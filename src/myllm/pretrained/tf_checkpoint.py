# Copyright 2023-2026 Sebastian Raschka, licensed under the Apache License 2.0 (see LICENSE.txt)
# Source: "Build a Large Language Model (From Scratch)" by Sebastian Raschka
#   - Book: https://www.manning.com/books/build-a-large-language-model-from-scratch
#   - Code repository: https://github.com/rasbt/LLMs-from-scratch
# Licensed under the Apache License, Version 2.0; see the LICENSE.txt file in this directory.

"""Read TensorFlow checkpoints with plain Python and numpy (no TensorFlow needed).

OpenAI published the GPT-2 weights as TensorFlow checkpoints. A checkpoint with the path
prefix ``model.ckpt`` consists of two files:

* ``model.ckpt.data-00000-of-00001``: the raw bytes of every tensor, back to back, uncompressed.
* ``model.ckpt.index``: the table of contents. For each tensor name it records the dtype,
  the shape, and the byte range the tensor occupies in the data file.

The index is a LevelDB "SSTable" (sorted string table). It is a sequence of data blocks
holding sorted key/value pairs, followed by an index block that points to those data blocks,
and a fixed-size footer at the very end that points to the index block. The keys are tensor
names such as ``model/h0/attn/c_attn/w``. Each value is a serialized ``BundleEntryProto``
protobuf message. The entry with the empty key ``""`` holds a ``BundleHeaderProto``
describing the checkpoint as a whole.

This module decodes just enough of both formats to read the GPT-2 checkpoints, which are
single-shard, little-endian, uncompressed and contain only float32 tensors. Anything else
raises ``ValueError``.

References:

* SSTable layout: https://github.com/google/leveldb/blob/main/doc/table_format.md
* Protobuf wire format: https://protobuf.dev/programming-guides/encoding/
* Message definitions: tensorflow/core/protobuf/tensor_bundle.proto in the TensorFlow repo
"""

import math
import struct
from pathlib import Path

import numpy as np

_TABLE_MAGIC = 0xDB4775248B80FB57  # last 8 bytes of every SSTable file
_FOOTER_SIZE = 48  # two block handles, padded to 40 bytes, plus the 8-byte magic number
_NO_COMPRESSION = 0  # block trailer compression type
_DT_FLOAT = 1  # tensorflow.DataType.DT_FLOAT
_LITTLE_ENDIAN = 0  # tensorflow.BundleHeaderProto.Endianness.LITTLE


def read_tf_checkpoint(prefix):
    """Load every tensor of a TensorFlow checkpoint as a numpy array.

    Replaces ``tf.train.list_variables`` + ``tf.train.load_variable``.

    Args:
        prefix: checkpoint path prefix, e.g. ``models/gpt2/124M/model.ckpt``
            (without the ``.index`` / ``.data-*`` suffix).

    Returns:
        Dict mapping each variable name (e.g. ``model/wte``) to a float32 array with the
        shape stored in the checkpoint.
    """
    index = _read_sstable(Path(f"{prefix}.index"))

    header = index.pop(b"", None)
    if header is None:
        raise ValueError(f"{prefix}.index has no checkpoint header entry")
    _check_header(_parse_proto(header), prefix)

    tensors = {}
    with open(f"{prefix}.data-00000-of-00001", "rb") as data_file:
        for key, value in index.items():
            name = key.decode("utf-8")
            tensors[name] = _read_tensor(data_file, name, _parse_proto(value))
    return tensors


def _check_header(header, prefix):
    # BundleHeaderProto: int32 num_shards = 1; Endianness endianness = 2; VersionDef version = 3
    num_shards = header.get(1, [1])[0]
    if num_shards != 1:
        raise ValueError(f"{prefix}: sharded checkpoints are not supported ({num_shards} shards)")
    if header.get(2, [_LITTLE_ENDIAN])[0] != _LITTLE_ENDIAN:
        raise ValueError(f"{prefix}: big-endian checkpoints are not supported")


def _read_tensor(data_file, name, entry):
    # BundleEntryProto: DataType dtype = 1; TensorShapeProto shape = 2; int32 shard_id = 3;
    #                   int64 offset = 4; int64 size = 5; fixed32 crc32c = 6; slices = 7
    dtype = entry.get(1, [0])[0]
    if dtype != _DT_FLOAT:
        raise ValueError(f"{name}: unsupported dtype {dtype} (only float32 is supported)")
    if entry.get(3, [0])[0] != 0 or 7 in entry:
        raise ValueError(f"{name}: sharded or partitioned tensors are not supported")

    shape = _parse_shape(entry[2][0]) if 2 in entry else ()
    offset = entry.get(4, [0])[0]
    size = entry.get(5, [0])[0]
    count = math.prod(shape)
    if size != count * 4:
        raise ValueError(f"{name}: {size} bytes stored for a float32 tensor of shape {shape}")

    # Read each tensor separately so the (multi-GB) data file is never held in memory at once
    data_file.seek(offset)
    array = np.fromfile(data_file, dtype="<f4", count=count)
    if array.size != count:
        raise ValueError(f"{name}: data file is truncated")
    return array.reshape(shape)


def _parse_shape(buf):
    # TensorShapeProto: repeated Dim dim = 2, where Dim is { int64 size = 1; string name = 2 }
    return tuple(_parse_proto(dim).get(1, [0])[0] for dim in _parse_proto(buf).get(2, []))


def _read_sstable(path):
    """Return ``{key: value}`` for every entry of an SSTable file."""
    table = path.read_bytes()
    if len(table) < _FOOTER_SIZE or struct.unpack("<Q", table[-8:])[0] != _TABLE_MAGIC:
        raise ValueError(f"{path} is not a TensorFlow checkpoint index (bad magic number)")

    # Footer: metaindex handle, then index handle; each handle is (varint offset, varint size)
    footer = table[-_FOOTER_SIZE:]
    _, pos = _read_varint(footer, 0)  # metaindex offset (unused)
    _, pos = _read_varint(footer, pos)  # metaindex size (unused)
    index_offset, pos = _read_varint(footer, pos)
    index_size, _ = _read_varint(footer, pos)

    # The index block maps (a key >= the last key of) each data block to that block's handle
    entries = {}
    for _, handle in _iter_block(table, index_offset, index_size):
        block_offset, pos = _read_varint(handle, 0)
        block_size, _ = _read_varint(handle, pos)
        entries.update(_iter_block(table, block_offset, block_size))
    return entries


def _iter_block(table, offset, size):
    """Yield the ``(key, value)`` pairs stored in one SSTable block.

    A block holds its entries, then ``num_restarts`` uint32 restart offsets, then
    ``num_restarts`` itself. Right after the block comes a 5-byte trailer: a compression type
    byte and a CRC. Each entry is ``varint shared | varint non_shared | varint value_len |
    key_suffix | value``. The key reuses the first ``shared`` bytes of the previous key
    (prefix compression), and ``key_suffix`` supplies the remaining ``non_shared`` bytes.
    """
    if offset + size + 5 > len(table):
        raise ValueError("checkpoint index is truncated")
    if table[offset + size] != _NO_COMPRESSION:
        raise ValueError("compressed checkpoint index blocks are not supported")

    block = table[offset : offset + size]
    (num_restarts,) = struct.unpack_from("<I", block, size - 4)
    entries_end = size - 4 - 4 * num_restarts

    pos, key = 0, b""
    while pos < entries_end:
        shared, pos = _read_varint(block, pos)
        non_shared, pos = _read_varint(block, pos)
        value_len, pos = _read_varint(block, pos)
        key = key[:shared] + block[pos : pos + non_shared]
        pos += non_shared
        yield key, block[pos : pos + value_len]
        pos += value_len


def _parse_proto(buf):
    """Decode a protobuf message into ``{field_number: [values]}``.

    Without the ``.proto`` schema, the wire format only reveals each field's number and wire
    type. So varints come back as ints, and length-delimited fields (strings, bytes, nested
    messages) and fixed-width fields come back as raw bytes. Callers interpret them.
    """
    fields = {}
    pos = 0
    while pos < len(buf):
        tag, pos = _read_varint(buf, pos)
        field, wire_type = tag >> 3, tag & 0x7
        if wire_type == 0:  # varint
            value, pos = _read_varint(buf, pos)
        elif wire_type == 1:  # 64-bit fixed
            value, pos = buf[pos : pos + 8], pos + 8
        elif wire_type == 2:  # length-delimited
            length, pos = _read_varint(buf, pos)
            value, pos = buf[pos : pos + length], pos + length
        elif wire_type == 5:  # 32-bit fixed
            value, pos = buf[pos : pos + 4], pos + 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type}")
        fields.setdefault(field, []).append(value)
    return fields


def _read_varint(buf, pos):
    """Decode a base-128 varint (7 bits per byte, least significant group first).

    Returns ``(value, position after the varint)``.
    """
    result = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if byte < 0x80:
            return result, pos
        shift += 7
