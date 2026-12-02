# Copyright 2023-2026 Sebastian Raschka, licensed under the Apache License 2.0 (see LICENSE.txt)
# Source: "Build a Large Language Model (From Scratch)" by Sebastian Raschka
#   - Book: https://www.manning.com/books/build-a-large-language-model-from-scratch
#   - Code repository: https://github.com/rasbt/LLMs-from-scratch
# Licensed under the Apache License, Version 2.0; see the LICENSE.txt file in this directory.

"""Download OpenAI's GPT-2 checkpoints and load them into ``GPTModel``.

This follows the chapter 5 weight-loading code of the book (``gpt_download.py`` and
``load_weights_into_gpt``), with TensorFlow replaced by ``tf_checkpoint.read_tf_checkpoint``.
"""

import http.client
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ..constants import GPT_CONFIG_124M, GPT2_MODEL_CONFIGS
from ..core.gpt import GPTModel
from .tf_checkpoint import read_tf_checkpoint

GPT2_SIZES = tuple(GPT2_MODEL_CONFIGS)  # ("124M", "355M", "774M", "1558M")

# The same files the book downloads; only checkpoint, hparams.json and model.ckpt.{index,data-*}
# are needed for loading (encoder.json and vocab.bpe are the tokenizer, model.ckpt.meta the TF graph)
GPT2_FILES = (
    "checkpoint",
    "encoder.json",
    "hparams.json",
    "model.ckpt.data-00000-of-00001",
    "model.ckpt.index",
    "model.ckpt.meta",
    "vocab.bpe",
)

_BASE_URL = "https://openaipublic.blob.core.windows.net/gpt-2/models"
_BACKUP_BASE_URL = "https://f001.backblazeb2.com/file/LLMs-from-scratch/gpt2"
_CHUNK_SIZE = 1 << 20  # 1 MiB
_TIMEOUT = 60  # seconds


def download_gpt2(model_size="124M", models_dir="models/gpt2"):
    """Download an OpenAI GPT-2 checkpoint into ``models_dir/model_size``.

    Files that already exist with the expected size are skipped. If OpenAI's server fails,
    the book's backup mirror is tried. Raises ``RuntimeError`` if a file cannot be downloaded.

    Returns:
        The model directory, ready to pass to ``load_gpt2`` / ``load_gpt2_params``.
    """
    if model_size not in GPT2_SIZES:
        raise ValueError(f"Unknown GPT-2 size {model_size!r}; expected one of {GPT2_SIZES}")

    model_dir = Path(models_dir) / model_size
    model_dir.mkdir(parents=True, exist_ok=True)
    for filename in GPT2_FILES:
        urls = [f"{base}/{model_size}/{filename}" for base in (_BASE_URL, _BACKUP_BASE_URL)]
        _download_file(urls, model_dir / filename)
    return model_dir


def _download_file(urls, destination):
    """Download ``destination`` from the first of ``urls`` that works."""
    errors = []
    for url in urls:
        if errors:
            print(f"Download failed ({errors[-1]}). Trying backup URL: {url}")
        try:
            _download(url, destination)
            return
        except (OSError, http.client.HTTPException) as e:  # URLError is an OSError
            errors.append(f"{url}: {e}")
    raise RuntimeError(f"Failed to download {destination.name}:\n  " + "\n  ".join(errors))


def _download(url, destination):
    with urllib.request.urlopen(url, timeout=_TIMEOUT) as response:
        expected = int(response.headers.get("Content-Length", 0))
        if expected and destination.is_file() and destination.stat().st_size == expected:
            print(f"File already exists and is up-to-date: {destination}")
            return

        # Write to a temporary file first, so an interrupted download never looks complete
        partial = destination.with_name(destination.name + ".part")
        received = 0
        with (
            open(partial, "wb") as f,
            tqdm(total=expected or None, unit="iB", unit_scale=True, desc=destination.name) as bar,
        ):
            while chunk := response.read(_CHUNK_SIZE):
                f.write(chunk)
                received += len(chunk)
                bar.update(len(chunk))

    if expected and received != expected:
        raise OSError(f"incomplete download: got {received} of {expected} bytes")
    partial.replace(destination)


def load_gpt2_params(model_dir):
    """Read a downloaded GPT-2 checkpoint into numpy arrays.

    Returns ``(settings, params)``, like the book's ``download_and_load_gpt2``. ``settings`` is
    the parsed ``hparams.json``. ``params`` holds the weights, nested as
    ``{"wte", "wpe", "g", "b", "blocks": [{"attn": {"c_attn": {"w", "b"}, ...}, ...}, ...]}``.
    """
    model_dir = Path(model_dir)
    settings = json.loads((model_dir / "hparams.json").read_text(encoding="utf-8"))
    tensors = read_tf_checkpoint(_checkpoint_prefix(model_dir))

    params = {"blocks": [{} for _ in range(settings["n_layer"])]}
    for name, array in tensors.items():
        parts = name.split("/")[1:]  # skip the "model/" prefix

        # Per-layer weights live under "h0", "h1", ...; everything else goes to the top level
        target = params
        if parts[0].startswith("h"):
            target = params["blocks"][int(parts[0][1:])]

        for key in parts[1:-1]:
            target = target.setdefault(key, {})
        # The Conv1D weights are stored as (1, in, out); drop the singleton dimension
        target[parts[-1]] = np.squeeze(array)

    return settings, params


def _checkpoint_prefix(model_dir):
    """Path prefix of the latest checkpoint in ``model_dir``.

    Replaces ``tf.train.latest_checkpoint``. The ``checkpoint`` file is a one-line text
    protobuf such as ``model_checkpoint_path: "model.ckpt"``.
    """
    name = "model.ckpt"
    state_file = model_dir / "checkpoint"
    if state_file.is_file():
        match = re.search(
            r'^model_checkpoint_path:\s*"([^"]+)"', state_file.read_text(encoding="utf-8"), re.M
        )
        if match:
            name = match.group(1)
    return model_dir / name


def gpt2_config_from_hparams(settings, drop_rate=GPT_CONFIG_124M["drop_rate"]):
    """Translate OpenAI's ``hparams.json`` into a ``GPTModel`` config."""
    return {
        "vocab_size": settings["n_vocab"],
        "context_length": settings["n_ctx"],
        "emb_dim": settings["n_embd"],
        "n_heads": settings["n_head"],
        "n_layers": settings["n_layer"],
        "drop_rate": drop_rate,
        "qkv_bias": True,  # GPT-2 has biases in the query/key/value projections
    }


def _assign(param, array):
    """Copy a numpy array into an existing parameter, checking the shape first."""
    if param is None:
        raise ValueError("GPTModel has no parameter for this weight; build it with qkv_bias=True")
    if tuple(param.shape) != array.shape:
        raise ValueError(f"Shape mismatch. Model: {tuple(param.shape)}, checkpoint: {array.shape}")
    with torch.no_grad():
        param.copy_(torch.from_numpy(array))


def load_weights_into_gpt(gpt, params):
    """Copy GPT-2 weights (as returned by ``load_gpt2_params``) into ``gpt`` in place."""
    _assign(gpt.pos_emb.weight, params["wpe"])
    _assign(gpt.tok_emb.weight, params["wte"])

    for block, p in zip(gpt.trf_blocks, params["blocks"], strict=True):
        att, mlp = p["attn"], p["mlp"]

        # OpenAI fuses the query/key/value projections into one matrix (c_attn); split it.
        # OpenAI's Conv1D stores weights as (in, out), while nn.Linear expects (out, in): transpose.
        q_w, k_w, v_w = np.split(att["c_attn"]["w"], 3, axis=-1)
        q_b, k_b, v_b = np.split(att["c_attn"]["b"], 3, axis=-1)
        _assign(block.att.W_query.weight, q_w.T)
        _assign(block.att.W_key.weight, k_w.T)
        _assign(block.att.W_value.weight, v_w.T)
        _assign(block.att.W_query.bias, q_b)
        _assign(block.att.W_key.bias, k_b)
        _assign(block.att.W_value.bias, v_b)

        _assign(block.att.out_proj.weight, att["c_proj"]["w"].T)
        _assign(block.att.out_proj.bias, att["c_proj"]["b"])

        _assign(block.ff.layers[0].weight, mlp["c_fc"]["w"].T)
        _assign(block.ff.layers[0].bias, mlp["c_fc"]["b"])
        _assign(block.ff.layers[2].weight, mlp["c_proj"]["w"].T)
        _assign(block.ff.layers[2].bias, mlp["c_proj"]["b"])

        _assign(block.norm1.scale, p["ln_1"]["g"])
        _assign(block.norm1.shift, p["ln_1"]["b"])
        _assign(block.norm2.scale, p["ln_2"]["g"])
        _assign(block.norm2.shift, p["ln_2"]["b"])

    _assign(gpt.final_norm.scale, params["g"])
    _assign(gpt.final_norm.shift, params["b"])
    # GPT-2 ties the output head to the token embedding (weight tying)
    _assign(gpt.out_head.weight, params["wte"])


def load_gpt2(model_dir):
    """Build a ``GPTModel`` from a downloaded GPT-2 checkpoint, in eval mode.

    The config is taken from the checkpoint's ``hparams.json``. Example::

        model = load_gpt2(download_gpt2("355M"))
    """
    settings, params = load_gpt2_params(model_dir)
    model = GPTModel(gpt2_config_from_hparams(settings))
    load_weights_into_gpt(model, params)
    model.eval()
    return model
