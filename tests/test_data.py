# Copyright 2023-2026 Sebastian Raschka, licensed under the Apache License 2.0 (see LICENSE.txt)
# Source: "Build a Large Language Model (From Scratch)" by Sebastian Raschka
#   - Book: https://www.manning.com/books/build-a-large-language-model-from-scratch
#   - Code repository: https://github.com/rasbt/LLMs-from-scratch
# Licensed under the Apache License, Version 2.0; see the LICENSE.txt file in this directory.

import pytest
import tiktoken

from myllm.data import GPTDatasetV1, create_dataloader_v1, load_text

TEXT = "Every effort moves you forward, one small step at a time. " * 20


def test_load_text_reads_existing_file(tmp_path):
    path = tmp_path / "story.txt"
    path.write_text("I HAD always thought", encoding="utf-8")

    assert load_text(path, url="http://unused.invalid") == "I HAD always thought"


def test_load_text_without_file_or_url_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_text(tmp_path / "missing.txt")


def test_dataset_targets_are_inputs_shifted_by_one():
    tokenizer = tiktoken.get_encoding("gpt2")
    token_ids = tokenizer.encode(TEXT)
    max_length, stride = 4, 3

    dataset = GPTDatasetV1(TEXT, tokenizer, max_length=max_length, stride=stride)

    assert len(dataset) == len(range(0, len(token_ids) - max_length, stride))
    for i in (0, 1, len(dataset) - 1):
        inputs, targets = dataset[i]
        start = i * stride
        assert inputs.tolist() == token_ids[start : start + max_length]
        assert targets.tolist() == token_ids[start + 1 : start + max_length + 1]


def test_create_dataloader_batch_shapes():
    batch_size, max_length = 2, 8

    loader = create_dataloader_v1(
        TEXT, batch_size=batch_size, max_length=max_length, stride=max_length, shuffle=False
    )

    assert len(loader) > 0
    for inputs, targets in loader:
        assert inputs.shape == targets.shape == (batch_size, max_length)
