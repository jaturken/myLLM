# Copyright 2023-2026 Sebastian Raschka, licensed under the Apache License 2.0 (see LICENSE.txt)
# Source: "Build a Large Language Model (From Scratch)" by Sebastian Raschka
#   - Book: https://www.manning.com/books/build-a-large-language-model-from-scratch
#   - Code repository: https://github.com/rasbt/LLMs-from-scratch
# Licensed under the Apache License, Version 2.0; see the LICENSE.txt file in this directory.

import pytest
import tiktoken
import torch

from myllm.core.gpt import GPTModel
from myllm.generate_text import generate, generate_text_simple
from myllm.tokenization import text_to_token_ids, token_ids_to_text

TINY_CONFIG = {
    "vocab_size": 100,
    "context_length": 8,
    "emb_dim": 16,
    "n_heads": 2,
    "n_layers": 2,
    "drop_rate": 0.1,
    "qkv_bias": False,
}
CONTEXT_SIZE = TINY_CONFIG["context_length"]


@pytest.fixture
def model():
    torch.manual_seed(123)
    model = GPTModel(TINY_CONFIG)
    model.eval()
    return model


@pytest.fixture
def idx():
    return torch.tensor([[1, 2, 3]])


def test_generate_defaults_match_greedy(model, idx):
    expected = generate_text_simple(model, idx, 10, CONTEXT_SIZE)

    out = generate(model, idx, 10, CONTEXT_SIZE)

    assert torch.equal(out, expected)


def test_generate_sampling_is_reproducible(model, idx):
    outputs = []
    for _ in range(2):
        torch.manual_seed(123)
        outputs.append(
            generate(model, idx, 10, CONTEXT_SIZE, temperature=1.4, top_k=25)
        )

    assert outputs[0].shape == (1, 13)
    assert torch.equal(outputs[0], outputs[1])


def test_generate_top_k_one_matches_greedy(model, idx):
    expected = generate_text_simple(model, idx, 10, CONTEXT_SIZE)

    out = generate(model, idx, 10, CONTEXT_SIZE, temperature=1.4, top_k=1)

    assert torch.equal(out, expected)


def test_generate_stops_at_eos(model, idx):
    greedy = generate_text_simple(model, idx, 10, CONTEXT_SIZE)
    eos_id = greedy[0, idx.shape[1]].item()  # the first token to be generated

    out = generate(model, idx, 10, CONTEXT_SIZE, eos_id=eos_id)

    assert torch.equal(out, idx)  # the EOS token itself is not appended


def test_token_ids_round_trip():
    tokenizer = tiktoken.get_encoding("gpt2")
    text = "Every effort moves you<|endoftext|>"

    token_ids = text_to_token_ids(text, tokenizer)

    assert token_ids.shape[0] == 1
    assert token_ids_to_text(token_ids, tokenizer) == text
