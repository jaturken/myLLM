# Copyright 2023-2026 Sebastian Raschka, licensed under the Apache License 2.0 (see LICENSE.txt)
# Source: "Build a Large Language Model (From Scratch)" by Sebastian Raschka
#   - Book: https://www.manning.com/books/build-a-large-language-model-from-scratch
#   - Code repository: https://github.com/rasbt/LLMs-from-scratch
# Licensed under the Apache License, Version 2.0; see the LICENSE.txt file in this directory.

import math

import pytest
import tiktoken
import torch

from myllm.core.gpt import GPTModel
from myllm.data import create_dataloader_v1
from myllm.training import (
    calc_loss_batch,
    calc_loss_loader,
    load_checkpoint,
    save_checkpoint,
    train_model_simple,
)

TINY_CONFIG = {
    "vocab_size": 50257,  # the gpt2 tokenizer's vocabulary, used by create_dataloader_v1
    "context_length": 8,
    "emb_dim": 32,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.1,
    "qkv_bias": False,
}
CONTEXT_LENGTH = TINY_CONFIG["context_length"]
BATCH_SIZE = 2
DEVICE = torch.device("cpu")

TEXT = "Every effort moves you forward, one small step at a time. " * 20


@pytest.fixture
def tokenizer():
    return tiktoken.get_encoding("gpt2")


@pytest.fixture
def model():
    torch.manual_seed(123)
    return GPTModel(TINY_CONFIG)


def make_loader(text=TEXT, shuffle=False, drop_last=True):
    return create_dataloader_v1(
        text,
        batch_size=BATCH_SIZE,
        max_length=CONTEXT_LENGTH,
        stride=CONTEXT_LENGTH,
        shuffle=shuffle,
        drop_last=drop_last,
    )


def make_optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)


def test_calc_loss_loader_of_empty_loader_is_nan(model):
    loader = make_loader(text="Too short")
    assert len(loader) == 0

    assert math.isnan(calc_loss_loader(loader, model, DEVICE))


def test_calc_loss_loader_averages_the_first_num_batches(model):
    model.eval()
    loader = make_loader()
    num_batches = 3

    with torch.no_grad():
        batch_losses = [calc_loss_batch(x, y, model, DEVICE).item() for x, y in loader]
        loss = calc_loss_loader(loader, model, DEVICE, num_batches=num_batches)
        loss_all = calc_loss_loader(loader, model, DEVICE, num_batches=len(loader) + 10)

    assert loss == pytest.approx(sum(batch_losses[:num_batches]) / num_batches)
    assert loss_all == pytest.approx(sum(batch_losses) / len(batch_losses))


def test_train_model_simple_tracks_and_reduces_loss(model, tokenizer, capsys):
    torch.manual_seed(123)
    train_loader = make_loader(shuffle=True)
    val_loader = make_loader(drop_last=False)
    num_epochs, eval_freq = 3, 4

    train_losses, val_losses, tokens_seen = train_model_simple(
        model,
        train_loader,
        val_loader,
        make_optimizer(model),
        DEVICE,
        num_epochs=num_epochs,
        eval_freq=eval_freq,
        eval_iter=2,
        start_context="Every effort moves you",
        tokenizer=tokenizer,
    )

    # The first evaluation is at step 0, then every eval_freq steps
    num_steps = num_epochs * len(train_loader)
    assert len(train_losses) == len(val_losses) == math.ceil(num_steps / eval_freq)
    tokens_per_step = BATCH_SIZE * CONTEXT_LENGTH
    assert tokens_seen == [(step + 1) * tokens_per_step for step in range(0, num_steps, eval_freq)]
    assert train_losses[-1] < train_losses[0]

    # One "Ep ..." line per evaluation, plus one generated sample per epoch
    lines = capsys.readouterr().out.splitlines()
    assert sum(line.startswith("Ep ") for line in lines) == len(train_losses)
    assert sum(line.startswith("Every effort moves you") for line in lines) == num_epochs


def test_checkpoint_round_trip(model, tmp_path):
    optimizer = make_optimizer(model)
    inputs, targets = next(iter(make_loader()))
    calc_loss_batch(inputs, targets, model, DEVICE).backward()
    optimizer.step()  # so that the optimizer has state to save
    path = tmp_path / "model_and_optimizer.pth"

    save_checkpoint(path, model, optimizer)

    torch.manual_seed(0)
    restored = GPTModel(TINY_CONFIG)
    restored_optimizer = make_optimizer(restored)
    load_checkpoint(path, restored, restored_optimizer)

    for name, tensor in model.state_dict().items():
        assert torch.equal(restored.state_dict()[name], tensor), name
    saved_state = optimizer.state_dict()["state"]
    restored_state = restored_optimizer.state_dict()["state"]
    assert saved_state.keys() == restored_state.keys()
    for key, state in saved_state.items():
        for name, value in state.items():
            assert torch.equal(restored_state[key][name], value), (key, name)


def test_checkpoint_without_optimizer(model, tmp_path):
    path = tmp_path / "model.pth"

    save_checkpoint(path, model)

    restored = GPTModel(TINY_CONFIG)
    load_checkpoint(path, restored)
    for name, tensor in model.state_dict().items():
        assert torch.equal(restored.state_dict()[name], tensor), name
    with pytest.raises(ValueError, match="no optimizer state"):
        load_checkpoint(path, restored, make_optimizer(restored))
