# Copyright 2023-2026 Sebastian Raschka, licensed under the Apache License 2.0 (see LICENSE.txt)
# Source: "Build a Large Language Model (From Scratch)" by Sebastian Raschka
#   - Book: https://www.manning.com/books/build-a-large-language-model-from-scratch
#   - Code repository: https://github.com/rasbt/LLMs-from-scratch
# Licensed under the Apache License, Version 2.0; see the LICENSE.txt file in this directory.

import math
from pathlib import Path

import pytest
import tiktoken
import torch
from torch.utils.data import DataLoader, TensorDataset

from myllm.constants import gpt2_config
from myllm.core.gpt import GPTModel
from myllm.finetuning.classification import (
    calc_accuracy_loader,
    calc_loss_batch,
    calc_loss_loader,
    classify_review,
    make_classifier,
    train_classifier_simple,
)
from myllm.training import load_checkpoint

SPAM_CLASSIFIER_PATH = (
    Path(__file__).resolve().parents[1] / "models/spam-classifier/review_classifier.pth"
)
PAD_TOKEN_ID = 50256  # <|endoftext|>

# The messages the book classifies in section 6.8
SPAM_TEXT = (
    "You are a winner you have been specially selected to receive $1000 cash or a $2000 award."
)
HAM_TEXT = "Hey, just wanted to check if we're still on for dinner tonight? Let me know!"

TINY_CONFIG = {
    "vocab_size": 50,
    "context_length": 8,
    "emb_dim": 16,
    "n_heads": 2,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": False,
}
NUM_CLASSES = 2
BATCH_SIZE = 4
DEVICE = torch.device("cpu")


@pytest.fixture
def model():
    """A tiny GPTModel with a classification head, as chapter 6 builds it."""
    torch.manual_seed(123)
    model = GPTModel(TINY_CONFIG)
    return make_classifier(model, NUM_CLASSES)


def make_loader(num_examples=32, seed=0, shuffle=False, drop_last=True):
    """Random token sequences, labeled 1 if the last token is in the vocabulary's upper half."""
    generator = torch.Generator().manual_seed(seed)
    shape = (num_examples, TINY_CONFIG["context_length"])
    inputs = torch.randint(0, TINY_CONFIG["vocab_size"], shape, generator=generator)
    labels = (inputs[:, -1] >= TINY_CONFIG["vocab_size"] // 2).long()
    return DataLoader(
        TensorDataset(inputs, labels), batch_size=BATCH_SIZE, shuffle=shuffle, drop_last=drop_last
    )


def test_calc_loss_batch_uses_last_token_logits(model):
    inputs, labels = next(iter(make_loader()))

    loss = calc_loss_batch(inputs, labels, model, DEVICE)

    expected = torch.nn.functional.cross_entropy(model(inputs)[:, -1, :], labels)
    assert loss.item() == pytest.approx(expected.item())


def test_calc_loss_loader_of_empty_loader_is_nan(model):
    loader = make_loader(num_examples=BATCH_SIZE - 1)  # drop_last leaves no batch
    assert len(loader) == 0

    assert math.isnan(calc_loss_loader(loader, model, DEVICE))


def test_calc_loss_loader_averages_the_first_num_batches(model):
    loader = make_loader()
    num_batches = 3

    with torch.no_grad():
        batch_losses = [calc_loss_batch(x, y, model, DEVICE).item() for x, y in loader]
        loss = calc_loss_loader(loader, model, DEVICE, num_batches=num_batches)
        loss_all = calc_loss_loader(loader, model, DEVICE, num_batches=len(loader) + 10)

    assert loss == pytest.approx(sum(batch_losses[:num_batches]) / num_batches)
    assert loss_all == pytest.approx(sum(batch_losses) / len(batch_losses))


def test_calc_accuracy_loader_counts_correct_last_token_predictions(model):
    loader = make_loader()
    num_batches = 3

    with torch.no_grad():
        correct = [(model(x)[:, -1, :].argmax(dim=-1) == y).sum().item() for x, y in loader]
    accuracy = calc_accuracy_loader(loader, model, DEVICE, num_batches=num_batches)
    accuracy_all = calc_accuracy_loader(loader, model, DEVICE, num_batches=len(loader) + 10)

    assert accuracy == pytest.approx(sum(correct[:num_batches]) / (num_batches * BATCH_SIZE))
    assert accuracy_all == pytest.approx(sum(correct) / (len(loader) * BATCH_SIZE))
    assert 0.0 <= accuracy_all <= 1.0
    assert not model.training  # left in eval mode


def test_train_classifier_simple_tracks_and_reduces_loss(model, capsys):
    torch.manual_seed(123)
    train_loader = make_loader(shuffle=True)
    val_loader = make_loader(num_examples=16, seed=1, drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    num_epochs, eval_freq = 3, 4

    train_losses, val_losses, train_accs, val_accs, examples_seen = train_classifier_simple(
        model,
        train_loader,
        val_loader,
        optimizer,
        DEVICE,
        num_epochs=num_epochs,
        eval_freq=eval_freq,
        eval_iter=2,
    )

    # The first evaluation is at step 0, then every eval_freq steps; accuracy after each epoch
    num_steps = num_epochs * len(train_loader)
    assert len(train_losses) == len(val_losses) == math.ceil(num_steps / eval_freq)
    assert len(train_accs) == len(val_accs) == num_epochs
    assert examples_seen == num_steps * BATCH_SIZE
    assert train_losses[-1] < train_losses[0]

    # One "Ep ..." line per evaluation and one accuracy line per epoch
    lines = capsys.readouterr().out.splitlines()
    assert sum(line.startswith("Ep ") for line in lines) == len(train_losses)
    assert sum(line.startswith("Training accuracy: ") for line in lines) == num_epochs


@pytest.fixture
def tokenizer():
    return tiktoken.get_encoding("gpt2")


@pytest.fixture
def gpt2_vocab_classifier():
    """The tiny classifier with GPT-2's vocabulary, so it accepts real tokenizer output."""
    torch.manual_seed(123)
    model = GPTModel({**TINY_CONFIG, "vocab_size": 50257})
    return make_classifier(model, NUM_CLASSES)


def test_classify_review_pads_and_truncates_to_max_length(gpt2_vocab_classifier, tokenizer):
    model = gpt2_vocab_classifier
    model_inputs = []
    model.register_forward_pre_hook(lambda module, args: model_inputs.append(args[0]))
    max_length = 6
    short = tokenizer.encode("Hi there")
    long = tokenizer.encode(SPAM_TEXT)
    assert len(short) < max_length < len(long)

    classify_review("Hi there", model, tokenizer, DEVICE, max_length=max_length)
    classify_review(SPAM_TEXT, model, tokenizer, DEVICE, max_length=max_length)

    assert model_inputs[0].tolist() == [short + [PAD_TOKEN_ID] * (max_length - len(short))]
    assert model_inputs[1].tolist() == [long[:max_length]]


def test_classify_review_returns_spam_for_label_1(gpt2_vocab_classifier, tokenizer):
    model = gpt2_vocab_classifier
    model.train()

    def classify_with_bias(bias):
        # A zero weight makes the prediction depend on the bias only
        with torch.no_grad():
            model.out_head.weight.zero_()
            model.out_head.bias.copy_(torch.tensor(bias))
        return classify_review(HAM_TEXT, model, tokenizer, DEVICE, max_length=8)

    assert classify_with_bias([0.0, 1.0]) == "spam"
    assert classify_with_bias([1.0, 0.0]) == "not spam"
    assert not model.training  # left in eval mode


def test_classify_review_rejects_bad_max_length(gpt2_vocab_classifier, tokenizer):
    context_length = TINY_CONFIG["context_length"]

    with pytest.raises(ValueError, match="max_length must be specified"):
        classify_review(HAM_TEXT, gpt2_vocab_classifier, tokenizer, DEVICE)
    with pytest.raises(ValueError, match="exceeds model's supported context length"):
        classify_review(
            HAM_TEXT, gpt2_vocab_classifier, tokenizer, DEVICE, max_length=context_length + 1
        )


@pytest.mark.skipif(
    not SPAM_CLASSIFIER_PATH.is_file(),
    reason=(
        f"Finetuned spam classifier not found at {SPAM_CLASSIFIER_PATH} "
        "(run `uv run train-spam-classifier`)"
    ),
)
def test_finetuned_classifier_reproduces_book_examples(tokenizer):
    model = make_classifier(GPTModel({**gpt2_config("124M"), "drop_rate": 0.0}), NUM_CLASSES)
    load_checkpoint(SPAM_CLASSIFIER_PATH, model, map_location=DEVICE)

    # The results printed in section 6.8 of the book, with the training length of 120 tokens
    assert classify_review(SPAM_TEXT, model, tokenizer, DEVICE, max_length=120) == "spam"
    assert classify_review(HAM_TEXT, model, tokenizer, DEVICE, max_length=120) == "not spam"


def test_make_classifier_trains_only_the_head_last_block_and_final_norm():
    model = make_classifier(GPTModel(TINY_CONFIG), NUM_CLASSES)

    assert model.out_head.out_features == NUM_CLASSES
    assert model.out_head.in_features == TINY_CONFIG["emb_dim"]
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert trainable == {
        name
        for name, _ in model.named_parameters()
        if name.startswith(
            ("out_head.", "final_norm.", f"trf_blocks.{TINY_CONFIG['n_layers'] - 1}.")
        )
    }
    assert trainable  # something is left to train


def test_train_spam_classifier_script_imports():
    # The chapter 6 run lives in the package; importing it must not start a run
    from myllm.finetuning.classification import train_spam_classifier

    assert callable(train_spam_classifier.main)
