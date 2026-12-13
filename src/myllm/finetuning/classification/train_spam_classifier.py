# Copyright 2023-2026 Sebastian Raschka, licensed under the Apache License 2.0 (see LICENSE.txt)
# Source: "Build a Large Language Model (From Scratch)" by Sebastian Raschka
#   - Book: https://www.manning.com/books/build-a-large-language-model-from-scratch
#   - Code repository: https://github.com/rasbt/LLMs-from-scratch
# Licensed under the Apache License, Version 2.0; see the LICENSE.txt file in this directory.

"""Finetune GPT-2 124M as a spam classifier, as in chapter 6 of the book.

Run it from the repository root, since the data and outputs go to ``data/`` and ``models/``
under the current directory::

    uv run train-spam-classifier
    uv run python -m myllm.finetuning.classification.train_spam_classifier

Add ``--test_mode`` for a quick check with a tiny untrained model on the CPU.
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import tiktoken
import torch
from torch.utils.data import DataLoader

from myllm.core.gpt import GPTModel
from myllm.pretrained import (
    download_gpt2,
    gpt2_config_from_hparams,
    load_gpt2_params,
    load_weights_into_gpt,
)
from myllm.training import get_device, save_checkpoint

from . import (
    calc_accuracy_loader,
    classify_review,
    make_classifier,
    train_classifier_simple,
)
from .spam_data import prepare_spam_datasets

SETTINGS = {
    "learning_rate": 5e-5,
    "weight_decay": 0.1,
    "num_epochs": 5,
    "batch_size": 8,
    "eval_freq": 50,  # Evaluate the loss every 50 steps...
    "eval_iter": 5,  # ...on the first 5 batches of each loader
    "train_frac": 0.7,  # Train/validation split; the test set gets the remaining 20%
    "validation_frac": 0.1,
}

MODEL_SIZE = "124M"  # The GPT-2 checkpoint to finetune: "124M", "355M", "774M" or "1558M"
NUM_CLASSES = 2  # ham (0) and spam (1)

# Small untrained GPT model for testing purposes (--test_mode)
TEST_MODE_CONFIG = {
    "vocab_size": 50257,
    "context_length": 120,
    "drop_rate": 0.0,
    "qkv_bias": False,
    "emb_dim": 12,
    "n_layers": 1,
    "n_heads": 2,
}

DATA_DIR = Path("data/sms_spam_collection")
OUTPUT_DIR = Path("models/spam-classifier")
TEST_MODE_OUTPUT_DIR = Path("models/spam-classifier-test-mode")

# The messages the book classifies after finetuning (section 6.8): spam, then not spam
EXAMPLE_TEXTS = (
    "You are a winner you have been specially selected to receive $1000 cash or a $2000 award.",
    "Hey, just wanted to check if we're still on for dinner tonight? Let me know!",
)


def plot_values(epochs_seen, examples_seen, train_values, val_values, path, label="loss"):
    fig, ax1 = plt.subplots(figsize=(5, 3))

    # Plot training and validation values against epochs
    ax1.plot(epochs_seen, train_values, label=f"Training {label}")
    ax1.plot(epochs_seen, val_values, linestyle="-.", label=f"Validation {label}")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel(label.capitalize())
    ax1.legend()

    # Create a second x-axis for examples seen
    ax2 = ax1.twiny()  # Create a second x-axis that shares the same y-axis
    ax2.plot(examples_seen, train_values, alpha=0)  # Invisible plot for aligning ticks
    ax2.set_xlabel("Examples seen")

    fig.tight_layout()  # Adjust layout to make room
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Finetune a GPT model for classification",
    )
    parser.add_argument(
        "--test_mode",
        default=False,
        action="store_true",
        help=(
            "Finetune a tiny untrained model on the CPU instead of GPT-2, as a quick check that "
            "the script runs. Otherwise, it runs as in the chapter (recommended)."
        ),
    )
    args = parser.parse_args()

    ##############################
    # Download and prepare dataset
    ##############################

    tokenizer = tiktoken.get_encoding("gpt2")
    train_dataset, val_dataset, test_dataset = prepare_spam_datasets(
        DATA_DIR,
        tokenizer,
        train_frac=SETTINGS["train_frac"],
        validation_frac=SETTINGS["validation_frac"],
    )

    ##############################
    # Create data loaders
    ##############################

    torch.manual_seed(123)
    train_loader = DataLoader(
        train_dataset,
        batch_size=SETTINGS["batch_size"],
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=SETTINGS["batch_size"], num_workers=0, drop_last=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=SETTINGS["batch_size"], num_workers=0, drop_last=False
    )

    ##############################
    # Load pretrained model
    ##############################

    if args.test_mode:
        model_config = TEST_MODE_CONFIG
        model = GPTModel(model_config)
        model.eval()
        device = torch.device("cpu")
        output_dir = TEST_MODE_OUTPUT_DIR
    else:
        # Code as it is used in the main chapter
        settings, params = load_gpt2_params(download_gpt2(MODEL_SIZE))
        model_config = gpt2_config_from_hparams(settings, drop_rate=0.0)  # No dropout
        model = GPTModel(model_config)
        load_weights_into_gpt(model, params)
        device = get_device()
        output_dir = OUTPUT_DIR
    print(f"Using {device} device.")

    if train_dataset.max_length > model_config["context_length"]:
        raise ValueError(
            f"Dataset length {train_dataset.max_length} exceeds the model's context length "
            f"{model_config['context_length']}. Create the datasets with "
            f"max_length={model_config['context_length']}."
        )

    ##############################
    # Modify pretrained model
    ##############################

    torch.manual_seed(123)
    model = make_classifier(model, NUM_CLASSES)
    model.to(device)  # no assignment model = model.to(device) necessary for nn.Module classes

    ##############################
    # Finetune modified model
    ##############################

    start_time = time.time()
    torch.manual_seed(123)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=SETTINGS["learning_rate"], weight_decay=SETTINGS["weight_decay"]
    )

    num_epochs = SETTINGS["num_epochs"]
    train_losses, val_losses, train_accs, val_accs, examples_seen = train_classifier_simple(
        model,
        train_loader,
        val_loader,
        optimizer,
        device,
        num_epochs=num_epochs,
        eval_freq=SETTINGS["eval_freq"],
        eval_iter=SETTINGS["eval_iter"],
    )

    execution_time_minutes = (time.time() - start_time) / 60
    print(f"Training completed in {execution_time_minutes:.2f} minutes.")

    ##############################
    # After training
    ##############################

    output_dir.mkdir(parents=True, exist_ok=True)

    for label, train_values, val_values in (
        ("loss", train_losses, val_losses),
        ("accuracy", train_accs, val_accs),
    ):
        epochs_tensor = torch.linspace(0, num_epochs, len(train_values))
        examples_seen_tensor = torch.linspace(0, examples_seen, len(train_values))
        plot_path = output_dir / f"{label}-plot.pdf"
        plot_values(
            epochs_tensor, examples_seen_tensor, train_values, val_values, plot_path, label=label
        )
        print(f"Saved the {label} plot to {plot_path}")

    # Accuracy on the whole datasets, not only on the first eval_iter batches
    train_accuracy = calc_accuracy_loader(train_loader, model, device)
    val_accuracy = calc_accuracy_loader(val_loader, model, device)
    test_accuracy = calc_accuracy_loader(test_loader, model, device)
    print(f"Training accuracy: {train_accuracy * 100:.2f}%")
    print(f"Validation accuracy: {val_accuracy * 100:.2f}%")
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")

    checkpoint_path = output_dir / "review_classifier.pth"
    save_checkpoint(checkpoint_path, model)
    print(f"Saved the finetuned model to {checkpoint_path}")

    # Use the finetuned model as a spam classifier, with the padded length used in training
    for text in EXAMPLE_TEXTS:
        label = classify_review(text, model, tokenizer, device, max_length=train_dataset.max_length)
        print(f"{label}: {text}")


if __name__ == "__main__":
    main()
