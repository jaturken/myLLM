# Copyright 2023-2026 Sebastian Raschka, licensed under the Apache License 2.0 (see LICENSE.txt)
# Source: "Build a Large Language Model (From Scratch)" by Sebastian Raschka
#   - Book: https://www.manning.com/books/build-a-large-language-model-from-scratch
#   - Code repository: https://github.com/rasbt/LLMs-from-scratch
# Licensed under the Apache License, Version 2.0; see the LICENSE.txt file in this directory.

# This file can be run as a standalone script.
# It pretrains GPT-2 124M from scratch on a short story, as in chapter 5 of the book.

import time
from pathlib import Path

import matplotlib.pyplot as plt
import tiktoken
import torch
from matplotlib.ticker import MaxNLocator

from myllm.constants import GPT_CONFIG_124M
from myllm.core.gpt import GPTModel
from myllm.data import THE_VERDICT_URL, create_dataloader_v1, load_text
from myllm.generate_text import generate
from myllm.tokenization import text_to_token_ids, token_ids_to_text
from myllm.training import calc_loss_loader, get_device, save_checkpoint, train_model_simple

TRAIN_CONFIG = {
    **GPT_CONFIG_124M,
    "context_length": 256,  # Shortened context length (orig: 1024)
}

SETTINGS = {
    "learning_rate": 4e-4,
    "weight_decay": 0.1,
    "num_epochs": 10,
    "batch_size": 2,
    "eval_freq": 5,  # Evaluate every 5 steps...
    "eval_iter": 5,  # ...on the first 5 batches of each loader
    "train_ratio": 0.90,  # Train/validation split
}

DATA_PATH = Path("data/the-verdict.txt")
OUTPUT_DIR = Path("models/the-verdict")
START_CONTEXT = "Every effort moves you"


def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses, path):
    fig, ax1 = plt.subplots(figsize=(5, 3))

    # Plot training and validation loss against epochs
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))  # only show integer labels on x-axis

    # Create a second x-axis for tokens seen
    ax2 = ax1.twiny()  # Create a second x-axis that shares the same y-axis
    ax2.plot(tokens_seen, train_losses, alpha=0)  # Invisible plot for aligning ticks
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()  # Adjust layout to make room
    fig.savefig(path)
    plt.close(fig)


def main():
    device = get_device()
    print(f"Using {device} device.")

    ##############################
    # Load data
    ##############################

    text_data = load_text(DATA_PATH, THE_VERDICT_URL)
    tokenizer = tiktoken.get_encoding("gpt2")
    print("Characters:", len(text_data))
    print("Tokens:", len(tokenizer.encode(text_data)))

    split_idx = int(SETTINGS["train_ratio"] * len(text_data))
    context_length = TRAIN_CONFIG["context_length"]

    torch.manual_seed(123)
    train_loader = create_dataloader_v1(
        text_data[:split_idx],
        batch_size=SETTINGS["batch_size"],
        max_length=context_length,
        stride=context_length,
        drop_last=True,
        shuffle=True,
        num_workers=0,
    )
    val_loader = create_dataloader_v1(
        text_data[split_idx:],
        batch_size=SETTINGS["batch_size"],
        max_length=context_length,
        stride=context_length,
        drop_last=False,
        shuffle=False,
        num_workers=0,
    )

    for name, loader in (("training", train_loader), ("validation", val_loader)):
        if len(loader) == 0:
            raise ValueError(
                f"Not enough tokens for the {name} loader. "
                "Lower TRAIN_CONFIG['context_length'] or change SETTINGS['train_ratio']."
            )

    ##############################
    # Initialize model
    ##############################

    torch.manual_seed(123)
    model = GPTModel(TRAIN_CONFIG)
    model.to(device)  # no assignment model = model.to(device) necessary for nn.Module classes
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=SETTINGS["learning_rate"], weight_decay=SETTINGS["weight_decay"]
    )

    # Loss of the untrained model. fork_rng keeps the loader shuffling here from changing
    # the random state that training starts with.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        model.eval()
        train_loss = calc_loss_loader(train_loader, model, device)
        val_loss = calc_loss_loader(val_loader, model, device)
    print(f"Initial training loss: {train_loss:.3f}, validation loss: {val_loss:.3f}")

    ##############################
    # Train model
    ##############################

    start_time = time.time()
    train_losses, val_losses, tokens_seen = train_model_simple(
        model,
        train_loader,
        val_loader,
        optimizer,
        device,
        num_epochs=SETTINGS["num_epochs"],
        eval_freq=SETTINGS["eval_freq"],
        eval_iter=SETTINGS["eval_iter"],
        start_context=START_CONTEXT,
        tokenizer=tokenizer,
    )
    execution_time_minutes = (time.time() - start_time) / 60
    print(f"Training completed in {execution_time_minutes:.2f} minutes.")

    ##############################
    # After training
    ##############################

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save the optimizer state too, so that training can be resumed later
    checkpoint_path = OUTPUT_DIR / "model_and_optimizer.pth"
    save_checkpoint(checkpoint_path, model, optimizer)
    print(f"Saved the model and optimizer to {checkpoint_path}")

    plot_path = OUTPUT_DIR / "loss-plot.pdf"
    epochs_seen = torch.linspace(0, SETTINGS["num_epochs"], len(train_losses))
    plot_losses(epochs_seen, tokens_seen, train_losses, val_losses, plot_path)
    print(f"Saved the loss plot to {plot_path}")

    # Generate on the CPU, as the book does: inference is cheap with this model
    model.to("cpu")
    model.eval()
    torch.manual_seed(123)
    token_ids = generate(
        model=model,
        idx=text_to_token_ids(START_CONTEXT, tokenizer),
        max_new_tokens=15,
        context_size=context_length,
        top_k=25,
        temperature=1.4,
    )
    print("Output text:\n", token_ids_to_text(token_ids, tokenizer))


if __name__ == "__main__":
    main()
