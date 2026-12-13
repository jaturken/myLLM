# Copyright 2023-2026 Sebastian Raschka, licensed under the Apache License 2.0 (see LICENSE.txt)
# Source: "Build a Large Language Model (From Scratch)" by Sebastian Raschka
#   - Book: https://www.manning.com/books/build-a-large-language-model-from-scratch
#   - Code repository: https://github.com/rasbt/LLMs-from-scratch
# Licensed under the Apache License, Version 2.0; see the LICENSE.txt file in this directory.

"""Classification finetuning: the chapter 6 loss, accuracy, training loop and inference.

The model's output head is replaced by one with a logit per class. Only the logits of the last
token are used: thanks to causal attention, it is the only token that has seen the whole input.
``make_classifier`` prepares the model for finetuning, and ``classify_review`` uses the
finetuned model on new text.

The chapter 6 dataset, the SMS Spam Collection, is in the ``spam_data`` subpackage. The
chapter 6 run, which turns GPT-2 into a spam classifier, is the ``train_spam_classifier``
module (``uv run train-spam-classifier``).
"""

from .accuracy import calc_accuracy_loader
from .inference import classify_review
from .loss import calc_loss_batch, calc_loss_loader
from .model import make_classifier
from .training import evaluate_model, train_classifier_simple

__all__ = [
    "calc_accuracy_loader",
    "calc_loss_batch",
    "calc_loss_loader",
    "classify_review",
    "evaluate_model",
    "make_classifier",
    "train_classifier_simple",
]
