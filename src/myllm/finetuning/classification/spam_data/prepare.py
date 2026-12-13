# Copyright 2023-2026 Sebastian Raschka, licensed under the Apache License 2.0 (see LICENSE.txt)
# Source: "Build a Large Language Model (From Scratch)" by Sebastian Raschka
#   - Book: https://www.manning.com/books/build-a-large-language-model-from-scratch
#   - Code repository: https://github.com/rasbt/LLMs-from-scratch
# Licensed under the Apache License, Version 2.0; see the LICENSE.txt file in this directory.

"""Prepare the SMS Spam Collection for finetuning: download, balance, split and tokenize it."""

from pathlib import Path

import pandas as pd

from .dataset import SpamDataset, create_balanced_dataset, random_split
from .download import SPAM_DATA_URLS, download_and_unzip_spam_data


def prepare_spam_datasets(data_dir, tokenizer, train_frac, validation_frac, urls=SPAM_DATA_URLS):
    """Download the spam data into ``data_dir`` and return ``(train, validation, test)`` datasets.

    The data is balanced, shuffled and split into train, validation and test parts, and each part is
    written to ``data_dir`` as a CSV file, which ``SpamDataset`` reads. The training set is
    padded to its longest message; the other two are padded to the same length.
    """
    data_dir = Path(data_dir)
    data_file_path = download_and_unzip_spam_data(data_dir, urls=urls)
    df = pd.read_csv(data_file_path, sep="\t", header=None, names=["Label", "Text"])
    balanced_df = create_balanced_dataset(df)
    balanced_df["Label"] = balanced_df["Label"].map({"ham": 0, "spam": 1})

    train_df, validation_df, test_df = random_split(balanced_df, train_frac, validation_frac)
    train_df.to_csv(data_dir / "train.csv", index=None)
    validation_df.to_csv(data_dir / "validation.csv", index=None)
    test_df.to_csv(data_dir / "test.csv", index=None)

    # Pad the validation and test sets to the longest training message
    train_dataset = SpamDataset(data_dir / "train.csv", tokenizer, max_length=None)
    val_dataset = SpamDataset(
        data_dir / "validation.csv", tokenizer, max_length=train_dataset.max_length
    )
    test_dataset = SpamDataset(
        data_dir / "test.csv", tokenizer, max_length=train_dataset.max_length
    )
    return train_dataset, val_dataset, test_dataset
