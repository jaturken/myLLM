# Copyright 2023-2026 Sebastian Raschka, licensed under the Apache License 2.0 (see LICENSE.txt)
# Source: "Build a Large Language Model (From Scratch)" by Sebastian Raschka
#   - Book: https://www.manning.com/books/build-a-large-language-model-from-scratch
#   - Code repository: https://github.com/rasbt/LLMs-from-scratch
# Licensed under the Apache License, Version 2.0; see the LICENSE.txt file in this directory.

"""Prepare the SMS Spam Collection for classification finetuning (chapter 6, sections 6.2-6.3)."""

import pandas as pd
import torch
from torch.utils.data import Dataset


def create_balanced_dataset(df):
    """Undersample "ham" so that it has as many messages as "spam".

    ``df`` has a ``Label`` column with "ham" and "spam" values, as read from the file returned by
    ``download_and_unzip_spam_data``. The sampling is seeded, so the result is always the same.
    """
    # Count the instances of "spam"
    num_spam = df[df["Label"] == "spam"].shape[0]

    # Randomly sample "ham" instances to match the number of "spam" instances
    ham_subset = df[df["Label"] == "ham"].sample(num_spam, random_state=123)

    # Combine ham "subset" with "spam"
    balanced_df = pd.concat([ham_subset, df[df["Label"] == "spam"]])

    return balanced_df


def random_split(df, train_frac, validation_frac):
    """Shuffle ``df`` and split it into ``(train_df, validation_df, test_df)``.

    The test part gets the remaining rows, ``1 - train_frac - validation_frac`` of them. The
    shuffle is seeded, so the split is always the same.
    """
    # Shuffle the entire DataFrame
    df = df.sample(frac=1, random_state=123).reset_index(drop=True)

    # Calculate split indices
    train_end = int(len(df) * train_frac)
    validation_end = train_end + int(len(df) * validation_frac)

    # Split the DataFrame
    train_df = df[:train_end]
    validation_df = df[train_end:validation_end]
    test_df = df[validation_end:]

    return train_df, validation_df, test_df


class SpamDataset(Dataset):
    """Text messages from a CSV file, tokenized and padded to the same length.

    The CSV file has a header row and the columns ``Label`` (0 for ham, 1 for spam) and ``Text``,
    as written by ``df.to_csv(path, index=None)``. Each item is a ``(token_ids, label)`` pair of
    tensors.

    If ``max_length`` is None, it is set to the longest message. Otherwise longer messages are
    truncated to ``max_length`` tokens. Shorter messages are padded with ``pad_token_id``, which
    defaults to GPT-2's ``<|endoftext|>`` token.
    """

    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=50256):
        self.data = pd.read_csv(csv_file)

        # Pre-tokenize texts
        self.encoded_texts = [tokenizer.encode(text) for text in self.data["Text"]]

        if max_length is None:
            self.max_length = self._longest_encoded_length()
        else:
            self.max_length = max_length
            # Truncate sequences if they are longer than max_length
            self.encoded_texts = [
                encoded_text[: self.max_length] for encoded_text in self.encoded_texts
            ]

        # Pad sequences to the longest sequence
        self.encoded_texts = [
            encoded_text + [pad_token_id] * (self.max_length - len(encoded_text))
            for encoded_text in self.encoded_texts
        ]

    def __getitem__(self, index):
        encoded = self.encoded_texts[index]
        label = self.data.iloc[index]["Label"]
        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
        )

    def __len__(self):
        return len(self.data)

    def _longest_encoded_length(self):
        return max((len(encoded_text) for encoded_text in self.encoded_texts), default=0)
