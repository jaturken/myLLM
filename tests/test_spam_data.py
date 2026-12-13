# Copyright 2023-2026 Sebastian Raschka, licensed under the Apache License 2.0 (see LICENSE.txt)
# Source: "Build a Large Language Model (From Scratch)" by Sebastian Raschka
#   - Book: https://www.manning.com/books/build-a-large-language-model-from-scratch
#   - Code repository: https://github.com/rasbt/LLMs-from-scratch
# Licensed under the Apache License, Version 2.0; see the LICENSE.txt file in this directory.

import zipfile
from pathlib import Path

import pandas as pd
import pytest
import tiktoken
import torch

from myllm.finetuning.classification.spam_data import (
    SpamDataset,
    create_balanced_dataset,
    download_and_unzip_spam_data,
    prepare_spam_datasets,
    random_split,
)

SPAM_DATA = "ham\tGo until jurong point, crazy..\nspam\tWINNER!! You have been selected\n"

SPAM_DATA_FILE = (
    Path(__file__).resolve().parents[1] / "data/sms_spam_collection/SMSSpamCollection.tsv"
)
PAD_TOKEN_ID = 50256  # <|endoftext|>


@pytest.fixture
def tokenizer():
    return tiktoken.get_encoding("gpt2")


def make_df(num_ham, num_spam):
    """A DataFrame laid out like the SMS Spam Collection, with unique texts."""
    return pd.DataFrame(
        {
            "Label": ["ham"] * num_ham + ["spam"] * num_spam,
            "Text": [f"ham message {i}" for i in range(num_ham)]
            + [f"spam message {i}" for i in range(num_spam)],
        }
    )


def write_csv(path, labels, texts):
    pd.DataFrame({"Label": labels, "Text": texts}).to_csv(path, index=None)
    return path


@pytest.fixture
def zip_url(tmp_path):
    """A file:// URL of a small zip laid out like the UCI download, so no test needs a network."""
    zip_path = tmp_path / "server" / "sms+spam+collection.zip"
    zip_path.parent.mkdir()
    with zipfile.ZipFile(zip_path, "w") as zip_ref:
        zip_ref.writestr("SMSSpamCollection", SPAM_DATA)
        zip_ref.writestr("readme", "SMS Spam Collection v.1")
    return zip_path.as_uri()


def test_downloads_and_unzips_spam_data(tmp_path, zip_url):
    extracted_path = tmp_path / "data" / "sms_spam_collection"

    data_file_path = download_and_unzip_spam_data(extracted_path, urls=(zip_url,))

    assert data_file_path == extracted_path / "SMSSpamCollection.tsv"
    assert data_file_path.read_text(encoding="utf-8") == SPAM_DATA
    assert not (extracted_path / "SMSSpamCollection").exists()  # renamed to .tsv
    assert (tmp_path / "data" / "sms_spam_collection.zip").is_file()


def test_existing_data_file_skips_download(tmp_path):
    extracted_path = tmp_path / "sms_spam_collection"
    extracted_path.mkdir()
    (extracted_path / "SMSSpamCollection.tsv").write_text(SPAM_DATA, encoding="utf-8")

    data_file_path = download_and_unzip_spam_data(extracted_path, urls=("http://unused.invalid",))

    assert data_file_path == extracted_path / "SMSSpamCollection.tsv"
    assert not (tmp_path / "sms_spam_collection.zip").exists()


def test_falls_back_to_backup_url(tmp_path, zip_url):
    missing_url = (tmp_path / "missing.zip").as_uri()

    data_file_path = download_and_unzip_spam_data(
        tmp_path / "sms_spam_collection", urls=(missing_url, zip_url)
    )

    assert data_file_path.read_text(encoding="utf-8") == SPAM_DATA


def test_all_urls_failing_raises(tmp_path):
    extracted_path = tmp_path / "sms_spam_collection"
    missing_urls = tuple((tmp_path / name).as_uri() for name in ("missing.zip", "backup.zip"))

    with pytest.raises(RuntimeError, match="Failed to download"):
        download_and_unzip_spam_data(extracted_path, urls=missing_urls)
    assert not (extracted_path / "SMSSpamCollection.tsv").exists()


def test_create_balanced_dataset_undersamples_ham():
    df = make_df(num_ham=10, num_spam=3)

    balanced_df = create_balanced_dataset(df)

    assert balanced_df["Label"].value_counts().to_dict() == {"ham": 3, "spam": 3}
    assert set(balanced_df["Text"]) <= set(df["Text"])
    assert set(df.loc[df["Label"] == "spam", "Text"]) <= set(balanced_df["Text"])  # all spam kept
    pd.testing.assert_frame_equal(balanced_df, create_balanced_dataset(df))  # seeded


def test_random_split_sizes_and_coverage():
    df = make_df(num_ham=10, num_spam=10)

    train_df, validation_df, test_df = random_split(df, 0.7, 0.1)

    assert (len(train_df), len(validation_df), len(test_df)) == (14, 2, 4)
    # Every row ends up in exactly one part, in shuffled order
    all_texts = pd.concat([train_df, validation_df, test_df])["Text"].tolist()
    assert sorted(all_texts) == sorted(df["Text"])
    assert all_texts != df["Text"].tolist()


def test_spam_dataset_pads_to_longest_message(tmp_path, tokenizer):
    texts = ["Hi", "You won a free prize, call now"]
    short, long = (tokenizer.encode(text) for text in texts)
    csv_file = write_csv(tmp_path / "train.csv", [0, 1], texts)

    dataset = SpamDataset(csv_file, tokenizer)

    assert len(dataset) == 2
    assert dataset.max_length == len(long)
    token_ids, label = dataset[0]
    assert token_ids.tolist() == short + [PAD_TOKEN_ID] * (len(long) - len(short))
    assert token_ids.dtype == label.dtype == torch.long
    assert label.item() == 0
    token_ids, label = dataset[1]
    assert token_ids.tolist() == long
    assert label.item() == 1


def test_spam_dataset_truncates_to_max_length(tmp_path, tokenizer):
    texts = ["Hi", "You won a free prize, call now"]
    short, long = (tokenizer.encode(text) for text in texts)
    csv_file = write_csv(tmp_path / "validation.csv", [0, 1], texts)

    dataset = SpamDataset(csv_file, tokenizer, max_length=3)

    assert dataset.max_length == 3
    assert dataset[0][0].tolist() == short + [PAD_TOKEN_ID] * (3 - len(short))
    assert dataset[1][0].tolist() == long[:3]


@pytest.mark.skipif(
    not SPAM_DATA_FILE.is_file(),
    reason=f"{SPAM_DATA_FILE} not found (run download_and_unzip_spam_data())",
)
def test_spam_data_reproduces_book_numbers(tmp_path, tokenizer):
    df = pd.read_csv(SPAM_DATA_FILE, sep="\t", header=None, names=["Label", "Text"])

    balanced_df = create_balanced_dataset(df)
    balanced_df["Label"] = balanced_df["Label"].map({"ham": 0, "spam": 1})
    train_df, validation_df, test_df = random_split(balanced_df, 0.7, 0.1)

    # The numbers printed in sections 6.2 and 6.3 of the book
    assert balanced_df["Label"].value_counts().to_dict() == {0: 747, 1: 747}
    assert (len(train_df), len(validation_df), len(test_df)) == (1045, 149, 300)

    train_df.to_csv(tmp_path / "train.csv", index=None)
    test_df.to_csv(tmp_path / "test.csv", index=None)
    train_dataset = SpamDataset(tmp_path / "train.csv", tokenizer)
    test_dataset = SpamDataset(
        tmp_path / "test.csv", tokenizer, max_length=train_dataset.max_length
    )

    assert train_dataset.max_length == 120
    assert test_dataset[0][0].shape == (120,)


def test_prepare_spam_datasets_splits_and_pads_the_data(tmp_path, tokenizer):
    # 10 ham and 4 spam messages: balancing keeps 4 of each, so 8 rows
    messages = [("ham", f"ham message number {i}") for i in range(10)]
    messages += [("spam", f"spam message number {i}") for i in range(4)]
    zip_path = tmp_path / "server" / "sms+spam+collection.zip"
    zip_path.parent.mkdir()
    with zipfile.ZipFile(zip_path, "w") as zip_ref:
        zip_ref.writestr(
            "SMSSpamCollection", "".join(f"{label}\t{text}\n" for label, text in messages)
        )
    data_dir = tmp_path / "data"

    train_dataset, val_dataset, test_dataset = prepare_spam_datasets(
        data_dir,
        tokenizer,
        train_frac=0.5,
        validation_frac=0.25,
        urls=(zip_path.as_uri(),),
    )

    assert (len(train_dataset), len(val_dataset), len(test_dataset)) == (4, 2, 2)
    assert val_dataset.max_length == test_dataset.max_length == train_dataset.max_length
    assert all(0 <= label.item() <= 1 for _, label in train_dataset)
    assert (data_dir / "train.csv").is_file() and (data_dir / "test.csv").is_file()
