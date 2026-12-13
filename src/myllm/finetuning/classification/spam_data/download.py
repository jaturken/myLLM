# Copyright 2023-2026 Sebastian Raschka, licensed under the Apache License 2.0 (see LICENSE.txt)
# Source: "Build a Large Language Model (From Scratch)" by Sebastian Raschka
#   - Book: https://www.manning.com/books/build-a-large-language-model-from-scratch
#   - Code repository: https://github.com/rasbt/LLMs-from-scratch
# Licensed under the Apache License, Version 2.0; see the LICENSE.txt file in this directory.

"""Download the SMS Spam Collection, the chapter 6 dataset for classification finetuning."""

import zipfile
from pathlib import Path

from myllm.download import download_file

# The UCI SMS Spam Collection, and the book's backup mirror of it
SPAM_DATA_URLS = (
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
    "https://f001.backblazeb2.com/file/LLMs-from-scratch/sms%2Bspam%2Bcollection.zip",
)


def download_and_unzip_spam_data(extracted_path="data/sms_spam_collection", urls=SPAM_DATA_URLS):
    """Download the SMS Spam Collection and unzip it into ``extracted_path``.

    Nothing is downloaded if the data file already exists. The zip is kept next to
    ``extracted_path`` (``data/sms_spam_collection.zip`` by default). If the first URL fails,
    the next one is tried. Raises ``RuntimeError`` if none works.

    Returns:
        The path of the data file, ``extracted_path/SMSSpamCollection.tsv``: tab-separated,
        without a header, one ``label<TAB>text`` line per message ("ham" or "spam").
    """
    extracted_path = Path(extracted_path)
    data_file_path = extracted_path / "SMSSpamCollection.tsv"
    if data_file_path.exists():
        print(f"{data_file_path} already exists. Skipping download and extraction.")
        return data_file_path

    # Download the zip file
    zip_path = extracted_path.with_name(extracted_path.name + ".zip")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    download_file(urls, zip_path)

    # Unzip the file
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extracted_path)

    # Add the .tsv file extension. This comes last, so an interrupted extraction is redone
    (extracted_path / "SMSSpamCollection").replace(data_file_path)
    print(f"File downloaded and saved as {data_file_path}")
    return data_file_path
