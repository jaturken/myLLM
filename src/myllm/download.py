# Copyright 2023-2026 Sebastian Raschka, licensed under the Apache License 2.0 (see LICENSE.txt)
# Source: "Build a Large Language Model (From Scratch)" by Sebastian Raschka
#   - Book: https://www.manning.com/books/build-a-large-language-model-from-scratch
#   - Code repository: https://github.com/rasbt/LLMs-from-scratch
# Licensed under the Apache License, Version 2.0; see the LICENSE.txt file in this directory.

"""Download files over HTTP(S), with a backup URL and a progress bar."""

import http.client
import urllib.request

from tqdm import tqdm

_CHUNK_SIZE = 1 << 20  # 1 MiB
_TIMEOUT = 60  # seconds


def download_file(urls, destination):
    """Download ``destination`` from the first of ``urls`` that works.

    A file that already exists with the expected size is not downloaded again. Raises
    ``RuntimeError`` if every URL fails.
    """
    errors = []
    for url in urls:
        if errors:
            print(f"Download failed ({errors[-1]}). Trying backup URL: {url}")
        try:
            _download(url, destination)
            return
        except (OSError, http.client.HTTPException) as e:  # URLError is an OSError
            errors.append(f"{url}: {e}")
    raise RuntimeError(f"Failed to download {destination.name}:\n  " + "\n  ".join(errors))


def _download(url, destination):
    with urllib.request.urlopen(url, timeout=_TIMEOUT) as response:
        expected = int(response.headers.get("Content-Length", 0))
        if expected and destination.is_file() and destination.stat().st_size == expected:
            print(f"File already exists and is up-to-date: {destination}")
            return

        # Write to a temporary file first, so an interrupted download never looks complete
        partial = destination.with_name(destination.name + ".part")
        received = 0
        with (
            open(partial, "wb") as f,
            tqdm(total=expected or None, unit="iB", unit_scale=True, desc=destination.name) as bar,
        ):
            while chunk := response.read(_CHUNK_SIZE):
                f.write(chunk)
                received += len(chunk)
                bar.update(len(chunk))

    if expected and received != expected:
        raise OSError(f"incomplete download: got {received} of {expected} bytes")
    partial.replace(destination)
