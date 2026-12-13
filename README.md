# myLLM

A GPT-style large language model in PyTorch. The goal of this project is to reproduce and play around the logic of LLMs, following Sebastian Raschka's book [*Build a Large Language Model (From Scratch)*](https://www.manning.com/books/build-a-large-language-model-from-scratch).

The code is a packaged, modular version of the book's GPT-2 (124M) implementation. It is a learning project, not a production library.

## Status

Implemented so far:

- GPT-2 124M architecture (`GPTModel`), assembled from the building blocks below
- Multi-head causal self-attention
- Layer normalization, GELU activation and feed-forward network
- Transformer block with pre-norm and residual (shortcut) connections
- Greedy text generation (`generate_text_simple`)
- Text generation with temperature sampling, top-k filtering and end-of-sequence stopping (`generate`)
- Downloading OpenAI's pretrained GPT-2 weights (124M, 355M, 774M, 1558M) and loading them into `GPTModel`, without TensorFlow (`myllm.pretrained`)
- Sliding-window dataset and dataloader for next-token prediction (`GPTDatasetV1`, `create_dataloader_v1`)
- Cross-entropy loss over a batch or a whole dataloader (`calc_loss_batch`, `calc_loss_loader`)
- Pretraining loop with periodic train/validation evaluation and a sample after each epoch (`train_model_simple`), plus the [`train.py`](#training) script
- Saving and loading model and optimizer checkpoints (`save_checkpoint`, `load_checkpoint`)
- The chapter 6 spam dataset: downloading the SMS Spam Collection, balancing the classes, splitting it into train/validation/test sets, and a padded `SpamDataset` (`myllm.finetuning.classification.spam_data`, see [Spam dataset](#spam-dataset))
- Classification finetuning: last-token loss and accuracy, a training loop that tracks both, and classifying new messages (`classify_review`) (`myllm.finetuning.classification`), plus the [`train-spam-classifier`](#finetuning-for-classification) command that turns GPT-2 into a spam classifier

Not implemented yet: instruction finetuning (chapter 7). A freshly constructed `GPTModel` is **untrained** (randomly initialized), so its generated text is gibberish. That is expected. [Train it](#training) or load the [pretrained GPT-2 weights](#pretrained-gpt-2-weights) to get readable text.

## Requirements

- Python 3.14 (see [.python-version](.python-version))
- [uv](https://docs.astral.sh/uv/) for dependency management

Runtime dependencies: `torch`, `tiktoken`, `tqdm`, `numpy`, `pandas`. The dev group adds `pytest`, `jupyterlab` and `matplotlib`; `train.py` and `train-spam-classifier` need `matplotlib` for their plots. TensorFlow, which the book uses to read OpenAI's GPT-2 checkpoints, is not needed: this project reads them with numpy.

Supported platforms: Linux, Windows and Apple Silicon macOS. Intel macOS is not supported because its torch builds have no Python 3.14 wheels.

## Getting started

```bash
# Install dependencies (including the dev group)
uv sync

# Run the demo: encode a prompt, generate 10 tokens, decode the result
uv run main.py

# Pretrain a small model on a short story (see "Training" below)
uv run train.py

# Finetune GPT-2 as a spam classifier (see "Finetuning for classification" below)
uv run train-spam-classifier

# Run the tests
uv run pytest
```

The demo feeds the prompt `"Hello, I am"` through an untrained `GPTModel` and prints the input tokens, the output tokens and the decoded text.

## Project layout

```
.
├── main.py                    # Demo script: tokenize, generate, decode
├── train.py                   # Training script: pretrain on "The Verdict", plot losses, save
├── src/myllm/
│   ├── constants.py           # GPT_CONFIG_124M, GPT2_MODEL_CONFIGS, gpt2_config()
│   ├── data.py                # GPTDatasetV1, create_dataloader_v1, load_text
│   ├── download.py            # download_file: download with backup URL and progress bar
│   ├── generate_text.py       # generate_text_simple (greedy), generate (sampling)
│   ├── tokenization.py        # text_to_token_ids, token_ids_to_text
│   ├── training.py            # loss, train_model_simple, evaluate_model, checkpoints, get_device
│   ├── finetuning/
│   │   └── classification/    # Chapter 6: finetune GPT-2 as a spam classifier
│   │       ├── loss.py        # calc_loss_batch, calc_loss_loader: last-token cross-entropy
│   │       ├── accuracy.py    # calc_accuracy_loader: last-token predictions
│   │       ├── training.py    # train_classifier_simple, evaluate_model
│   │       ├── model.py       # make_classifier: new 2-class head, freeze all but the last block
│   │       ├── inference.py   # classify_review: classify one message
│   │       ├── train_spam_classifier.py  # Chapter 6 run: GPT-2 spam classifier, plots, save
│   │       └── spam_data/     # Chapter 6 dataset: the SMS Spam Collection
│   │           ├── prepare.py  # prepare_spam_datasets: download, split, tokenize
│   │           ├── download.py # download_and_unzip_spam_data
│   │           └── dataset.py  # create_balanced_dataset, random_split, SpamDataset
│   ├── pretrained/
│   │   ├── gpt2.py            # download_gpt2, load_gpt2, load_gpt2_params, load_weights_into_gpt
│   │   └── tf_checkpoint.py   # read_tf_checkpoint: TensorFlow checkpoint reader (numpy only)
│   └── core/
│       ├── gpt.py             # GPTModel: embeddings + transformer blocks + output head
│       ├── transformer.py     # TransformerBlock
│       ├── mha.py             # MultiHeadAttention (causal)
│       ├── ff.py              # FeedForward
│       ├── activation.py      # GELU
│       └── norm.py            # LayerNorm
└── tests/                     # pytest tests
```

## Model configuration

`GPT_CONFIG_124M` in [src/myllm/constants.py](src/myllm/constants.py):

| Parameter        | Value  | Meaning                           |
| ---------------- | ------ | --------------------------------- |
| `vocab_size`     | 50257  | GPT-2 BPE vocabulary size         |
| `context_length` | 1024   | Maximum number of input tokens    |
| `emb_dim`        | 768    | Embedding dimension               |
| `n_heads`        | 12     | Attention heads per block         |
| `n_layers`       | 12     | Number of transformer blocks      |
| `drop_rate`      | 0.1    | Dropout rate                      |
| `qkv_bias`       | False  | Bias in query/key/value projections |

## Usage

```python
import tiktoken
import torch

from myllm.constants import GPT_CONFIG_124M
from myllm.core.gpt import GPTModel
from myllm.generate_text import generate_text_simple

torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.eval()  # disable dropout

tokenizer = tiktoken.get_encoding("gpt2")
idx = torch.tensor(tokenizer.encode("Hello, I am")).unsqueeze(0)

out = generate_text_simple(
    model=model,
    idx=idx,
    max_new_tokens=10,
    context_size=GPT_CONFIG_124M["context_length"],
)
print(tokenizer.decode(out.squeeze(0).tolist()))
```

To sample instead of always picking the most likely token, use `generate` (continuing from the snippet above):

```python
from myllm.generate_text import generate
from myllm.tokenization import text_to_token_ids, token_ids_to_text

out = generate(
    model=model,
    idx=text_to_token_ids("Every effort moves you", tokenizer),
    max_new_tokens=15,
    context_size=GPT_CONFIG_124M["context_length"],
    temperature=1.4,  # 0.0 (default) means greedy decoding
    top_k=25,  # sample only from the 25 most likely tokens
)
print(token_ids_to_text(out, tokenizer))
```

Passing `eos_id` stops generation when that token is produced; this works only with a batch size of 1.

## Training

[train.py](train.py) repeats the book's chapter 5 pretraining run. It trains a GPT-2 124M model from scratch on Edith Wharton's short story *The Verdict*: about 5,000 tokens, split 90% for training and 10% for validation. The model's context length is shortened to 256 tokens.

```bash
uv run train.py
```

The script:

1. Downloads the story to `data/the-verdict.txt` on the first run.
2. Prints the loss of the untrained model, which is about 11, close to `ln(50257)`, i.e. a uniform guess over the vocabulary.
3. Trains for 10 epochs with AdamW (learning rate 4e-4, weight decay 0.1, batch size 2). Every 5 steps it prints the training and validation loss, and after each epoch it prints a greedy sample.
4. Writes `models/the-verdict/model_and_optimizer.pth` (about 1.9 GB, as AdamW keeps two extra values per weight) and `models/the-verdict/loss-plot.pdf`.
5. Prints a sampled continuation of `"Every effort moves you"` (`top_k=25`, `temperature=1.4`).

The hyperparameters are `TRAIN_CONFIG` and `SETTINGS` at the top of the script. Training uses CUDA if available, then MPS (PyTorch 2.9 or newer), then the CPU. On a CPU, one epoch takes about 2 minutes.

The first losses match the book's output exactly: `Ep 1 (Step 000000): Train loss 9.781, Val loss 9.933`. By the end, the book reports a training loss below 1 and a validation loss that stays around 6.4. The model memorizes this tiny training set (overfitting) instead of learning general language. The run is for learning the mechanics; for a capable model, load the [pretrained GPT-2 weights](#pretrained-gpt-2-weights).

The building blocks live in `myllm.data` and `myllm.training`:

```python
import torch

from myllm.constants import GPT_CONFIG_124M
from myllm.core.gpt import GPTModel
from myllm.training import load_checkpoint

# Resume training from the checkpoint written by train.py
model = GPTModel({**GPT_CONFIG_124M, "context_length": 256})
optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.1)
load_checkpoint("models/the-verdict/model_and_optimizer.pth", model, optimizer)
model.train()  # or model.eval() to generate text
```

- `create_dataloader_v1(text, batch_size, max_length, stride, ...)` turns text into (input, target) batches, where the targets are the inputs shifted by one token.
- `calc_loss_batch` / `calc_loss_loader` compute the cross-entropy loss. Perplexity is `torch.exp(loss)`.
- `train_model_simple(...)` runs the training loop and returns the train losses, validation losses and tokens seen at each evaluation.
- `save_checkpoint(path, model, optimizer=None)` saves the weights, and the optimizer state if one is given.

## Pretrained GPT-2 weights

`myllm.pretrained` downloads OpenAI's original GPT-2 checkpoints and loads them into `GPTModel`:

```python
import tiktoken
import torch

from myllm.generate_text import generate
from myllm.pretrained import download_gpt2, load_gpt2
from myllm.tokenization import text_to_token_ids, token_ids_to_text

model_dir = download_gpt2("124M")  # -> models/gpt2/124M; already-downloaded files are skipped
model = load_gpt2(model_dir)  # config from hparams.json + weights, in eval mode

tokenizer = tiktoken.get_encoding("gpt2")
torch.manual_seed(123)
out = generate(
    model=model,
    idx=text_to_token_ids("Every effort moves you", tokenizer),
    max_new_tokens=25,
    context_size=1024,
    top_k=50,
    temperature=1.5,
)
print(token_ids_to_text(out, tokenizer))
# Every effort moves you toward finding an ideal new way to practice something! ...
```

| Size    | Name        | `emb_dim` | `n_layers` | `n_heads` | Download |
| ------- | ----------- | --------- | ---------- | --------- | -------- |
| `124M`  | gpt2-small  | 768       | 12         | 12        | ~0.5 GB  |
| `355M`  | gpt2-medium | 1024      | 24         | 16        | ~1.4 GB  |
| `774M`  | gpt2-large  | 1280      | 36         | 20        | ~3.1 GB  |
| `1558M` | gpt2-xl     | 1600      | 48         | 25        | ~6.2 GB  |

Loading needs roughly twice the download size in RAM (the numpy weights plus the model), so about 13 GB for `1558M`.

The building blocks are public too:

- `load_gpt2_params(model_dir)` returns `(settings, params)`, the same as the book's `download_and_load_gpt2`.
- `load_weights_into_gpt(model, params)` is the book's mapping from OpenAI's weight names to `GPTModel`.
- `gpt2_config(size)` in `myllm.constants` gives the full config for any size, e.g. to build an untrained model.

**Why no TensorFlow?** The book uses TensorFlow only to read the checkpoint files, and TensorFlow has no Python 3.14 builds. A checkpoint is just raw float32 bytes (`model.ckpt.data-*`) plus a small index (`model.ckpt.index`) listing each tensor's name, shape and byte offset. `read_tf_checkpoint` in [src/myllm/pretrained/tf_checkpoint.py](src/myllm/pretrained/tf_checkpoint.py) decodes that index with plain Python and reads the tensors with numpy.

The test `test_pretrained_124m_reproduces_book_output` checks the result against the book's chapter 5 output. It runs when `models/gpt2/124M` exists, or when `MYLLM_GPT2_124M_DIR` points to a downloaded 124M checkpoint.

## Spam dataset

Chapter 6 finetunes GPT-2 to classify text messages as spam or not spam ("ham"). `myllm.finetuning.classification.spam_data` prepares the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) for that, as sections 6.2 and 6.3 of the book do:

```python
import pandas as pd
import tiktoken
from torch.utils.data import DataLoader

from myllm.finetuning.classification.spam_data import (
    SpamDataset,
    create_balanced_dataset,
    download_and_unzip_spam_data,
    random_split,
)

data_file_path = download_and_unzip_spam_data()  # -> data/sms_spam_collection/SMSSpamCollection.tsv
df = pd.read_csv(data_file_path, sep="\t", header=None, names=["Label", "Text"])
print(df["Label"].value_counts())  # ham: 4825, spam: 747

balanced_df = create_balanced_dataset(df)  # 747 ham, 747 spam
balanced_df["Label"] = balanced_df["Label"].map({"ham": 0, "spam": 1})
train_df, validation_df, test_df = random_split(balanced_df, 0.7, 0.1)  # 1045, 149, 300 rows

data_dir = data_file_path.parent
for name, split_df in (("train", train_df), ("validation", validation_df), ("test", test_df)):
    split_df.to_csv(data_dir / f"{name}.csv", index=None)

tokenizer = tiktoken.get_encoding("gpt2")
train_dataset = SpamDataset(data_dir / "train.csv", tokenizer)  # padded to 120 tokens
val_dataset = SpamDataset(data_dir / "validation.csv", tokenizer, train_dataset.max_length)
test_dataset = SpamDataset(data_dir / "test.csv", tokenizer, train_dataset.max_length)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, drop_last=True)
```

- `download_and_unzip_spam_data()` saves the zip as `data/sms_spam_collection.zip` and unzips it next to it. If the data file already exists, nothing is downloaded. If the UCI server fails, the book's backup mirror is tried.
- `create_balanced_dataset(df)` randomly drops "ham" messages until both classes have 747 messages.
- `random_split(df, train_frac, validation_frac)` shuffles the rows and splits them; the test set gets the rest (here 20%).
- `SpamDataset(csv_file, tokenizer, max_length=None)` tokenizes each message and pads it with `<|endoftext|>` (token 50256) to the longest training message. The validation and test sets reuse the training length, so longer messages there are truncated. Each item is a `(token_ids, label)` pair.

The sampling and shuffling are seeded (`random_state=123`), so the numbers above match the book. The test `test_spam_data_reproduces_book_numbers` checks them; it runs once the data has been downloaded.

The book switched this download from `urllib` to `requests`, because `urllib` caused problems for some readers behind a VPN. This project keeps `urllib`, through the same `download_file` helper (`myllm.download`) that downloads the GPT-2 weights.

## Finetuning for classification

The `train-spam-classifier` command repeats the book's chapter 6 run. It turns the pretrained GPT-2 124M into a spam classifier, trained on the [spam dataset](#spam-dataset). The code is in [train_spam_classifier.py](src/myllm/finetuning/classification/train_spam_classifier.py).

```bash
uv run train-spam-classifier
# or, equivalently
uv run python -m myllm.finetuning.classification.train_spam_classifier
```

Run it from the repository root: the data and outputs go to `data/` and `models/` under the current directory.

The script:

1. Downloads the SMS Spam Collection on the first run, balances and splits it, and writes `train.csv`, `validation.csv` and `test.csv` to `data/sms_spam_collection/`.
2. Loads the pretrained GPT-2 124M weights (downloading them to `models/gpt2/124M` on the first run), with dropout turned off.
3. Prepares the model for classification:
   - It replaces the output head, which has one output per vocabulary token (50257), with a new `Linear(768, 2)` that has one output per class: 0 for ham, 1 for spam.
   - It freezes all weights except this new head, the last transformer block and the final LayerNorm.
4. Finetunes for 5 epochs with AdamW (learning rate 5e-5, weight decay 0.1, batch size 8). Every 50 steps it prints the training and validation loss, and after each epoch the accuracy, both measured on the first 5 batches.
5. Writes `models/spam-classifier/loss-plot.pdf` and `models/spam-classifier/accuracy-plot.pdf`, and prints the accuracy on the whole training, validation and test sets.
6. Saves the model to `models/spam-classifier/review_classifier.pth` (about 0.5 GB).
7. Classifies the book's two example messages with `classify_review`: the first is spam, the second is not.

The output matches the book's exactly, line for line, from the first evaluation (`Ep 1 (Step 000000): Train loss 2.153, Val loss 2.392`) to the final accuracy:

| Dataset    | Accuracy |
| ---------- | -------- |
| Training   | 97.21%   |
| Validation | 97.32%   |
| Test       | 95.67%   |

Training uses CUDA if available, then MPS, then the CPU. The finetuning takes about 40 minutes on a CPU (the book reports about 1 minute on an Apple M-series GPU).

`uv run train-spam-classifier --test_mode` runs the same steps with a tiny untrained model on the CPU, so nothing large is downloaded and the run takes about 20 seconds. It checks that the script works; the accuracy stays around 50%. Its outputs go to `models/spam-classifier-test-mode/`.

The model classifies a message by the logits of its last token. Because of causal attention, the last token is the only one that has seen the whole message. That is why `myllm.finetuning.classification` has its own `calc_loss_batch`, `calc_loss_loader` and `evaluate_model`: they have the same names as chapter 5's functions in `myllm.training`, but use only the last token. It also adds `calc_accuracy_loader` and `train_classifier_simple`, which returns the losses, the accuracies after each epoch and the number of examples seen.

To use the finetuned model, rebuild it the way `train_spam_classifier` does, load the weights, and classify messages with `classify_review`:

```python
import tiktoken
import torch

from myllm.constants import gpt2_config
from myllm.core.gpt import GPTModel
from myllm.finetuning.classification import classify_review, make_classifier
from myllm.training import load_checkpoint

model = make_classifier(GPTModel({**gpt2_config("124M"), "drop_rate": 0.0}), 2)  # 2 classes
load_checkpoint("models/spam-classifier/review_classifier.pth", model, map_location="cpu")
model.eval()

tokenizer = tiktoken.get_encoding("gpt2")
text = "You are a winner you have been specially selected to receive $1000 cash or a $2000 award."
print(classify_review(text, model, tokenizer, "cpu", max_length=120))  # spam
```

`classify_review` prepares the text like `SpamDataset` does: it truncates and pads it with `<|endoftext|>` to `max_length` tokens. Pass the padded length used in training (`train_dataset.max_length`, 120 here). The class is read from the last token's logits, so a different length changes the prediction. A missing `max_length`, or one longer than the model's context, raises `ValueError`.

## Architecture overview

```
token ids ─► token embedding ─┐
                              ├─► + ─► dropout ─► N × TransformerBlock ─► LayerNorm ─► Linear ─► logits
position ids ─► pos embedding ┘

TransformerBlock:
  x ─► LayerNorm ─► MultiHeadAttention ─► dropout ─► + x
    ─► LayerNorm ─► FeedForward (Linear ► GELU ► Linear) ─► dropout ─► + x
```

## Attribution and license

This project is based on the code and ideas from Sebastian Raschka's book *Build a Large Language Model (From Scratch)*:

- Book: https://www.manning.com/books/build-a-large-language-model-from-scratch
- Code repository: https://github.com/rasbt/LLMs-from-scratch

Copyright 2023-2026 Sebastian Raschka. The original code is licensed under the Apache License 2.0, and this project is distributed under the same license; see [LICENSE.txt](LICENSE.txt). The attribution header is kept in every source file.
