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

Not implemented yet: training loop, loss computation and fine-tuning. A freshly constructed `GPTModel` is **untrained** (randomly initialized), so its generated text is gibberish. That is expected. Load the [pretrained GPT-2 weights](#pretrained-gpt-2-weights) to get coherent text.

## Requirements

- Python 3.14 (see [.python-version](.python-version))
- [uv](https://docs.astral.sh/uv/) for dependency management

Runtime dependencies: `torch`, `tiktoken`, `tqdm`, `numpy`. The dev group adds `pytest`, `jupyterlab`, `matplotlib` and `pandas`. TensorFlow, which the book uses to read OpenAI's GPT-2 checkpoints, is not needed: this project reads them with numpy.

Supported platforms: Linux, Windows and Apple Silicon macOS. Intel macOS is not supported because its torch builds have no Python 3.14 wheels.

## Getting started

```bash
# Install dependencies (including the dev group)
uv sync

# Run the demo: encode a prompt, generate 10 tokens, decode the result
uv run main.py

# Run the tests
uv run pytest
```

The demo feeds the prompt `"Hello, I am"` through an untrained `GPTModel` and prints the input tokens, the output tokens and the decoded text.

## Project layout

```
.
├── main.py                    # Demo script: tokenize, generate, decode
├── src/myllm/
│   ├── constants.py           # GPT_CONFIG_124M, GPT2_MODEL_CONFIGS, gpt2_config()
│   ├── generate_text.py       # generate_text_simple (greedy), generate (sampling)
│   ├── tokenization.py        # text_to_token_ids, token_ids_to_text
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
