# Copyright 2023-2026 Sebastian Raschka, licensed under the Apache License 2.0 (see LICENSE.txt)
# Source: "Build a Large Language Model (From Scratch)" by Sebastian Raschka
#   - Book: https://www.manning.com/books/build-a-large-language-model-from-scratch
#   - Code repository: https://github.com/rasbt/LLMs-from-scratch
# Licensed under the Apache License, Version 2.0; see the LICENSE.txt file in this directory.

GPT_CONFIG_124M = {
    "vocab_size": 50257,  # Vocabulary size
    "context_length": 1024,  # Context length
    "emb_dim": 768,  # Embedding dimension
    "n_heads": 12,  # Number of attention heads
    "n_layers": 12,  # Number of layers
    "drop_rate": 0.1,  # Dropout rate
    "qkv_bias": False,  # Query-Key-Value bias
}

# Size-specific overrides of GPT_CONFIG_124M for the four released GPT-2 checkpoints
GPT2_MODEL_CONFIGS = {
    "124M": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},  # gpt2-small
    "355M": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},  # gpt2-medium
    "774M": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},  # gpt2-large
    "1558M": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},  # gpt2-xl
}


def gpt2_config(model_size):
    """Full GPTModel config for a released GPT-2 size ("124M", "355M", "774M", "1558M")."""
    if model_size not in GPT2_MODEL_CONFIGS:
        raise ValueError(
            f"Unknown GPT-2 size {model_size!r}; expected one of {tuple(GPT2_MODEL_CONFIGS)}"
        )
    # OpenAI's GPT-2 uses a 1024-token context and has biases in the query/key/value projections
    return {
        **GPT_CONFIG_124M,
        **GPT2_MODEL_CONFIGS[model_size],
        "context_length": 1024,
        "qkv_bias": True,
    }
