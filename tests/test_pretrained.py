# Copyright 2023-2026 Sebastian Raschka, licensed under the Apache License 2.0 (see LICENSE.txt)
# Source: "Build a Large Language Model (From Scratch)" by Sebastian Raschka
#   - Book: https://www.manning.com/books/build-a-large-language-model-from-scratch
#   - Code repository: https://github.com/rasbt/LLMs-from-scratch
# Licensed under the Apache License, Version 2.0; see the LICENSE.txt file in this directory.

import os
from pathlib import Path

import numpy as np
import pytest
import tiktoken
import torch

from myllm.constants import gpt2_config
from myllm.core.gpt import GPTModel
from myllm.generate_text import generate
from myllm.pretrained import (
    download_gpt2,
    gpt2_config_from_hparams,
    load_gpt2,
    load_weights_into_gpt,
    read_tf_checkpoint,
)
from myllm.tokenization import text_to_token_ids, token_ids_to_text

TINY_CONFIG = {
    "vocab_size": 100,
    "context_length": 8,
    "emb_dim": 16,
    "n_heads": 2,
    "n_layers": 2,
    "drop_rate": 0.1,
    "qkv_bias": True,
}

GPT2_124M_DIR = Path(
    os.environ.get(
        "MYLLM_GPT2_124M_DIR", Path(__file__).resolve().parents[1] / "models/gpt2/124M"
    )
)


def make_gpt2_params(cfg, seed=0):
    """Random weights in the layout returned by load_gpt2_params."""
    rng = np.random.default_rng(seed)
    d = cfg["emb_dim"]

    def r(*shape):
        return rng.standard_normal(shape).astype(np.float32)

    def block():
        return {
            "attn": {
                "c_attn": {"w": r(d, 3 * d), "b": r(3 * d)},
                "c_proj": {"w": r(d, d), "b": r(d)},
            },
            "mlp": {
                "c_fc": {"w": r(d, 4 * d), "b": r(4 * d)},
                "c_proj": {"w": r(4 * d, d), "b": r(d)},
            },
            "ln_1": {"g": r(d), "b": r(d)},
            "ln_2": {"g": r(d), "b": r(d)},
        }

    return {
        "wte": r(cfg["vocab_size"], d),
        "wpe": r(cfg["context_length"], d),
        "g": r(d),
        "b": r(d),
        "blocks": [block() for _ in range(cfg["n_layers"])],
    }


def nan_model(cfg):
    """A GPTModel with every parameter set to NaN, so unassigned weights stand out."""
    model = GPTModel(cfg)
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(float("nan"))
    return model


def assert_equal(param, array):
    np.testing.assert_array_equal(param.detach().numpy(), array)


def test_load_weights_into_gpt_assigns_every_parameter():
    model = nan_model(TINY_CONFIG)

    load_weights_into_gpt(model, make_gpt2_params(TINY_CONFIG))

    for name, p in model.named_parameters():
        assert not torch.isnan(p).any(), f"{name} was not loaded"


def test_load_weights_into_gpt_maps_weights_like_the_book():
    params = make_gpt2_params(TINY_CONFIG)
    model = nan_model(TINY_CONFIG)
    d = TINY_CONFIG["emb_dim"]

    load_weights_into_gpt(model, params)

    assert_equal(model.tok_emb.weight, params["wte"])
    assert_equal(model.pos_emb.weight, params["wpe"])
    assert_equal(model.out_head.weight, params["wte"])  # weight tying
    assert_equal(model.final_norm.scale, params["g"])
    assert_equal(model.final_norm.shift, params["b"])

    block, p = model.trf_blocks[-1], params["blocks"][-1]  # the last block, to check ordering
    c_attn = p["attn"]["c_attn"]
    assert_equal(block.att.W_query.weight, c_attn["w"][:, :d].T)
    assert_equal(block.att.W_key.weight, c_attn["w"][:, d : 2 * d].T)
    assert_equal(block.att.W_value.weight, c_attn["w"][:, 2 * d :].T)
    assert_equal(block.att.W_query.bias, c_attn["b"][:d])
    assert_equal(block.att.W_value.bias, c_attn["b"][2 * d :])
    assert_equal(block.att.out_proj.weight, p["attn"]["c_proj"]["w"].T)
    assert_equal(block.ff.layers[0].weight, p["mlp"]["c_fc"]["w"].T)
    assert_equal(block.ff.layers[2].bias, p["mlp"]["c_proj"]["b"])
    assert_equal(block.norm1.scale, p["ln_1"]["g"])
    assert_equal(block.norm2.shift, p["ln_2"]["b"])


def test_load_weights_into_gpt_rejects_shape_mismatch():
    params = make_gpt2_params({**TINY_CONFIG, "context_length": 4})

    with pytest.raises(ValueError, match="Shape mismatch"):
        load_weights_into_gpt(GPTModel(TINY_CONFIG), params)


def test_load_weights_into_gpt_requires_qkv_bias():
    model = GPTModel({**TINY_CONFIG, "qkv_bias": False})

    with pytest.raises(ValueError, match="qkv_bias=True"):
        load_weights_into_gpt(model, make_gpt2_params(TINY_CONFIG))


def test_config_from_hparams_matches_static_config():
    # Contents of OpenAI's gpt2/124M/hparams.json
    hparams = {"n_vocab": 50257, "n_ctx": 1024, "n_embd": 768, "n_head": 12, "n_layer": 12}

    assert gpt2_config_from_hparams(hparams) == gpt2_config("124M")


def test_unknown_model_size_raises(tmp_path):
    with pytest.raises(ValueError, match="Unknown GPT-2 size"):
        gpt2_config("1B")
    with pytest.raises(ValueError, match="Unknown GPT-2 size"):
        download_gpt2("1B", models_dir=tmp_path)
    assert not any(tmp_path.iterdir())  # nothing was created


@pytest.mark.skipif(
    not (GPT2_124M_DIR / "model.ckpt.index").is_file(),
    reason=f"GPT-2 124M checkpoint not found in {GPT2_124M_DIR} "
    "(run download_gpt2('124M') or set MYLLM_GPT2_124M_DIR)",
)
def test_pretrained_124m_reproduces_book_output():
    tensors = read_tf_checkpoint(GPT2_124M_DIR / "model.ckpt")
    assert len(tensors) == 4 + 12 * 12  # wte, wpe, ln_f/{g,b} + 12 tensors per layer

    model = load_gpt2(GPT2_124M_DIR)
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

    # The output printed in chapter 5 of the book
    assert token_ids_to_text(out, tokenizer) == (
        "Every effort moves you toward finding an ideal new way to practice something!"
        "\n\nWhat makes us want to be on top of that?\n\n"
    )
