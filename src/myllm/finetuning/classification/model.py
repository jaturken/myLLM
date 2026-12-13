# Copyright 2023-2026 Sebastian Raschka, licensed under the Apache License 2.0 (see LICENSE.txt)
# Source: "Build a Large Language Model (From Scratch)" by Sebastian Raschka
#   - Book: https://www.manning.com/books/build-a-large-language-model-from-scratch
#   - Code repository: https://github.com/rasbt/LLMs-from-scratch
# Licensed under the Apache License, Version 2.0; see the LICENSE.txt file in this directory.

"""Turning a pretrained GPT model into a classifier (chapter 6, section 6.4)."""

import torch


def make_classifier(model, num_classes):
    """Give ``model`` a new output head with ``num_classes`` outputs, and freeze most layers.

    Every parameter is frozen first. Then the new head, the last transformer block and the final
    LayerNorm are unfrozen, so only those are trained. The model is changed in place and returned.

    The new head is randomly initialized. Call ``torch.manual_seed`` before this for reproducible
    results. Move the model to its device afterwards.
    """
    for param in model.parameters():
        param.requires_grad = False

    model.out_head = torch.nn.Linear(model.out_head.in_features, num_classes)

    for param in model.trf_blocks[-1].parameters():
        param.requires_grad = True

    for param in model.final_norm.parameters():
        param.requires_grad = True

    return model
