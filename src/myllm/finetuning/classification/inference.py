# Copyright 2023-2026 Sebastian Raschka, licensed under the Apache License 2.0 (see LICENSE.txt)
# Source: "Build a Large Language Model (From Scratch)" by Sebastian Raschka
#   - Book: https://www.manning.com/books/build-a-large-language-model-from-scratch
#   - Code repository: https://github.com/rasbt/LLMs-from-scratch
# Licensed under the Apache License, Version 2.0; see the LICENSE.txt file in this directory.

"""Using the finetuned classifier on new text (chapter 6, section 6.8)."""

import torch


def classify_review(text, model, tokenizer, device, max_length=None, pad_token_id=50256):
    """Classify ``text`` with the finetuned spam classifier: returns "spam" or "not spam".

    The text is prepared like ``SpamDataset`` prepares the training data: tokenized, truncated
    to ``max_length`` tokens and padded with ``pad_token_id``. Pass the padded length used in
    training (``train_dataset.max_length``, 120 in the book): the class is read from the last
    token's logits, so a different padding length changes the prediction.

    Leaves ``model`` in eval mode. Raises ``ValueError`` if ``max_length`` is missing or longer
    than the model's context length.
    """
    model.eval()

    # Prepare inputs to the model
    input_ids = tokenizer.encode(text)
    supported_context_length = model.pos_emb.weight.shape[0]
    # Note: In the book, this was originally written as pos_emb.weight.shape[1] by mistake
    # It didn't break the code but would have caused unnecessary truncation (to 768 instead of 1024)

    # Check max_length before using it (the book's version truncates first, so max_length=None
    # fails with a TypeError instead of this message)
    if max_length is None:
        raise ValueError(
            "max_length must be specified. If you want to use the full model context, "
            "pass max_length=model.pos_emb.weight.shape[0]."
        )
    if max_length > supported_context_length:
        raise ValueError(
            f"max_length ({max_length}) exceeds model's supported context length "
            f"({supported_context_length})."
        )

    # Truncate sequences if they are too long
    input_ids = input_ids[:max_length]

    # Pad sequences to the longest sequence
    input_ids += [pad_token_id] * (max_length - len(input_ids))
    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0)  # add batch dimension

    # Model inference
    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]  # Logits of the last output token
    predicted_label = torch.argmax(logits, dim=-1).item()

    # Return the classified result
    return "spam" if predicted_label == 1 else "not spam"
