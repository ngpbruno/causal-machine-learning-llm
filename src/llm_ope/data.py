"""Prompts and the small helpers that save and load arrays"""

import numpy as np
from datasets import load_dataset


def load_prompts(tokenizer, dataset_cfg, n_prompts, n_tokens, seed):
    """Return `n_prompts` prompts of exactly `n_tokens` tokens each.

    """
    ds = load_dataset(
        dataset_cfg["path"],
        data_files=dataset_cfg.get("data_files"),
        split=dataset_cfg["split"],
    )
    texts = [t.replace("<br />", " ") for t in ds[dataset_cfg["text_column"]]]
    order = np.random.default_rng(seed).permutation(len(texts))

    prompts = []
    for i in order:
        ids = tokenizer(texts[i])["input_ids"]
        if len(ids) >= n_tokens:
            prompts.append(ids[:n_tokens])
        if len(prompts) == n_prompts:
            break
    if len(prompts) < n_prompts:
        raise ValueError(f"Only {len(prompts)} usable prompts; asked for {n_prompts}")
    return np.array(prompts, dtype=np.int64)


def positive_token_ids(tokenizer, words):
    """Token ids of words that GPT-2 encodes as one token (with a leading space)."""
    ids = []
    for word in words:
        encoded = tokenizer.encode(" " + word)
        if len(encoded) == 1:
            ids.append(encoded[0])
    return sorted(set(ids))


def decode(tokenizer, prompt_ids, response_ids):
    """Prompt plus response as plain text, one string per row."""
    full = np.concatenate([prompt_ids, response_ids], axis=1)
    return tokenizer.batch_decode(full.tolist(), skip_special_tokens=True)


def save_arrays(path, **arrays):
    np.savez_compressed(path, **arrays)


def load_arrays(path):
    with np.load(path) as f:
        return {key: f[key] for key in f.files}
