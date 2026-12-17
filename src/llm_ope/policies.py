"""Language models as policies: sampling responses and scoring their probability.

A policy is a language model plus an optional logit bias. The bias adds a
constant `delta` to the logits of chosen tokens (here: positive words), which
gives a family of target policies whose distance from the base model we control.

Sampling and scoring use the same `apply_bias`, so the probability recorded
while sampling equals the probability computed later by scoring.
"""

import inspect

import numpy as np
import torch


def make_bias(token_ids, delta, vocab_size, device):
    """A vector that adds `delta` to the logits of `token_ids`."""
    bias = torch.zeros(vocab_size, device=device)
    bias[list(token_ids)] = delta
    return bias


def apply_bias(logits, bias):
    return logits if bias is None else logits + bias


def response_logits(model, prompt_ids, response_ids):
    """Logits that predict each response token, shape (batch, T, vocab).

    The logits at position t predict token t + 1, so the response tokens are
    predicted by positions p - 1, ..., p + T - 2, where p is the prompt length.
    """
    input_ids = torch.cat([prompt_ids, response_ids], dim=1)
    logits = model(input_ids).logits
    n_prompt = prompt_ids.shape[1]
    return logits[:, n_prompt - 1 : -1, :]


def token_logprobs(logits, response_ids, bias=None):
    """Log-probability of each response token, shape (batch, T)."""
    logprobs = torch.log_softmax(apply_bias(logits, bias), dim=-1)
    return logprobs.gather(-1, response_ids.unsqueeze(-1)).squeeze(-1)


def token_entropy(logits, bias=None):
    """Entropy of the next-token distribution at each position, shape (batch, T)."""
    logprobs = torch.log_softmax(apply_bias(logits, bias), dim=-1)
    return -(logprobs.exp() * logprobs).sum(dim=-1)


def token_kl(logits_p, logits_q):
    """KL(p || q) between next-token distributions at each position."""
    logp = torch.log_softmax(logits_p, dim=-1)
    logq = torch.log_softmax(logits_q, dim=-1)
    return (logp.exp() * (logp - logq)).sum(dim=-1)


def _step(model, input_ids, cache=None):
    """One forward pass that reuses the key-value cache of earlier tokens.

    Recent versions of transformers call the cache `cache`; older ones call it
    `past_key_values`. This helper works with both.
    """
    name = (
        "cache"
        if "cache" in inspect.signature(model.forward).parameters
        else ("past_key_values")
    )
    kwargs = {"use_cache": True}
    if cache is not None:
        kwargs[name] = cache
    out = model(input_ids, **kwargs)
    new_cache = out["cache"] if "cache" in out else out["past_key_values"]
    return out.logits[:, -1, :], new_cache


@torch.no_grad()
def sample(model, prompt_ids, n_new, bias=None, generator=None):
    """Draw responses by plain sampling: temperature 1, no top-k, no top-p.

    Truncated sampling would give some tokens probability zero, which breaks
    importance weighting, so we sample from the full distribution.

    Returns the response ids (batch, n_new), the log-probability of each sampled
    token under the sampling policy, and the entropy at each step.
    """
    logits, cache = _step(model, prompt_ids)
    tokens, logps, entropies = [], [], []
    for _ in range(n_new):
        logprobs = torch.log_softmax(apply_bias(logits, bias), dim=-1)
        next_token = torch.multinomial(logprobs.exp(), 1, generator=generator)
        tokens.append(next_token)
        logps.append(logprobs.gather(-1, next_token).squeeze(-1))
        entropies.append(-(logprobs.exp() * logprobs).sum(dim=-1))
        logits, cache = _step(model, next_token, cache)
    return torch.cat(tokens, dim=1), torch.stack(logps, 1), torch.stack(entropies, 1)


def sample_many(model, prompt_ids, n_new, batch_size, bias=None, generator=None):
    """`sample` over a numpy array of prompts, in batches. Returns numpy arrays."""
    device = next(model.parameters()).device
    responses, logps, entropies = [], [], []
    for start in range(0, len(prompt_ids), batch_size):
        batch = torch.as_tensor(prompt_ids[start : start + batch_size], device=device)
        r, lp, h = sample(model, batch, n_new, bias=bias, generator=generator)
        responses.append(r.cpu().numpy())
        logps.append(lp.double().cpu().numpy())
        entropies.append(h.double().cpu().numpy())
    return np.concatenate(responses), np.concatenate(logps), np.concatenate(entropies)


@torch.no_grad()
def score_many(model, prompt_ids, response_ids, batch_size, biases=None):
    """Token log-probabilities of given responses under one or more policies.

    All policies share `model` and differ only in their logit bias, so one
    forward pass scores them all. `biases` maps a name to a bias vector (or
    None for the unbiased model). Returns {name: array of shape (n, T)}.
    """
    biases = {"base": None} if biases is None else biases
    device = next(model.parameters()).device
    out = {name: [] for name in biases}
    for start in range(0, len(prompt_ids), batch_size):
        p = torch.as_tensor(prompt_ids[start : start + batch_size], device=device)
        r = torch.as_tensor(response_ids[start : start + batch_size], device=device)
        logits = response_logits(model, p, r)
        for name, bias in biases.items():
            lp = token_logprobs(logits, r, bias)
            out[name].append(lp.double().cpu().numpy())
    return {name: np.concatenate(chunks) for name, chunks in out.items()}


@torch.no_grad()
def bias_kl_many(model, prompt_ids, response_ids, bias, batch_size):
    """KL(target || base) per sequence, summed over positions.

    The responses must be sampled from the biased (target) policy. Summing the
    exact per-position KL along sampled prefixes is an unbiased estimate of the
    sequence-level KL, with less noise than averaging log-weights.
    """
    device = next(model.parameters()).device
    kls = []
    for start in range(0, len(prompt_ids), batch_size):
        p = torch.as_tensor(prompt_ids[start : start + batch_size], device=device)
        r = torch.as_tensor(response_ids[start : start + batch_size], device=device)
        logits = response_logits(model, p, r)
        kl = token_kl(apply_bias(logits, bias), logits).sum(dim=-1)
        kls.append(kl.double().cpu().numpy())
    return np.concatenate(kls)


def importance_weights(logp_target, logp_logger, length=None):
    """Sequence importance weights pi(y | x) / pi_0(y | x) from token log-probs.

    Works in log space and exponentiates last, in float64, to avoid overflow.
    `length` keeps only the first `length` response tokens.
    """
    log_ratio = logp_target - logp_logger
    if length is not None:
        log_ratio = log_ratio[:, :length]
    return np.exp(log_ratio.sum(axis=1))
