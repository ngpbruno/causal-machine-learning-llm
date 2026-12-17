"""Checks that run in seconds on a tiny random GPT-2, with no downloads."""

import copy

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from llm_ope import estimators as est
from llm_ope.finetune import finetune
from llm_ope.policies import (
    importance_weights,
    make_bias,
    sample_many,
    score_many,
)

VOCAB = 50


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=VOCAB, n_positions=32, n_embd=32, n_layer=2, n_head=2
    )
    return GPT2LMHeadModel(config).eval()


@pytest.fixture(scope="module")
def prompts():
    return np.random.default_rng(0).integers(0, VOCAB, size=(400, 4))


def test_sampling_and_scoring_agree(tiny_model, prompts):
    """The log-probability recorded while sampling equals the scored one."""
    bias = make_bias([1, 2, 3], 1.5, VOCAB, "cpu")
    gen = torch.Generator().manual_seed(1)
    responses, logp_sampled, _ = sample_many(tiny_model, prompts, 6, 64, bias, gen)
    logp_scored = score_many(tiny_model, prompts, responses, 64, {"t": bias})["t"]
    assert np.allclose(logp_sampled, logp_scored, atol=1e-4)


def test_mean_weight_is_one(tiny_model):
    """E_{pi_0}[w] = 1, so the average weight over logged responses is near 1."""
    prompts = np.random.default_rng(1).integers(0, VOCAB, size=(4000, 4))
    gen = torch.Generator().manual_seed(2)
    responses, logp_logger, _ = sample_many(tiny_model, prompts, 5, 500, None, gen)
    bias = make_bias([1, 2, 3, 4, 5], 0.5, VOCAB, "cpu")
    logp_target = score_many(tiny_model, prompts, responses, 500, {"t": bias})["t"]
    w = importance_weights(logp_target, logp_logger)
    assert abs(w.mean() - 1) < 0.05


def test_estimators_recover_value_on_a_bandit():
    """On a two-action bandit, IPW, SNIPS and DR are close to the true value."""
    rng = np.random.default_rng(3)
    n, reps = 2000, 200
    p_logger, p_target, means = 0.7, 0.2, np.array([0.3, 0.8])
    truth = (1 - p_target) * means[0] + p_target * means[1]
    results = {name: [] for name in ["IPW", "SNIPS", "DR"]}
    for _ in range(reps):
        a = rng.random(n) < p_logger
        r = rng.binomial(1, means[a.astype(int)]).astype(float)
        w = np.where(a, p_target / p_logger, (1 - p_target) / (1 - p_logger))
        mu = np.full(n, 0.5)  # a bad reward model: DR must still work
        out = est.estimate_all(w, r, mu, mu)
        for name in results:
            results[name].append(out[name])
    for name, values in results.items():
        assert abs(np.mean(values) - truth) < 0.01, name


def test_shrinkage_limits():
    w = np.array([0.1, 1.0, 10.0, 100.0])
    assert np.allclose(est.shrink_optimistic(w, 1e-12), 0, atol=1e-8)
    assert np.allclose(est.shrink_optimistic(w, 1e12), w, rtol=1e-6)
    assert np.allclose(est.shrink_pessimistic(w, 5.0), [0.1, 1.0, 5.0, 5.0])


@pytest.mark.parametrize("regulator", ["reverse", "forward"])
def test_kl_regulators_keep_the_model_closer(tiny_model, prompts, regulator):
    """With the same data, each regulated model drifts less from the base model."""
    gen = torch.Generator().manual_seed(4)
    responses, logp_base, _ = sample_many(tiny_model, prompts, 6, 64, None, gen)
    base_responses, _, _ = sample_many(tiny_model, prompts, 6, 64, None, gen)
    keep = responses[:, 0] < 10  # an arbitrary "reward" filter
    drift = {}
    for name, beta in [("none", 0.0), (regulator, 5.0)]:
        model = copy.deepcopy(tiny_model)
        finetune(
            model,
            prompts[keep],
            responses[keep],
            learning_rate=1e-2,
            epochs=3,
            batch_size=16,
            seed=0,
            ref_model=tiny_model,
            regulator=name,
            beta=beta,
            base_prompt_ids=prompts,
            base_response_ids=base_responses,
        )
        logp_new = score_many(model, prompts, responses, 64)["base"]
        drift[name] = np.abs(logp_new - logp_base).mean()
    assert drift[regulator] < drift["none"]
