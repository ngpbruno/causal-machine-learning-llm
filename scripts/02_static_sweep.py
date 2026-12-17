"""Step 2 (experiment A): how the estimators degrade as the target drifts.

Target policies add a logit bias delta to positive words. For each target we
1. score the logged responses under it, giving importance weights;
2. sample its own responses on the pool prompts (for the direct method and KL);
3. compute its true value on held-out prompts with the sentiment classifier.
Then we draw many subsamples of the logs and apply every estimator to each.
"""

import time

import numpy as np
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_ope.config import get_device, load_config, make_generator, parse_args, set_seed
from llm_ope.data import decode, load_arrays, positive_token_ids, save_arrays
from llm_ope.estimators import ess, estimate_all
from llm_ope.policies import (
    bias_kl_many,
    importance_weights,
    make_bias,
    sample_many,
    score_many,
)
from llm_ope.rewards import SentimentReward, fit_crossfit_reward_model


def true_values(model, tokenizer, reward_fn, prompts, biases, cfg, device):
    """Mean classifier reward of fresh samples from each policy (delta 0 = pi_0).

    Each held-out prompt gets `truth_repeats` responses. The standard error is
    computed from the per-prompt means, since responses to one prompt are not
    independent.
    """
    repeats = cfg["truth_repeats"]
    repeated = np.repeat(prompts, repeats, axis=0)
    rows = []
    for j, (delta, bias) in enumerate(biases.items()):
        generator = make_generator(cfg["seed"] + 100 + j, device)
        responses, _, _ = sample_many(
            model,
            repeated,
            cfg["response_tokens"],
            cfg["sample_batch_size"],
            bias,
            generator,
        )
        rewards = reward_fn(decode(tokenizer, repeated, responses))
        per_prompt = rewards.reshape(len(prompts), repeats).mean(axis=1)
        rows.append(
            {
                "delta": delta,
                "true_value": per_prompt.mean(),
                "true_se": per_prompt.std(ddof=1) / np.sqrt(len(per_prompt)),
            }
        )
    return pd.DataFrame(rows)


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config, args.profile)
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model_name"]).to(device).eval()
    reward_fn = SentimentReward(cfg["reward_model_name"], device)
    logs = load_arrays(cfg["data_dir"] / "logs.npz")
    pool = logs["pool_prompts"]

    token_ids = positive_token_ids(tokenizer, cfg["static"]["positive_words"])
    deltas = cfg["static"]["deltas"]
    biases = {
        d: make_bias(token_ids, d, model.config.vocab_size, device) for d in deltas
    }
    print(f"{len(token_ids)} positive words are single tokens")

    # 1. Importance weights: logged responses scored under every target at once.
    logp_targets = score_many(
        model,
        pool,
        logs["responses"],
        cfg["score_batch_size"],
        biases,
    )
    weights = {d: importance_weights(logp_targets[d], logs["logp"]) for d in deltas}

    # 2. Target responses on the pool prompts, and the KL of each target.
    target_responses, kl = {}, {}
    for j, delta in enumerate(deltas):
        generator = make_generator(cfg["seed"] + 200 + j, device)
        target_responses[delta], _, _ = sample_many(
            model,
            pool,
            cfg["response_tokens"],
            cfg["sample_batch_size"],
            biases[delta],
            generator,
        )
        kl[delta] = bias_kl_many(
            model, pool, target_responses[delta], biases[delta], cfg["score_batch_size"]
        )
    save_arrays(
        cfg["data_dir"] / "static_targets.npz",
        **{f"responses_{d:g}": r for d, r in target_responses.items()},
    )

    # 3. True values on held-out prompts, including pi_0 itself (delta 0).
    truth = true_values(
        model,
        tokenizer,
        reward_fn,
        logs["truth_prompts"],
        {0.0: None, **biases},
        cfg,
        device,
    )
    truth.to_parquet(cfg["data_dir"] / "static_truth.parquet")
    print(truth.round(3).to_string(index=False))

    # Replications: subsample the logs, fit the reward model on that subsample
    # only (cross-fitted), and apply every estimator. Refitting per replication
    # means the direct method and DR see no more data than the weights do.
    logged_texts = np.array(decode(tokenizer, pool, logs["responses"]), dtype=object)
    target_texts = [
        np.array(decode(tokenizer, pool, target_responses[d]), dtype=object)
        for d in deltas
    ]
    rm = cfg["reward_model"]
    rng = np.random.default_rng(cfg["seed"] + 7)
    rows, rm_errors = [], []
    for rep in range(cfg["n_reps"]):
        idx = rng.choice(len(pool), cfg["n_sub"], replace=False)
        rewards = logs["rewards"][idx]
        mu_logged, mu_targets = fit_crossfit_reward_model(
            logged_texts[idx],
            rewards,
            [texts[idx] for texts in target_texts],
            rm["n_folds"],
            rm["max_features"],
            rm["alpha"],
            cfg["seed"] + rep,
        )
        rm_errors.append(np.sqrt(np.mean((mu_logged - rewards) ** 2)))
        for delta, mu_target in zip(deltas, mu_targets, strict=True):
            estimates = estimate_all(weights[delta][idx], rewards, mu_logged, mu_target)
            for name, value in estimates.items():
                rows.append(
                    {"rep": rep, "delta": delta, "estimator": name, "estimate": value}
                )
    print(
        f"Reward model RMSE on logged responses: {np.mean(rm_errors):.3f} "
        f"(reward SD {logs['rewards'].std():.3f})"
    )
    estimates = pd.DataFrame(rows).merge(truth[["delta", "true_value"]], on="delta")
    estimates["error"] = estimates["estimate"] - estimates["true_value"]
    estimates.to_parquet(cfg["data_dir"] / "static_estimates.parquet")

    summary = (
        estimates.groupby(["delta", "estimator"])["error"]
        .agg(
            bias="mean",
            sd="std",
            rmse=lambda e: np.sqrt(np.mean(e**2)),
        )
        .reset_index()
    )
    summary.to_parquet(cfg["data_dir"] / "static_summary.parquet")

    # Divergence and overlap diagnostics on the full pool.
    divergence = pd.DataFrame(
        [
            {
                "delta": d,
                "kl": kl[d].mean(),
                # ESS / n can be at most exp(-KL), since KL <= log(1 + chi^2)
                "ess_ceiling_from_kl": np.exp(-kl[d].mean()),
                "ess_frac": ess(weights[d]) / len(pool),
                "chi2_plugin": len(pool) / ess(weights[d]) - 1,
                "mean_weight": weights[d].mean(),
                "max_weight_share": weights[d].max() / weights[d].sum(),
            }
            for d in deltas
        ]
    )
    divergence.to_parquet(cfg["data_dir"] / "static_divergence.parquet")
    print(divergence.round(3).to_string(index=False))

    # Effective sample size when only the first L response tokens are weighted.
    ess_rows = [
        {
            "delta": d,
            "length": length,
            "ess_frac": ess(importance_weights(logp_targets[d], logs["logp"], length))
            / len(pool),
        }
        for d in deltas
        for length in cfg["static"]["lengths"]
    ]
    pd.DataFrame(ess_rows).to_parquet(cfg["data_dir"] / "static_ess_by_length.parquet")

    print(summary.pivot(index="delta", columns="estimator", values="rmse").round(4))
    print(f"Done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
