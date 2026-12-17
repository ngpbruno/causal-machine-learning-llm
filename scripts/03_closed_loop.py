"""Step 3 (experiment B): a fine-tuning loop that trains on its own best outputs.

Each round, the current model pi_k samples responses, the classifier scores
them, and the model is fine-tuned on the top fraction. The arms differ only in
the regulator (see config.yaml and llm_ope/finetune.py): none, the RLHF-style
reverse KL(pi_k || pi_0), or the forward KL(pi_0 || pi_k). Every arm is run with
`loop_seeds` seeds, and arms with the same seed see the same prompts.

Each round we measure
- the true mean reward and mean token entropy of pi_k;
- both KL divergences between pi_k and pi_0;
- drift: the ESS of evaluating pi_k with pi_0's logs;
- variety loss: how well pi_k's logs can still evaluate two fixed
  alternatives, pi_0 and the target with delta = alt_delta.
"""

import copy
import time

import numpy as np
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_ope.config import get_device, load_config, make_generator, parse_args, set_seed
from llm_ope.data import decode, load_arrays, positive_token_ids
from llm_ope.estimators import doubly_robust_shrunk, ess, snips
from llm_ope.finetune import finetune, top_fraction
from llm_ope.policies import importance_weights, make_bias, sample_many, score_many
from llm_ope.rewards import SentimentReward, fit_crossfit_reward_model


def evaluate_alternatives(
    base, tokenizer, prompts, responses, logp_k, rewards, alts, cfg
):
    """Use round-k logs (sampled from pi_k) to evaluate each fixed alternative.

    `alts` maps a name to (bias, responses of that policy on the same prompts,
    true value). Returns ESS / n, DR (pessimistic shrinkage) and SNIPS errors.
    """
    biases = {name: bias for name, (bias, _, _) in alts.items()}
    logp_alts = score_many(base, prompts, responses, cfg["score_batch_size"], biases)
    rm = cfg["reward_model"]
    mu_logged, mu_alts = fit_crossfit_reward_model(
        decode(tokenizer, prompts, responses),
        rewards,
        [
            decode(tokenizer, prompts, alt_responses)
            for _, alt_responses, _ in alts.values()
        ],
        rm["n_folds"],
        rm["max_features"],
        rm["alpha"],
        cfg["seed"],
    )
    # KL(pi_k || pi_0), estimated on pi_k's own responses.
    out = {"kl_reverse": np.mean(logp_k.sum(axis=1) - logp_alts["pi0"].sum(axis=1))}
    for (name, (_, _, true_value)), mu_alt in zip(alts.items(), mu_alts, strict=True):
        w = importance_weights(logp_alts[name], logp_k)
        out[f"ess_{name}"] = ess(w) / len(w)
        out[f"dr_error_{name}"] = (
            doubly_robust_shrunk(w, rewards, mu_logged, mu_alt, "pessimistic")
            - true_value
        )
        out[f"snips_error_{name}"] = snips(w, rewards) - true_value
    return out


def run_arm(arm, seed_index, base, tokenizer, reward_fn, logs, alts, cfg, device):
    """Run one arm of the loop with one seed. Returns per-round rows and examples."""
    model = copy.deepcopy(base)
    pool = logs["pool_prompts"]
    loop_cfg = cfg["loop"]
    seed = cfg["seed"] + 1000 * seed_index
    rng = np.random.default_rng(seed + 300)  # same prompts in every arm
    rows, examples = [], []
    for k in range(cfg["loop_rounds"] + 1):
        idx = rng.choice(len(pool), cfg["loop_samples"], replace=False)
        prompts = pool[idx]
        generator = make_generator(seed + 400 + k, device)
        responses, logp_k, entropy = sample_many(
            model,
            prompts,
            cfg["response_tokens"],
            cfg["sample_batch_size"],
            generator=generator,
        )
        rewards = reward_fn(decode(tokenizer, prompts, responses))

        # Drift: pi_k scored on pi_0's logged responses.
        logp_on_logs = score_many(
            model, pool, logs["responses"], cfg["score_batch_size"]
        )["base"]
        w_drift = importance_weights(logp_on_logs, logs["logp"])

        alts_k = {
            name: (bias, alt_responses[idx], true_value)
            for name, (bias, alt_responses, true_value) in alts.items()
        }
        row = {
            "arm": arm["name"],
            "seed": seed_index,
            "round": k,
            "true_value": rewards.mean(),
            "entropy": entropy.mean(),
            # KL(pi_0 || pi_k), estimated on pi_0's logged responses.
            "kl_forward": np.mean(logs["logp"].sum(axis=1) - logp_on_logs.sum(axis=1)),
            "ess_drift": ess(w_drift) / len(w_drift),
            **evaluate_alternatives(
                base, tokenizer, prompts, responses, logp_k, rewards, alts_k, cfg
            ),
        }
        rows.append(row)
        print(
            f"[{arm['name']}, seed {seed_index}] round {k}: "
            f"reward {row['true_value']:.3f}, entropy {row['entropy']:.2f}, "
            f"ESS(pi_0) {row['ess_pi0']:.3f}, ESS(drift) {row['ess_drift']:.4f}",
            flush=True,
        )

        if seed_index == 0:
            n = loop_cfg["n_examples"]
            prompt_texts = tokenizer.batch_decode(prompts[:n].tolist())
            response_texts = tokenizer.batch_decode(responses[:n].tolist())
            for i in range(n):
                examples.append(
                    {
                        "arm": arm["name"],
                        "round": k,
                        "prompt": prompt_texts[i],
                        "response": response_texts[i],
                        "reward": rewards[i],
                    }
                )

        if k < cfg["loop_rounds"]:
            keep = top_fraction(rewards, loop_cfg["keep_fraction"])
            base_responses = None
            if arm["regulator"] == "forward":
                # Fresh responses from pi_0 on the same prompts: where it goes.
                base_responses, _, _ = sample_many(
                    base,
                    prompts[keep],
                    cfg["response_tokens"],
                    cfg["sample_batch_size"],
                    generator=make_generator(seed + 500 + k, device),
                )
            finetune(
                model,
                prompts[keep],
                responses[keep],
                loop_cfg["learning_rate"],
                loop_cfg["epochs"],
                loop_cfg["train_batch_size"],
                seed + k,
                ref_model=base,
                regulator=arm["regulator"],
                beta=loop_cfg["beta"],
                base_prompt_ids=prompts[keep],
                base_response_ids=base_responses,
            )
    return rows, examples


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config, args.profile)
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    base = AutoModelForCausalLM.from_pretrained(cfg["model_name"]).to(device).eval()
    for param in base.parameters():
        param.requires_grad_(False)
    reward_fn = SentimentReward(cfg["reward_model_name"], device)
    logs = load_arrays(cfg["data_dir"] / "logs.npz")
    targets = load_arrays(cfg["data_dir"] / "static_targets.npz")
    truth = pd.read_parquet(cfg["data_dir"] / "static_truth.parquet")
    truth = dict(zip(truth["delta"], truth["true_value"], strict=True))

    alt_delta = cfg["loop"]["alt_delta"]
    token_ids = positive_token_ids(tokenizer, cfg["static"]["positive_words"])
    alts = {
        "pi0": (None, logs["responses"], truth[0.0]),
        "delta": (
            make_bias(token_ids, alt_delta, base.config.vocab_size, device),
            targets[f"responses_{alt_delta:g}"],
            truth[alt_delta],
        ),
    }

    rows, examples = [], []
    for seed_index in range(cfg["loop_seeds"]):
        for arm in cfg["loop"]["arms"]:
            arm_rows, arm_examples = run_arm(
                arm, seed_index, base, tokenizer, reward_fn, logs, alts, cfg, device
            )
            rows += arm_rows
            examples += arm_examples
    loop = pd.DataFrame(rows)
    loop.to_parquet(cfg["data_dir"] / "loop.parquet")
    pd.DataFrame(examples).to_parquet(cfg["data_dir"] / "loop_examples.parquet")
    summary = (
        loop.groupby(["arm", "round"]).mean(numeric_only=True).drop(columns="seed")
    )
    print(summary.round(4).to_string())
    print(f"Done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
