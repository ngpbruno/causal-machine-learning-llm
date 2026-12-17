"""Step 1: prompts and the logged data of the base model pi_0.

Each pool prompt gets one response sampled from distilgpt2, its token
log-probabilities under pi_0 and its reward. A second, held-out set of prompts is
saved for computing true policy values later.
"""

import time

from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_ope.config import get_device, load_config, make_generator, parse_args, set_seed
from llm_ope.data import decode, load_prompts, save_arrays
from llm_ope.policies import sample_many
from llm_ope.rewards import SentimentReward


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config, args.profile)
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model_name"]).to(device).eval()
    reward_fn = SentimentReward(cfg["reward_model_name"], device)

    n_pool, n_truth = cfg["n_pool"], cfg["n_truth"]
    prompts = load_prompts(
        tokenizer, cfg["dataset"], n_pool + n_truth, cfg["prompt_tokens"], cfg["seed"]
    )
    pool_prompts, truth_prompts = prompts[:n_pool], prompts[n_pool:]

    generator = make_generator(cfg["seed"] + 1, device)
    responses, logp, entropy = sample_many(
        model,
        pool_prompts,
        cfg["response_tokens"],
        cfg["sample_batch_size"],
        generator=generator,
    )
    rewards = reward_fn(decode(tokenizer, pool_prompts, responses))

    save_arrays(
        cfg["data_dir"] / "logs.npz",
        pool_prompts=pool_prompts,
        truth_prompts=truth_prompts,
        responses=responses,
        logp=logp,
        entropy=entropy,
        rewards=rewards,
    )
    print(f"Logged {n_pool} responses; mean reward {rewards.mean():.3f}")
    print(f"Example: {decode(tokenizer, pool_prompts[:1], responses[:1])[0]!r}")
    print(f"Done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
