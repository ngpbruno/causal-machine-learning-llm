"""One round of fine-tuning on the model's own best responses.

This is rejection-sampling fine-tuning, the simplest RL-style update: keep the
highest-reward responses and raise their probability with the usual next-token
loss. An optional regulator adds a KL penalty towards a frozen copy of the base
model pi_0, in one of two directions:

- "reverse": KL(model || pi_0), computed on the responses being trained on.
  This is the penalty used in RLHF. It looks where the fine-tuned model goes,
  so it barely notices when the model abandons regions pi_0 still visits.
- "forward": KL(pi_0 || model), computed on fresh responses from pi_0.
  It looks where the base model goes, so abandoning those regions is costly.
"""

import numpy as np
import torch

from llm_ope.policies import response_logits, token_kl, token_logprobs

REGULATORS = ("none", "reverse", "forward")


def finetune(
    model,
    prompt_ids,
    response_ids,
    learning_rate,
    epochs,
    batch_size,
    seed,
    ref_model=None,
    regulator="none",
    beta=0.0,
    base_prompt_ids=None,
    base_response_ids=None,
):
    """Fine-tune `model` in place on (prompt, response) pairs.

    The loss is the mean negative log-likelihood of the response tokens (prompt
    tokens are never trained on), plus beta times the regulator's KL, averaged
    over response positions. The forward regulator needs responses sampled from
    `ref_model`: `base_prompt_ids` and `base_response_ids`. Returns the loss per
    step.
    """
    if regulator not in REGULATORS:
        raise ValueError(f"regulator must be one of {REGULATORS}")
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed)
    losses = []
    model.requires_grad_(True)
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(prompt_ids))
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            p = torch.as_tensor(prompt_ids[idx], device=device)
            r = torch.as_tensor(response_ids[idx], device=device)
            logits = response_logits(model, p, r)
            loss = -token_logprobs(logits, r).mean()

            if regulator == "reverse":
                with torch.no_grad():
                    ref_logits = response_logits(ref_model, p, r)
                loss = loss + beta * token_kl(logits, ref_logits).mean()

            elif regulator == "forward":
                j = rng.choice(len(base_prompt_ids), size=len(idx), replace=False)
                bp = torch.as_tensor(base_prompt_ids[j], device=device)
                br = torch.as_tensor(base_response_ids[j], device=device)
                with torch.no_grad():
                    ref_logits = response_logits(ref_model, bp, br)
                model_logits = response_logits(model, bp, br)
                loss = loss + beta * token_kl(ref_logits, model_logits).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    model.eval()
    return losses


def top_fraction(rewards, fraction):
    """Indices of the highest-reward responses."""
    n_keep = max(1, int(round(fraction * len(rewards))))
    return np.argsort(rewards)[::-1][:n_keep]
