# Evaluating a fine-tuned language model with its parent's data

Final project for *Causal Machine Learning* 

The project asks whether ratings of a base language model's outputs can tell us
how good a fine-tuned model is, without rating the new model's outputs. This is basically an 
off-policy evaluation, with one convenient feature for causal experiments: the language
model reports the exact probability of every response, so the propensities are known. Two
simulations show where this still breaks down:

- **Experiment A (static sweep):** Target policies add a logit bias δ to positive
  words. As δ grows, the target drifts from the logger and sequence-level
  importance weights explode. Six estimators are compared: IPW, SNIPS, the direct
  method, doubly robust (DR), and DR with pessimistic and optimistic shrinkage.
- **Experiment B (closed loop):** The model is fine-tuned, round after round, on
  its own best responses. We track reward, output entropy, and how well each
  round's logs can still evaluate other policies. Three arms differ only in the
  regulator: no penalty; the RLHF penalty, KL(π_k ‖ π₀), computed on the
  responses being trained on; and a forward penalty, KL(π₀ ‖ π_k), computed on
  fresh responses from the base model. Each arm runs with three seeds in the
  full profile, and the arms are compared at equal reward.

The sentiment classifier `lvwerra/distilbert-imdb` plays the human rater, so the
true value of every policy is known.

## Setup

With [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

The first run downloads `distilgpt2`, the classifier and the IMDB dataset from
Hugging Face (a few hundred MB).

## Running

```bash
uv run main.py --profile quick   # laptop CPU, for smaller samples
uv run main.py --profile full    # GPU, the numbers used in the report
```

`main.py` runs the four steps in order. Each step saves to `data/<profile>/`, so
steps can be rerun on their own:

```bash
uv run scripts/01_sample_logs.py --profile quick   # logged responses from pi_0
uv run scripts/02_static_sweep.py --profile quick  # experiment A
uv run scripts/03_closed_loop.py --profile quick   # experiment B
uv run scripts/04_figures.py --profile quick       # figures/<profile>/
```

Sample sizes, the δ grid, the learning rate and the KL weight are all in
`config.yaml`.

### Running the full profile on Colab

The full profile needs a GPU. If that's not available, you can use a free Colab T4 runtime:

```python
!git clone <this repository's URL> project
%cd project
!pip install -q -e .
!python main.py --profile full
```

Then download `data/full/` and `figures/full/` into your local copy.

## Tests

```bash
uv run pytest
```

The tests use a tiny random GPT-2, so they run in seconds without downloads. They
check that the probability recorded while sampling equals the scored one, that
importance weights average to one, that the estimators recover a known value on
a bandit, and that both KL penalties keep the fine-tuned model closer to the base.

## Report

 After rerunning any step, print the numbers quoted in the report's tables with

```bash
uv run scripts/05_report_numbers.py --profile full
```

## Repository layout

```
config.yaml          settings for every experiment, with quick and full profiles
main.py              runs the pipeline
src/llm_ope/
  policies.py        sampling and scoring; importance weights
  rewards.py         classifier reward and the cross-fitted reward model
  estimators.py      IPW, SNIPS, DM, DR, DR with shrinkage, ESS
  finetune.py        one round of fine-tuning, with an optional KL penalty
                     in either direction
  plots.py           the report's figures
  config.py, data.py helpers
scripts/             the four pipeline steps, plus a GPU check (00) and the
                     report numbers (05)
tests/               fast checks with a tiny model
data/, figures/      cached results and figures, committed so nothing needs a GPU to inspect
```

## Glossary

| Term | Plain meaning |
| --- | --- |
| Policy π(a \| x) | A rule giving the probability of each action in each situation. A language model is a policy: the prompt is the situation, the response is the action |
| Behaviour / logging policy π₀ | The policy that generated your data (here, the base `distilgpt2`) |
| Target policy π | The policy you want to evaluate but haven't run |
| Off-policy evaluation (OPE) | Estimating the target's average reward from the behaviour policy's data |
| Propensity | The probability the behaviour policy took the action it took |
| Importance weight | π ÷ π₀: how much more (or less) likely the target is to take that action |
| IPW / IPS | Averaging rewards using those weights |
| Self-normalized IPW (SNIPS) | IPW divided by the sum of the weights, trading a little bias for stability |
| Overlap / positivity | The target only does things the behaviour policy also sometimes did |
| Effective sample size (ESS) | How many observations your weighted sample is really worth |
| Direct method (DM) | Predicting rewards with a model instead of reweighting |
| Doubly robust (DR) | DM plus a weighted correction of its errors; works if either part is right |
| Shrinkage | Pulling extreme weights down (by clipping or smoothly) to reduce variance, at the cost of some bias |
| Logit bias δ | How strongly a target policy is nudged towards positive words; larger δ means further from π₀ |
| KL divergence | A measure of how different two probability distributions are |
| Reverse vs forward KL | KL(π_k ‖ π₀), the RLHF penalty, is measured on the new model's responses; KL(π₀ ‖ π_k) is measured on the base model's responses |
| Entropy | How varied a model's outputs are; it falls as a model becomes more repetitive |
| SFT | Fine-tuning by imitating example answers |
| RLHF | Learning a reward model from human preferences, then optimizing the LLM against it with RL (PPO) |
| DPO | Learning directly from preference pairs, with no separate reward model or RL loop |
| PPO | An RL algorithm that limits how far each update moves the policy (by clipping the importance ratio) |
| Reward hacking | Exploiting flaws in the reward model instead of genuinely improving |
