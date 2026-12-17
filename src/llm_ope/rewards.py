"""The true reward (a sentiment classifier) and the imperfect reward model.

In the simulation the classifier plays the expensive human rater: it gives the
exact reward of any response, so the true value of every policy is known. The
estimators never see it for target responses; they only see the reward model,
a deliberately simple regression fitted to the logged data.
"""

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class SentimentReward:
    """Probability that a text is positive, according to a sentiment classifier."""

    def __init__(self, model_name, device, batch_size=64):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(device).eval()
        self.device = device
        self.batch_size = batch_size
        labels = {i: label.upper() for i, label in self.model.config.id2label.items()}
        positive = [i for i, label in labels.items() if label.startswith("POS")]
        self.positive_index = positive[0] if positive else 1

    @torch.no_grad()
    def __call__(self, texts):
        scores = []
        for start in range(0, len(texts), self.batch_size):
            batch = self.tokenizer(
                texts[start : start + self.batch_size],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(self.device)
            probs = torch.softmax(self.model(**batch).logits, dim=-1)
            scores.append(probs[:, self.positive_index].cpu().numpy())
        return np.concatenate(scores).astype(np.float64)


def fit_crossfit_reward_model(
    logged_texts, logged_rewards, other_texts, n_folds, max_features, alpha, seed
):
    """Cross-fitted reward model mu_hat(x, y): TF-IDF features + ridge regression.

    Each prompt i has one logged response and, for each entry of `other_texts`,
    one response from another policy. Prompts are split into folds; the model
    that predicts for prompt i is fitted without i's fold, so no response is
    scored by a model that saw its own reward.

    Returns mu_hat for the logged responses and a list with mu_hat for each
    entry of `other_texts`, all clipped to [0, 1].
    """
    n = len(logged_texts)
    folds = np.random.default_rng(seed).permutation(n) % n_folds
    logged_texts = np.asarray(logged_texts, dtype=object)
    other_texts = [np.asarray(t, dtype=object) for t in other_texts]

    mu_logged = np.empty(n)
    mu_other = [np.empty(n) for _ in other_texts]
    for k in range(n_folds):
        train, test = folds != k, folds == k
        model = make_pipeline(
            TfidfVectorizer(max_features=max_features), Ridge(alpha=alpha)
        )
        model.fit(logged_texts[train], logged_rewards[train])
        mu_logged[test] = model.predict(logged_texts[test])
        for texts, mu in zip(other_texts, mu_other, strict=True):
            mu[test] = model.predict(texts[test])
    return np.clip(mu_logged, 0, 1), [np.clip(mu, 0, 1) for mu in mu_other]
