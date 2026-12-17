"""Off-policy value estimators (Dudik et al. 2011; Su et al. 2020).

Notation, for n logged responses:
    w          importance weights pi(y_i | x_i) / pi_0(y_i | x_i)
    r          observed rewards of the logged responses
    mu_logged  reward-model predictions for the logged responses
    mu_target  reward-model predictions for responses drawn from the target
               policy on the same prompts (estimates E_{y ~ pi} mu_hat(x, y))
"""

import numpy as np


def ess(w):
    """Kish's effective sample size: (sum w)^2 / sum w^2."""
    return w.sum() ** 2 / (w**2).sum()


def ipw(w, r):
    return np.mean(w * r)


def snips(w, r):
    return np.sum(w * r) / np.sum(w)


def direct_method(mu_target):
    return np.mean(mu_target)


def doubly_robust(w, r, mu_logged, mu_target):
    return np.mean(mu_target + w * (r - mu_logged))


def shrink_pessimistic(w, lam):
    """Weight clipping, min(lambda, w): the pessimistic shrinkage of Su et al."""
    return np.minimum(w, lam)


def shrink_optimistic(w, lam):
    """lambda / (w^2 + lambda) * w: the optimistic shrinkage of Su et al."""
    return lam * w / (w**2 + lam)


SHRINKERS = {"pessimistic": shrink_pessimistic, "optimistic": shrink_optimistic}


def lambda_grid(w, kind, size=30):
    """Geometric grid of shrinkage levels, with the bounds used by Su et al."""
    w05, w95 = np.quantile(w, [0.05, 0.95])
    if kind == "pessimistic":
        low, high = w05, w95
    else:
        low, high = 0.01 * w05**2, 100 * w95**2
    low = max(low, 1e-12)
    high = max(high, low * (1 + 1e-9))
    return np.geomspace(low, high, size)


def select_lambda(w, r, mu_logged, mu_target, kind):
    """Pick lambda by minimising an estimate of the mean squared error.

    Bias: plain DR is unbiased, so the bias of shrunk DR is estimated by
    mean((w_hat - w) * (r - mu_logged)). Variance: the sample variance of the
    per-response terms divided by n.
    """
    residual = r - mu_logged
    best_lam, best_mse = None, np.inf
    for lam in lambda_grid(w, kind):
        w_hat = SHRINKERS[kind](w, lam)
        terms = mu_target + w_hat * residual
        bias = np.mean((w_hat - w) * residual)
        mse = bias**2 + terms.var(ddof=1) / len(w)
        if mse < best_mse:
            best_lam, best_mse = lam, mse
    return best_lam


def doubly_robust_shrunk(w, r, mu_logged, mu_target, kind):
    lam = select_lambda(w, r, mu_logged, mu_target, kind)
    w_hat = SHRINKERS[kind](w, lam)
    return doubly_robust(w_hat, r, mu_logged, mu_target)


def estimate_all(w, r, mu_logged, mu_target):
    """Every estimator on one logged sample, as a dict."""
    return {
        "IPW": ipw(w, r),
        "SNIPS": snips(w, r),
        "DM": direct_method(mu_target),
        "DR": doubly_robust(w, r, mu_logged, mu_target),
        "DR-pessimistic": doubly_robust_shrunk(
            w, r, mu_logged, mu_target, "pessimistic"
        ),
        "DR-optimistic": doubly_robust_shrunk(w, r, mu_logged, mu_target, "optimistic"),
    }
