"""Exact distributional calculations and canonical QUEST metrics."""

from __future__ import annotations

import numpy as np
from scipy.special import betaln, gammaln
from scipy.stats import betabinom, binom


def validate_count_ratio(k, n):
    """Validate integer count pairs and return ``(k, n, y)`` arrays."""
    k = np.asarray(k, dtype=float).reshape(-1)
    n = np.asarray(n, dtype=float).reshape(-1)
    if len(k) != len(n):
        raise ValueError("k and n must have identical length")
    if not np.all(np.isfinite(k)) or not np.all(np.isfinite(n)):
        raise ValueError("k and n must be finite")
    if np.any(n <= 0):
        raise ValueError("every n_i must be positive")
    if np.any(k < 0) or np.any(k > n):
        raise ValueError("require 0 <= k_i <= n_i")
    if not np.allclose(k, np.rint(k)) or not np.allclose(n, np.rint(n)):
        raise ValueError("QUEST requires integer numerator and denominator counts")
    k = np.rint(k).astype(np.int64)
    n = np.rint(n).astype(np.int64)
    return k, n, k / n


def smoothed_empirical_logit(k, n):
    """Jeffreys-smoothed empirical logit from the supplied specification."""
    k, n, _ = validate_count_ratio(k, n)
    return np.log((k + 0.5) / (n - k + 0.5))


def betabinom_logpmf_exact(k, n, a, b):
    """Exact beta-binomial log PMF, including the combinatorial term."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    log_choose = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    return log_choose + betaln(k + a, n - k + b) - betaln(a, b)


def predictive_ratio_variance(mu, kappa, n):
    """Var(k/n | x,n) under the beta-binomial hierarchy."""
    mu = np.asarray(mu, dtype=float)
    kappa = np.asarray(kappa, dtype=float)
    n = np.asarray(n, dtype=float)
    return mu * (1 - mu) * (n + kappa) / (n * (kappa + 1))


def ratio_quantile_interval(mu, kappa, n, alpha, tau=1.0):
    """Central beta-binomial count quantiles mapped to the ratio scale."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    if tau <= 0:
        raise ValueError("tau must be positive")
    mu = np.clip(np.asarray(mu, dtype=float), 1e-12, 1 - 1e-12)
    kappa = np.asarray(kappa, dtype=float)
    n = np.asarray(n, dtype=np.int64)
    if np.any(kappa <= 0) or np.any(n <= 0):
        raise ValueError("kappa and n must be positive")
    adjusted = kappa / float(tau)
    a = mu * adjusted
    b = (1 - mu) * adjusted
    q_lower = betabinom.ppf(alpha / 2, n, a, b).astype(np.int64)
    q_upper = betabinom.ppf(1 - alpha / 2, n, a, b).astype(np.int64)
    return q_lower / n, q_upper / n, q_lower, q_upper


def ratio_quantile_interval_v(mu, kappa, n, alpha, v):
    """Exact count-quantile interval under ``v=tau/(1+tau)``.

    The closed structural domain ``v in [0, 1]`` represents the two limiting
    predictive laws explicitly.  Interior values delegate to the unchanged
    exact beta-binomial quantile implementation.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    v = float(v)
    if not 0.0 <= v <= 1.0:
        raise ValueError("v must lie in [0, 1]")
    mu = np.clip(np.asarray(mu, dtype=float), 1e-12, 1 - 1e-12)
    kappa = np.asarray(kappa, dtype=float)
    n = np.asarray(n, dtype=np.int64)
    if np.any(kappa <= 0) or np.any(n <= 0):
        raise ValueError("kappa and n must be positive")
    if v == 0.0:
        q_lower = binom.ppf(alpha / 2.0, n, mu).astype(np.int64)
        q_upper = binom.ppf(1.0 - alpha / 2.0, n, mu).astype(np.int64)
        return q_lower / n, q_upper / n, q_lower, q_upper
    if v == 1.0:
        q_low = alpha / 2.0
        q_high = 1.0 - alpha / 2.0
        q_lower = np.where(q_low <= 1.0 - mu, 0, n).astype(np.int64)
        q_upper = np.where(q_high <= 1.0 - mu, 0, n).astype(np.int64)
        return q_lower / n, q_upper / n, q_lower, q_upper
    tau = v / (1.0 - v)
    return ratio_quantile_interval(mu, kappa, n, alpha, tau)


def interval_score(y, lower, upper, alpha):
    """Gneiting-Raftery interval score used by QUEST."""
    y = np.asarray(y, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    return (
        upper - lower
        + (2 / alpha) * (lower - y) * (y < lower)
        + (2 / alpha) * (y - upper) * (y > upper)
    )


def binomial_cross_entropy(k, n, p, *, average="trial"):
    k, n, _ = validate_count_ratio(k, n)
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    loss = -(k * np.log(p) + (n - k) * np.log(1 - p))
    if average == "trial":
        return float(loss.sum() / n.sum())
    if average == "record":
        return float(loss.mean())
    raise ValueError("average must be 'trial' or 'record'")


def point_metrics(k, n, p):
    k, n, y = validate_count_ratio(k, n)
    p = np.asarray(p, dtype=float)
    return {
        "MAE": float(np.mean(np.abs(y - p))),
        "denominator_weighted_MAE": float(np.sum(n * np.abs(y - p)) / np.sum(n)),
        "binomial_CE_per_trial": binomial_cross_entropy(k, n, p, average="trial"),
    }
