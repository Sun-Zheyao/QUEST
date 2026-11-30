"""Exact interval mechanisms and split-risk selection shared by QUEST ablations.

The helpers in this module are deliberately independent of the execution
backend.  CUDA is used to fit the evidence objective, while the specified
integer count quantiles remain exact.  This prevents an acceleration backend
from silently changing the statistical model being ablated.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import binom

from .betabinom_quantile import (
    QUANTILE_BACKEND as BETA_BINOMIAL_QUANTILE_BACKEND,
    beta_binomial_ppf_levels,
)


INTERVAL_BETA_BINOMIAL = "beta_binomial_exact"
INTERVAL_BINOMIAL = "binomial_exact"
INTERVAL_NORMAL_CLIP = "normal_clip"


def interval_score(y, lower, upper, alpha):
    """Gneiting--Raftery central interval score."""
    y = np.asarray(y, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    return (
        upper
        - lower
        + (2.0 / alpha) * (lower - y) * (y < lower)
        + (2.0 / alpha) * (y - upper) * (y > upper)
    )


def count_ratio_interval(mu, kappa, n, alpha, tau, mechanism):
    """Return the interval defined by exactly one specified mechanism.

    ``beta_binomial_exact`` evaluates the same discrete quantiles as the
    frozen P1 implementation through a mode-centered recurrence.
    ``binomial_exact`` is A05.  ``normal_clip`` is A06 and is the only path
    allowed to use a normal approximation.
    """
    if not 0 < float(alpha) < 1:
        raise ValueError("alpha must lie in (0, 1)")
    if float(tau) <= 0:
        raise ValueError("tau must be positive")
    mu = np.clip(np.asarray(mu, dtype=float), 1e-12, 1 - 1e-12)
    n = np.asarray(n, dtype=np.int64)
    if np.any(n <= 0):
        raise ValueError("denominators must be positive")

    if mechanism == INTERVAL_BINOMIAL:
        lower_count = binom.ppf(alpha / 2.0, n, mu).astype(np.int64)
        upper_count = binom.ppf(1.0 - alpha / 2.0, n, mu).astype(np.int64)
    else:
        kappa = np.asarray(kappa, dtype=float)
        if np.any(kappa <= 0):
            raise ValueError("evidence must be positive")
        adjusted = kappa / float(tau)
        if mechanism == INTERVAL_BETA_BINOMIAL:
            a = mu * adjusted
            b = (1.0 - mu) * adjusted
            values = beta_binomial_ppf_levels(
                (alpha / 2.0, 1.0 - alpha / 2.0), n, a, b
            )
            lower_count, upper_count = values[0], values[1]
        elif mechanism == INTERVAL_NORMAL_CLIP:
            variance = mu * (1.0 - mu) * (n + adjusted) / (
                n * (adjusted + 1.0)
            )
            radius = float(ndtri(1.0 - alpha / 2.0)) * np.sqrt(
                np.maximum(variance, 0.0)
            )


            lower = np.clip(mu - radius, 0, 1)
            upper = np.clip(mu + radius, 0, 1)
            return lower, upper, lower * n, upper * n
        else:
            raise ValueError(f"unknown interval mechanism: {mechanism}")
    return lower_count / n, upper_count / n, lower_count, upper_count


def count_ratio_interval_v(mu, kappa, n, alpha, v):
    """Exact Beta-Binomial interval on the continuous profile coordinate."""
    if not 0 < float(alpha) < 1:
        raise ValueError("alpha must lie in (0, 1)")
    v = float(v)
    if not 0.0 <= v <= 1.0:
        raise ValueError("v must lie in [0, 1]")
    mu = np.clip(np.asarray(mu, dtype=float), 1e-12, 1 - 1e-12)
    kappa = np.asarray(kappa, dtype=float)
    n = np.asarray(n, dtype=np.int64)
    if np.any(kappa <= 0) or np.any(n <= 0):
        raise ValueError("evidence and denominators must be positive")
    if v == 0.0:
        lower_count = binom.ppf(alpha / 2.0, n, mu).astype(np.int64)
        upper_count = binom.ppf(1.0 - alpha / 2.0, n, mu).astype(np.int64)
    elif v == 1.0:
        lower_count = np.where(alpha / 2.0 <= 1.0 - mu, 0, n).astype(
            np.int64
        )
        upper_count = np.where(
            1.0 - alpha / 2.0 <= 1.0 - mu, 0, n
        ).astype(np.int64)
    else:
        tau = v / (1.0 - v)
        adjusted = kappa / tau
        values = beta_binomial_ppf_levels(
            (alpha / 2.0, 1.0 - alpha / 2.0),
            n,
            mu * adjusted,
            (1.0 - mu) * adjusted,
        )
        lower_count, upper_count = values[0], values[1]
    return lower_count / n, upper_count / n, lower_count, upper_count


def multi_level_count_ratio_intervals_v(mu, kappa, n, alphas, v):
    """Evaluate all exact continuous-profile levels in one distribution scan.

    This is mathematically identical to repeated ``count_ratio_interval_v``
    calls.  The shared exact recurrence resolves all requested tail
    probabilities together, avoiding three scans of the same distribution.
    """
    alphas = tuple(float(value) for value in alphas)
    if not alphas or any(not 0.0 < value < 1.0 for value in alphas):
        raise ValueError("alphas must be a nonempty sequence in (0,1)")
    v = float(v)
    if not 0.0 <= v <= 1.0:
        raise ValueError("v must lie in [0, 1]")
    mu = np.clip(np.asarray(mu, dtype=float), 1e-12, 1 - 1e-12)
    kappa = np.asarray(kappa, dtype=float)
    n = np.asarray(n, dtype=np.int64)
    if np.any(kappa <= 0) or np.any(n <= 0):
        raise ValueError("evidence and denominators must be positive")
    if v == 1.0:
        return {
            alpha: count_ratio_interval_v(mu, kappa, n, alpha, v)
            for alpha in alphas
        }
    probabilities = np.asarray(
        [alpha / 2.0 for alpha in alphas]
        + [1.0 - alpha / 2.0 for alpha in alphas],
        dtype=float,
    )
    if v == 0.0:
        values = binom.ppf(
            probabilities[:, None], n[None, :], mu[None, :]
        ).astype(np.int64)
    else:
        tau = v / (1.0 - v)
        adjusted = kappa / tau
        values = beta_binomial_ppf_levels(
            probabilities,
            n,
            mu * adjusted,
            (1.0 - mu) * adjusted,
        )
    count = len(alphas)
    return {
        alpha: (
            values[index] / n,
            values[index + count] / n,
            values[index],
            values[index + count],
        )
        for index, alpha in enumerate(alphas)
    }


def mechanism_interval_v(mu, kappa, n, alpha, v, mechanism):
    """Evaluate one ablation interval mechanism on the continuous v scale.

    Full QUEST uses exact Beta-Binomial quantiles.  A05 ignores evidence and
    temperature by construction, while A06 preserves the same calibrated
    variance but replaces the discrete asymmetric quantiles with a symmetric
    normal interval clipped to [0, 1].  The v endpoints are evaluated by their
    mathematical limits rather than by an arbitrary epsilon truncation.
    """
    if mechanism == INTERVAL_BETA_BINOMIAL:
        return count_ratio_interval_v(mu, kappa, n, alpha, v)
    if not 0 < float(alpha) < 1:
        raise ValueError("alpha must lie in (0, 1)")
    v = float(v)
    if not 0.0 <= v <= 1.0:
        raise ValueError("v must lie in [0, 1]")
    mu = np.clip(np.asarray(mu, dtype=float), 1e-12, 1 - 1e-12)
    n = np.asarray(n, dtype=np.int64)
    if np.any(n <= 0):
        raise ValueError("denominators must be positive")
    if mechanism == INTERVAL_BINOMIAL:
        lower_count = binom.ppf(alpha / 2.0, n, mu).astype(np.int64)
        upper_count = binom.ppf(1.0 - alpha / 2.0, n, mu).astype(np.int64)
        return lower_count / n, upper_count / n, lower_count, upper_count
    if mechanism != INTERVAL_NORMAL_CLIP:
        raise ValueError(f"unknown interval mechanism: {mechanism}")
    kappa = np.asarray(kappa, dtype=float)
    if np.any(kappa <= 0):
        raise ValueError("evidence must be positive")
    if v == 0.0:
        variance = mu * (1.0 - mu) / n
    elif v == 1.0:
        variance = mu * (1.0 - mu)
    else:
        tau = v / (1.0 - v)
        adjusted = kappa / tau
        variance = mu * (1.0 - mu) * (n + adjusted) / (
            n * (adjusted + 1.0)
        )
    radius = float(ndtri(1.0 - alpha / 2.0)) * np.sqrt(
        np.maximum(variance, 0.0)
    )
    lower = np.clip(mu - radius, 0.0, 1.0)
    upper = np.clip(mu + radius, 0.0, 1.0)
    return lower, upper, lower * n, upper * n


def multi_level_count_ratio_intervals(mu, kappa, n, alphas, tau, mechanism):
    """Vectorized exact intervals for all requested nominal levels at once."""
    alphas = tuple(float(value) for value in alphas)
    if not alphas or any(not 0 < value < 1 for value in alphas):
        raise ValueError("alphas must be a nonempty sequence in (0,1)")
    mu = np.clip(np.asarray(mu, dtype=float), 1e-12, 1 - 1e-12)
    n = np.asarray(n, dtype=np.int64)
    if np.any(n <= 0):
        raise ValueError("denominators must be positive")
    if mechanism == INTERVAL_NORMAL_CLIP:
        return {
            alpha: count_ratio_interval(mu, kappa, n, alpha, tau, mechanism)
            for alpha in alphas
        }

    q = np.asarray(
        [value / 2.0 for value in alphas]
        + [1.0 - value / 2.0 for value in alphas],
        dtype=float,
    )[:, None]
    if mechanism == INTERVAL_BINOMIAL:
        values = binom.ppf(q, n[None, :], mu[None, :]).astype(np.int64)
    elif mechanism == INTERVAL_BETA_BINOMIAL:
        kappa = np.asarray(kappa, dtype=float)
        adjusted = kappa / float(tau)
        a = mu * adjusted
        b = (1.0 - mu) * adjusted
        values = beta_binomial_ppf_levels(q[:, 0], n, a, b)
    else:
        raise ValueError(f"unknown interval mechanism: {mechanism}")
    count = len(alphas)
    return {
        alpha: (
            values[index] / n,
            values[index + count] / n,
            values[index],
            values[index + count],
        )
        for index, alpha in enumerate(alphas)
    }


def build_selection_table(
    model,
    X,
    k,
    n,
    *,
    lambdas: Iterable[float],
    temperatures: Iterable[float],
    alphas: Iterable[float],
    alpha_weights: Iterable[float],
    soft_gamma: float,
    mechanism: str = INTERVAL_BETA_BINOMIAL,
    neutralized_n: int | None = None,
):
    """Compute the exact DC candidate table for a fitted mean/evidence model."""
    k = np.asarray(k, dtype=np.int64)
    n = np.asarray(n, dtype=np.int64)
    y = k / n
    n_interval = (
        np.full(len(n), int(neutralized_n), dtype=np.int64)
        if neutralized_n is not None
        else n
    )
    if np.any(n_interval <= 0):
        raise ValueError("selection denominators must be positive")
    lambdas = tuple(float(value) for value in lambdas)
    temperatures = tuple(float(value) for value in temperatures)
    alphas = tuple(float(value) for value in alphas)
    alpha_weights = tuple(float(value) for value in alpha_weights)
    if len(alphas) != len(alpha_weights):
        raise ValueError("alpha weights must match alpha levels")
    weights = dict(zip(alphas, alpha_weights))

    p_a, p_b = model._base_means(X)
    candidates = []
    probability_levels = np.asarray(
        [value / 2.0 for value in alphas]
        + [1.0 - value / 2.0 for value in alphas],
        dtype=float,
    )
    temperature_array = np.asarray(temperatures, dtype=float)
    n_matrix = np.broadcast_to(
        n_interval[None, :], (len(temperatures), len(n_interval))
    )
    kappa_grid = None
    if mechanism != INTERVAL_BINOMIAL and hasattr(model, "predict_kappa_grid"):
        kappa_grid = np.asarray(model.predict_kappa_grid(X, lambdas), dtype=float)
        if kappa_grid.shape != (len(n), len(lambdas)):
            raise ValueError("predict_kappa_grid returned an invalid shape")
    for lambda_index, lam in enumerate(lambdas):
        mu = model._path(p_a, p_b, lam)
        kappa = (
            np.ones(len(mu), dtype=float)
            if mechanism == INTERVAL_BINOMIAL
            else (
                kappa_grid[:, lambda_index]
                if kappa_grid is not None
                else model.predict_kappa_for_lambda(X, lam)
            )
        )


        mu_matrix = np.broadcast_to(mu[None, :], n_matrix.shape)
        if mechanism == INTERVAL_BETA_BINOMIAL:
            adjusted = kappa[None, :] / temperature_array[:, None]
            values = beta_binomial_ppf_levels(
                probability_levels,
                n_matrix,
                mu_matrix * adjusted,
                (1.0 - mu_matrix) * adjusted,
            )
            count = len(alphas)
            lower_matrix = values[:count] / n_matrix[None, :, :]
            upper_matrix = values[count:] / n_matrix[None, :, :]
        elif mechanism == INTERVAL_BINOMIAL:
            values = binom.ppf(
                probability_levels[:, None, None],
                n_matrix[None, :, :],
                mu_matrix[None, :, :],
            ).astype(np.int64)
            count = len(alphas)
            lower_matrix = values[:count] / n_matrix[None, :, :]
            upper_matrix = values[count:] / n_matrix[None, :, :]
        elif mechanism == INTERVAL_NORMAL_CLIP:
            adjusted = kappa[None, :] / temperature_array[:, None]
            variance = mu_matrix * (1.0 - mu_matrix) * (n_matrix + adjusted) / (
                n_matrix * (adjusted + 1.0)
            )
            radii = np.asarray(
                [float(ndtri(1.0 - alpha / 2.0)) for alpha in alphas]
            )[:, None, None] * np.sqrt(np.maximum(variance, 0.0))[None, :, :]
            lower_matrix = np.clip(mu_matrix[None, :, :] - radii, 0.0, 1.0)
            upper_matrix = np.clip(mu_matrix[None, :, :] + radii, 0.0, 1.0)
        else:
            raise ValueError(f"unknown interval mechanism: {mechanism}")

        for tau_index, tau in enumerate(temperatures):
            record = {"lambda": lam, "tau": tau}
            risk = 0.0
            penalty = 0.0
            feasible = True
            for alpha_index, alpha in enumerate(alphas):
                lower = lower_matrix[alpha_index, tau_index]
                upper = upper_matrix[alpha_index, tau_index]
                target = 1.0 - alpha
                level = int(round(100.0 * target))
                score = float(interval_score(y, lower, upper, alpha).mean())
                coverage = float(np.mean((lower <= y) & (y <= upper)))
                width = float(np.mean(upper - lower))
                record.update(
                    {
                        f"IS_{level}": score,
                        f"coverage_{level}": coverage,
                        f"width_{level}": width,
                    }
                )
                risk += weights[alpha] * score
                deficit = max(0.0, target - coverage)
                penalty += deficit * deficit
                feasible = feasible and coverage + 1e-15 >= target
            record.update(
                {
                    "WMLIS": float(risk),
                    "hard_feasible": bool(feasible),
                    "coverage_deficit_penalty": float(penalty),
                    "soft_risk": float(risk + soft_gamma * penalty),
                    "interval_mechanism": mechanism,
                    "selection_n_neutralized": neutralized_n is not None,
                }
            )
            candidates.append(record)
    return pd.DataFrame(candidates), (p_a, p_b, y)


def select_candidate(table: pd.DataFrame, *, require_hard: bool = False):
    """Apply the frozen hard-feasible then soft-fallback selection rule."""
    feasible = table[table.hard_feasible]
    if len(feasible):
        return (
            feasible.sort_values(
                ["WMLIS", "lambda", "tau"], kind="mergesort"
            ).iloc[0],
            "hard-constrained",
        )
    if require_hard:
        raise RuntimeError("no hard-feasible candidate")
    return (
        table.sort_values(["soft_risk", "lambda", "tau"], kind="mergesort").iloc[
            0
        ],
        "soft-constrained-fallback",
    )
