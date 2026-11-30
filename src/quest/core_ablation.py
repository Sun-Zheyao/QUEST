"""QUEST estimator with explicit ablation mechanisms for interval selection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import time
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.optimize import direct, minimize
from scipy.special import digamma, expit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from .metrics import (
    betabinom_logpmf_exact,
    interval_score,
    point_metrics,
    ratio_quantile_interval,
    ratio_quantile_interval_v,
    smoothed_empirical_logit,
    validate_count_ratio,
)

MASTER_SEED = 20260809


@dataclass
class QUESTConfig:
    alphas: tuple[float, ...] = (0.20, 0.10, 0.05)
    profile_outer_maxfun: int = 12
    profile_inner_maxfun: int = 9
    profile_len_tol: float = 1e-3
    alpha_weights: tuple[float, ...] | None = None
    kappa_min: float = 20.0
    kappa_max: float = 5000.0
    evidence_rho: float = 1e-3
    soft_gamma: float = 1e6
    evidence_n_knots: int = 4
    evidence_degree: int = 3
    evidence_maxiter: int = 250
    evidence_gtol: float = 1e-6
    prob_eps: float = 1e-10
    mean_a_params: dict[str, Any] = field(default_factory=lambda: {
        "n_estimators": 250,
        "learning_rate": 0.04,
        "num_leaves": 31,
        "min_child_samples": 20,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_lambda": 1.0,
        "random_state": MASTER_SEED,
        "verbosity": -1,
        "n_jobs": 1,
    })
    mean_b_params: dict[str, Any] = field(default_factory=lambda: {
        "n_estimators": 250,
        "learning_rate": 0.04,
        "num_leaves": 31,
        "min_child_samples": 20,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_lambda": 1.0,
        "random_state": MASTER_SEED + 1,
        "verbosity": -1,
        "n_jobs": 1,
    })

    def __post_init__(self):
        if self.alpha_weights is None:
            self.alpha_weights = tuple([1 / len(self.alphas)] * len(self.alphas))
        if len(self.alpha_weights) != len(self.alphas):
            raise ValueError("alpha_weights and alphas must have identical length")
        if any(w < 0 for w in self.alpha_weights) or sum(self.alpha_weights) <= 0:
            raise ValueError("alpha weights must be nonnegative and not all zero")
        if not (0 < self.kappa_min < self.kappa_max):
            raise ValueError("require 0 < kappa_min < kappa_max")
        if any(not 0 < alpha < 1 for alpha in self.alphas):
            raise ValueError("all alpha values must be in (0,1)")
        if self.profile_outer_maxfun <= 0 or self.profile_inner_maxfun <= 0:
            raise ValueError("profile function budgets must be positive")
        if self.profile_len_tol <= 0:
            raise ValueError("profile_len_tol must be positive")


def _as_frame(X):
    if isinstance(X, pd.DataFrame):
        return X.copy()
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("X must be two-dimensional")
    return pd.DataFrame(X, columns=[f"x{j}" for j in range(X.shape[1])])


def _preprocessor(X, *, evidence=False, n_knots=4, degree=3):
    num = [c for c in X if pd.api.types.is_numeric_dtype(X[c])]
    cat = [c for c in X if c not in num]
    transformers = []
    if num:
        steps = [("impute", SimpleImputer(strategy="median"))]
        if evidence:
            steps.append(("spline", SplineTransformer(
                n_knots=n_knots, degree=degree, knots="quantile", include_bias=False
            )))
        else:
            steps.append(("scale", StandardScaler()))
        transformers.append(("numeric", Pipeline(steps), num))
    if cat:
        transformers.append(("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat))
    if not transformers:
        raise ValueError("X has no usable feature columns")
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0)


class ConditionalEvidenceModel:
    """Bounded penalized GAM-style evidence function fitted by exact BB NLL."""

    def __init__(self, config: QUESTConfig):
        self.config = config

    def fit(self, X, k, n, mu, initial_coef=None):
        X = _as_frame(X)
        k, n, _ = validate_count_ratio(k, n)
        mu = np.clip(np.asarray(mu, dtype=float).reshape(-1), 1e-10, 1 - 1e-10)
        if len(mu) != len(k):
            raise ValueError("mu length mismatch")
        cfg = self.config
        self.preprocessor_ = _preprocessor(
            X,
            evidence=True,
            n_knots=cfg.evidence_n_knots,
            degree=cfg.evidence_degree,
        )
        Z = np.asarray(self.preprocessor_.fit_transform(X), dtype=float)
        Z1 = np.column_stack([np.ones(len(Z)), Z])
        delta = cfg.kappa_max - cfg.kappa_min

        def objective(beta):
            s = expit(Z1 @ beta)
            kappa = cfg.kappa_min + delta * s
            a = mu * kappa
            b = (1 - mu) * kappa
            nll = -betabinom_logpmf_exact(k, n, a, b).sum()
            penalty = cfg.evidence_rho * np.dot(beta[1:], beta[1:])
            dlog_dkappa = (
                mu * (digamma(k + a) - digamma(a))
                + (1 - mu) * (digamma(n - k + b) - digamma(b))
                - digamma(n + kappa)
                + digamma(kappa)
            )
            dloss_dg = -(dlog_dkappa * delta * s * (1 - s))
            grad = Z1.T @ dloss_dg
            grad[1:] += 2 * cfg.evidence_rho * beta[1:]
            return float(nll + penalty), grad

        if initial_coef is None:
            start = np.zeros(Z1.shape[1], dtype=float)
        else:
            start = np.asarray(initial_coef, dtype=float).copy()
            if start.shape != (Z1.shape[1],):
                raise ValueError("initial_coef shape mismatch")
        self.optim_result_ = minimize(
            fun=lambda beta: objective(beta)[0],
            x0=start,
            jac=lambda beta: objective(beta)[1],
            method="L-BFGS-B",
            options={"maxiter": cfg.evidence_maxiter, "gtol": cfg.evidence_gtol, "ftol": 1e-12},
        )
        self.coef_ = self.optim_result_.x
        return self

    def predict_kappa(self, X):
        X = _as_frame(X)
        Z = np.asarray(self.preprocessor_.transform(X), dtype=float)
        Z1 = np.column_stack([np.ones(len(Z)), Z])
        cfg = self.config
        return cfg.kappa_min + (cfg.kappa_max - cfg.kappa_min) * expit(Z1 @ self.coef_)


class QUEST:
    """Quantile-Evidence Split-Risk Training estimator."""

    def __init__(self, config: QUESTConfig | None = None):
        self.config = config or QUESTConfig()

    def _fit_mean_models(self, X, k, n):
        X = _as_frame(X)
        k, n, y = validate_count_ratio(k, n)
        mean_path_mode = getattr(self, "mean_path_mode", "both")
        if mean_path_mode not in {"both", "mean-a-only", "mean-b-only"}:
            raise ValueError(f"unknown mean_path_mode: {mean_path_mode}")
        self.mean_preprocessor_ = _preprocessor(X)
        Z_array = np.asarray(self.mean_preprocessor_.fit_transform(X), dtype=float)
        self.mean_feature_names_ = [f"z{j}" for j in range(Z_array.shape[1])]
        Z = pd.DataFrame(Z_array, columns=self.mean_feature_names_)
                                                                              
                                                                
        self.mean_a_ = None
        self.mean_b_ = None
        if mean_path_mode != "mean-b-only":
            self.mean_a_ = LGBMRegressor(
                objective="cross_entropy", **self.config.mean_a_params
            )
            self.mean_a_.fit(Z, y, sample_weight=n.astype(float))
        if mean_path_mode != "mean-a-only":
            self.mean_b_ = LGBMRegressor(
                objective="regression_l2", **self.config.mean_b_params
            )
            self.mean_b_.fit(
                Z,
                smoothed_empirical_logit(k, n),
                sample_weight=np.sqrt(n.astype(float)),
            )
        self.mean_components_ = mean_path_mode

    def _base_means(self, X):
        Z = pd.DataFrame(
            np.asarray(self.mean_preprocessor_.transform(_as_frame(X)), dtype=float),
            columns=self.mean_feature_names_,
        )
        eps = self.config.prob_eps
        p_a = (
            None
            if self.mean_a_ is None
            else np.clip(self.mean_a_.predict(Z), eps, 1 - eps)
        )
        p_b = (
            None
            if self.mean_b_ is None
            else np.clip(expit(self.mean_b_.predict(Z)), eps, 1 - eps)
        )
                                                                           
                                                                           
                                                            
        if p_a is None:
            p_a = np.asarray(p_b, dtype=float).copy()
        if p_b is None:
            p_b = np.asarray(p_a, dtype=float).copy()
        return p_a, p_b

    @staticmethod
    def _path(p_a, p_b, lam):
        return lam * p_a + (1 - lam) * p_b

    def _fit_evidence_model(self, X, k, n, mu, *, initial_coef=None):
        """Backend hook for one on-demand evidence fit at a proposed lambda."""
        return ConditionalEvidenceModel(self.config).fit(
            X, k, n, mu, initial_coef=initial_coef
        )

    def _ratio_quantile_interval_v(self, mu, kappa, n, alpha, v):
        """Backend hook retaining the exact count-distribution definition."""
        return ratio_quantile_interval_v(mu, kappa, n, alpha, v)

    def _profile_selection_denominators(self, n):
        """Hook for the A10 structural denominator diagnostic."""
        return np.asarray(n, dtype=np.int64)

    def fit_from_splits(self, X_DM, k_DM, n_DM, X_DE, k_DE, n_DE, X_DC, k_DC, n_DC):
        X_DM, X_DE, X_DC = map(_as_frame, (X_DM, X_DE, X_DC))
        k_DM, n_DM, _ = validate_count_ratio(k_DM, n_DM)
        k_DE, n_DE, _ = validate_count_ratio(k_DE, n_DE)
        k_DC, n_DC, y_DC = validate_count_ratio(k_DC, n_DC)
        if not (list(X_DM.columns) == list(X_DE.columns) == list(X_DC.columns)):
            raise ValueError("DM, DE, and DC feature schemas differ")
        if min(len(X_DM), len(X_DE), len(X_DC)) == 0:
            raise ValueError("DM, DE, and DC must all be nonempty")

        n_profile = np.asarray(
            self._profile_selection_denominators(n_DC), dtype=np.int64
        )
        if n_profile.shape != n_DC.shape or np.any(n_profile <= 0):
            raise ValueError("profile-selection denominators are invalid")
        constraints_enabled = bool(
            getattr(self, "profile_constraints_enabled", True)
        )
        lambda_objective = getattr(self, "profile_lambda_objective", "interval")
        if lambda_objective not in {"interval", "point-mae"}:
            raise ValueError(f"unknown profile_lambda_objective: {lambda_objective}")
        fixed_lambda = getattr(self, "profile_fixed_lambda", None)
        fixed_v = getattr(self, "profile_fixed_v", None)

        self.feature_names_in_ = list(X_DM.columns)
        self._fit_mean_models(X_DM, k_DM, n_DM)
        p_a_de, p_b_de = self._base_means(X_DE)
        p_a_dc, p_b_dc = self._base_means(X_DC)
        started = time.perf_counter()
        weights = dict(zip(self.config.alphas, self.config.alpha_weights))
        evidence_cache = {}
        pair_cache = {}
        profile_cache = {}
        statuses = []
        counters = {
            "evidence_cache_hits": 0,
            "pair_cache_hits": 0,
            "profile_cache_hits": 0,
            "quantile_evaluation_count": 0,
        }

        def _lambda_value(value):
            value = float(np.float64(value))
            if not 0.0 <= value <= 1.0:
                raise ValueError("lambda must lie in [0, 1]")
            return value

        def _v_value(value):
            value = float(np.float64(value))
            if not 0.0 <= value <= 1.0:
                raise ValueError("v must lie in [0, 1]")
            return value

        def _float_key(value):
            return np.float64(value).hex()

        def _coordinates(v):
            if v == 0.0:
                return -np.inf, 0.0
            if v == 1.0:
                return np.inf, np.inf
            delta = float(np.log(v) - np.log1p(-v))
            return delta, float(v / (1.0 - v))

        def _get_evidence(lambda_):
            lambda_ = _lambda_value(lambda_)
            key = _float_key(lambda_)
            if key in evidence_cache:
                counters["evidence_cache_hits"] += 1
                return evidence_cache[key]
            nearest = None
            if evidence_cache:
                nearest = min(
                    evidence_cache.values(),
                    key=lambda item: (abs(item["lambda"] - lambda_), item["lambda"]),
                )
            initial_coef = None if nearest is None else nearest["model"].coef_
            mu_de = self._path(p_a_de, p_b_de, lambda_)
            model = self._fit_evidence_model(
                X_DE,
                k_DE,
                n_DE,
                mu_de,
                initial_coef=initial_coef,
            )
            result = model.optim_result_
            entry = {
                "lambda": lambda_,
                "lambda_hex": key,
                "model": model,
                "kappa_DC": model.predict_kappa(X_DC),
                "warm_start_lambda": None if nearest is None else nearest["lambda"],
            }
            evidence_cache[key] = entry
            statuses.append(
                {
                    "lambda": lambda_,
                    "lambda_hex": key,
                    "warm_start_lambda": entry["warm_start_lambda"],
                    "success": bool(result.success),
                    "objective": float(result.fun),
                    "iterations": int(getattr(result, "nit", -1)),
                    "message": str(result.message),
                }
            )
            return entry

        def _evaluate_pair(lambda_, v):
            lambda_ = _lambda_value(lambda_)
            v = _v_value(v)
            key = (_float_key(lambda_), _float_key(v))
            if key in pair_cache:
                counters["pair_cache_hits"] += 1
                return pair_cache[key]
            evidence = _get_evidence(lambda_)
            mu_dc = self._path(p_a_dc, p_b_dc, lambda_)
            delta, tau = _coordinates(v)
            record = {
                "lambda": lambda_,
                "v": v,
                "delta": delta,
                "tau": tau,
            }
            risk = 0.0
            deficit_penalty = 0.0
            feasible = True
            for alpha in self.config.alphas:
                lower, upper, _, _ = self._ratio_quantile_interval_v(
                    mu_dc, evidence["kappa_DC"], n_profile, alpha, v
                )
                counters["quantile_evaluation_count"] += 1
                target = 1.0 - alpha
                level = int(round(100.0 * target))
                score = float(interval_score(y_DC, lower, upper, alpha).mean())
                coverage = float(np.mean((lower <= y_DC) & (y_DC <= upper)))
                width = float(np.mean(upper - lower))
                record[f"IS_{level}"] = score
                record[f"coverage_{level}"] = coverage
                record[f"width_{level}"] = width
                risk += weights[alpha] * score
                deficit = max(0.0, target - coverage)
                deficit_penalty += deficit * deficit
                feasible = feasible and coverage + 1e-15 >= target
            soft_risk = float(risk + self.config.soft_gamma * deficit_penalty)
            record.update(
                {
                    "MultiLevelRisk": float(risk),
                    "WMLIS": float(risk),
                    "HardFeasible": bool(feasible),
                    "hard_feasible": bool(feasible),
                    "CoverageDeficitPenalty": float(deficit_penalty),
                    "coverage_deficit_penalty": float(deficit_penalty),
                    "SoftRisk": soft_risk,
                    "soft_risk": soft_risk,
                    "profile_constraints_enabled": constraints_enabled,
                    "profile_n_neutralized": bool(
                        not np.array_equal(n_profile, n_DC)
                    ),
                }
            )
            pair_cache[key] = record
            return record

        def _profile_lambda(lambda_):
            lambda_ = _lambda_value(lambda_)
            lambda_key = _float_key(lambda_)
            if lambda_key in profile_cache:
                counters["profile_cache_hits"] += 1
                return profile_cache[lambda_key]
            if fixed_v is None:
                for anchor_v in (0.0, 0.5, 1.0):
                    _evaluate_pair(lambda_, anchor_v)
                pair_objective = (
                    "SoftRisk" if constraints_enabled else "MultiLevelRisk"
                )
                result_v = direct(
                    lambda z: _evaluate_pair(lambda_, float(z[0]))[
                        pair_objective
                    ],
                    bounds=[(0.0, 1.0)],
                    maxfun=int(self.config.profile_inner_maxfun),
                    len_tol=float(self.config.profile_len_tol),
                    locally_biased=True,
                )
            else:
                _evaluate_pair(lambda_, _v_value(fixed_v))
                result_v = None
            records = [
                record
                for (stored_lambda, _), record in pair_cache.items()
                if stored_lambda == lambda_key
            ]
            feasible_records = [
                record for record in records if record["HardFeasible"]
            ]
            if constraints_enabled and feasible_records:
                best = min(
                    feasible_records,
                    key=lambda record: (record["MultiLevelRisk"], record["v"]),
                )
                interval_objective = best["MultiLevelRisk"]
                profile_selection_mode = "hard-constrained"
            elif constraints_enabled:
                best = min(
                    records, key=lambda record: (record["SoftRisk"], record["v"])
                )
                interval_objective = best["SoftRisk"]
                profile_selection_mode = "soft-constrained-fallback"
            else:
                best = min(
                    records,
                    key=lambda record: (record["MultiLevelRisk"], record["v"]),
                )
                interval_objective = best["MultiLevelRisk"]
                profile_selection_mode = "unconstrained-WMLIS"
            if lambda_objective == "point-mae":
                mu_dc = self._path(p_a_dc, p_b_dc, lambda_)
                objective = float(np.mean(np.abs(y_DC - mu_dc)))
            else:
                objective = float(interval_objective)
            output = {
                "lambda": lambda_,
                "profile_objective": float(objective),
                "profile_interval_objective": float(interval_objective),
                "profile_selection_mode": profile_selection_mode,
                "profile_record": best,
                "direct_result": result_v,
            }
            profile_cache[lambda_key] = output
            return output

        if fixed_lambda is None:
                                                                     
                                                                            
                            
            _profile_lambda(0.0)
            _profile_lambda(1.0)
            result_lambda = direct(
                lambda z: _profile_lambda(float(z[0]))["profile_objective"],
                bounds=[(0.0, 1.0)],
                maxfun=int(self.config.profile_outer_maxfun),
                len_tol=float(self.config.profile_len_tol),
                locally_biased=True,
            )
        else:
            _profile_lambda(_lambda_value(fixed_lambda))
            result_lambda = None

        self.selection_table_ = pd.DataFrame(pair_cache.values()).sort_values(
            ["lambda", "v"], kind="mergesort"
        ).reset_index(drop=True)
        feasible = self.selection_table_[self.selection_table_.HardFeasible]
        if lambda_objective == "point-mae":
            selected_profile = min(
                profile_cache.values(),
                key=lambda item: (item["profile_objective"], item["lambda"]),
            )
            selected = pd.Series(selected_profile["profile_record"])
            self.selection_mode_ = (
                "point-selected-lambda/"
                + selected_profile["profile_selection_mode"]
            )
        elif constraints_enabled and len(feasible):
            selected = feasible.sort_values(
                ["MultiLevelRisk", "lambda", "v"], kind="mergesort"
            ).iloc[0]
            self.selection_mode_ = "hard-constrained"
        elif constraints_enabled:
            selected = self.selection_table_.sort_values(
                ["SoftRisk", "lambda", "v"], kind="mergesort"
            ).iloc[0]
            self.selection_mode_ = "soft-constrained-fallback"
        else:
            selected = self.selection_table_.sort_values(
                ["MultiLevelRisk", "lambda", "v"], kind="mergesort"
            ).iloc[0]
            self.selection_mode_ = "unconstrained-WMLIS"
        self.lambda_star_ = float(selected["lambda"])
        self.v_star_ = float(selected["v"])
        self.delta_star_ = float(selected["delta"])
        self.tau_star_ = float(selected["tau"])
        self.selected_row_ = selected.to_dict()
        self.selected_evidence_model_ = _get_evidence(self.lambda_star_)["model"]
        self.evidence_models_ = {
            entry["lambda"]: entry["model"] for entry in evidence_cache.values()
        }
        self.evidence_fit_status_ = pd.DataFrame(statuses).sort_values(
            "lambda", kind="mergesort"
        ).reset_index(drop=True)
        self.profile_outer_result_ = result_lambda
        self.profile_counts_ = {
            "K_lambda": int(len(evidence_cache)),
            "K_pair": int(len(pair_cache)),
            "evidence_fit_count": int(len(evidence_cache)),
            "quantile_evaluation_count": int(counters["quantile_evaluation_count"]),
            "evidence_cache_hits": int(counters["evidence_cache_hits"]),
            "pair_cache_hits": int(counters["pair_cache_hits"]),
            "profile_cache_hits": int(counters["profile_cache_hits"]),
            "profile_outer_maxfun": int(self.config.profile_outer_maxfun),
            "profile_inner_maxfun": int(self.config.profile_inner_maxfun),
            "profile_len_tol": float(self.config.profile_len_tol),
            "profile_wall_sec": float(time.perf_counter() - started),
            "fixed_lambda": None if fixed_lambda is None else float(fixed_lambda),
            "fixed_v": None if fixed_v is None else float(fixed_v),
            "constraints_enabled": constraints_enabled,
            "lambda_objective": lambda_objective,
            "selection_denominator_neutralized": bool(
                not np.array_equal(n_profile, n_DC)
            ),
        }
        self.acceleration_ = {
            **getattr(self, "acceleration_", {}),
            "backend": "continuous-profile-serial-exact",
            "profile": dict(self.profile_counts_),
        }
        self.is_fitted_ = True
        return self

    def _check_fitted(self):
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("QUEST is not fitted")

    def predict_mean(self, X):
        self._check_fitted()
        p_a, p_b = self._base_means(X)
        return self._path(p_a, p_b, self.lambda_star_)

    def predict_kappa(self, X):
        self._check_fitted()
        return self.selected_evidence_model_.predict_kappa(X)

    def predict_interval(self, X, n, alpha=0.10):
        self._check_fitted()
        if alpha not in self.config.alphas:
            warnings.warn("alpha was not used during split-risk selection", stacklevel=2)
        return self._ratio_quantile_interval_v(
            self.predict_mean(X), self.predict_kappa(X), n, alpha, self.v_star_
        )[:2]

    def predict_distribution_params(self, X, n):
        """Return selected mean/evidence parameters, including boundary limits."""
        self._check_fitted()
        n = np.asarray(n, dtype=np.int64)
        mu = self.predict_mean(X)
        kappa = self.predict_kappa(X)
        if self.v_star_ == 0.0:
            kappa_tau = np.full_like(kappa, np.inf, dtype=float)
        elif self.v_star_ == 1.0:
            kappa_tau = np.zeros_like(kappa, dtype=float)
        else:
            kappa_tau = kappa / self.tau_star_
        return pd.DataFrame(
            {
                "n": n,
                "mu": mu,
                "kappa": kappa,
                "kappa_tau": kappa_tau,
                "a": mu * kappa_tau,
                "b": (1.0 - mu) * kappa_tau,
            }
        )

    def evaluate(self, X, k, n):
        self._check_fitted()
        k, n, y = validate_count_ratio(k, n)
        mu = self.predict_mean(X)
        out = point_metrics(k, n, mu)
        weights = dict(zip(self.config.alphas, self.config.alpha_weights))
        WMLIS = 0.0
        for alpha in self.config.alphas:
            lower, upper = self.predict_interval(X, n, alpha)
            target = 1 - alpha
            level = int(round(100 * target))
            coverage = float(np.mean((lower <= y) & (y <= upper)))
            score = float(np.mean(interval_score(y, lower, upper, alpha)))
            out[f"coverage_{level}"] = coverage
            out[f"coverage_error_{level}"] = abs(coverage - target)
            out[f"width_{level}"] = float(np.mean(upper - lower))
            out[f"IS_{level}"] = score
            WMLIS += weights[alpha] * score
        out["WMLIS"] = float(WMLIS)
        return out
