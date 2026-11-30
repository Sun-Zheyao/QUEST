"""Faithful continuous-profile QUEST ablation adapters.

Every E5 condition reuses the canonical adaptive (lambda, v) profile from the
main implementation and changes only the named mechanism.  No fixed
lambda/temperature candidate grid is used by the E5 execution path.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import digamma, expit
from .quest_intervals import (
    INTERVAL_BETA_BINOMIAL,
    INTERVAL_BINOMIAL,
    INTERVAL_NORMAL_CLIP,
    mechanism_interval_v,
)

from .modeling import LEVELS, PredictionBundle
from .gpu_ablation import gpu_quest_class
from .project import find_project_root


def _quest_module():
    source = (
        find_project_root() / "src"
    )
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    import quest.core_ablation as core
    from quest.metrics import ratio_quantile_interval, smoothed_empirical_logit, validate_count_ratio

    return core, ratio_quantile_interval, smoothed_empirical_logit, validate_count_ratio


@dataclass(frozen=True)
class QuestCondition:
    condition_id: str = "FULL"
    parameters: dict[str, Any] | None = None

    @property
    def values(self) -> dict[str, Any]:
        return dict(self.parameters or {})


class _GlobalEvidenceModel:
    """A04: one beta-binomial concentration per lambda."""

    def __init__(self, config):
        self.config = config

    def fit(self, X, k, n, mu, initial_coef=None):
        del initial_coef
        del X
        core, _, _, validate = _quest_module()
        k, n, _ = validate(k, n)
        mu = np.clip(np.asarray(mu, float), 1e-10, 1 - 1e-10)

        def objective(logit_kappa):
            s = expit(float(logit_kappa))
            kappa = self.config.kappa_min + (
                self.config.kappa_max - self.config.kappa_min
            ) * s
            a, b = mu * kappa, (1 - mu) * kappa
            from quest.metrics import betabinom_logpmf_exact

            return float(-betabinom_logpmf_exact(k, n, a, b).sum())

        result = minimize_scalar(objective, bounds=(-12, 12), method="bounded")
        self.kappa_ = self.config.kappa_min + (
            self.config.kappa_max - self.config.kappa_min
        ) * expit(float(result.x))
        self.optim_result_ = SimpleNamespace(
            success=bool(result.success), fun=float(result.fun), nit=int(result.nfev), message=str(result.message)
        )
        self.coef_ = np.asarray([float(result.x)], dtype=float)
        return self

    def predict_kappa(self, X):
        return np.full(len(X), self.kappa_, dtype=float)


class _UnboundedEvidenceModel:
    """A15: positive softplus evidence without specified upper/lower bounds."""

    def __init__(self, config):
        self.config = config

    @staticmethod
    def _softplus(value):
        value = np.asarray(value, float)
        return np.logaddexp(0.0, value) + 1e-8

    def fit(self, X, k, n, mu, initial_coef=None):
        core, _, _, validate = _quest_module()
        X = core._as_frame(X)
        k, n, _ = validate(k, n)
        mu = np.clip(np.asarray(mu, float), 1e-10, 1 - 1e-10)
        self.preprocessor_ = core._preprocessor(
            X,
            evidence=True,
            n_knots=self.config.evidence_n_knots,
            degree=self.config.evidence_degree,
        )
        Z = np.asarray(self.preprocessor_.fit_transform(X), float)
        Z1 = np.column_stack([np.ones(len(Z)), Z])
        from quest.metrics import betabinom_logpmf_exact

        def objective(beta):
            linear = Z1 @ beta
            kappa = self._softplus(linear)
            a, b = mu * kappa, (1 - mu) * kappa
            nll = -betabinom_logpmf_exact(k, n, a, b).sum()
            penalty = self.config.evidence_rho * np.dot(beta[1:], beta[1:])
            dlog_dkappa = (
                mu * (digamma(k + a) - digamma(a))
                + (1 - mu) * (digamma(n - k + b) - digamma(b))
                - digamma(n + kappa)
                + digamma(kappa)
            )
            gradient = Z1.T @ (-(dlog_dkappa * expit(linear)))
            gradient[1:] += 2 * self.config.evidence_rho * beta[1:]
            return float(nll + penalty), gradient

        if initial_coef is None:
            start = np.zeros(Z1.shape[1])
        else:
            start = np.asarray(initial_coef, dtype=float).copy()
            if start.shape != (Z1.shape[1],):
                raise ValueError("initial_coef shape mismatch")
        self.optim_result_ = minimize(
            lambda beta: objective(beta)[0],
            start,
            jac=lambda beta: objective(beta)[1],
            method="L-BFGS-B",
            options={"maxiter": self.config.evidence_maxiter, "gtol": self.config.evidence_gtol},
        )
        self.coef_ = self.optim_result_.x
        return self

    def predict_kappa(self, X):
        core, _, _, _ = _quest_module()
        Z = np.asarray(self.preprocessor_.transform(core._as_frame(X)), float)
        return self._softplus(np.column_stack([np.ones(len(Z)), Z]) @ self.coef_)


class _NoEvidenceModel:
    """A05: explicit no-op evidence component for the binomial limit."""

    def __init__(self, config):
        self.config = config

    def fit(self, X, k, n, mu, initial_coef=None):
        del X, k, n, mu, initial_coef
        self.coef_ = np.zeros(1, dtype=float)
        self.optim_result_ = SimpleNamespace(
            success=True,
            fun=0.0,
            nit=0,
            message="evidence removed by A05 binomial limit",
        )
        return self

    def predict_kappa(self, X):
        return np.ones(len(X), dtype=float)


def _flexible_quest_class():
    core, ratio_interval, smooth_logit, validate = _quest_module()

    class FlexibleQUEST(core.QUEST):
        evidence_kind = "conditional"
        mean_b_mode = "default"
        interval_kind = INTERVAL_BETA_BINOMIAL
        neutralize_denominator = False

        def _fit_mean_models(self, X, k, n):
            shared = getattr(self, "_shared_mean_source_", None)
            if shared is not None:
                self.mean_preprocessor_ = shared.mean_preprocessor_
                self.mean_feature_names_ = list(shared.mean_feature_names_)
                self.mean_a_ = shared.mean_a_
                if self.mean_b_mode == "default":
                    self.mean_b_ = shared.mean_b_
                    self.mean_reuse_ = "Mean-A+Mean-B reused from exact FULL"
                    return
                self.mean_reuse_ = "Mean-A reused; ablated Mean-B refitted"
            if self.mean_b_mode == "default":
                return super()._fit_mean_models(X, k, n)
            X = core._as_frame(X)
            k, n, y = validate(k, n)
            if shared is None:
                self.mean_preprocessor_ = core._preprocessor(X)
                Z_array = np.asarray(self.mean_preprocessor_.fit_transform(X), float)
                self.mean_feature_names_ = [
                    f"z{j}" for j in range(Z_array.shape[1])
                ]
                self.mean_a_ = core.LGBMRegressor(
                    objective="cross_entropy", **self.config.mean_a_params
                )
                Z_for_a = pd.DataFrame(Z_array, columns=self.mean_feature_names_)
                self.mean_a_.fit(Z_for_a, y, sample_weight=n.astype(float))
            else:
                Z_array = np.asarray(self.mean_preprocessor_.transform(X), float)
            Z = pd.DataFrame(Z_array, columns=self.mean_feature_names_)
            if self.mean_b_mode == "unit_weight":
                target = smooth_logit(k, n)
                weights = np.ones(len(n))
            elif self.mean_b_mode == "raw_logit":
                clipped = np.clip(y, 1e-6, 1 - 1e-6)
                target = np.log(clipped / (1 - clipped))
                weights = np.sqrt(n.astype(float))
            else:
                raise ValueError(self.mean_b_mode)
            self.mean_b_ = core.LGBMRegressor(objective="regression_l2", **self.config.mean_b_params)
            self.mean_b_.fit(Z, target, sample_weight=weights)

        def _make_evidence(self):
            if self.evidence_kind == "global":
                return _GlobalEvidenceModel(self.config)
            if self.evidence_kind == "unbounded":
                return _UnboundedEvidenceModel(self.config)
            if self.evidence_kind == "none":
                return _NoEvidenceModel(self.config)
            return core.ConditionalEvidenceModel(self.config)

        def _fit_evidence_model(
            self, X, k, n, mu, *, initial_coef=None
        ):
            return self._make_evidence().fit(
                X, k, n, mu, initial_coef=initial_coef
            )

        def predict_kappa_for_lambda(self, X, lam):
            return self.evidence_models_[float(lam)].predict_kappa(X)

    return FlexibleQUEST


class QuestVariantAdapter:
    """Adapter for Full QUEST and A01--A15 on the continuous profile."""

    def __init__(self, condition: QuestCondition, random_state: int = 20260809, preflight: bool = False):
        self.condition = condition
        self.random_state = random_state
        self.preflight = preflight

    def _configuration(self):
        core, _, _, _ = _quest_module()
        cfg = core.QUESTConfig()
        cfg.profile_outer_maxfun = int(
            os.environ.get(
                "QUEST_ABLATION_PROFILE_OUTER_MAXFUN",
                os.environ.get("QUEST_PROFILE_OUTER_MAXFUN", "12"),
            )
        )
        cfg.profile_inner_maxfun = int(
            os.environ.get(
                "QUEST_ABLATION_PROFILE_INNER_MAXFUN",
                os.environ.get("QUEST_PROFILE_INNER_MAXFUN", "9"),
            )
        )
        cfg.mean_a_params["random_state"] = self.random_state
        cfg.mean_b_params["random_state"] = self.random_state + 1
        threads = int(os.environ.get("QUEST_CPU_THREADS_PER_GROUP", "1"))
        if threads < 1:
            raise ValueError("QUEST_CPU_THREADS_PER_GROUP must be positive")
        cfg.mean_a_params["n_jobs"] = threads
        cfg.mean_b_params["n_jobs"] = threads
        lightgbm_device = os.environ.get("QUEST_LIGHTGBM_DEVICE", "").strip().lower()
        if lightgbm_device:
            if lightgbm_device not in {"gpu", "cuda"}:
                raise ValueError("QUEST_LIGHTGBM_DEVICE must be gpu or cuda")
            for parameters in (cfg.mean_a_params, cfg.mean_b_params):
                parameters["device_type"] = lightgbm_device


                if lightgbm_device == "gpu":
                    parameters["gpu_use_dp"] = True
        if self.preflight:
            cfg.mean_a_params["n_estimators"] = 60
            cfg.mean_b_params["n_estimators"] = 60
            cfg.evidence_maxiter = 40
            cfg.profile_outer_maxfun = min(cfg.profile_outer_maxfun, 5)
            cfg.profile_inner_maxfun = min(cfg.profile_inner_maxfun, 4)
        values = self.condition.values
        if "lambdas" in values or "temperatures" in values:
            raise ValueError(
                "fixed lambda/temperature grids are not valid for the E5 "
                "continuous-profile adapter"
            )
        for key in ("alphas", "alpha_weights"):
            if key in values:
                setattr(cfg, key, tuple(values[key]))
        for key in (
            "kappa_min",
            "kappa_max",
            "evidence_rho",
            "evidence_n_knots",
            "evidence_degree",
            "soft_gamma",
            "profile_outer_maxfun",
            "profile_inner_maxfun",
            "profile_len_tol",
        ):
            if key in values:
                setattr(cfg, key, values[key])
        variant = self.condition.condition_id
        if variant == "A08":
            cfg.alphas, cfg.alpha_weights = (0.10,), (1.0,)
        if cfg.profile_outer_maxfun <= 0 or cfg.profile_inner_maxfun <= 0:
            raise ValueError("continuous-profile budgets must be positive")
        return cfg

    def fit(
        self,
        X_DM,
        k_DM,
        n_DM,
        X_DE,
        k_DE,
        n_DE,
        X_DC,
        k_DC,
        n_DC,
        *,
        shared_mean_model=None,
    ):
        core, _, _, _ = _quest_module()
        FlexibleQUEST = _flexible_quest_class()
        cfg, variant = self._configuration(), self.condition.condition_id
        gpu_requested = os.environ.get("QUEST_BACKEND", "").strip().lower() in {
            "gpu",
            "cuda",
            "torch",
        }


        if gpu_requested and variant != "A05":
            BaseQUEST = gpu_quest_class(core)
        else:
            BaseQUEST = FlexibleQUEST

        class AblationQUEST(BaseQUEST):
            def _ratio_quantile_interval_v(self, mu, kappa, n, alpha, v):
                return mechanism_interval_v(
                    mu, kappa, n, alpha, v, self.interval_kind
                )

            def _profile_selection_denominators(self, n):
                n = np.asarray(n, dtype=np.int64)
                if not self.neutralize_denominator:
                    return n
                return np.full(
                    len(n), self.training_median_n_, dtype=np.int64
                )

            def fit_from_splits(
                self,
                X_DM,
                k_DM,
                n_DM,
                X_DE,
                k_DE,
                n_DE,
                X_DC,
                k_DC,
                n_DC,
            ):
                self.training_median_n_ = max(
                    1,
                    int(
                        round(
                            np.median(
                                np.concatenate(
                                    [
                                        np.asarray(n_DM),
                                        np.asarray(n_DE),
                                        np.asarray(n_DC),
                                    ]
                                )
                            )
                        )
                    ),
                )
                fitted = super().fit_from_splits(
                    X_DM,
                    k_DM,
                    n_DM,
                    X_DE,
                    k_DE,
                    n_DE,
                    X_DC,
                    k_DC,
                    n_DC,
                )
                quantile_backend = {
                    INTERVAL_BETA_BINOMIAL: "adaptive-exact-beta-binomial",
                    INTERVAL_BINOMIAL: "exact-binomial",
                    INTERVAL_NORMAL_CLIP: "analytic-normal-clip",
                }[self.interval_kind]
                self.acceleration_["quantile_backend"] = quantile_backend
                return fitted

        model = AblationQUEST(cfg)
        model.interval_kind = INTERVAL_BETA_BINOMIAL
        model.neutralize_denominator = False
        if variant == "A04": model.evidence_kind = "global"
        if variant == "A05":
            model.evidence_kind = "none"
            model.interval_kind = INTERVAL_BINOMIAL
            model.profile_fixed_v = 0.5
        if variant == "A06":
            model.interval_kind = INTERVAL_NORMAL_CLIP
        if variant == "A01":
            model.mean_path_mode = "mean-a-only"
            model.profile_fixed_lambda = 1.0
        if variant == "A02":
            model.mean_path_mode = "mean-b-only"
            model.profile_fixed_lambda = 0.0
        if variant == "A03":
            model.profile_lambda_objective = "point-mae"
        if variant == "A07":
            model.profile_fixed_v = 0.5
        if variant == "A09":
            model.profile_constraints_enabled = False
        if variant == "A10": model.neutralize_denominator = True
        if variant == "A11": model.mean_b_mode = "unit_weight"
        if variant == "A12": model.mean_b_mode = "raw_logit"
        if variant == "A15": model.evidence_kind = "unbounded"
        if shared_mean_model is not None:
            model._shared_mean_source_ = shared_mean_model
        if variant == "A13":
            X_DC, k_DC, n_DC = X_DE, k_DE, n_DE
        model.fit_from_splits(X_DM, k_DM, n_DM, X_DE, k_DE, n_DE, X_DC, k_DC, n_DC)
        if variant == "A13":
            model.selection_mode_ = f"DE-reused-as-DC/{model.selection_mode_}"
        if variant == "A14" and model.selection_mode_ != "hard-constrained":
            raise RuntimeError("A14 specified fold failure: no hard-feasible candidate")
        self.model_ = model
        self.training_median_n_ = model.training_median_n_
        return self

    def predict(self, X, n):
        mean = self.model_.predict_mean(X)
        n = np.asarray(n, int)
        if self.condition.condition_id == "A10":
            n_interval = np.full(len(n), max(1, int(round(self.training_median_n_))), dtype=int)
        else:
            n_interval = n
        intervals = {}
        variant = self.condition.condition_id
        kappa = (
            np.ones(len(mean), dtype=float)
            if self.model_.interval_kind == INTERVAL_BINOMIAL
            else self.model_.predict_kappa(X)
        )
        alphas = tuple({80: .20, 90: .10, 95: .05}[level] for level in LEVELS)
        for level, alpha in zip(LEVELS, alphas):
            intervals[level] = self.model_._ratio_quantile_interval_v(
                mean,
                kappa,
                n_interval,
                alpha,
                self.model_.v_star_,
            )[:2]
        return PredictionBundle(mean, intervals, {
            "condition_id": self.condition.condition_id,
            "parameters": self.condition.values,
            "lambda_star": self.model_.lambda_star_,
            "v_star": self.model_.v_star_,
            "delta_star": self.model_.delta_star_,
            "tau_star": self.model_.tau_star_,
            "selection_mode": self.model_.selection_mode_,
            "diagnostic_only": self.condition.condition_id in {"A10", "A13"},
            "interval_mechanism": self.model_.interval_kind,
            "denominator_neutralized": bool(self.model_.neutralize_denominator),
            "mean_components": getattr(self.model_, "mean_components_", "both"),
            "mean_reuse": getattr(self.model_, "mean_reuse_", "none"),
            "profile": dict(getattr(self.model_, "profile_counts_", {})),
            "acceleration": getattr(self.model_, "acceleration_", None),
        })
