"""CUDA evidence backend for continuous-profile QUEST.

The canonical core class owns the adaptive DIRECT profile, exact discrete
interval construction, coverage constraints, cache, and deterministic final
selection.  CUDA accelerates only the exact Beta-Binomial evidence objective
for each lambda requested by that driver.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import expit

from .quest_intervals import (
    BETA_BINOMIAL_QUANTILE_BACKEND,
    count_ratio_interval_v,
)


def gpu_quest_class(core_module):
    """Return a CUDA-backed subclass bound to the imported QUEST core."""

    import torch

    class GPUConditionalEvidenceModel(core_module.ConditionalEvidenceModel):
        def __init__(self, config, *, evidence_kind, device, dtype):
            super().__init__(config)
            self.evidence_kind = evidence_kind
            self.device = device
            self.dtype = dtype

        def fit(self, X, k, n, mu, initial_coef=None):
            X = core_module._as_frame(X)
            k, n, _ = core_module.validate_count_ratio(k, n)
            mu = np.clip(np.asarray(mu, dtype=float).reshape(-1), 1e-10, 1 - 1e-10)
            if len(mu) != len(k):
                raise ValueError("mu length mismatch")
            cfg = self.config
            if self.evidence_kind in {"global", "none"}:
                self.preprocessor_ = None
                Z1 = np.ones((len(X), 1), dtype=float)
            else:
                self.preprocessor_ = core_module._preprocessor(
                    X,
                    evidence=True,
                    n_knots=cfg.evidence_n_knots,
                    degree=cfg.evidence_degree,
                )
                Z = np.asarray(self.preprocessor_.fit_transform(X), dtype=float)
                Z1 = np.column_stack([np.ones(len(Z)), Z])
            if initial_coef is None:
                initial = np.zeros(Z1.shape[1], dtype=float)
            else:
                initial = np.asarray(initial_coef, dtype=float).copy()
                if initial.shape != (Z1.shape[1],):
                    raise ValueError("initial_coef shape mismatch")

            if self.evidence_kind == "none":
                self.coef_ = initial
                self.closure_calls_ = 0
                self.optim_result_ = SimpleNamespace(
                    success=True,
                    fun=0.0,
                    nit=0,
                    message="constant evidence; no optimization",
                )
                return self

            Z_tensor = torch.as_tensor(Z1, device=self.device, dtype=self.dtype)
            k_tensor = torch.as_tensor(k, device=self.device, dtype=self.dtype)
            n_tensor = torch.as_tensor(n, device=self.device, dtype=self.dtype)
            mu_tensor = torch.as_tensor(mu, device=self.device, dtype=self.dtype)
            beta = torch.nn.Parameter(
                torch.as_tensor(initial, device=self.device, dtype=self.dtype).clone()
            )
            kappa_range = cfg.kappa_max - cfg.kappa_min
            log_choose = (
                torch.lgamma(n_tensor + 1)
                - torch.lgamma(k_tensor + 1)
                - torch.lgamma(n_tensor - k_tensor + 1)
            )

            def torch_kappa(linear):
                if self.evidence_kind == "unbounded":
                    return torch.nn.functional.softplus(linear) + 1e-8
                return cfg.kappa_min + kappa_range * torch.sigmoid(linear)

            optimizer = torch.optim.LBFGS(
                [beta],
                lr=1.0,
                max_iter=cfg.evidence_maxiter,
                tolerance_grad=cfg.evidence_gtol,
                tolerance_change=1e-12,
                history_size=50,
                line_search_fn="strong_wolfe",
            )
            self.closure_calls_ = 0

            def objective():
                linear = Z_tensor @ beta
                kappa = torch_kappa(linear)
                a = mu_tensor * kappa
                b = (1.0 - mu_tensor) * kappa
                log_pmf = (
                    log_choose
                    + torch.lgamma(k_tensor + a)
                    + torch.lgamma(n_tensor - k_tensor + b)
                    - torch.lgamma(n_tensor + a + b)
                    - torch.lgamma(a)
                    - torch.lgamma(b)
                    + torch.lgamma(a + b)
                )
                return -log_pmf.sum() + cfg.evidence_rho * (beta[1:] ** 2).sum()

            def closure():
                self.closure_calls_ += 1
                optimizer.zero_grad(set_to_none=True)
                loss = objective()
                loss.backward()
                return loss

            optimizer.step(closure)
            with torch.no_grad():
                final_objective = float(objective().detach().cpu())
            self.coef_ = beta.detach().cpu().numpy()
            self.optim_result_ = SimpleNamespace(
                success=bool(np.isfinite(final_objective)),
                fun=final_objective,
                nit=int(self.closure_calls_),
                message="single-lambda CUDA torch.optim.LBFGS",
            )
            del optimizer, beta, Z_tensor, k_tensor, n_tensor, mu_tensor, log_choose
            torch.cuda.empty_cache()
            return self

        def predict_kappa(self, X):
            X = core_module._as_frame(X)
            if self.evidence_kind in {"global", "none"}:
                Z1 = np.ones((len(X), 1), dtype=float)
            else:
                Z = np.asarray(self.preprocessor_.transform(X), dtype=float)
                Z1 = np.column_stack([np.ones(len(Z)), Z])
            if self.evidence_kind == "none":
                return np.ones(len(X), dtype=float)
            linear = Z1 @ self.coef_
            if self.evidence_kind == "unbounded":
                return np.logaddexp(0.0, linear) + 1e-8
            cfg = self.config
            return cfg.kappa_min + (cfg.kappa_max - cfg.kappa_min) * expit(linear)

    class GPUQUEST(core_module.QUEST):
        evidence_kind = "conditional"
        mean_b_mode = "default"

        def __init__(self, config=None, *, device: str = "cuda"):
            super().__init__(config)
            if not torch.cuda.is_available():
                raise RuntimeError("QUEST GPU backend requested but CUDA is unavailable")
            self.device = torch.device(device)
            self.dtype = torch.float64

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
            X = core_module._as_frame(X)
            k, n, y = core_module.validate_count_ratio(k, n)
            if shared is None:
                self.mean_preprocessor_ = core_module._preprocessor(X)
                Z_array = np.asarray(
                    self.mean_preprocessor_.fit_transform(X), dtype=float
                )
                self.mean_feature_names_ = [
                    f"z{j}" for j in range(Z_array.shape[1])
                ]
                self.mean_a_ = core_module.LGBMRegressor(
                    objective="cross_entropy", **self.config.mean_a_params
                )
                self.mean_a_.fit(
                    pd.DataFrame(Z_array, columns=self.mean_feature_names_),
                    y,
                    sample_weight=n.astype(float),
                )
            else:
                Z_array = np.asarray(self.mean_preprocessor_.transform(X), dtype=float)
            Z = pd.DataFrame(Z_array, columns=self.mean_feature_names_)
            if self.mean_b_mode == "unit_weight":
                target = np.log((k + 0.5) / (n - k + 0.5))
                weights = np.ones(len(n), dtype=float)
            elif self.mean_b_mode == "raw_logit":
                clipped = np.clip(y, 1e-6, 1 - 1e-6)
                target = np.log(clipped / (1.0 - clipped))
                weights = np.sqrt(n.astype(float))
            else:
                raise ValueError(self.mean_b_mode)
            self.mean_b_ = core_module.LGBMRegressor(
                objective="regression_l2", **self.config.mean_b_params
            )
            self.mean_b_.fit(Z, target, sample_weight=weights)

        def _fit_evidence_model(self, X, k, n, mu, *, initial_coef=None):
            return GPUConditionalEvidenceModel(
                self.config,
                evidence_kind=self.evidence_kind,
                device=self.device,
                dtype=self.dtype,
            ).fit(X, k, n, mu, initial_coef=initial_coef)

        def _ratio_quantile_interval_v(self, mu, kappa, n, alpha, v):
            return count_ratio_interval_v(mu, kappa, n, alpha, v)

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
            n_arrays = [np.asarray(values) for values in (n_DM, n_DE, n_DC)]
            self.training_median_n_ = max(
                1, int(round(np.median(np.concatenate(n_arrays))))
            )
            torch.cuda.reset_peak_memory_stats(self.device)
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
            closure_calls = int(
                sum(
                    getattr(model, "closure_calls_", 0)
                    for model in self.evidence_models_.values()
                )
            )
            self.acceleration_.update(
                {
                    "backend": "torch-cuda-dynamic-continuous-profile",
                    "quantile_backend": BETA_BINOMIAL_QUANTILE_BACKEND,
                    "device": str(self.device),
                    "closure_calls": closure_calls,
                    "evidence_kind": self.evidence_kind,
                    "mean_b_mode": self.mean_b_mode,
                    "mean_reuse": getattr(self, "mean_reuse_", "none"),
                    "peak_vram_mb": float(
                        torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
                    ),
                }
            )
            torch.cuda.empty_cache()
            return fitted

        def predict_kappa_for_lambda(self, X, lam):
            try:
                model = self.evidence_models_[float(lam)]
            except KeyError as error:
                raise KeyError("lambda was not evaluated by the continuous profile") from error
            return model.predict_kappa(X)

        def predict_kappa_grid(self, X, lambdas):
            return np.column_stack(
                [self.predict_kappa_for_lambda(X, lam) for lam in lambdas]
            )

    return GPUQUEST
