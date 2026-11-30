"""Fast distribution-exact beta-binomial count quantiles.

SciPy's generic discrete PPF repeatedly re-sums the PMF from zero.  That is
correct but becomes prohibitive when ``n`` reaches millions.  The routines
below exploit the beta-binomial adjacent-PMF recurrence and start at a mode
or stable boundary.  All requested tail probabilities for one record are
resolved in the same scan, so runtime is linear in the visited support rather
than in ``number_of_quantiles * bisection_steps * n``.

The implementation changes only the numerical algorithm.  It evaluates the
same finite beta-binomial distribution and returns integer count quantiles.
"""

from __future__ import annotations

import math
import os

import numpy as np
from scipy.special import gammaln

try:
    from numba import njit, prange
except ImportError:                                                            
    njit = None
    prange = range


QUANTILE_BACKEND = (
    "adaptive-exact-beta-binomial-recurrence(cuda-small-n,numba-mode-centered)"
)
CDF_COMPARISON_TOLERANCE = 1e-12
CUDA_SMALL_N_MAX = 256
CUDA_MIN_RECORDS = 20_000


if njit is not None:

    @njit(cache=True)
    def _logpmf(k, n, a, b):
        return (
            math.lgamma(n + 1.0)
            - math.lgamma(k + 1.0)
            - math.lgamma(n - k + 1.0)
            + math.lgamma(k + a)
            + math.lgamma(n - k + b)
            - math.lgamma(n + a + b)
            - math.lgamma(a)
            - math.lgamma(b)
            + math.lgamma(a + b)
        )


    @njit(cache=True)
    def _ratio(k, n, a, b):
        """Return PMF(k+1) / PMF(k), for 0 <= k < n."""
        return ((n - k) * (k + a)) / ((k + 1.0) * (n - k - 1.0 + b))


    @njit(cache=True)
    def _interior_mode(n, a, b):


        value = math.floor((n * (a - 1.0) - (b - 1.0)) / (a + b - 2.0)) + 1
        if value < 0:
            return 0
        if value > n:
            return n
        return int(value)


    @njit(cache=True)
    def _scan_lower_one(n, a, b, targets, output):
        """Fill lower-tail PPFs for sorted targets in (0,.5]."""
        qcount = len(targets)
        if qcount == 0:
            return


        if a <= 1.0:
            p = math.exp(_logpmf(0, n, a, b))
            cdf = p
            j = 0
            while j < qcount and targets[j] <= cdf + CDF_COMPARISON_TOLERANCE:
                output[j] = 0
                j += 1
            k = 0
            turned_up = False
            while j < qcount and k < n:
                r = _ratio(k, n, a, b)
                if b <= 1.0 and r > 1.0:
                    turned_up = True
                    break
                p *= r
                k += 1
                cdf += p
                while j < qcount and targets[j] <= cdf + CDF_COMPARISON_TOLERANCE:
                    output[j] = k
                    j += 1
            if j == qcount:
                return
            if not turned_up:
                for index in range(j, qcount):
                    output[index] = n
                return


            p = math.exp(_logpmf(n, n, a, b))
            survival_above = 0.0
            k = n
            j = qcount - 1
            while j >= 0 and output[j] >= 0:
                j -= 1
            while j >= 0 and k >= 0:
                cdf_k = 1.0 - survival_above
                cdf_previous = cdf_k - p
                while j >= 0 and targets[j] > cdf_previous + CDF_COMPARISON_TOLERANCE:
                    output[j] = k
                    j -= 1
                if j < 0 or k == 0:
                    break
                survival_above += p
                p /= _ratio(k - 1, n, a, b)
                k -= 1
            while j >= 0:
                output[j] = 0
                j -= 1
            return


        if b <= 1.0:
            p = math.exp(_logpmf(n, n, a, b))
            survival_above = 0.0
            k = n
            j = qcount - 1
            while j >= 0 and k >= 0:
                cdf_k = 1.0 - survival_above
                cdf_previous = cdf_k - p
                while j >= 0 and targets[j] > cdf_previous + CDF_COMPARISON_TOLERANCE:
                    output[j] = k
                    j -= 1
                if j < 0 or k == 0:
                    break
                survival_above += p
                p /= _ratio(k - 1, n, a, b)
                k -= 1
            while j >= 0:
                output[j] = 0
                j -= 1
            return


        mode = _interior_mode(n, a, b)
        p_mode = math.exp(_logpmf(mode, n, a, b))
        cdf_mode = p_mode
        p = p_mode
        k = mode
        while k > 0:
            p /= _ratio(k - 1, n, a, b)
            k -= 1
            cdf_mode += p

        split = 0
        while split < qcount and targets[split] <= cdf_mode + CDF_COMPARISON_TOLERANCE:
            split += 1


        j = split - 1
        p = p_mode
        cdf_current = cdf_mode
        k = mode
        while j >= 0:
            cdf_previous = cdf_current - p
            while j >= 0 and targets[j] > cdf_previous + CDF_COMPARISON_TOLERANCE:
                output[j] = k
                j -= 1
            if j < 0 or k == 0:
                break
            p /= _ratio(k - 1, n, a, b)
            k -= 1
            cdf_current = cdf_previous
        while j >= 0:
            output[j] = 0
            j -= 1


        j = split
        p = p_mode
        cdf_current = cdf_mode
        k = mode
        while j < qcount and k < n:
            p *= _ratio(k, n, a, b)
            k += 1
            cdf_current += p
            while j < qcount and targets[j] <= cdf_current + CDF_COMPARISON_TOLERANCE:
                output[j] = k
                j += 1
        while j < qcount:
            output[j] = n
            j += 1


    @njit(cache=True, parallel=True)
    def _scan_lower_rows(n, a, b, targets):
        rows = len(n)
        output = np.full((len(targets), rows), -1, dtype=np.int64)
        for row in prange(rows):
            local = np.full(len(targets), -1, dtype=np.int64)
            _scan_lower_one(int(n[row]), float(a[row]), float(b[row]), targets, local)
            for level in range(len(targets)):
                output[level, row] = local[level]
        return output


def beta_binomial_ppf_levels(probabilities, n, a, b):
    """Return exact PPFs with shape ``(levels, records)``.

    Parameters broadcast record-wise; probabilities are a shared one-
    dimensional set of levels.  Upper-tail quantiles are obtained by exact
    reflection, so each record needs at most two stable support scans.
    """
    if njit is None:
        raise RuntimeError("numba is required by the exact quantile backend")
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 1 or len(probabilities) == 0:
        raise ValueError("probabilities must be a nonempty one-dimensional array")
    if np.any((probabilities <= 0.0) | (probabilities >= 1.0)):
        raise ValueError("probabilities must lie in (0,1)")
    n, a, b = np.broadcast_arrays(
        np.asarray(n, dtype=np.int64),
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
    )
    original_shape = n.shape
    n = np.ascontiguousarray(n.reshape(-1), dtype=np.int64)
    a = np.ascontiguousarray(a.reshape(-1), dtype=np.float64)
    b = np.ascontiguousarray(b.reshape(-1), dtype=np.float64)
    if np.any(n < 0) or np.any(a <= 0.0) or np.any(b <= 0.0):
        raise ValueError("invalid beta-binomial parameters")

    if (
        os.environ.get("QUEST_BACKEND", "").strip().lower()
        in {"gpu", "cuda", "torch"}
        and len(n) >= CUDA_MIN_RECORDS
        and int(n.max(initial=0)) <= CUDA_SMALL_N_MAX
    ):
        try:
            return _cuda_small_n_ppf(probabilities, n, a, b).reshape(
                (len(probabilities),) + original_shape
            )
        except Exception:


            pass

    return _cpu_ppf_levels(probabilities, n, a, b, original_shape)


def _cpu_ppf_levels(probabilities, n, a, b, original_shape):
    """Mode-centered exact CPU backend for already validated flat inputs."""
    order = np.argsort(probabilities, kind="mergesort")
    sorted_q = probabilities[order]
    sorted_values = np.empty((len(sorted_q), len(n)), dtype=np.int64)
    lower_count = int(np.searchsorted(sorted_q, 0.5, side="right"))
    if lower_count:
        sorted_values[:lower_count] = _scan_lower_rows(
            n,
            a,
            b,
            np.ascontiguousarray(sorted_q[:lower_count]),
        )
    if lower_count < len(sorted_q):


        reflected_q = np.ascontiguousarray(
            (1.0 - sorted_q[lower_count:])[::-1], dtype=np.float64
        )
        reflected = _scan_lower_rows(n, b, a, reflected_q)
        sorted_values[lower_count:] = (n[None, :] - reflected)[::-1]

    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    values = sorted_values[inverse]
    return values.reshape((len(probabilities),) + original_shape)


def _cuda_small_n_ppf(probabilities, n, a, b):
    """Exact full-support recurrence for small n and large CUDA batches."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    probabilities = np.asarray(probabilities, dtype=np.float64)
    chunk_size = int(os.environ.get("QUEST_GPU_PPF_CHUNK", "1000000"))
    if chunk_size < 1:
        raise ValueError("QUEST_GPU_PPF_CHUNK must be positive")
    device = torch.device("cuda")
    logp_zero = (
        gammaln(n.astype(float) + b)
        - gammaln(n.astype(float) + a + b)
        - gammaln(b)
        + gammaln(a + b)
    )
    logp_n = (
        gammaln(n.astype(float) + a)
        - gammaln(n.astype(float) + a + b)
        - gammaln(a)
        + gammaln(a + b)
    )
    threshold = math.log(np.finfo(np.float64).tiny) + 8.0
    left = logp_zero > threshold
    right = (~left) & (logp_n > threshold)
    cpu = ~(left | right)
    combined = np.empty((len(probabilities), len(n)), dtype=np.int64)
    if np.any(cpu):
        combined[:, cpu] = _cpu_ppf_levels(
            probabilities,
            np.ascontiguousarray(n[cpu]),
            np.ascontiguousarray(a[cpu]),
            np.ascontiguousarray(b[cpu]),
            (int(np.sum(cpu)),),
        )

    def forward(values_n, values_a, values_b):
        outputs = []
        with torch.no_grad():
            for start in range(0, len(values_n), chunk_size):
                stop = min(len(values_n), start + chunk_size)
                nt = torch.as_tensor(values_n[start:stop], device=device, dtype=torch.int64)
                nf = nt.to(torch.float64)
                at = torch.as_tensor(values_a[start:stop], device=device, dtype=torch.float64)
                bt = torch.as_tensor(values_b[start:stop], device=device, dtype=torch.float64)
                probability = torch.exp(
                    torch.lgamma(nf + bt)
                    - torch.lgamma(nf + at + bt)
                    - torch.lgamma(bt)
                    + torch.lgamma(at + bt)
                )
                cdf = torch.zeros_like(probability)
                result = torch.full(
                    (len(probabilities), len(nt)), -1, device=device, dtype=torch.int32
                )
                max_n = int(nt.max().item())
                for k in range(max_n + 1):
                    active = nt >= k
                    cdf = cdf + torch.where(active, probability, 0.0)
                    for level, quantile in enumerate(probabilities):
                        hit = (result[level] < 0) & (
                            cdf + CDF_COMPARISON_TOLERANCE >= float(quantile)
                        )
                        result[level] = torch.where(
                            hit, torch.full_like(result[level], k), result[level]
                        )
                    if k == max_n:
                        break
                    update = nt > k
                    kd = float(k)
                    numerator = (nf - kd) * (kd + at)
                    denominator = (kd + 1.0) * (nf - kd - 1.0 + bt)
                    ratio = numerator / torch.where(
                        update, denominator, torch.ones_like(denominator)
                    )
                    probability = torch.where(update, probability * ratio, 0.0)
                result = torch.where(
                    result < 0, nt.to(torch.int32)[None, :], result
                )
                outputs.append(result.cpu().numpy().astype(np.int64, copy=False))
        return np.concatenate(outputs, axis=1)

    def backward(values_n, values_a, values_b):
        outputs = []
        with torch.no_grad():
            for start in range(0, len(values_n), chunk_size):
                stop = min(len(values_n), start + chunk_size)
                nt = torch.as_tensor(values_n[start:stop], device=device, dtype=torch.int64)
                nf = nt.to(torch.float64)
                at = torch.as_tensor(values_a[start:stop], device=device, dtype=torch.float64)
                bt = torch.as_tensor(values_b[start:stop], device=device, dtype=torch.float64)
                probability = torch.exp(
                    torch.lgamma(nf + at)
                    - torch.lgamma(nf + at + bt)
                    - torch.lgamma(at)
                    + torch.lgamma(at + bt)
                )
                survival_above = torch.zeros_like(probability)
                result = torch.full(
                    (len(probabilities), len(nt)), -1, device=device, dtype=torch.int32
                )
                max_n = int(nt.max().item())
                for k in range(max_n, -1, -1):
                    active = nt >= k
                    cdf_k = 1.0 - survival_above
                    cdf_previous = cdf_k - torch.where(active, probability, 0.0)
                    for level, quantile in enumerate(probabilities):
                        hit = (
                            active
                            & (result[level] < 0)
                            & (float(quantile) > cdf_previous + CDF_COMPARISON_TOLERANCE)
                        )
                        result[level] = torch.where(
                            hit, torch.full_like(result[level], k), result[level]
                        )
                    if k == 0:
                        break
                    survival_above = survival_above + torch.where(
                        active, probability, 0.0
                    )
                    kd = float(k)
                    ratio = ((nf - kd + 1.0) * (kd - 1.0 + at)) / (
                        kd * (nf - kd + bt)
                    )
                    probability = torch.where(active, probability / ratio, probability)
                result = torch.where(
                    result < 0, torch.zeros_like(result), result
                )
                outputs.append(result.cpu().numpy().astype(np.int64, copy=False))
        return np.concatenate(outputs, axis=1)

    if np.any(left):
        combined[:, left] = forward(
            np.ascontiguousarray(n[left]),
            np.ascontiguousarray(a[left]),
            np.ascontiguousarray(b[left]),
        )
    if np.any(right):
        combined[:, right] = backward(
            np.ascontiguousarray(n[right]),
            np.ascontiguousarray(a[right]),
            np.ascontiguousarray(b[right]),
        )
    return combined
