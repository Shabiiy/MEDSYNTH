import math
from typing import Iterable
import numpy as np
from scipy.special import gammaln, logsumexp


def _log_comb(n: int, k: int) -> float:
    return float(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1))


def compute_rdp_subsampled_gaussian(
    q: float, noise_multiplier: float, steps: int, orders: Iterable[int]
) -> np.ndarray:
    """Compute Rényi Differential Privacy (RDP) for Poisson-subsampled Gaussian mechanism."""
    if noise_multiplier <= 0:
        return np.full(len(list(orders)), float("inf"))

    q = min(max(q, 1e-6), 1.0)
    orders_list = list(orders)
    rdp = np.zeros(len(orders_list), dtype=np.float64)

    for idx, alpha in enumerate(orders_list):
        if q >= 1.0:
            single_step = alpha / (2.0 * (noise_multiplier ** 2))
        else:
            log_terms = [
                (alpha - 1) * math.log(1.0 - q) + math.log(alpha * q - q + 1.0)
            ]
            for k in range(2, alpha + 1):
                log_binom = _log_comb(alpha, k)
                log_q = k * math.log(q) + (alpha - k) * math.log(1.0 - q)
                log_exp = (k * (k - 1)) / (2.0 * (noise_multiplier ** 2))
                log_terms.append(log_binom + log_q + log_exp)
            single_step = float(logsumexp(log_terms)) / (alpha - 1)
        rdp[idx] = steps * max(single_step, 0.0)
    return rdp


def compute_epsilon(
    sample_rate: float, noise_multiplier: float, steps: int, delta: float = 1e-5
) -> float:
    """Convert RDP across orders [2..64] into (epsilon, delta)-DP."""
    if steps <= 0:
        return 0.0
    if noise_multiplier <= 0:
        return float("inf")

    orders = list(range(2, 65))
    rdp = compute_rdp_subsampled_gaussian(sample_rate, noise_multiplier, steps, orders)
    epsilons = [
        float(rdp_val + math.log(1.0 / delta) / (alpha - 1))
        for alpha, rdp_val in zip(orders, rdp)
    ]
    return round(max(min(epsilons), 0.01), 4)


def calibrate_noise_multiplier(
    target_epsilon: float,
    sample_rate: float,
    total_steps: int,
    delta: float = 1e-5,
) -> float:
    """Binary-search Gaussian noise multiplier sigma to meet target (epsilon, delta)-DP."""
    low, high = 0.25, 40.0
    for _ in range(32):
        mid = (low + high) / 2.0
        eps = compute_epsilon(sample_rate, mid, total_steps, delta)
        if eps > target_epsilon:
            low = mid
        else:
            high = mid
    return round(high, 4)
