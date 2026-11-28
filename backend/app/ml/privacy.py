import math
from typing import Iterable, List, Optional, Tuple
import numpy as np
from scipy.special import gammaln, logsumexp
from sklearn.metrics import roc_auc_score


def _log_comb(n: int, k: int) -> float:
    return float(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1))


def compute_rdp_subsampled_gaussian(
    q: float, noise_multiplier: float, steps: int, orders: Iterable[int]
) -> np.ndarray:
    """Compute Rényi Differential Privacy (RDP) for Poisson-subsampled Gaussian mechanism."""
    orders_list = list(orders)
    if steps <= 0:
        return np.zeros(len(orders_list), dtype=np.float64)
    if noise_multiplier <= 0:
        return np.full(len(orders_list), float("inf"))

    q = min(max(q, 1e-6), 1.0)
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
    """Convert RDP across orders [2..64] into (epsilon, delta)-DP (rounded conservatively up)."""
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
    raw_eps = min(epsilons)
    # Round UP to 4 decimal places so reported epsilon never understates spent privacy
    return round(math.ceil(max(raw_eps, 0.0001) * 10000.0) / 10000.0, 4)


def compute_composed_epsilon(
    mechanisms: List[Tuple[float, float, int]],
    base_stat_epsilon: float = 0.0,
    delta: float = 1e-5,
) -> float:
    """Compose multiple subsampled Gaussian mechanisms via RDP plus any reserved statistic epsilon."""
    orders = list(range(2, 65))
    total_rdp = np.zeros(len(orders), dtype=np.float64)
    active_steps = 0
    for q, sigma, steps in mechanisms:
        if steps > 0:
            active_steps += steps
            if sigma <= 0:
                return float("inf")
            total_rdp = total_rdp + compute_rdp_subsampled_gaussian(q, sigma, steps, orders)

    if active_steps == 0:
        return round(float(base_stat_epsilon), 4)

    epsilons = [
        float(rdp_val + math.log(1.0 / delta) / (alpha - 1))
        for alpha, rdp_val in zip(orders, total_rdp)
    ]
    sgd_eps = min(epsilons)
    total_eps = float(base_stat_epsilon) + sgd_eps
    return round(math.ceil(max(total_eps, 0.0001) * 10000.0) / 10000.0, 4)


def compute_rdp_single_step_vector(
    sample_rate: float, noise_multiplier: float
) -> np.ndarray:
    """Precompute length-63 per-step RDP vector for O(1) runtime DP budget tracking."""
    orders = list(range(2, 65))
    return compute_rdp_subsampled_gaussian(sample_rate, noise_multiplier, 1, orders)


def epsilon_from_single_step_rdp(
    single_step_rdp: np.ndarray,
    steps: int,
    base_stat_epsilon: float = 0.0,
    delta: float = 1e-5,
) -> float:
    """Compute exact conservative (epsilon, delta)-DP in O(1) from precomputed step RDP vector."""
    if steps <= 0:
        return round(float(base_stat_epsilon), 4)
    orders = np.arange(2, 65, dtype=np.float64)
    log_delta_inv = math.log(1.0 / delta)
    epsilons = steps * single_step_rdp + (log_delta_inv / (orders - 1.0))
    total_eps = float(base_stat_epsilon) + float(np.min(epsilons))
    return round(math.ceil(max(total_eps, 0.0001) * 10000.0) / 10000.0, 4)


def max_steps_within_budget(
    sample_rate: float,
    noise_multiplier: float,
    target_epsilon: float,
    base_stat_epsilon: float = 0.0,
    delta: float = 1e-5,
    upper_bound: int = 100000,
) -> Tuple[int, np.ndarray]:
    """Return (max_steps_allowed, single_step_rdp) guaranteeing achieved_epsilon <= target_epsilon."""
    step_rdp = compute_rdp_single_step_vector(sample_rate, noise_multiplier)
    if epsilon_from_single_step_rdp(step_rdp, 1, base_stat_epsilon, delta) > target_epsilon:
        return 0, step_rdp
    lo, hi = 1, max(upper_bound, 1)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if epsilon_from_single_step_rdp(step_rdp, mid, base_stat_epsilon, delta) <= target_epsilon:
            lo = mid
        else:
            hi = mid - 1
    return lo, step_rdp


def calibrate_noise_multiplier(
    target_epsilon: float,
    sample_rate: float,
    total_steps: int,
    delta: float = 1e-5,
) -> float:
    """Binary-search noise multiplier sigma so compute_epsilon <= target_epsilon strictly."""
    if total_steps <= 0:
        return 1.0
    target_epsilon = max(float(target_epsilon), 0.01)

    low, high = 0.25, 20.0
    while compute_epsilon(sample_rate, high, total_steps, delta) > target_epsilon and high < 4096.0:
        high *= 2.0

    for _ in range(40):
        mid = (low + high) / 2.0
        eps = compute_epsilon(sample_rate, mid, total_steps, delta)
        if eps > target_epsilon:
            low = mid
        else:
            high = mid

    # Round UP to 4 decimals and nudge upward if needed so discrete sigma never exceeds target
    sigma = round(math.ceil(high * 10000.0) / 10000.0, 4)
    while compute_epsilon(sample_rate, sigma, total_steps, delta) > target_epsilon and sigma < 8192.0:
        sigma = round(sigma + 0.0005, 4)
    return sigma


def compute_privacy_verdict(
    dp_enabled: bool,
    achieved_epsilon: Optional[float],
    target_epsilon: Optional[float],
    exact_match_count: int,
    proximity_rate_pct: float,
) -> str:
    """Return strict privacy compliance verdict (achieved_epsilon must strictly be <= target_epsilon)."""
    if not dp_enabled:
        return "Non-DP Baseline (No Formal DP)"
    if achieved_epsilon is None or target_epsilon is None:
        return "Incomplete DP Audit — Review Required"
    if float(achieved_epsilon) > float(target_epsilon):
        return "DP Budget Exceeded — Review Required"
    if exact_match_count > 0 or proximity_rate_pct >= 5.0:
        return "Near-Match Risk — Review Recommended"
    return "DP-Verified & Safe"


def compute_dcr_mia_auc(
    train_mat: np.ndarray, test_mat: np.ndarray, syn_mat: np.ndarray
) -> Optional[float]:
    """Distance-to-Closest-Record membership inference attack AUC (0.50 ~ random safe)."""
    if len(train_mat) < 4 or len(test_mat) < 4 or len(syn_mat) < 2:
        return None
    from scipy.spatial.distance import cdist

    d_tr = np.min(cdist(train_mat[:500], syn_mat[:1000], metric="euclidean"), axis=1)
    d_te = np.min(cdist(test_mat[:500], syn_mat[:1000], metric="euclidean"), axis=1)
    labels = np.concatenate([np.ones(len(d_tr)), np.zeros(len(d_te))])
    # Closer to synthetic records -> higher membership suspicion score
    scores = np.concatenate([-d_tr, -d_te])
    try:
        return round(float(roc_auc_score(labels, scores)), 4)
    except Exception:
        return None


def compute_discriminator_mia_auc(
    train_scores: np.ndarray, test_scores: np.ndarray
) -> Optional[float]:
    """Discriminator-confidence membership inference attack AUC (0.50 ~ safe)."""
    if len(train_scores) < 4 or len(test_scores) < 4:
        return None
    labels = np.concatenate([np.ones(len(train_scores)), np.zeros(len(test_scores))])
    scores = np.concatenate([train_scores, test_scores])
    try:
        return round(float(roc_auc_score(labels, scores)), 4)
    except Exception:
        return None
