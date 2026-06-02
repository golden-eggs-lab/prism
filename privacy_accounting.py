import numpy as np
from opacus.accountants import RDPAccountant
import math

def compute_epsilon_opacus(k, noise_multiplier, sample_rate, delta, alphas=None):
    """
    Compute the privacy loss (epsilon) for a given number of queries using Opacus's RDPAccountant.

    Args:
        k (int): Number of queries.
        noise_multiplier (float): Adjusted noise multiplier (sigma / sensitivity).
        sample_rate (float): Sampling rate.
        delta (float): Delta parameter for DP.
        alphas (np.ndarray, optional): RDP orders. Defaults to None.

    Returns:
        tuple: (epsilon, best_alpha)
    """
    # Initialize RDPAccountant
    accountant = RDPAccountant()

    # Directly set the history to include k identical steps
    # Each step has the same noise_multiplier and sample_rate
    # This leverages Opacus's internal handling for performance
    accountant.history = [(noise_multiplier, sample_rate, k)]

    # Compute epsilon using the provided delta and alphas
    if alphas is None:
        alphas = accountant.DEFAULT_ALPHAS

    epsilon, best_alpha = accountant.get_privacy_spent(delta=delta, alphas=alphas)

    return epsilon, best_alpha

def find_max_queries_opacus(target_epsilon, delta, sensitivity, base_noise_multiplier, sample_rate=1, max_k=10**10, tol=1):
    """
    Find the maximum number of queries (k) that can be performed without exceeding the target privacy budget.

    Args:
        target_epsilon (float): Target epsilon value.
        delta (float): Delta parameter for DP.
        sensitivity (float): Sensitivity of the mechanism.
        base_noise_multiplier (float): Base noise multiplier (sigma).
        sample_rate (float, optional): Sampling rate. Defaults to 1.
        max_k (int, optional): Maximum number of queries to consider. Defaults to 10**10.
        tol (int, optional): Tolerance for binary search. Defaults to 1.

    Returns:
        tuple: (maximum k, corresponding epsilon, best_alpha)
    """
    # Adjust noise multiplier based on sensitivity
    adjusted_noise_multiplier = base_noise_multiplier / sensitivity

    # Initialize binary search bounds
    low = 0
    high = 1

    # Find an upper bound for k where epsilon exceeds target_epsilon
    while True:
        epsilon, _ = compute_epsilon_opacus(high, adjusted_noise_multiplier, sample_rate, delta)
        if epsilon < target_epsilon:
            low = high
            high *= 2
            if high > max_k:
                high = max_k
                break
        else:
            break

    # Binary search to find the maximum k within tolerance
    while high - low > tol:
        mid = (high + low) // 2
        epsilon, _ = compute_epsilon_opacus(mid, adjusted_noise_multiplier, sample_rate, delta)
        
        if epsilon <= target_epsilon:
            low = mid
        else:
            high = mid - 1

    # After binary search, low is the maximum k where epsilon <= target_epsilon
    # Verify and adjust if necessary
    final_epsilon, best_alpha = compute_epsilon_opacus(low, adjusted_noise_multiplier, sample_rate, delta)
    if final_epsilon > target_epsilon:
        low -= 1
        final_epsilon, best_alpha = compute_epsilon_opacus(low, adjusted_noise_multiplier, sample_rate, delta)

    return low, final_epsilon, best_alpha

if __name__ == "__main__":
    # Parameters
    target_epsilon = 10         # Target total privacy budget
    delta = 1 / 70000           # Delta value
    sensitivity = math.sqrt(2)  # Sensitivity
    base_noise_multiplier = 70  # Base noise multiplier (sigma)
    sample_rate = 8/10          # Sample rate

    # Find maximum queries
    max_k_rdp, corresponding_epsilon, optimal_alpha = find_max_queries_opacus(
        target_epsilon=target_epsilon,
        delta=delta,
        sensitivity=sensitivity,
        base_noise_multiplier=base_noise_multiplier,
        sample_rate=sample_rate
    )

    print(f"Using RDP method, with σ={base_noise_multiplier} and ε={target_epsilon},")
    print(f"the maximum number of queries k ≈ {max_k_rdp}")
    print(f"Corresponding optimal alpha ≈ {optimal_alpha}")
    print(f"Achieved epsilon ≈ {corresponding_epsilon:.4f} for delta = {delta}")
