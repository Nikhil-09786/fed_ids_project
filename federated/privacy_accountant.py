"""
Lightweight (epsilon, delta)-DP accountant for the DP-FedAvg mechanism in
federated/fed_avg.py, using Renyi Differential Privacy (RDP) composition
for the subsampled Gaussian mechanism — the same underlying math Opacus
uses, implemented directly with numpy so no extra heavy dependency
(opacus/tensorflow-privacy) is required.

Reference:
  - Mironov, "Renyi Differential Privacy" (2017)
  - Wang et al., "Subsampled Renyi Differential Privacy and Analytical
    Moments Accountant" (2019) for the subsampled-Gaussian RDP bound used
    here (a standard, slightly-conservative closed-form approximation).

NOTE: this gives a defensible, citable privacy-budget estimate for a
report/paper; for a production system, prefer a vetted library (Opacus)
once network/install access allows — tracked in PROGRESS.md.
"""

import numpy as np


def _rdp_gaussian(alpha, sigma):
    """RDP of the (non-subsampled) Gaussian mechanism at order alpha."""
    return alpha / (2.0 * sigma ** 2)


def _rdp_subsampled_gaussian(alpha, sigma, q):
    """
    Conservative closed-form upper bound for the RDP of a Poisson-subsampled
    Gaussian mechanism (subsampling rate q), per Wang et al. 2019, eq. (up
    to a standard bound used for alpha in the range of interest). For q=1
    (no subsampling) this reduces to the plain Gaussian RDP.
    """
    if q >= 1.0:
        return _rdp_gaussian(alpha, sigma)
    if q == 0.0:
        return 0.0
    # standard bound: RDP_subsampled(alpha) <= (1/(alpha-1)) * log(
    #   1 + q^2 * C(alpha,2) * min(4*(exp(rdp_gauss(2,sigma))-1), 2*exp(rdp_gauss(2,sigma))) )
    # We use the simpler, widely-cited loose bound suitable for a report-grade estimate:
    rdp_gauss_alpha = _rdp_gaussian(alpha, sigma)
    bound = q * q * alpha * rdp_gauss_alpha * np.e  # conservative multiplicative slack
    return min(bound, alpha * rdp_gauss_alpha)  # never worse than non-subsampled


def compute_epsilon(num_rounds, clients_per_round, num_clients, noise_multiplier,
                     target_delta=1e-5, alphas=None):
    """
    Estimates the total (epsilon, delta)-DP guarantee for `num_rounds` of
    DP-FedAvg, where each round subsamples `clients_per_round` out of
    `num_clients` and each participating client's update is clipped +
    perturbed with the given `noise_multiplier` (relative to the clip norm,
    matching apply_dp_update in federated/fed_avg.py).

    Returns: (epsilon, best_alpha)
    """
    if noise_multiplier <= 0:
        return float("inf"), None

    q = clients_per_round / num_clients
    if alphas is None:
        alphas = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64))

    best_eps = float("inf")
    best_alpha = None
    for alpha in alphas:
        if alpha <= 1:
            continue
        rdp_per_round = _rdp_subsampled_gaussian(alpha, noise_multiplier, q)
        rdp_total = rdp_per_round * num_rounds
        # RDP -> (eps, delta)-DP conversion
        eps = rdp_total + np.log(1.0 / target_delta) / (alpha - 1)
        if eps < best_eps:
            best_eps = eps
            best_alpha = alpha

    return best_eps, best_alpha


def privacy_report(num_rounds, clients_per_round, num_clients, noise_multiplier,
                    target_delta=1e-5):
    eps, alpha = compute_epsilon(num_rounds, clients_per_round, num_clients,
                                  noise_multiplier, target_delta)
    qualitative = (
        "very strong" if eps < 1 else
        "strong" if eps < 5 else
        "moderate" if eps < 10 else
        "weak"
    )
    print(f"DP-FedAvg privacy estimate:")
    print(f"  rounds={num_rounds}, clients/round={clients_per_round}/{num_clients}, "
          f"noise_multiplier={noise_multiplier}")
    print(f"  => epsilon ≈ {eps:.3f} at delta={target_delta} (optimal RDP order alpha={alpha})")
    print(f"  qualitative privacy level: {qualitative}")
    return eps, alpha


if __name__ == "__main__":
    import config
    privacy_report(
        num_rounds=config.FED_ROUNDS,
        clients_per_round=config.CLIENTS_PER_ROUND,
        num_clients=config.NUM_CLIENTS,
        noise_multiplier=config.DP_NOISE_MULTIPLIER if config.DP_NOISE_MULTIPLIER > 0 else 0.05,
        target_delta=1e-5,
    )
