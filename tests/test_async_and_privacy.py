import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from federated.async_server import staleness_weight
from federated.privacy_accountant import compute_epsilon, privacy_report


def test_staleness_weight_no_staleness_equals_alpha():
    w = staleness_weight(current_version=5, client_version=5, alpha=0.6)
    assert abs(w - 0.6) < 1e-9


def test_staleness_weight_decreases_with_staleness():
    w_fresh = staleness_weight(current_version=10, client_version=10, alpha=0.6, mode="polynomial")
    w_stale = staleness_weight(current_version=10, client_version=2, alpha=0.6, mode="polynomial")
    assert w_stale < w_fresh


def test_staleness_weight_never_negative():
    w = staleness_weight(current_version=100, client_version=0, alpha=0.6, mode="polynomial")
    assert w >= 0


def test_epsilon_infinite_when_no_noise():
    eps, alpha = compute_epsilon(num_rounds=10, clients_per_round=5, num_clients=10,
                                  noise_multiplier=0.0)
    assert eps == float("inf")


def test_epsilon_decreases_with_more_noise():
    eps_low_noise, _ = compute_epsilon(num_rounds=10, clients_per_round=5, num_clients=10,
                                        noise_multiplier=0.05)
    eps_high_noise, _ = compute_epsilon(num_rounds=10, clients_per_round=5, num_clients=10,
                                         noise_multiplier=0.5)
    assert eps_high_noise < eps_low_noise


def test_epsilon_increases_with_more_rounds():
    eps_few, _ = compute_epsilon(num_rounds=5, clients_per_round=5, num_clients=10,
                                  noise_multiplier=0.1)
    eps_many, _ = compute_epsilon(num_rounds=50, clients_per_round=5, num_clients=10,
                                   noise_multiplier=0.1)
    assert eps_many > eps_few


def test_privacy_report_runs():
    eps, alpha = privacy_report(num_rounds=10, clients_per_round=5, num_clients=10,
                                 noise_multiplier=0.1)
    assert eps > 0
    assert alpha is not None
