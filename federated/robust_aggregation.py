"""
Byzantine-Robust Aggregation Operators for Federated Learning in IoT Networks.

Protects the FL Server against malicious or compromised IoT edge devices sending
poisoned model updates (e.g., label flipping, model replacement attacks, or random noise).

Supported Aggregators:
1. Trimmed Mean: Removes top and bottom beta fraction of updates per parameter coordinate.
2. Coordinate-wise Median: Computes elementwise median across client updates.
3. Krum: Selects the update that minimizes sum of squared Euclidean distances to its k nearest neighbors.
"""

import copy
import torch


def trimmed_mean_aggregate(local_state_dicts, client_num_samples=None, beta=0.1):
    """
    Per-parameter coordinate-wise trimmed mean.
    Sorts parameter values across clients for each coordinate, trims top/bottom beta fraction,
    and averages the remaining values.
    """
    num_clients = len(local_state_dicts)
    trim_count = int(beta * num_clients)

    avg_state = copy.deepcopy(local_state_dicts[0])

    for key in avg_state.keys():
        if not avg_state[key].dtype.is_floating_point:
            continue

        # Stack parameter tensors across clients: shape (num_clients, *param_shape)
        stacked = torch.stack([state[key].float() for state in local_state_dicts], dim=0)

        if trim_count > 0 and num_clients > 2 * trim_count:
            # Sort along client dimension (dim 0)
            sorted_stacked, _ = torch.sort(stacked, dim=0)
            # Trim bottom trim_count and top trim_count
            trimmed = sorted_stacked[trim_count : num_clients - trim_count]
            avg_param = torch.mean(trimmed, dim=0)
        else:
            avg_param = torch.mean(stacked, dim=0)

        avg_state[key] = avg_param.to(local_state_dicts[0][key].dtype)

    return avg_state


def median_aggregate(local_state_dicts, client_num_samples=None):
    """
    Per-parameter coordinate-wise median aggregation.
    Extremely robust to extreme outliers / Byzantine poisoned updates.
    """
    avg_state = copy.deepcopy(local_state_dicts[0])

    for key in avg_state.keys():
        if not avg_state[key].dtype.is_floating_point:
            continue

        stacked = torch.stack([state[key].float() for state in local_state_dicts], dim=0)
        median_param = torch.median(stacked, dim=0).values
        avg_state[key] = median_param.to(local_state_dicts[0][key].dtype)

    return avg_state


def krum_aggregate(local_state_dicts, client_num_samples=None, num_byzantine=1):
    """
    Krum Aggregation (Blanchard et al., 2017).
    Selects the single local state dict that is closest to its (n - f - 2) neighbors
    in L2 parameter space.

    Args:
        local_state_dicts: list of client state dicts
        num_byzantine: estimated maximum number of Byzantine/malicious clients (f)
    """
    num_clients = len(local_state_dicts)
    if num_clients <= 2 * num_byzantine + 2:
        # Fallback to simple median if client count is too small for Krum requirement
        return median_aggregate(local_state_dicts)

    # Flatten parameter vector for each client
    flat_vectors = []
    for state in local_state_dicts:
        flat = torch.cat([
            v.float().flatten() for k, v in state.items() if v.dtype.is_floating_point
        ])
        flat_vectors.append(flat)

    # Pairwise L2 distance matrix
    dists = torch.zeros((num_clients, num_clients))
    for i in range(num_clients):
        for j in range(i + 1, num_clients):
            d = torch.norm(flat_vectors[i] - flat_vectors[j], p=2)
            dists[i, j] = d
            dists[j, i] = d

    # For each client i, sum the distances to its k closest neighbors (k = n - f - 2)
    k_neighbors = num_clients - num_byzantine - 2
    scores = torch.zeros(num_clients)
    for i in range(num_clients):
        sorted_dists, _ = torch.sort(dists[i])
        # Skip index 0 (distance to self = 0)
        scores[i] = torch.sum(sorted_dists[1 : 1 + k_neighbors])

    best_client_idx = int(torch.argmin(scores).item())
    return copy.deepcopy(local_state_dicts[best_client_idx])


def get_robust_aggregator(method="trimmed_mean"):
    """
    Factory function returning the appropriate aggregation function.
    """
    if method == "trimmed_mean":
        return trimmed_mean_aggregate
    elif method == "median":
        return median_aggregate
    elif method == "krum":
        return krum_aggregate
    else:
        raise ValueError(f"Unknown robust aggregation method: {method}")
