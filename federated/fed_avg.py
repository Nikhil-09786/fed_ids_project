"""
Federated Averaging (FedAvg) implemented from scratch on top of PyTorch
state_dicts — no external federated-learning framework dependency, so the
whole system stays lightweight and easy to audit/deploy.

Reference: McMahan et al., "Communication-Efficient Learning of Deep
Networks from Decentralized Data" (2017).
"""

import copy
import torch


def fed_avg_aggregate(local_state_dicts, client_num_samples):
    """
    Weighted average of client model parameters, weighted by each client's
    local dataset size (standard FedAvg weighting).

    Args:
        local_state_dicts: list of model.state_dict() from each participating client
        client_num_samples: list of ints, number of training samples per client
    Returns:
        aggregated state_dict
    """
    total_samples = sum(client_num_samples)
    weights = [n / total_samples for n in client_num_samples]

    avg_state = copy.deepcopy(local_state_dicts[0])
    for key in avg_state.keys():
        if avg_state[key].dtype in (torch.int64, torch.int32, torch.bool):
            # skip non-float buffers (e.g. BatchNorm num_batches_tracked) — just take first client's
            continue
        avg_state[key] = torch.zeros_like(avg_state[key], dtype=torch.float32)
        for state_dict, w in zip(local_state_dicts, weights):
            avg_state[key] += w * state_dict[key].float()
        avg_state[key] = avg_state[key].to(local_state_dicts[0][key].dtype)

    return avg_state


def compute_update(local_state, global_state):
    """delta = local - global, per-parameter (only floating point tensors)."""
    return {
        k: (local_state[k].float() - global_state[k].float())
        for k in local_state.keys() if local_state[k].dtype.is_floating_point
    }


def clip_update_(delta, clip_norm=1.0):
    """
    In-place L2-norm clipping of a client's full parameter update (flattened
    across all layers), standard DP-SGD/DP-FedAvg style sensitivity bounding.
    """
    total_norm = torch.sqrt(sum((v ** 2).sum() for v in delta.values()))
    clip_coef = clip_norm / (total_norm + 1e-6)
    if clip_coef < 1.0:
        for k in delta:
            delta[k] = delta[k] * clip_coef
    return delta


def apply_dp_update(global_state, local_state, clip_norm=1.0, noise_multiplier=0.0):
    """
    Full DP-FedAvg client-side step: compute delta = local - global, clip its
    global L2 norm, add calibrated Gaussian noise, then return
    global + noisy_clipped_delta as the "sanitized" local state to feed into
    fed_avg_aggregate. Non-float buffers are copied through unchanged.

    NOTE: this is a standard local-DP-style approximation (no formal (epsilon,
    delta) accountant is computed here) — sufficient for demonstrating the
    privacy-utility tradeoff mechanism; a rigorous accountant (e.g. via
    Opacus' RDP accountant) is listed in PROGRESS.md for future work.
    """
    delta = compute_update(local_state, global_state)
    delta = clip_update_(delta, clip_norm=clip_norm)

    if noise_multiplier > 0:
        for k in delta:
            delta[k] = delta[k] + torch.randn_like(delta[k]) * noise_multiplier * clip_norm

    sanitized = copy.deepcopy(local_state)
    for k in delta:
        sanitized[k] = (global_state[k].float() + delta[k]).to(local_state[k].dtype)
    return sanitized
