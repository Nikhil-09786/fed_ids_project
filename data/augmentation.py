"""
Efficient data augmentation techniques for tabular / time-windowed IoT
network traffic features, used to address class imbalance (rare attack
classes) and improve generalization under federated non-IID conditions.

Implements, from scratch (no heavyweight deps beyond numpy/sklearn):
  - Gaussian jitter
  - Mixup
  - SMOTE-style minority oversampling (k-NN interpolation)
  - Time-warp style feature perturbation (simulates jitter in traffic timing)
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors

import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def jitter(X, sigma=config.JITTER_SIGMA, seed=None):
    rng = np.random.default_rng(seed)
    return X + rng.normal(loc=0.0, scale=sigma, size=X.shape).astype(np.float32)


def mixup(X, y, alpha=config.MIXUP_ALPHA, seed=None):
    """
    Standard mixup: blends pairs of samples and their (soft) labels.
    Returns augmented X and one-hot-mixed y (float labels).
    """
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    perm = rng.permutation(n)
    lam = rng.beta(alpha, alpha, size=n).astype(np.float32) if alpha > 0 else np.ones(n, dtype=np.float32)
    lam_x = lam.reshape(-1, 1)

    X_mix = lam_x * X + (1 - lam_x) * X[perm]

    n_classes = int(np.max(y)) + 1
    y_onehot = np.eye(n_classes, dtype=np.float32)[y]
    y_mix = lam.reshape(-1, 1) * y_onehot + (1 - lam.reshape(-1, 1)) * y_onehot[perm]
    return X_mix, y_mix


def smote_oversample(X, y, k_neighbors=config.SMOTE_K_NEIGHBORS,
                      target_multiplier=config.AUGMENT_MULTIPLIER, seed=None):
    """
    Lightweight from-scratch SMOTE implementation: for each minority class,
    synthesize new points by interpolating between a sample and one of its
    k nearest same-class neighbors.
    """
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    max_count = counts.max()

    X_aug_list, y_aug_list = [X], [y]

    for c, cnt in zip(classes, counts):
        idx_c = np.where(y == c)[0]
        if len(idx_c) < 2:
            continue  # not enough points to interpolate
        n_needed = max(0, int(max_count * (target_multiplier / max(1, target_multiplier))) - cnt)
        # also always at least double small classes if requested
        n_needed = max(n_needed, int(cnt * (target_multiplier - 1))) if cnt < max_count else 0
        if n_needed <= 0:
            continue

        X_c = X[idx_c]
        k = min(k_neighbors, len(idx_c) - 1)
        if k < 1:
            continue
        nn = NearestNeighbors(n_neighbors=k + 1).fit(X_c)
        _, neighbor_idx = nn.kneighbors(X_c)

        synth = np.zeros((n_needed, X.shape[1]), dtype=np.float32)
        for i in range(n_needed):
            base_i = rng.integers(0, len(idx_c))
            neighbor_choice = rng.integers(1, k + 1)  # skip self (index 0)
            nb_i = neighbor_idx[base_i, neighbor_choice]
            gap = rng.random()
            synth[i] = X_c[base_i] + gap * (X_c[nb_i] - X_c[base_i])

        X_aug_list.append(synth)
        y_aug_list.append(np.full(n_needed, c, dtype=y.dtype))

    return np.vstack(X_aug_list).astype(np.float32), np.concatenate(y_aug_list)


def time_warp(X, sigma=0.05, knot=4, seed=None):
    """
    Simulates temporal jitter across the feature vector (treating the feature
    axis as a pseudo-time axis for packet/window statistics) by applying a
    smooth random warping curve. Cheap approximation using a random smooth
    multiplicative curve instead of full spline warping, to stay lightweight.
    """
    rng = np.random.default_rng(seed)
    n, f = X.shape
    control_points = rng.normal(loc=1.0, scale=sigma, size=(n, knot))
    # linear-interpolate control points to length f
    x_old = np.linspace(0, 1, knot)
    x_new = np.linspace(0, 1, f)
    warp_curves = np.vstack([np.interp(x_new, x_old, control_points[i]) for i in range(n)])
    return (X * warp_curves).astype(np.float32)


def augment_dataset(X, y, methods=config.AUGMENTATION_METHODS, seed=config.RANDOM_SEED):
    """
    Applies the configured pipeline of augmentation methods and returns an
    expanded, shuffled (X, y) hard-labeled dataset ready for training.

    Mixup blends pairs of samples with a soft (interpolated) label; since
    standard cross-entropy training expects one hard label per sample, the
    blended samples are folded into the returned set with their soft label
    hardened via argmax (the majority class of the blend). The original,
    unhardened soft-label array is also returned separately as `soft_labels`
    for anyone who wants to train with a soft-label loss (e.g. KL-divergence)
    instead — in that case, ignore the hardened copy mixed into (X, y) and
    use `soft_labels` directly.
    """
    rng = np.random.default_rng(seed)
    X_out, y_out = X.copy(), y.copy()

    if "smote" in methods:
        X_out, y_out = smote_oversample(X_out, y_out, seed=seed)

    if "jitter" in methods:
        X_jittered = jitter(X_out, seed=seed)
        X_out = np.vstack([X_out, X_jittered])
        y_out = np.concatenate([y_out, y_out[:len(X_jittered)] if len(X_jittered) <= len(y_out) else y_out])
        # (safe fallback if shapes differ slightly)
        if len(X_out) != len(y_out):
            m = min(len(X_out), len(y_out))
            X_out, y_out = X_out[:m], y_out[:m]

    if "time_warp" in methods:
        X_tw = time_warp(X_out[:len(y_out)], seed=seed)
        X_out = np.vstack([X_out, X_tw])
        y_out = np.concatenate([y_out, y_out])

    soft_labels = None
    if "mixup" in methods:
        X_mix, y_mix_soft = mixup(X_out, y_out, seed=seed)
        soft_labels = y_mix_soft  # exposed as-is for an optional soft-label loss
        y_mix_hard = np.argmax(y_mix_soft, axis=1).astype(y_out.dtype)
        X_out = np.vstack([X_out, X_mix])
        y_out = np.concatenate([y_out, y_mix_hard])

    perm = rng.permutation(len(y_out))
    return X_out[perm], y_out[perm], soft_labels


if __name__ == "__main__":
    from dataset_loader import load_dataset
    X_train, X_test, y_train, y_test, n_classes, class_names, scaler = load_dataset()
    print("Before augmentation:", X_train.shape, np.bincount(y_train))
    X_aug, y_aug, _ = augment_dataset(X_train, y_train)
    print("After augmentation:", X_aug.shape, np.bincount(y_aug))
