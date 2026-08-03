"""
Simulated IoT-device federated learning client: holds a local shard of
data, trains the shared model locally for a few epochs, and reports back
the updated weights (never raw data) — the core federated-learning privacy
property.

Supports both standard FedAvg local training and FedProx proximal regularization
(Li et al., 2020) to handle client data heterogeneity (non-IID IoT distributions).
"""

import os, sys
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from data.augmentation import augment_dataset


class FederatedClient:
    def __init__(self, client_id, X, y, use_augmentation=config.USE_AUGMENTATION):
        self.client_id = client_id
        if use_augmentation:
            X, y, _ = augment_dataset(X, y)
        self.X = X
        self.y = y
        self.num_samples = len(y)

    def _make_loader(self, batch_size=None):
        batch_size = config.LOCAL_BATCH_SIZE if batch_size is None else batch_size
        X_t = torch.tensor(self.X, dtype=torch.float32)
        y_t = torch.tensor(self.y, dtype=torch.long)
        ds = TensorDataset(X_t, y_t)
        return DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    def local_train(self, global_state_dict, model_fn, local_epochs=None,
                     lr=None, device=None, fedprox_mu=None):
        """
        Loads current global weights, trains locally (with optional FedProx proximal penalty),
        and returns the updated local state_dict + sample count + loss history.

        Args:
            global_state_dict: PyTorch state dict of global model
            model_fn: factory function to instantiate fresh model architecture
            local_epochs: int, epochs per round
            lr: float, learning rate
            device: string ("cpu" or "cuda")
            fedprox_mu: float, proximal term coefficient (mu > 0 enables FedProx)
        """
        local_epochs = config.LOCAL_EPOCHS if local_epochs is None else local_epochs
        lr = config.LEARNING_RATE if lr is None else lr
        device = config.DEVICE if device is None else device
        fedprox_mu = getattr(config, "FEDPROX_MU", 0.0) if fedprox_mu is None else fedprox_mu

        model = model_fn().to(device)
        model.load_state_dict(copy.deepcopy(global_state_dict))
        model.train()

        # Prepare global state parameter copy for FedProx proximal term
        global_params = {}
        if fedprox_mu > 0.0:
            for name, param in global_state_dict.items():
                if param.dtype.is_floating_point:
                    global_params[name] = param.clone().detach().to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
        criterion = nn.CrossEntropyLoss()
        loader = self._make_loader()

        epoch_losses = []
        for epoch in range(local_epochs):
            running_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)

                # FedProx proximal penalty term
                if fedprox_mu > 0.0:
                    prox_loss = 0.0
                    for name, param in model.named_parameters():
                        if name in global_params:
                            prox_loss += torch.sum((param - global_params[name]) ** 2)
                    loss += (fedprox_mu / 2.0) * prox_loss

                loss.backward()
                optimizer.step()
                running_loss += loss.item() * xb.size(0)
            epoch_losses.append(running_loss / max(1, len(loader.dataset)))

        return model.state_dict(), self.num_samples, epoch_losses
