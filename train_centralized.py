"""
Centralized baseline training (non-federated) — used as an upper-bound
comparison point against the federated results, and to sanity-check the
model/augmentation/data pipeline quickly before running full FL rounds.
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import config
from data.dataset_loader import load_dataset
from data.augmentation import augment_dataset
from models.lightweight_cnn import get_model
from utils.metrics import compute_classification_metrics, measure_inference_latency
from utils.logger import ExperimentLogger


def main():
    logger = ExperimentLogger("centralized_training")

    X_train, X_test, y_train, y_test, n_classes, class_names, scaler = load_dataset()
    # config.NUM_FEATURES/NUM_CLASSES are auto-updated by load_dataset() above.

    if config.USE_AUGMENTATION:
        X_train, y_train, _ = augment_dataset(X_train, y_train)

    device = config.DEVICE
    model = get_model().to(device)
    print(f"Model parameter count: {model.count_parameters():,}")

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=config.BATCH_SIZE, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE,
                                  weight_decay=config.WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, config.CENTRAL_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)
        epoch_loss = running_loss / len(loader.dataset)

        model.eval()
        with torch.no_grad():
            X_test_t = torch.tensor(X_test, dtype=torch.float32, device=device)
            preds = torch.argmax(model(X_test_t), dim=1).cpu().numpy()
        metrics = compute_classification_metrics(y_test, preds, class_names)

        logger.log(epoch=epoch, loss=round(epoch_loss, 4),
                    accuracy=round(metrics["accuracy"], 4),
                    f1_macro=round(metrics["f1_macro"], 4))

    print("\nFinal classification report:\n", metrics["report"])

    latency = measure_inference_latency(model, X_test[0], device=device)
    print(f"Inference latency (single sample): mean={latency['mean_ms']:.3f}ms "
          f"p95={latency['p95_ms']:.3f}ms")

    ckpt_path = os.path.join(config.CHECKPOINT_DIR, "centralized_model.pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved model to {ckpt_path}")

    return model, scaler, class_names


if __name__ == "__main__":
    main()
