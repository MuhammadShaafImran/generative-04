"""A.1 - MAE pretraining on the 16.2k unlabelled EuroSAT training tiles."""

from __future__ import annotations

import csv
import pathlib
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "starter"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from eurosat import load_eurosat_split  # noqa: E402
from model import MAE  # noqa: E402

EPOCHS = 100
BATCH_SIZE = 256
LR = 5e-4
WEIGHT_DECAY = 0.05
CHECKPOINT = REPO_ROOT / "part_a_mae" / "mae.pt"
HISTORY = REPO_ROOT / "results" / "mae_loss.csv"


def seed_everything(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, optimizer, device):
    """One pass over the data; returns the mean masked-reconstruction loss."""
    model.train()
    total, seen = 0.0, 0

    for (images,) in loader:
        images = images.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = model(images)
        loss.backward()
        optimizer.step()

        total += loss.item() * images.size(0)
        seen += images.size(0)

    return total / max(seen, 1)


def main():
    seed_everything(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_tr, _ = load_eurosat_split("train")          # labels are not used
    loader = DataLoader(
        TensorDataset(x_tr),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )

    model = MAE().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )

    print(f"device={device} images={len(x_tr)} batches/epoch={len(loader)} "
          f"params={sum(p.numel() for p in model.parameters())}")

    history = []
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        loss = train_one_epoch(model, loader, optimizer, device)
        history.append(loss)
        print(f"epoch {epoch:3d}/{EPOCHS}  loss {loss:.6f}  "
              f"({time.time() - start:.1f}s)", flush=True)
        torch.save(model.state_dict(), CHECKPOINT)

    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss"])
        writer.writerows((i, value) for i, value in enumerate(history, start=1))

    print(f"saved {CHECKPOINT}")
    print(f"saved {HISTORY}")


if __name__ == "__main__":
    main()
