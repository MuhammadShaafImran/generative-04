"""B - Train the VAE on UHaT characters (30 epochs, ELBO terms logged per epoch)."""

from __future__ import annotations

import json
import pathlib
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "starter"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from uhat import load_uhat_characters  # noqa: E402
from model import VAE, check_kl, vae_loss  # noqa: E402

UHAT_ROOT = REPO_ROOT / "data" / "uhat"
CHECKPOINT = REPO_ROOT / "part_b_vae" / "vae.pt"
HISTORY = REPO_ROOT / "results" / "vae_history.json"

EPOCHS = 30
BATCH_SIZE = 128
LR = 1e-3


def seed_everything(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device):
    """Return ``(recon, kl, total)`` averaged per image over the loader."""
    model.eval()
    totals = torch.zeros(3, dtype=torch.float64)
    seen = 0

    with torch.no_grad():
        for (images,) in loader:
            images = images.to(device, non_blocking=True)
            logits, mu, logvar = model(images)
            total, recon, kl = vae_loss(logits, images, mu, logvar)

            totals += torch.tensor(
                [recon.item(), kl.item(), total.item()], dtype=torch.float64
            ) * images.size(0)
            seen += images.size(0)

    totals /= max(seen, 1)
    return totals[0].item(), totals[1].item(), totals[2].item()


def main():
    seed_everything(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_tr, _, names = load_uhat_characters(root=str(UHAT_ROOT), split="train")
    x_te, _, _ = load_uhat_characters(
        root=str(UHAT_ROOT), split="test", class_names=names
    )

    train_loader = DataLoader(
        TensorDataset(x_tr), batch_size=BATCH_SIZE, shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(x_te), batch_size=BATCH_SIZE, shuffle=False
    )

    model = VAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print(f"device={device} train={len(x_tr)} test={len(x_te)} "
          f"classes={len(names)} params={sum(p.numel() for p in model.parameters())}")

    history = {
        "epoch": [],
        "train": {"recon": [], "kl": [], "total": []},
        "test": {"recon": [], "kl": [], "total": []},
    }

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = torch.zeros(3, dtype=torch.float64)
        seen = 0

        for (images,) in train_loader:
            images = images.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits, mu, logvar = model(images)
            total, recon, kl = vae_loss(logits, images, mu, logvar)
            total.backward()
            optimizer.step()

            running += torch.tensor(
                [recon.item(), kl.item(), total.item()], dtype=torch.float64
            ) * images.size(0)
            seen += images.size(0)

        running /= max(seen, 1)
        test_recon, test_kl, test_total = evaluate(model, test_loader, device)

        history["epoch"].append(epoch)
        for key, value in zip(("recon", "kl", "total"), running.tolist()):
            history["train"][key].append(value)
        for key, value in zip(("recon", "kl", "total"),
                              (test_recon, test_kl, test_total)):
            history["test"][key].append(value)

        print(
            f"epoch {epoch:2d}/{EPOCHS} | train "
            f"{running[0]:8.2f} {running[1]:6.2f} {running[2]:8.2f} | test "
            f"{test_recon:8.2f} {test_kl:6.2f} {test_total:8.2f}",
            flush=True,
        )

    torch.save(model.state_dict(), CHECKPOINT)
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    HISTORY.write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"saved {CHECKPOINT}")
    print(f"saved {HISTORY}")


if __name__ == "__main__":
    check_kl("cuda" if torch.cuda.is_available() else "cpu")
    main()
