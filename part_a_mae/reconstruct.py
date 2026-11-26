"""A.2 - Masked / reconstructed / original grid for the pretrained MAE."""

from __future__ import annotations

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "starter"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from eurosat import load_eurosat_split, patchify, unpatchify  # noqa: E402
from model import MAE  # noqa: E402

CHECKPOINT = REPO_ROOT / "part_a_mae" / "mae.pt"
OUTPUT = REPO_ROOT / "results" / "mae_reconstructions.png"


def masked_view(model, images, mask=None):
    """The image as the encoder sees it: visible patches kept, masked ones grey 0.5."""
    patches = patchify(images)
    if mask is None:
        with torch.no_grad():
            _, _, mask = model(images)
    grey = torch.full_like(patches, 0.5)
    view = torch.where(mask.unsqueeze(-1) > 0, grey, patches)
    return unpatchify(view)


def reconstruction_grid(model, images, path=OUTPUT):
    """Stack masked input / reconstruction / original for the given images."""
    model.eval()
    with torch.no_grad():
        _, pred, mask = model(images)

    target = patchify(images)
    recon = torch.where(mask.unsqueeze(-1) > 0, pred, target)

    rows = [
        masked_view(model, images, mask).cpu(),
        unpatchify(recon).cpu(),
        images.cpu(),
    ]
    titles = ["Masked input", "Reconstruction", "Original"]

    n = rows[0].size(0)
    fig, axes = plt.subplots(3, n, figsize=(2.2 * n, 7), squeeze=False)
    for r, (row, title) in enumerate(zip(rows, titles)):
        for c in range(n):
            img = row[c].clamp(0, 1).permute(1, 2, 0).numpy()
            axes[r, c].imshow(img)
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(f"Image {c + 1}")
        axes[r, 0].set_ylabel(title, fontsize=11)

    fig.tight_layout()
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")
    return path


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MAE().to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()

    x_te, _ = load_eurosat_split("test")
    images = x_te[:8].to(device)

    with torch.no_grad():
        mask = model(images)[2]

    reconstruction_grid(model, images)
    print(f"masked patches per image: {int(mask.sum(dim=1)[0])}/64")


if __name__ == "__main__":
    main()
