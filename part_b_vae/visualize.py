"""B.4 - Reconstructions, prior samples and latent interpolation for the VAE."""

from __future__ import annotations

import pathlib
import sys

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "starter"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from uhat import load_uhat_characters  # noqa: E402
from viz import save_grid  # noqa: E402
from model import VAE  # noqa: E402

UHAT_ROOT = REPO_ROOT / "data" / "uhat"
CHECKPOINT = REPO_ROOT / "part_b_vae" / "vae.pt"
RESULTS = REPO_ROOT / "results"


def save_reconstructions(model, x_te, path=None):
    """Top row: 16 originals, bottom row: their reconstructions."""
    path = path or RESULTS / "vae_reconstructions.png"
    model.eval()
    images = x_te[:16].to(next(model.parameters()).device)

    with torch.no_grad():
        logits, _, _ = model(images)
        recon = torch.sigmoid(logits)

    grid = torch.cat([images, recon], dim=0)
    save_grid(grid, str(path), nrow=8)
    print(f"saved {path}")
    return path


def sample_prior(model, n=64, path=None):
    """Decode 64 samples drawn from the standard normal prior."""
    path = path or RESULTS / "vae_samples.png"
    device = next(model.parameters()).device
    model.eval()

    with torch.no_grad():
        z = torch.randn(n, model.latent_dim, device=device)
        samples = torch.sigmoid(model.decode(z))

    save_grid(samples, str(path), nrow=8)
    print(f"saved {path}")
    return path


def interpolate(model, x_a, x_b, steps=10, path=None):
    """Walk the latent means of two images in ``steps`` equally spaced points."""
    path = path or RESULTS / "vae_interpolation.png"
    device = next(model.parameters()).device
    model.eval()

    with torch.no_grad():
        mu_a, _ = model.encode(x_a.to(device))
        mu_b, _ = model.encode(x_b.to(device))

        alphas = torch.linspace(0.0, 1.0, steps, device=device)
        alphas = alphas.view(steps, 1)
        z = (1.0 - alphas) * mu_a + alphas * mu_b

        images = torch.sigmoid(model.decode(z))

    save_grid(images, str(path), nrow=steps)
    print(f"saved {path}")
    return path


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = VAE().to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()

    x_te, y_te, names = load_uhat_characters(
        root=str(UHAT_ROOT), split="test"
    )

    RESULTS.mkdir(parents=True, exist_ok=True)

    save_reconstructions(model, x_te)
    sample_prior(model)

    # two test images from different classes for the morph
    first = 0
    second = int((y_te != y_te[first]).nonzero()[0])
    print(f"interpolating {names[y_te[first]]!r} -> {names[y_te[second]]!r}")
    interpolate(model, x_te[first:first + 1], x_te[second:second + 1])


if __name__ == "__main__":
    main()
