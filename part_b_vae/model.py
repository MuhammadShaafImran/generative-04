"""Part B - Variational Autoencoder (VAE) on UHaT Urdu characters.

Encoder/decoder with latent dim 16, the reparameterisation trick, the negative ELBO
(Bernoulli reconstruction in logits + closed-form KL) and the KL correctness check.

Run this file directly to execute ``check_kl()`` and a shape check.
"""

from __future__ import annotations

import pathlib
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "starter"))

LATENT_DIM = 16
FLAT_DIM = 64 * 7 * 7      # 3136, after 28 -> 14 -> 7
IMAGE_PIXELS = 28 * 28     # 784


class Encoder(nn.Module):
    """``(N, 1, 28, 28) -> mu (N, 16), logvar (N, 16)``."""

    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
        self.fc_mu = nn.Linear(FLAT_DIM, latent_dim)
        self.fc_logvar = nn.Linear(FLAT_DIM, latent_dim)

    def forward(self, x):
        x = F.relu(self.conv1(x))       # (N, 32, 14, 14)
        x = F.relu(self.conv2(x))       # (N, 64, 7, 7)
        x = x.flatten(start_dim=1)      # (N, 3136)
        return self.fc_mu(x), self.fc_logvar(x)


class Decoder(nn.Module):
    """``(N, 16) -> logits (N, 1, 28, 28)``; sigmoid is applied only for images."""

    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.fc_decode = nn.Linear(latent_dim, FLAT_DIM)
        self.deconv1 = nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1)
        self.deconv2 = nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1)

    def forward(self, z):
        x = self.fc_decode(z).view(-1, 64, 7, 7)
        x = F.relu(self.deconv1(x))     # (N, 32, 14, 14)
        return self.deconv2(x)          # (N, 1, 28, 28) logits


def reparameterize(mu, logvar, generator=None):
    """``z = mu + exp(0.5 * logvar) * eps`` with ``eps ~ N(0, I)``."""
    std = torch.exp(0.5 * logvar)
    eps = torch.randn(
        std.shape, dtype=std.dtype, device=std.device, generator=generator
    )
    return mu + std * eps


class VAE(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss(logits, x, mu, logvar):
    """Negative ELBO split into ``(total, recon, kl)``, nats per image."""
    recon_pixels = F.binary_cross_entropy_with_logits(
        logits, x, reduction="none"
    )
    recon = recon_pixels.flatten(start_dim=1).sum(dim=1).mean()

    kl = -0.5 * (
        1 + logvar - mu.pow(2) - logvar.exp()
    ).sum(dim=1).mean()

    return recon + kl, recon, kl


def check_kl(device="cpu"):
    """KL must be 0 for the prior and non-negative everywhere."""
    logits = torch.zeros(4, 1, 28, 28, device=device)
    x = torch.zeros_like(logits)

    zeros = torch.zeros(4, LATENT_DIM, device=device)
    total, recon, kl = vae_loss(logits, x, zeros, zeros)
    assert torch.isclose(kl, torch.zeros_like(kl)), kl

    torch.manual_seed(0)
    mu = torch.randn(4, LATENT_DIM, device=device)
    logvar = torch.randn(4, LATENT_DIM, device=device)
    _, _, kl_random = vae_loss(logits, x, mu, logvar)
    assert kl_random.item() >= 0, kl_random

    print(f"check_kl OK: kl(prior)={kl.item():.6f} kl(random)={kl_random.item():.4f}")
    return True


def check_shapes(device="cpu"):
    model = VAE().to(device).eval()
    x = torch.rand(4, 1, 28, 28, device=device)
    with torch.no_grad():
        logits, mu, logvar = model(x)

    assert tuple(logits.shape) == (4, 1, 28, 28), logits.shape
    assert tuple(mu.shape) == (4, LATENT_DIM), mu.shape
    assert tuple(logvar.shape) == (4, LATENT_DIM), logvar.shape

    print(f"check_shapes OK: logits={tuple(logits.shape)} mu={tuple(mu.shape)} "
          f"params={sum(p.numel() for p in model.parameters())}")
    return True


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    check_shapes(device)
    check_kl(device)
