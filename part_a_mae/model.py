"""Part A - Masked Autoencoder (MAE) on EuroSAT.

Contains the patch embedding, random masking, transformer encoder/decoder, the MAE
module with its masked-only reconstruction loss, and the masking correctness check.

Run this file directly to execute ``check_masking()``.
"""

from __future__ import annotations

import pathlib
import sys

import torch
import torch.nn as nn

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "starter"))

from eurosat import patchify  # noqa: E402

NUM_PATCHES = 64      # 64x64 image, 8x8 patches
PATCH_DIM = 192       # 8 * 8 * 3 pixels per patch
ENC_DIM = 192
DEC_DIM = 128
MASK_RATIO = 0.75     # keep 16 of 64 patches


class PatchEmbed(nn.Module):
    """Linear projection of pixels patches plus learned positional embedding.

    Input patches come from ``starter.patchify`` as ``(N, 64, 192)``, so no
    convolution is needed: one ``nn.Linear(192, 192)`` is enough.
    """

    def __init__(self, patch_dim: int = PATCH_DIM, dim: int = ENC_DIM,
                 num_patches: int = NUM_PATCHES):
        super().__init__()
        self.proj = nn.Linear(patch_dim, dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, patches):
        # (N, 64, 192) -> (N, 64, dim)
        return self.proj(patches) + self.pos_embed


def random_masking(x, mask_ratio: float = MASK_RATIO):
    """Drop ``mask_ratio`` of the patches at random, per image, per call.

    Args:
        x: ``(N, L, D)`` embedded patches.
        mask_ratio: fraction to hide (0.75 -> keep 16 of 64).

    Returns:
        ``(x_visible, mask, ids_restore)`` where ``x_visible`` is ``(N, len_keep, D)``,
        ``mask`` is ``(N, L)`` float with 1 = masked (in the original patch order), and
        ``ids_restore`` unscrambles the shuffled order back to the original one.
    """
    n, length, dim = x.shape

    # fresh noise every call -> a new mask for every image and every step
    noise = torch.rand(n, length, device=x.device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    len_keep = int(length * (1.0 - mask_ratio))
    ids_keep = ids_shuffle[:, :len_keep]

    x_visible = torch.gather(
        x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, dim)
    )

    # 1 = masked; first len_keep entries of the shuffled order stay visible
    mask = torch.ones(n, length, device=x.device)
    mask[:, :len_keep] = 0.0
    mask = torch.gather(mask, 1, ids_restore)

    return x_visible, mask, ids_restore


class MAEEncoder(nn.Module):
    """Transformer over the visible patches only; ``(N, 16, 192) -> (N, 16, 192)``."""

    def __init__(self, dim: int = ENC_DIM, depth: int = 6, heads: int = 3,
                 mlp_ratio: float = 4.0):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=int(dim * mlp_ratio),   # 768
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            layer, num_layers=depth, norm=nn.LayerNorm(dim)
        )

    def forward(self, x):
        return self.blocks(x)


class MAEDecoder(nn.Module):
    """Re-insert mask tokens, unshuffle positions, decode ``(N, 16, 192) -> (N, 64, 192)``."""

    def __init__(self, encoder_dim: int = ENC_DIM, dim: int = DEC_DIM,
                 num_patches: int = NUM_PATCHES, depth: int = 2, heads: int = 4,
                 mlp_ratio: float = 4.0):
        super().__init__()
        self.num_patches = num_patches
        self.decoder_embed = nn.Linear(encoder_dim, dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches, dim))

        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=int(dim * mlp_ratio),   # 512
            batch_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.pred = nn.Linear(dim, encoder_dim)

        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)

    def forward(self, tokens, ids_restore):
        n, len_keep, _ = tokens.shape
        dim = self.mask_token.size(-1)

        # ids_shuffle = inverse of ids_restore; its first len_keep entries are the
        # slots that survived the random masking
        ids_keep = torch.argsort(ids_restore, dim=1)[:, :len_keep]

        x = self.decoder_embed(tokens)
        full = self.mask_token.expand(n, self.num_patches, dim).clone()
        full.scatter_(
            1,
            ids_keep.unsqueeze(-1).expand(-1, -1, dim),
            x,
        )

        x = full + self.decoder_pos_embed
        return self.pred(self.blocks(x))


def masked_mse(pred, target, mask):
    """MSE on masked patches only: mean over patch pixels, averaged over 48 patches."""
    per_patch = ((pred - target) ** 2).mean(dim=-1)      # (N, 64)
    return (per_patch * mask).sum() / mask.sum()


class MAE(nn.Module):
    """Masked autoencoder: patch embed -> mask -> encode -> decode -> masked MSE."""

    def __init__(self, dim: int = ENC_DIM, decoder_dim: int = DEC_DIM,
                 mask_ratio: float = MASK_RATIO):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.patch_embed = PatchEmbed(dim=dim)
        self.encoder = MAEEncoder(dim=dim)
        self.decoder = MAEDecoder(encoder_dim=dim, dim=decoder_dim)

    def forward(self, images, mask_ratio: float | None = None):
        """Return ``(loss, pred_patches, mask)``."""
        ratio = self.mask_ratio if mask_ratio is None else mask_ratio

        target = patchify(images)                       # (N, 64, 192)
        tokens = self.patch_embed(target)               # (N, 64, 192)
        visible, mask, ids_restore = random_masking(tokens, ratio)

        pred = self.decoder(self.encoder(visible), ids_restore)
        loss = masked_mse(pred, target, mask)
        return loss, pred, mask

    def encode(self, images):
        """All 64 patches, no masking -> ``(N, 64, 192)`` encoder tokens."""
        return self.encoder(self.patch_embed(patchify(images)))


def check_masking(model: MAE | None = None, device="cpu", batch_size: int = 4):
    """Assert 48/64 masks, fresh masks per call, and a masked-only loss."""
    model = model or MAE()
    model.to(device).eval()

    images = torch.rand(batch_size, 3, 64, 64, device=device)
    with torch.no_grad():
        loss, pred, mask = model(images)
        _, _, mask_again = model(images)

    assert tuple(pred.shape) == (batch_size, NUM_PATCHES, PATCH_DIM), pred.shape
    assert tuple(mask.shape) == (batch_size, NUM_PATCHES), mask.shape
    assert torch.all(mask.sum(dim=1) == 48), mask.sum(dim=1)
    assert not torch.equal(mask, mask_again), "mask is not resampled on every call"

    # predictions at visible positions must not influence the loss
    target = patchify(images)
    perturbed = pred.clone()
    perturbed[mask == 0] += 1.0
    assert torch.allclose(loss, masked_mse(perturbed, target, mask))

    print(f"check_masking OK: masked={mask.sum(dim=1).tolist()} "
          f"loss={loss.item():.6f} params={sum(p.numel() for p in model.parameters())}")
    return True


if __name__ == "__main__":
    check_masking(device="cuda" if torch.cuda.is_available() else "cpu")
