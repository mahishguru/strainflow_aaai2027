"""Train-time augmentations for the sparse-token operator (TRAIN split only).

All helpers operate on an already-collated batch dict, so they compose with
`collate_varlen` / `collate_raw` and leave val/test loaders untouched.

Motivation, measured on the large LOFO holdout (concave_cr150_wa30, n=5,346):

* The *geometry* pathway of the v1 trunk generalises poorly: with the latent
  channels zeroed it reaches 0.366 OOD, while a slice-bottleneck trunk on the
  identical inputs reaches 0.670. Since the only geometry signal is
  `FourierPE(centers)`, this points at the default random Fourier features
  (sigma=10, i.e. ~10 oscillations across the part) acting as a spatial hash
  that memorises the training families. `coord_jitter` and `sym_aug` attack
  that memorisation from the data side; `--pe-type/--pe-sigma` attack it from
  the model side.
* `latent_dropout` / `latent_noise` stop the operator relying on
  family-identifying latent signatures, which is what breaks when the frozen
  encoder meets an unseen family.

`sym_aug` is label-preserving by construction: eps1 and eps2 are *principal*
strains, invariant to in-plane rotations and reflections, and every quantity
is stored per token, so mirroring the token coordinates leaves the row-aligned
targets valid.
"""

from __future__ import annotations

import torch


def make_aug_collate(
    base,
    *,
    latent_dropout: float = 0.0,
    latent_noise: float = 0.0,
    coord_jitter: float = 0.0,
    token_dropout: float = 0.0,
    sym_aug: bool = False,
):
    """Wrap a collate fn with the train-time augmentations listed above.

    latent_dropout: per-sample probability of zeroing all latent channels
                    (p=1 is exactly `--features raw`).
    latent_noise:   std of additive Gaussian noise on the standardized latents.
    coord_jitter:   std of additive Gaussian noise on token centers, in the
                    same units as `centers` (the 64^3 grid maps to [-0.5, 0.5],
                    so one voxel pitch is 1/64 = 0.0156).
    token_dropout:  per-token probability of masking a token out of attention
                    and the loss.
    sym_aug:        random x/y mirrors and an x<->y swap of the token centers.
    """
    if not (latent_dropout or latent_noise or coord_jitter
            or token_dropout or sym_aug):
        return base

    def coll(items):
        b = base(items)
        lat = b["latents"]
        n_batch = lat.shape[0]

        if latent_dropout > 0.0:
            keep = (torch.rand(n_batch) >= latent_dropout).to(lat.dtype)
            lat = lat * keep.view(-1, *([1] * (lat.dim() - 1)))
        if latent_noise > 0.0:
            lat = lat + latent_noise * torch.randn_like(lat)
        b["latents"] = lat

        if sym_aug or coord_jitter > 0.0:
            c = b["centers"].clone()
            if sym_aug:
                sign = torch.randint(0, 2, (n_batch, 2), dtype=torch.long)
                sign = sign.to(c.dtype) * 2 - 1          # {-1, +1}
                c[..., 0] = c[..., 0] * sign[:, 0:1]
                c[..., 1] = c[..., 1] * sign[:, 1:2]
                swap = torch.rand(n_batch) < 0.5
                if bool(swap.any()):
                    c[swap] = c[swap][..., [1, 0, 2]]
            if coord_jitter > 0.0:
                c = c + coord_jitter * torch.randn_like(c)
            b["centers"] = c

        if token_dropout > 0.0:
            drop = torch.rand(b["pad_mask"].shape) < token_dropout
            b["pad_mask"] = b["pad_mask"] & ~drop
            b["mask"] = b["mask"] & b["pad_mask"]

        return b

    return coll


def collate_from_args(base, args):
    """Build the train collate from an argparse namespace (0 defaults = off)."""
    return make_aug_collate(
        base,
        latent_dropout=float(getattr(args, "latent_dropout", 0.0) or 0.0),
        latent_noise=float(getattr(args, "latent_noise", 0.0) or 0.0),
        coord_jitter=float(getattr(args, "coord_jitter", 0.0) or 0.0),
        token_dropout=float(getattr(args, "token_dropout", 0.0) or 0.0),
        sym_aug=bool(getattr(args, "sym_aug", False)),
    )


def aug_summary(args) -> str:
    return (f"latent_dropout={getattr(args, 'latent_dropout', 0.0)} "
            f"latent_noise={getattr(args, 'latent_noise', 0.0)} "
            f"coord_jitter={getattr(args, 'coord_jitter', 0.0)} "
            f"token_dropout={getattr(args, 'token_dropout', 0.0)} "
            f"sym_aug={getattr(args, 'sym_aug', False)}")
