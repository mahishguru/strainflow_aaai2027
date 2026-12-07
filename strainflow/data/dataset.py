"""PyTorch dataset for StrainFlow.

Per sample (one simulation, one springback stage):
  latents : (N, C) float32 — C=24 for TRELLIS-1 (3 scalar-field SLAT latents),
            C=128 for TRELLIS-2 (shape_latent + 3 texture_latents); static per family
  coords  : (N, 3)  int64   — voxel indices on the 64^3 grid
  centers : (N, 3)  float32 — voxel centers in [-0.5, 0.5] (TRELLIS frame)
  theta   : (4,)    float32 — normalized (BHF, thickness, material_scaling, friction)
  stage   : ()      int64   — 0 = beforeSB, 1 = afterSB
  targets : (N, 2)  float32 — (major_strain, minor_strain), NaN -> 0
  mask    : (N,)    bool    — True where targets are valid (contact mask)

The input<->label voxel join is the IDENTITY (verified by
scripts/00_sanity_voxel_join.py and tests/test_join.py: voxel_centers are
bitwise identical between encodings and every label npz of a family).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .join import load_npz_arrays
from .paths import SCALAR_FIELDS, DataRoot

GRID = 64
THETA_COLS = (
    "blankholder_force",
    "sheet_metal_thickness",
    "material_scaling_factor",
    "friction_coefficient",
)
STAGES = ("beforeSB", "afterSB")


def boundary_distance(coords: np.ndarray, mask: np.ndarray, clamp: float = 8.0) -> np.ndarray:
    """Per-voxel distance (voxel units) to the nearest invalid voxel,
    clamped and scaled to [0, 1]. Invalid voxels get 0."""
    from scipy.spatial import cKDTree

    d = np.zeros(len(coords), dtype=np.float32)
    invalid = coords[~mask]
    if len(invalid) == 0:
        d[mask] = clamp
    else:
        d[mask] = cKDTree(invalid).query(coords[mask].astype(np.float64))[0]
    return np.clip(d, 0, clamp).astype(np.float32) / clamp


@dataclass
class FamilyInputs:
    """Static per-family geometry conditioning."""

    latents: np.ndarray  # (N, C) f32; C=24 (TRELLIS-1) or 128 (TRELLIS-2)
    coords: np.ndarray   # (N, 3) i64 voxel indices
    centers: np.ndarray  # (N, 3) f32


def load_family_inputs(dr: DataRoot, family: str) -> FamilyInputs:
    if getattr(dr, "feature", ""):
        # input-study feature variant (rawcurv, randfam, slat2_*, slat1_rp128)
        from strainflow.data.features import load_variant_inputs

        return load_variant_inputs(dr, family)
    if dr.kind == "trellis2":
        # TRELLIS-2: shape_latent (K,32) shared across the 3 descriptor files,
        # texture_latent (K,32) per descriptor -> (K, 128) tokens. latent_coords
        # are the canonical integer token identity (documented row-aligned with
        # every label file of the family).
        lats, coords_ref, centers_ref = [], None, None
        for sf in SCALAR_FIELDS:
            arrs = load_npz_arrays(dr.encoding_path(family, sf))
            if coords_ref is None:
                coords_ref = arrs["latent_coords"]
                centers_ref = arrs["voxel_centers"]
                lats.append(arrs["shape_latent"].astype(np.float32))
            elif not np.array_equal(coords_ref, arrs["latent_coords"]):
                raise ValueError(f"{family}/{sf}: latent_coords differ across descriptors")
            lats.append(arrs["texture_latent"].astype(np.float32))
        coords = coords_ref.astype(np.int64)
        if coords.min() < 0 or coords.max() >= GRID:
            raise ValueError(f"{family}: coords out of 64^3 range")
        return FamilyInputs(
            latents=np.concatenate(lats, axis=1),
            coords=coords,
            centers=centers_ref.astype(np.float32),
        )

    lats, centers_ref = [], None
    for sf in SCALAR_FIELDS:
        arrs = load_npz_arrays(dr.encoding_path(family, sf))
        lats.append(arrs["latent"].astype(np.float32))
        c = arrs["voxel_centers"]
        if centers_ref is None:
            centers_ref = c
        elif not np.array_equal(centers_ref, c):
            raise ValueError(f"{family}/{sf}: voxel_centers differ across scalar fields")
    coords = np.round((centers_ref + 0.5) * GRID - 0.5).astype(np.int64)
    if coords.min() < 0 or coords.max() >= GRID:
        raise ValueError(f"{family}: coords out of 64^3 range")
    return FamilyInputs(
        latents=np.concatenate(lats, axis=1),
        coords=coords,
        centers=centers_ref.astype(np.float32),
    )


@dataclass
class ThetaNormalizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "ThetaNormalizer":
        x = df[list(THETA_COLS)].to_numpy(np.float64)
        return cls(mean=x.mean(0), std=x.std(0) + 1e-12)

    def __call__(self, row) -> np.ndarray:
        x = np.array([row[c] for c in THETA_COLS], dtype=np.float64)
        return ((x - self.mean) / self.std).astype(np.float32)


def load_index(dr: DataRoot) -> pd.DataFrame:
    """All simulations.csv concatenated with a `family` column."""
    dfs = []
    for fam in dr.families():
        df = pd.read_csv(dr.simulations_csv(fam))
        df["family"] = fam
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def select_split(
    index: pd.DataFrame,
    split: str,
    *,
    regime: str = "shipped",
    holdout_families: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Split regimes:

    - "shipped" (S1, in-distribution): use the csv `split` column, excluding
      holdout families entirely from train/val.
    - "family_holdout" (S2, OOD geometry): test = ALL sims of holdout
      families; train/val = shipped split of the remaining families.
    """
    if regime == "shipped":
        df = index[index["split"] == split]
        if holdout_families:
            df = df[~df["family"].isin(holdout_families)]
        return df
    if regime == "family_holdout":
        if not holdout_families:
            raise ValueError("family_holdout regime needs holdout_families")
        held = index["family"].isin(holdout_families)
        if split == "test":
            return index[held]
        return index[~held & (index["split"] == split)]
    raise ValueError(f"unknown regime {regime}")


class StrainFieldDataset(Dataset):
    """One item = (sim, stage). Family inputs are cached in memory."""

    def __init__(
        self,
        data_root: DataRoot,
        index: pd.DataFrame,
        theta_norm: ThetaNormalizer,
        stages: tuple[str, ...] = ("beforeSB",),
        return_ezz: bool = False,
        return_bdist: bool = False,
        ezz_kind: str = "global",
    ):
        if ezz_kind not in ("global", "thickness"):
            raise ValueError(f"ezz_kind must be global|thickness, got {ezz_kind}")
        self.ezz_kind = ezz_kind
        self.dr = data_root
        self.rows = index.reset_index(drop=True)
        self.theta_norm = theta_norm
        self.stages = stages
        self.return_ezz = return_ezz
        self.return_bdist = return_bdist
        self._family_cache: dict[str, FamilyInputs] = {}

    def __len__(self) -> int:
        return len(self.rows) * len(self.stages)

    def _family(self, fam: str) -> FamilyInputs:
        if fam not in self._family_cache:
            self._family_cache[fam] = load_family_inputs(self.dr, fam)
        return self._family_cache[fam]

    def __getitem__(self, i: int):
        row = self.rows.iloc[i // len(self.stages)]
        stage = self.stages[i % len(self.stages)]
        fam = self._family(row["family"])

        arrs = load_npz_arrays(self.dr.label_npz(int(row["index"])))
        major = arrs[f"major_strain_{stage}"].astype(np.float32)
        minor = arrs[f"minor_strain_{stage}"].astype(np.float32)
        targets = np.stack([major, minor], axis=1)
        mask = np.isfinite(targets).all(axis=1)
        targets = np.nan_to_num(targets, nan=0.0)

        if len(targets) != len(fam.latents):
            raise ValueError(
                f"sim {row['index']}: {len(targets)} label voxels vs "
                f"{len(fam.latents)} input voxels — identity join broken"
            )

        out = {
            "latents": torch.from_numpy(fam.latents),
            "coords": torch.from_numpy(fam.coords),
            "centers": torch.from_numpy(fam.centers),
            "theta": torch.from_numpy(self.theta_norm(row)),
            "stage": torch.tensor(STAGES.index(stage), dtype=torch.int64),
            "targets": torch.from_numpy(targets),
            "mask": torch.from_numpy(mask),
            "sim_id": int(row["index"]),
        }
        if self.return_ezz:
            # through-thickness strain (zz) for the volume-constancy sensor:
            # tr(eps) ~ 0  =>  eps1 + eps2 ~ -ezz (verified corr 0.9996)
            # ezz_kind="global" (default, legacy): GLOBAL-frame zz component,
            # equal to the thickness strain only where the sheet is horizontal.
            # ezz_kind="thickness": FE through-thickness strain
            # eps_t = tr(E) - eps1 - eps2 (tr is frame invariant).
            st6 = arrs[f"strain_tensor_mean_{stage}"]
            if self.ezz_kind == "thickness":
                ezz = (st6[:, 0] + st6[:, 1] + st6[:, 2] - major - minor).astype(np.float32)
            else:
                ezz = st6[:, 2].astype(np.float32)
            out["ezz"] = torch.from_numpy(np.nan_to_num(ezz, nan=0.0))
        if self.return_bdist:
            # distance (in voxels, clamped to 8, scaled to [0, 1]) from each
            # voxel to the nearest invalid (no-contact) voxel; sensor I6 shows
            # errors concentrate 1.4-1.8x at these mask boundaries
            out["bdist"] = torch.from_numpy(
                boundary_distance(fam.coords, mask, clamp=8.0)
            )
        return out


def collate_varlen(batch: list[dict]) -> dict:
    """Pad variable-length voxel sets to the batch max; adds `pad_mask`."""
    n_max = max(b["latents"].shape[0] for b in batch)
    out: dict = {"sim_id": torch.tensor([b["sim_id"] for b in batch])}
    pad_mask = torch.zeros(len(batch), n_max, dtype=torch.bool)
    for j, b in enumerate(batch):
        pad_mask[j, : b["latents"].shape[0]] = True
    out["pad_mask"] = pad_mask

    for key in ("latents", "coords", "centers", "targets", "mask", "ezz", "bdist"):
        if key not in batch[0]:
            continue
        ref = batch[0][key]
        shape = (len(batch), n_max) + tuple(ref.shape[1:])
        buf = torch.zeros(shape, dtype=ref.dtype)
        for j, b in enumerate(batch):
            buf[j, : b[key].shape[0]] = b[key]
        out[key] = buf
    for key in ("theta", "stage"):
        out[key] = torch.stack([b[key] for b in batch])
    # valid loss mask = contact mask AND not padding
    out["mask"] = out["mask"] & pad_mask
    return out
