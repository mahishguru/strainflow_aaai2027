"""Dataset layout discovery for the deep-drawing datasets.

All data lives under one directory, $STRAINFLOW_DATA (default: ./data at the
repository root), as unpacked from the released data archive:

    data/Trellis1_dataset/      TRELLIS-1 latents (+ labels/, not released)
    data/Trellis2_dataset/      TRELLIS-2 latents (+ labels/, not released)
    data/crossdie_rebuilt/      cross dies T2/T3, Trellis{1,2}_dataset/
    data/crossdie_scaled/       training-scale cross die T4, Trellis{1,2}_dataset/
    data/protocol/              geometry-shift protocol files (families, splits)

TRELLIS-1 layout (Trellis1_dataset/):
    <root>/input/<family>/{gaussian_curvature,mean_curvature,shape_index}_slat_encoding.npz
    <root>/input/<family>/simulations.csv
    <root>/labels/<sim_id>/<sim_id>_OP10_voxel_labels.npz

TRELLIS-2 layout (Trellis2_dataset/): same structure, encodings named
    {scalar_field}_trellis2_encoding.npz
with keys shape_latent (K,32, shared across fields) + texture_latent (K,32
per field) + latent_coords (K,3 int, canonical) + voxel_centers.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

SCALAR_FIELDS = ("gaussian_curvature", "mean_curvature", "shape_index")

# input channels per feature set (raw = zeroed slat channels, same width)
FEATURE_CHANNELS = {"slat": 24, "raw": 24, "slat2": 32 + 32 * len(SCALAR_FIELDS)}

# Input-study feature variants (strainflow/data/features.py):
# name -> base dataset kind. Loaded through the same DataRoot/dataset path.
LADDER_BASE = {
    "rawcurv": "trellis2", "randfam": "slat", "slat2_shape": "trellis2",
    "slat2_tex": "trellis2", "slat2_pca24": "trellis2", "slat1_rp128": "slat",
}
FEATURE_CHANNELS.update({
    "rawcurv": len(SCALAR_FIELDS), "randfam": 24, "slat2_shape": 32,
    "slat2_tex": 32 * len(SCALAR_FIELDS), "slat2_pca24": 24, "slat1_rp128": 128,
})
FEATURE_CHOICES = ["slat", "raw", "slat2", *LADDER_BASE]


@dataclass(frozen=True)
class DataRoot:
    root: Path
    kind: str = "slat"  # "slat" (TRELLIS-1) | "trellis2"
    # E3 ladder variant tag ("" = plain root, unchanged legacy behaviour) and
    # the run's holdout families (selects the training-only fit of PCA/stats)
    feature: str = ""
    holdout: tuple = ()

    @property
    def input_dir(self) -> Path:
        return self.root / "input"

    @property
    def labels_dir(self) -> Path:
        return self.root / "labels"

    def families(self) -> list[str]:
        return sorted(
            d.name for d in self.input_dir.iterdir() if d.is_dir()
        )

    def encoding_path(self, family: str, scalar_field: str) -> Path:
        suffix = "trellis2_encoding" if self.kind == "trellis2" else "slat_encoding"
        return self.input_dir / family / f"{scalar_field}_{suffix}.npz"

    def simulations_csv(self, family: str) -> Path:
        return self.input_dir / family / "simulations.csv"

    def label_npz(self, sim_id: int | str) -> Path:
        sim_id = str(sim_id)
        return self.labels_dir / sim_id / f"{sim_id}_OP10_voxel_labels.npz"

    def label_ply(self, sim_id: int | str) -> Path:
        sim_id = str(sim_id)
        return self.labels_dir / sim_id / f"{sim_id}_OP10_midsurface_voxels.ply"

    def label_ids(self) -> list[int]:
        """All sim ids that have a labels folder (fast scandir)."""
        out = []
        with os.scandir(self.labels_dir) as it:
            for e in it:
                if e.is_dir() and e.name.isdigit():
                    out.append(int(e.name))
        return sorted(out)


REPO_ROOT = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    """$STRAINFLOW_DATA, else <repo>/data."""
    return Path(os.environ.get("STRAINFLOW_DATA", REPO_ROOT / "data"))


def _root(sub: str) -> Path:
    cand = data_dir() / sub
    if not (cand / "input").is_dir():
        raise FileNotFoundError(
            f"{cand}/input not found. Unpack the data archive into {data_dir()} "
            "or set STRAINFLOW_DATA (see README.md).")
    return cand


def default_data_root() -> DataRoot:
    """TRELLIS-1 dataset root."""
    return DataRoot(_root("Trellis1_dataset"))


def default_data_root2() -> DataRoot:
    """TRELLIS-2 dataset root."""
    return DataRoot(_root("Trellis2_dataset"), kind="trellis2")


def data_root_for(features: str, holdout=()) -> DataRoot:
    """Data root for a feature set. `holdout` only matters for the E3 ladder
    variants with fitted transforms (rawcurv, slat2_pca24): they are fit on
    families outside (protocol holdout H + holdout). Legacy features ignore it."""
    if features in LADDER_BASE:
        from dataclasses import replace

        base = (default_data_root2() if LADDER_BASE[features] == "trellis2"
                else default_data_root())
        return replace(base, feature=features,
                       holdout=tuple(sorted(holdout or ())))
    return default_data_root2() if features == "slat2" else default_data_root()
