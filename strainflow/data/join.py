"""Voxel correspondence between SLAT input latents and label voxel grids.

Inputs (per family): slat_encoding.npz with per-voxel `positions` (on the
64^3 TRELLIS grid, either integer indices or normalized coordinates) and
`latent` features.

Labels (per sim): voxel_labels.npz with float `voxel_centers` (N, 3) in some
world/normalized coordinate frame, generally a slightly different voxel set
(e.g. 5652 input vs 5588 label voxels).

Strategy: quantize both point sets onto a common integer grid, then search a
small integer offset that maximizes the intersection. This is deliberately
assumption-light; the sanity script reports what the data actually looks like
and the resulting join quality.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRID = 64


def load_npz_arrays(path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def find_key(keys, *needles: str) -> str:
    """Find the unique key containing all needles (case-insensitive)."""
    hits = [k for k in keys if all(n.lower() in k.lower() for n in needles)]
    if len(hits) != 1:
        raise KeyError(f"needles={needles} matched {hits} in {list(keys)}")
    return hits[0]


def positions_to_indices(pos: np.ndarray, grid: int = GRID) -> np.ndarray:
    """Convert SLAT `positions` to integer grid indices.

    Handles: already-integer indices; normalized coords in [0, 1);
    normalized voxel centers ((i + 0.5) / grid).
    """
    pos = np.asarray(pos)
    if np.issubdtype(pos.dtype, np.integer):
        return pos.astype(np.int64)
    if np.allclose(pos, np.round(pos)):
        return np.round(pos).astype(np.int64)
    lo, hi = float(pos.min()), float(pos.max())
    if lo >= 0.0 and hi <= 1.0:
        idx = np.floor(pos * grid).astype(np.int64)
        return np.clip(idx, 0, grid - 1)
    if lo >= -0.5 - 1e-6 and hi <= 0.5 + 1e-6:
        idx = np.floor((pos + 0.5) * grid).astype(np.int64)
        return np.clip(idx, 0, grid - 1)
    raise ValueError(
        f"Unrecognized positions frame: dtype={pos.dtype} min={lo} max={hi}"
    )


def infer_pitch(centers: np.ndarray) -> np.ndarray:
    """Infer voxel pitch per axis from unique-coordinate spacing."""
    pitch = np.empty(3)
    for a in range(3):
        u = np.unique(centers[:, a])
        d = np.diff(u)
        d = d[d > 1e-9]
        if d.size == 0:
            pitch[a] = np.nan
        else:
            pitch[a] = np.min(d)
    # A degenerate axis (single plane) inherits the median pitch of the others.
    med = np.nanmedian(pitch)
    pitch[np.isnan(pitch)] = med
    return pitch


def centers_to_indices(centers: np.ndarray, pitch: np.ndarray | None = None):
    """Quantize float voxel centers onto their own integer lattice.

    Returns (indices, pitch, origin); indices start at 0 per axis.
    """
    centers = np.asarray(centers, dtype=np.float64)
    if pitch is None:
        pitch = infer_pitch(centers)
    origin = centers.min(axis=0)
    idx = np.round((centers - origin) / pitch).astype(np.int64)
    return idx, pitch, origin


def _to_set(idx: np.ndarray) -> set[tuple[int, int, int]]:
    return set(map(tuple, idx.tolist()))


@dataclass
class JoinResult:
    offset: tuple[int, int, int]
    n_input: int
    n_label: int
    n_match: int
    input_only: int
    label_only: int
    # input_perm[j] = row in the input arrays for matched label row j
    label_rows: np.ndarray
    input_rows: np.ndarray

    @property
    def match_frac_label(self) -> float:
        return self.n_match / max(self.n_label, 1)

    @property
    def match_frac_input(self) -> float:
        return self.n_match / max(self.n_input, 1)


def join_by_offset_search(
    input_idx: np.ndarray,
    label_idx: np.ndarray,
    search: int = 3,
) -> JoinResult:
    """Find integer offset o such that (label_idx + o) best matches input_idx.

    The search is centered on the offset aligning the two bounding-box minima.
    """
    input_set = _to_set(input_idx)
    base = input_idx.min(axis=0) - label_idx.min(axis=0)

    best = None
    for dx in range(-search, search + 1):
        for dy in range(-search, search + 1):
            for dz in range(-search, search + 1):
                o = base + np.array([dx, dy, dz])
                shifted = label_idx + o
                n = sum(1 for t in map(tuple, shifted.tolist()) if t in input_set)
                if best is None or n > best[0]:
                    best = (n, tuple(int(v) for v in o))
    n_match, offset = best

    # Build row-level correspondence for the best offset.
    input_lut = {t: i for i, t in enumerate(map(tuple, input_idx.tolist()))}
    shifted = label_idx + np.array(offset)
    label_rows, input_rows = [], []
    for j, t in enumerate(map(tuple, shifted.tolist())):
        i = input_lut.get(t)
        if i is not None:
            label_rows.append(j)
            input_rows.append(i)

    return JoinResult(
        offset=offset,
        n_input=len(input_idx),
        n_label=len(label_idx),
        n_match=n_match,
        input_only=len(input_idx) - n_match,
        label_only=len(label_idx) - n_match,
        label_rows=np.asarray(label_rows, dtype=np.int64),
        input_rows=np.asarray(input_rows, dtype=np.int64),
    )
