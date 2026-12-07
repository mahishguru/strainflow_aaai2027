"""Tests for input<->label voxel correspondence.

Verified ground truth (Jul 11 sanity run): input encoding `voxel_centers`
and label `voxel_centers` are BITWISE IDENTICAL per family (same voxels,
same row order). The join is the identity; only NaN masking is needed.
These tests guard that invariant against future data drops.
"""

import numpy as np
import pandas as pd
import pytest

from strainflow.data.join import (
    centers_to_indices,
    join_by_offset_search,
    load_npz_arrays,
)
from strainflow.data.paths import SCALAR_FIELDS, default_data_root

try:
    DR = default_data_root()
    HAVE_DATA = DR.labels_dir.is_dir()
except FileNotFoundError:
    HAVE_DATA = False

needs_data = pytest.mark.skipif(not HAVE_DATA, reason="data with labels not found (see docs/data.md)")


def test_offset_search_synthetic():
    rng = np.random.default_rng(0)
    inp = rng.integers(0, 64, size=(500, 3))
    inp = np.unique(inp, axis=0)
    lab = inp[:-7] - np.array([0, 0, 27])  # subset, shifted
    res = join_by_offset_search(inp, lab)
    assert res.offset == (0, 0, 27)
    assert res.n_match == len(lab)
    assert np.array_equal(lab[res.label_rows] + res.offset, inp[res.input_rows])


@needs_data
@pytest.mark.parametrize("family", ["concave_cr50_wa10", "rectangular_cr40_wa30"])
def test_input_label_centers_identical(family):
    enc = load_npz_arrays(DR.encoding_path(family, "shape_index"))
    df = pd.read_csv(DR.simulations_csv(family))
    for sim_id in df["index"].iloc[[0, len(df) // 2]]:
        lab = load_npz_arrays(DR.label_npz(sim_id))
        assert np.array_equal(enc["voxel_centers"], lab["voxel_centers"]), (
            f"{family}/{sim_id}: voxel_centers differ from encoding — "
            "identity join invariant broken"
        )


@needs_data
def test_positions_identical_across_scalar_fields():
    for family in DR.families():
        ref = load_npz_arrays(DR.encoding_path(family, SCALAR_FIELDS[0]))["voxel_centers"]
        for sf in SCALAR_FIELDS[1:]:
            p = load_npz_arrays(DR.encoding_path(family, sf))["voxel_centers"]
            assert np.array_equal(ref, p), f"{family}/{sf}: positions differ"


@needs_data
def test_centers_quantize_to_64_grid():
    enc = load_npz_arrays(DR.encoding_path("concave_cr50_wa10", "shape_index"))
    idx, pitch, _ = centers_to_indices(enc["voxel_centers"])
    assert np.allclose(pitch, 1.0 / 64.0)
    assert idx.min() >= 0 and idx.max() <= 63
    assert len(np.unique(idx, axis=0)) == len(idx)  # no duplicate voxels


@needs_data
def test_nan_mask_consistent_across_channels():
    """Within a stage, all label channels share the same NaN mask (contact mask)."""
    df = pd.read_csv(DR.simulations_csv("concave_cr50_wa10"))
    lab = load_npz_arrays(DR.label_npz(df["index"].iloc[0]))
    for stage in ("beforeSB", "afterSB"):
        ref = np.isnan(lab[f"major_strain_{stage}"])
        for k in (f"minor_strain_{stage}", f"von_mises_{stage}"):
            assert np.array_equal(ref, np.isnan(lab[k]))
        tens = np.isnan(lab[f"strain_tensor_mean_{stage}"])
        assert np.array_equal(ref, tens.any(axis=1))
        assert np.array_equal(ref, tens.all(axis=1))


@needs_data
def test_mask_matches_generator_contract():
    """labels_generator contract: NaN mask == (triangle_count == 0), PER
    STAGE (masks may differ between beforeSB and afterSB)."""
    df = pd.read_csv(DR.simulations_csv("concave_cr50_wa10"))
    lab = load_npz_arrays(DR.label_npz(df["index"].iloc[0]))
    for stage in ("beforeSB", "afterSB"):
        nanmask = np.isnan(lab[f"major_strain_{stage}"])
        assert np.array_equal(nanmask, lab[f"triangle_count_{stage}"] == 0)


@needs_data
def test_volume_constancy_holds_in_labels():
    """Plastic volume constancy: |trace(eps)| << |eps_xx| on valid voxels.
    Validates the physics-loss assumption on real data."""
    df = pd.read_csv(DR.simulations_csv("concave_cr50_wa10"))
    lab = load_npz_arrays(DR.label_npz(df["index"].iloc[0]))
    tc = lab["triangle_count_beforeSB"] > 0
    s = lab["strain_tensor_mean_beforeSB"][tc]
    trace = np.abs(s[:, :3].sum(axis=1))
    assert np.quantile(trace, 0.95) < 0.01
    assert trace.mean() < 0.1 * np.abs(s[:, 0]).mean()
