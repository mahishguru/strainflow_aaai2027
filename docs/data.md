# Data format

## Released archive (`strainflow_aaai2027_data.zip`)

```
data/
  Trellis1_dataset/input/<family>/
      {gaussian_curvature,mean_curvature,shape_index}_slat_encoding.npz
      simulations.csv
  Trellis2_dataset/input/<family>/
      {gaussian_curvature,mean_curvature,shape_index}_trellis2_encoding.npz
      simulations.csv
  crossdie_rebuilt/Trellis{1,2}_dataset/input/<family>/   T2, T3 (4 families)
  crossdie_scaled/Trellis{1,2}_dataset/input/<family>/    T4 (1 family)
  protocol/families.json                                   family sets of docs/protocol.md
  protocol/crossdie_splits/T{2,3}.json                     few-shot evaluation ids
```

18 tool families of the databank (6 concave, 6 convex, 6 rectangular die
shapes) plus 5 cross-die families. One family = one tool geometry; all
simulations of a family share the same latents and differ in the process
parameters.

Every tool surface was encoded three times, with one of three curvature
descriptors (Gaussian curvature, mean curvature, shape index) as the surface
field. The encoders are frozen TRELLIS (TRELLIS-1) and TRELLIS.2 (TRELLIS-2).

### TRELLIS-1 files (`*_slat_encoding.npz`)

| Key | Shape | Content |
|---|---|---|
| `latent` | (K, 8) float32 | structured latent of each active voxel for this descriptor |
| `voxel_centers` | (K, 3) float32 | voxel centres in the normalized unit cube, `c = (i + 0.5) / 64 - 0.5` |

The model input concatenates the three descriptors: 3 x 8 = 24 channels.

### TRELLIS-2 files (`*_trellis2_encoding.npz`)

| Key | Shape | Content |
|---|---|---|
| `shape_latent` | (K, 32) float32 | shape latent (identical for the three descriptors) |
| `texture_latent` | (K, 32) float32 | texture latent of this descriptor |
| `latent_coords` | (K, 3) int16 | integer voxel coordinates on the 64^3 grid |
| `voxel_centers` | (K, 3) float32 | voxel centres in the normalized unit cube |
| `scalar`, `scalar_<descriptor>` | (K,) float32 | the descriptor value at each voxel (raw-curvature input of the input study) |
| `scalar_name` | () str | descriptor name |
| `resolution` | () int32 | encoder resolution |
| `normalization_center`, `normalization_scale` | (3,), () float32 | normalization of the tool coordinates (mm) to the unit cube |

Model input: shape latent + 3 texture latents = 128 channels.

### `simulations.csv`

| Column | Content |
|---|---|
| `index` | simulation id (names the label folder) |
| `blankholder_force` | N |
| `sheet_metal_thickness` | mm |
| `material_scaling_factor` | material scaling factor (dimensionless) |
| `friction_coefficient` | friction coefficient |
| `split` | shipped split: `train`, `val`, `test` (ignored for the cross dies) |

## Strain labels (not in the archive)

Training and evaluation read one label file per simulation from

```
data/Trellis{1,2}_dataset/labels/<index>/<index>_OP10_voxel_labels.npz
```

(one labels folder per encoding). The voxels are the active voxels
of the tool encoding, in the same order (`voxel_centers` identical to the
encoding). The code reads:

| Key | Shape | Content |
|---|---|---|
| `voxel_centers` | (K, 3) float32 | must equal the encoding's `voxel_centers` |
| `major_strain_<stage>` | (K,) float32 | major principal true strain eps1 |
| `minor_strain_<stage>` | (K,) float32 | minor principal true strain eps2 |
| `strain_tensor_mean_<stage>` | (K, 6) float32 | mean strain tensor, components xx, yy, zz, xy, yz, zx |
| `stress_tensor_mean_<stage>` | (K, 6) float32 | mean stress tensor (physics analyses only) |

`<stage>` is `beforeSB` (end of drawing, before springback; the target of the
paper) or `afterSB`. The label of a voxel is the mean over the blank
mid-surface elements assigned to it (nearest active voxel). Voxels not reached
by the blank are NaN and are masked out of the loss and all metrics.

The databank extends the public DDACS dataset (Baum et al. 2025; Heinzelmann
et al. 2025) with further tool geometries simulated with the same pipeline.
The label files are not distributed with this release; contact the
corresponding author.
