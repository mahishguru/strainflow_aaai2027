# Baseline implementations

Re-implementations of the raw-geometry baselines of the paper (Table 2 and the
geometry-shift table), adapted to the deep-drawing strain-operator task. All
are pure `torch` (+ `scipy` for neighbourhood queries). This file records the
architectural choices and the deviations from the source papers.

## Task and shared interface

All models solve the same operator-learning problem:

- **Input**: per-part sparse voxel tokens on the 64^3 TRELLIS grid (about
  5.6k occupied mid-surface voxels per tool), process parameters
  theta = (blank-holder force, sheet thickness, material scaling factor,
  friction coefficient), z-normalized. Baselines consume raw geometry (voxel
  positions and occupancy; the latent channels are zeroed, `--features raw`).
- **Output**: per-voxel major and minor principal strain (eps1, eps2).
- **Interface**: `forward(latents (B,N,C), centers (B,N,3), theta (B,4),
  stage (B,), pad_mask (B,N)) -> (B,N,2)`. Trainer, loss, metrics and
  evaluation code are shared with StrainFlow.

## Training protocol (shipped split)

| Setting | Value |
|---|---|
| Steps | 30,000 |
| Optimizer | AdamW, lr 3e-4, weight decay 0.01 |
| Schedule | linear warmup 1,000 steps, cosine decay |
| Loss | masked Huber in per-channel normalized target space |
| Precision | bf16 autocast, grad clip 1.0 |
| Batch size | 2 (baselines), 8 (StrainFlow anchor) |
| Split | shipped train/val/test (31,086 / 3,246 / 3,247 simulations), 18 families |
| Model selection | best validation hotspot IoU |
| Seed | 0 |

The geometry-shift protocol uses its own grid of learning rates and step
counts at an equal number of training samples (docs/protocol.md).

## Grid adapter (used by UNet3D, FNO3D, PITO)

Grid-based models operate on the dense volume. `grid.py` provides a lossless
sparse-dense adapter, verified bitwise:

- Voxel indices recovered exactly from centers: `i = round((c + 0.5) * 64 - 0.5)`
  (center convention `c = (i + 0.5)/64 - 0.5`, verified in `tests/test_join.py`).
- Dense input: 30 channels = 24 SLAT (scattered, zero elsewhere)
  + 1 occupancy + 4 theta + 1 stage (broadcast constant).
- Output gathered back at the occupied voxels only; loss and metrics are
  masked to valid voxels, so empty space is never supervised.
- Audited: round trip bitwise exact, scatter collision-free (each voxel maps
  to a unique cell), occupancy sums to N, conditioning broadcast correct.

## Models

### 1. 3D U-Net (Cicek et al., MICCAI 2016, arXiv:1606.06650)

`unet3d.py`, 5.6M parameters, dense 64^3 adapter.

- Faithful 4-level encoder-decoder: channels 32-64-128-256, two 3x3x3 convs
  per block, max-pool down, transposed-conv up, skip concatenations.
- Deviations: (a) BatchNorm replaced by GroupNorm(8) because training runs at
  batch 2 on one GPU, where BatchNorm statistics degenerate; (b) segmentation
  head replaced by a zero-initialized 1x1x1 regression head (30 -> 2 channels).

### 2. FNO-3D (Li et al., ICLR 2021, arXiv:2010.08895)

`fno3d.py`, 15.9M parameters, dense adapter.

- Standard FNO: 1x1x1 lifting conv -> 4 x (SpectralConv3d + pointwise conv
  skip, GELU) -> two-layer projection head (zero-initialized).
- `SpectralConv3d` matches the reference repo (`SpectralConv3d_fast`):
  complex weights on the 4 corner blocks of the (kx, ky) plane x low kz
  rfft half-spectrum; modes=12, width=24.
- Implementation note: input is cast to fp32 around `rfftn`/`irfftn` (cuFFT
  does not support bf16) and cast back, so the layer is autocast-safe.

### 3. MeshGraphNets (Pfaff et al., ICLR 2021, arXiv:2010.03409)

`mgn.py`, 1.6M parameters, native point-cloud (no grid adapter).

- Faithful encode-process-decode: node/edge encoders (2-layer MLPs + LayerNorm),
  10 message-passing blocks (edge MLP + node MLP, residual connections,
  sum aggregation via `index_add`), zero-initialized decoder. dim=128.
- Graph: k-NN (k=8) over voxel centers, cKDTree; edge features (dx, |dx|).
  Graphs are cached per geometry family (all sims of a family share bitwise
  identical centers; cache keys verified collision-free across families).
- Node features: 24 SLAT channels + 4 theta + stage = 29 (conditioning
  broadcast to every node).
- Deviations, both forced by the task:
  (a) single edge set instead of mesh/world duality (we have one static point
  cloud, no contact dynamics); (b) no autoregressive rollout (the target is a
  steady strain field, not a trajectory), so the model is applied once,
  matching every other baseline.
- Audit: degree exactly 8 per node, no self-loops, min edge length = 1 voxel.

### 4. GINO (Li et al., NeurIPS 2023: Geometry-Informed Neural Operator)

`gino.py`, 8.5M parameters, native point-cloud.

- Faithful GNO -> FNO -> GNO composition: input kernel-integral transform
  (point cloud -> 32^3 regular latent grid), FNO core (modes=8, width=32,
  grid coordinates appended as 3 geometry channels), output kernel-integral
  transform (latent grid -> query points = the input voxels), MLP head.
- GNO layers compute v(y) = mean over x in N(y) of MLP(y - x) f(x) with ball
  neighborhoods of radius 2.5 latent-grid cells (cKDTree ball query, cached
  per family, `index_add` mean aggregation).
- Deviation: GINO's signed-distance-function input degenerates on our data
  (all points lie ON the midsurface, SDF = 0 everywhere), so the latent grid
  receives aggregated SLAT features + occupancy instead of SDF samples.
- Audit: 100% of output points receive messages (min neighborhood 21, mean 66);
  ~19% of latent cells are hit, as expected for a thin shell, with the FNO
  core providing global propagation.
- Note: GINO's validation curve was still improving at
  the 30k-step budget (IoU 0.74 at 2k -> 0.91 at 28k, no plateau). Under the
  equal-budget protocol it ranks last; with a longer schedule it would likely
  narrow the gap.

### 5. PITO (Guo et al., Acta Mech. Sin. 2026; github Gzh-sustech/PITO)

`pito.py`, 7.9M parameters, dense adapter. Two variants.

- 3D ViT operator: 4^3 patch embedding (Conv3d stride 4) -> 4096 tokens,
  dim 256, depth 8, heads 8, pre-norm transformer encoder, learned positional
  embedding, zero-initialized linear unpatch (dim -> 2 * 4^3 per token).
- `pito`: their architecture with our data loss.
- `pito_pi`: physics-informed variant. Their LES-equation residual does not
  transfer to steady-state forming, so we use the metal-forming analogue:
  volume-constancy residual lambda * mean_masked |eps1 + eps2 + eps_zz| with
  lambda = 0.1, using the FEM eps_zz label (plastic incompressibility,
  trace(eps) = 0).

### 6. Transolver, Transolver++, GNOT

`transolver.py`, `transolver_plus.py`, `gnot.py`: point-cloud transformers on
the voxel tokens (physics-attention slices for Transolver / Transolver++, the
latter with and without Gumbel-softmax slice assignment; heterogeneous
normalized attention for GNOT), conditioned on theta like the other models.
The Transolver port was checked against the official ShapeNet-Car recipe
(`scripts/R_E11_transolver_official.py`).

## Reproduction

```bash
# train one baseline on the shipped split
python scripts/03_train_baseline.py --model unet3d --features raw --run-dir runs/raw_unet3d
# smoke test
python scripts/03_train_baseline.py --model gino --features raw --smoke
# evaluate trained models on the shipped test split
python scripts/05_eval_test.py --help
```
