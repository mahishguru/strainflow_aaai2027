# StrainFlow

Code for the AAAI-27 paper

> **StrainFlow: Anchored Residual Rectified Flows on Structured Generative Latents for 3D Physics Surrogates**
> Mahish K. Guru, Christine Heinzel, Frederic E. Bock, Ayoub Rouine, Roland Aydin, Noomane Ben Khalifa.
> AAAI Conference on Artificial Intelligence (AAAI-27).

StrainFlow predicts the major and minor principal strain field of a deep-drawn
sheet-metal part from the tool geometry and the process parameters, with
per-voxel uncertainty. The tool active surface is encoded once by a **frozen
TRELLIS 3D generative encoder** (TRELLIS-1 or TRELLIS-2 structured latents);
the operator works directly on these latent tokens:

1. **Anchor**: a deterministic transformer on the latent tokens, conditioned on
   the process parameters (AdaLN-Zero).
2. **Residual rectified flow**: a conditional flow on the residual of the frozen
   anchor; its samples give the mean prediction and predictive intervals.
3. **Split-conformal calibration** of the intervals (voxel-marginal and part-level).

<p align="center">
  <img src="assets/qualitative.png" width="85%" alt="Predicted major strain, error and formability zones for StrainFlow and baselines"><br>
  <em>Predicted major strain, absolute error and formability zones on a test part.</em>
</p>
<p align="center">
  <img src="assets/fld.png" width="85%" alt="Forming limit diagrams of ground truth, StrainFlow and the best baseline"><br>
  <em>Forming limit diagrams pooled over 121 test parts.</em>
</p>
<p align="center">
  <img src="assets/geometry_shift.png" width="70%" alt="Predictions from training tools to unseen cross dies"><br>
  <em>From training tools to unseen tools (MAE in 10<sup>-3</sup>): accuracy drops sharply under geometry shift.</em>
</p>

## What is in this repository

| Path | Content |
|---|---|
| `strainflow/` | Python package: data loading, anchor and flow models, trainers, metrics, the nine raw-geometry baselines, 2D top-view baselines |
| `scripts/` | Training, evaluation, geometry-shift protocol, uncertainty, physics, ShapeNet-Car and figure scripts |
| `docs/reproduce.md` | Which script produces which table and figure of the paper, with commands |
| `docs/protocol.md` | The pre-registered geometry-shift protocol (families, selection rule, seeds) |
| `docs/data.md` | Format of the released data and of the strain labels the code expects |

## Data

The released data archive (`strainflow_aaai2027_data.zip`, attached to the
[GitHub release v1.0](https://github.com/mahishguru/strainflow_aaai2027/releases/tag/v1.0)) contains what the paper promises: the
**cached structured latents** of all tool geometries and the **splits**.

```
data/
  Trellis1_dataset/input/<family>/   TRELLIS-1 latents (3 curvature fields) + simulations.csv
  Trellis2_dataset/input/<family>/   TRELLIS-2 latents + simulations.csv
  crossdie_rebuilt/                  cross dies of the geometry-shift test sets T2, T3
  crossdie_scaled/                   training-scale cross die T4
  protocol/                          family sets of the protocol, few-shot split files
```

`simulations.csv` lists every simulation of a family with its process
parameters and its shipped `split` (train / val / test).

**Not included:** the finite-element strain labels (about 90 GB). The databank
extends the public Deep Drawing and Cutting Simulations (DDACS) dataset
(Baum et al. 2025; Heinzelmann et al. 2025) with further tool geometries. Training
and evaluation need labels in the format described in `docs/data.md`; please
contact the corresponding author about access to the label files. Tool meshes are
also not included.

Unpack the archive at the repository root, or anywhere and point to it:

```bash
unzip strainflow_aaai2027_data.zip          # creates ./data
export STRAINFLOW_DATA=/path/to/data        # optional, default ./data
```

## Installation

Tested with Python 3.10, PyTorch 2.5.1 (CUDA 12.4) on NVIDIA H100/H200 GPUs.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e .
```

`pyvista` is only needed for the 3D figure renders; `scikit-learn` and `vtk`
only for preparing ShapeNet-Car. A `Dockerfile` with the same environment is
provided:

```bash
docker build -t strainflow .
docker run --gpus all -v $PWD/data:/workspace/strainflow/data -it strainflow
```

## Quick start

All commands run from the repository root.

```bash
# 1. deterministic anchor on TRELLIS-2 latents (shipped split)
python scripts/02_train_s1.py --features slat2 --run-dir runs/anchor_slat2

# 2. anchored residual rectified flow on the frozen anchor
python scripts/09_train_h2p.py --features slat2 --anchor-ckpt runs/anchor_slat2/best.pt \
    --steps 60000 --batch 24 --lr 4e-4 --warmup 2000 --ema 0.9995 --run-dir runs/strainflow_slat2

# 3. test-split metrics of the flow mean and of its anchor (S = 32 samples)
python scripts/09b_eval_point.py --ckpt runs/strainflow_slat2/best.pt --split test --samples 32

# 4. split-conformal calibration of the flow intervals
python scripts/11_conformal.py --help
```

Every training script has a `--smoke` flag for a short end-to-end test. Use
`--features slat` for TRELLIS-1 latents and `--features raw` for the
latents-zeroed (geometry from positions only) setting. The full mapping from
paper tables and figures to scripts is in [`docs/reproduce.md`](docs/reproduce.md).

## Forming limit diagram

`scripts/fld_heinzelmann.py` implements the DP600 forming limit curve and zones
of the DDACS dataset paper (Heinzelmann et al. 2025), used for the forming limit
diagrams. The FLC metrics and the zone maps use the parametric Keeler-Brazier-type
curve in `strainflow/eval/metrics.py` and `scripts/10_make_figures.py`
(see Appendix F of the paper).

## Citation

```bibtex
@inproceedings{guru2027strainflow,
  title     = {StrainFlow: Anchored Residual Rectified Flows on Structured Generative Latents for 3D Physics Surrogates},
  author    = {Guru, Mahish K. and Heinzel, Christine and Bock, Frederic E. and Rouine, Ayoub and Aydin, Roland and Ben Khalifa, Noomane},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

Please also cite TRELLIS / TRELLIS.2 for the encoders and the DDACS dataset
(Baum et al. 2025; Heinzelmann et al. 2025) for the simulation data.

## Acknowledgments

This study was funded by the Deutsche Forschungsgemeinschaft (DFG, German
Research Foundation), project number 520204466, as part of the Priority
Programme SPP 2422. M. K. Guru acknowledges support through an Add-on
Fellowship of the Joachim Herz Foundation.

## License

Code: MIT License (see `LICENSE`); ported baseline code keeps its upstream
license (see `THIRD_PARTY_NOTICES.md`). Data archive: CC BY 4.0 (see
`DATA_LICENSE` in the archive).
