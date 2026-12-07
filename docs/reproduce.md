# Reproducing the paper

All commands run from the repository root with the data in `./data` (or
`$STRAINFLOW_DATA`), including the strain labels (see `docs/data.md`).
`--help` on any script lists its options. Runs are written to `runs/`,
aggregated tables to `results/`.

Naming: `SLAT-1` = `--features slat` (TRELLIS-1, 24 channels), `SLAT-2` =
`--features slat2` (TRELLIS-2, 128 channels), `raw` = latents zeroed (positions
only). Scripts prefixed `R_` were added for the experiments of the final paper
version (geometry-shift protocol, uncertainty, physics, ShapeNet-Car); their
docstrings refer to internal experiment ids (E3 input study, E7 distances, E8
top-view baselines, E11 ShapeNet-Car, E12 few-shot).

## Main paper

| Result | Scripts |
|---|---|
| Table 1, component ladder | anchor `02_train_s1.py`; plain flow `07_train_h2.py`; StrainFlow `09_train_h2p.py`; evaluation `09b_eval_point.py` (flow mean and anchor), `08_eval_h2.py` (with CRPS and coverage) |
| Table 2, in-distribution comparison | baselines `03_train_baseline.py --features raw --model {unet3d,fno3d,gino,mgn,pito,pito_pi,transolver,transolver_plus,gnot}`; evaluation `05_eval_test.py`; uncertainty columns `11_conformal.py`, `12_conformal_baseline.py` |
| Table 3, geometry shift | see "Geometry-shift protocol" below; top-view rows `R_2d_*.py` |
| Table 4 / Appendix J, input study | `02_train_s1.py --features {raw,rawcurv,randfam,slat,slat1_rp128,slat2,slat2_shape,slat2_tex,slat2_pca24}` on the shipped split and under the protocol; `R_eval.py` |
| Fig. 3, qualitative comparison | prediction caches `10_make_figures.py`, `18_cache_baselines.py`; layout `14_fig3_compose.py` |
| Fig. 4, forming limit diagrams | `15_fig5_compose.py --fld heinzelmann` (uses `fld_heinzelmann.py`) |
| Fig. 5, geometry shift | `26_fig_shift_data.py`, `26_fig_shift_compose.py` |
| Efficiency | `09c_timing.py`, `R_uq_timing.py` |

### Shipped split (Tables 1 and 2)

```bash
# anchors (30k steps, batch 8, lr 3e-4)
python scripts/02_train_s1.py --features slat  --run-dir runs/s1_v1
python scripts/02_train_s1.py --features slat2 --run-dir runs/v1_slat2
# plain rectified flow on the full field (Table 1, middle row)
python scripts/07_train_h2.py --features slat2 --run-dir runs/h2_slat2
# StrainFlow: residual flow on the frozen anchor
python scripts/09_train_h2p.py --features slat --anchor-ckpt runs/s1_v1/best.pt \
    --steps 60000 --batch 24 --lr 4e-4 --warmup 2000 --ema 0.9995 --run-dir runs/h2p_flow_v2
python scripts/09_train_h2p.py --features slat2 --anchor-ckpt runs/v1_slat2/best.pt \
    --steps 60000 --batch 24 --lr 4e-4 --warmup 2000 --ema 0.9995 --run-dir runs/h2p_slat2_v2
# metrics on the test split, S = 32
python scripts/09b_eval_point.py --ckpt runs/h2p_flow_v2/best.pt --split test --samples 32
python scripts/08_eval_h2.py --help
# a baseline
python scripts/03_train_baseline.py --model gnot --features raw --run-dir runs/raw_gnot
```

### Geometry-shift protocol (Table 3, Figure 5, Appendix I)

The protocol is defined in `docs/protocol.md`; the family sets are in
`data/protocol/families.json` and in `scripts/R_eval.py` (`SETS`).

```bash
H="concave_cr150_wa30 convex_cr100_br5_wa30 convex_cr100_br10_wa30 rectangular_cr30_br5_wa30 rectangular_cr30_br10_wa30"
# 1. every configuration of the grid, e.g. our SLAT-2 anchor, random PE sigma 1.0, 4k steps
python scripts/02_train_s1.py --features slat2 --regime family_holdout --holdout $H \
    --pe-type random --pe-sigma 1.0 --steps 4000 --seed 0 --run-dir runs/R_sel_ours_slat2_r10_st4k_s0
#    a baseline configuration (batch 2, equal number of training samples)
python scripts/03_train_baseline.py --model gnot --features raw --regime family_holdout --holdout $H \
    --lr 3e-4 --steps 40000 --seed 0 --run-dir runs/R_sel_gnot_lr3e-4_st40k_s0
# 2. validation and T1 evaluation of every configuration (final.pt)
python scripts/R_eval.py --run runs/R_sel_ours_slat2_r10_st4k_s0 --set V
python scripts/R_eval.py --run runs/R_sel_ours_slat2_r10_st4k_s0 --set T1
# 3. selection on V only -> results/selection.{json,md}
python scripts/R_select.py
# 4. flow on the selected anchor, sampler chosen on V
python scripts/09_train_h2p.py --features slat2 --regime family_holdout --holdout $H \
    --anchor-ckpt runs/R_sel_ours_slat2_r10_st4k_s0/final.pt --steps 4000 --run-dir runs/R_flow_ours_slat2_r10_st4k_s0
for tau in 1.0 0.7; do for eta in 0.0 0.1; do
  python scripts/R_eval.py --run runs/R_flow_ours_slat2_r10_st4k_s0 --set V --samples 16 --tau $tau --eta $eta \
      --out runs/R_flow_ours_slat2_r10_st4k_s0/eval_V_tau${tau}_eta${eta}_S16.json
done; done
python scripts/R_select_sampler.py runs/R_flow_ours_slat2_r10_st4k_s0
# 5. test sets, once, with the selected configuration / sampler (seeds 0, 1, 2)
python scripts/R_eval.py --run runs/R_sel_ours_slat2_r10_st4k_s0 --set T2
python scripts/R_eval.py --run runs/R_flow_ours_slat2_r10_st4k_s0 --set T1 --samples 32 --tau 1.0 --eta 0.1 \
    --out runs/R_flow_ours_slat2_r10_st4k_s0/eval_T1_sel_S32.json
# 6. the table -> results/ood_table.{json,md}
python scripts/R_collect.py
```

Top-view (2D) rows: `R_2d_build.py` and `R_2d_build64.py` build the height-map
images (they need the tool meshes, which are not in the data archive),
`R_2d_train.py` trains UNet2D and the diffusion models of Meyer and Mohr,
`R_2d_eval_cross.py` evaluates them on the cross dies, `R_2d_collect.py`
applies the same selection rule, `R_2d_stats.py` / `R_2d_rt64.py` give the
resolution caps quoted in Appendix I.

Figure 5: `python scripts/26_fig_shift_data.py rectangular_cr40_wa30` (GPU),
then `python scripts/26_fig_shift_compose.py`.

## Appendices

| Appendix | Scripts |
|---|---|
| A, perturbation study | `16_perturbation.py` |
| D, volume constancy, projection, guidance | `06_validate_physics.py`, `R_phys_train_lam.py`, `R_phys_train_flow.py`, `R_phys_flow_eval.py`, `R_phys_merge.py`, `R_phys_report.py`, `08_eval_h2.py --help` (guidance strength) |
| E, conformal calibration and uncertainty baselines | `11_conformal.py`, `12_conformal_baseline.py`, `R_uq_anchor_eval.py`, `R_uq_analyze.py`, `R_uq_fewshot_conformal.py`, `R_uq_report.py` |
| F, forming limit curves and zones | `fld_heinzelmann.py` (forming limit diagrams), `strainflow/eval/metrics.py` (FLC metrics) |
| G, databank and latents | `22_figA2_slat.py`, `23_figA1_databank.py` |
| H, qualitative galleries | `24_figA345_galleries.py`, `25_figA5_gallery.py`, `27_fld_gallery.py` |
| I, protocol diagnostics | distances `R_dist_compute.py`, `R_dist_report.py`, `R_dist_correlate.py`; few-shot `R_fewshot.py`; flow vs. anchor under shift `R_diag_flow_cache.py`, `R_diag_det_cache.py` |
| K, failure strata | `R_uq_analyze.py`, `R_uq_report.py` |
| L, ShapeNet-Car | `R_E11_prep_cars.py`, `R_E11_cache.py`, `R_E11_vcache.py`, `R_E11_train_car.py`, `R_E11_train_car_s.py`, `R_E11_flow_car.py`, `R_E11_flow_car_s.py`, `R_E11_transolver_official.py`, `R_E11_report.py`, `R_E11_vreport.py` |

Sharded evaluations are merged with `merge_shards.py` / `R_phys_merge.py` /
`R_eval.py --merge`.

Not reproducible from this repository alone: the encoder reconstruction table
(it needs the TRELLIS decoders and the tool meshes) and the encoding of new
geometries into latents (TRELLIS / TRELLIS.2 plus the geometric preprocessing
of the tool surfaces, which is not part of this release). The ShapeNet-Car
caches need TRELLIS encodings of the cars and, for the raw-curvature features,
the same geometric preprocessing.
