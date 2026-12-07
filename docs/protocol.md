# Geometry-shift protocol

The selection rule and the test sets were fixed before any model was evaluated
on a test set, and are the same for every model. The protocol measures
generalization to tool geometries that never influenced training or model
selection.

## Families

| Set | Families | Role |
|---|---|---|
| Training | the 13 remaining families of the databank, shipped train split | training, identical for every model |
| V | `convex_cr100_br5_wa30`, `convex_cr100_br10_wa30`, `rectangular_cr30_br5_wa30`, `rectangular_cr30_br10_wa30` | model selection only, held out from training as two sibling pairs |
| T1 | `concave_cr150_wa30` (all 5,346 simulations) | test, held-out concave family |
| T2 | `cross_cr8_wa0` + `cross_rect_cr8_wa0` (500 simulations) | test, cross die with die corner radius 8 mm |
| T3 | `cross_cr12_wa0` + `cross_rect_cr12_wa0` (500 simulations) | test, cross die with die corner radius 12 mm |
| T4 | `cross_scaled_nonuniform_cr9.6_wa0` (500 simulations) | test, cross die at training scale (Appendix I) |

T2 and T3 each pool a cross-shaped and a rectangular blank on the same die; the
blank outline is not a model input. The cross-die input surface follows the
training definition: the die mid-surface clipped at the punch stroke, joined to
the punch-face mid-surface where the die is open, as one consistently oriented
sheet. The file `data/protocol/families.json` lists all sets.

## Selection rule

- Each model gets 9 configurations.
  - Ours: positional encoding in {random Fourier sigma 1.0, random sigma 2.0,
    axis-aligned 6 frequencies} x steps {4k, 10k, 30k} at batch 8.
  - Baselines: lr in {1e-4, 3e-4, 1e-3} x steps {16k, 40k, 120k} at batch 2
    (the same number of training samples as ours: 32k / 80k / 240k).
  - GINO, MeshGraphNets, PITO, PITO-PI: steps only, lr 3e-4 (3 configurations).
- Checkpoint: `final.pt`. Score: mean hotspot IoU over the two V sibling pairs
  (each pair weighted by simulations); tie-break: eps1 MAE.
- Flow: trained on the selected anchor (4k steps); sampler chosen on V from
  tau in {1.0, 0.7} x eta in {0, 0.1} at S = 16.
- The selected configuration of each model is retrained with seeds 1 and 2 and
  evaluated once on T1, T2, T3 (and T4); tables report mean and standard
  deviation over the three seeds (rows marked with a dagger in the paper have
  one seed).
- All configurations are also evaluated on T1 and reported as the
  test-selected ("oracle") number, so the selection gap of every model is visible.

Implementation: `scripts/R_eval.py` (evaluation), `scripts/R_select.py`
(configuration selection), `scripts/R_select_sampler.py` (flow sampler),
`scripts/R_collect.py` (table).

## Few-shot adaptation (Appendix I)

Shots k in {0, 16, 64, 256} labelled simulations of the target geometry, two
independent draws (seeds 0, 1). Evaluation on simulations disjoint from all
shots: on T1, 1,000 fixed simulations; on T2 and T3, 244 simulations drawn with
`numpy.random.default_rng(1234)` from the id-sorted pooled simulations, the other
256 forming the shot pool (`data/protocol/crossdie_splits/T{2,3}.json`, with
SHA-1 checksums of the evaluation ids). Two modes: input layer only, and full
fine-tuning; 300 steps, AdamW, lr 1e-4, for every model. Implementation:
`scripts/R_fewshot.py`.
