"""Baseline operators for StrainFlow comparison.

All baselines implement the same interface as StrainFieldTransformer:
    forward(latents, centers, theta, stage, pad_mask) -> (B, N, 2)
so they plug into strainflow.train.trainer_det.train unchanged and are
trained/evaluated under an identical protocol (same dataset, normalizers,
masked Huber loss, FLD metrics, step budget, seed).
"""
