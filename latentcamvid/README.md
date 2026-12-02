# LatentCamVid changes to E.T. (DIRECTOR)

Base: robincourant/DIRECTOR @ 63fa652.

- `src/train.py`, `src/training/diffuser.py`, `utils/visualization.py` hold our small training and visualisation fixes.
- `configs/dataset/standardization/*.yaml` hold the standardisation stats for our corpora:
  - d200s91
  - v5fallv2
  - v6fullvlm
  - v6onlyvlm with the A, B, Abox and Bbox variants, plus the `_ss` scene-scale ones
- `latentcamvid/r937`: the E.T. retraining scripts, copied from LatentCamVid tmp/r937.
- `latentcamvid/r938`: the E.T. retraining scripts, copied from LatentCamVid tmp/r938. The SOTA table row "E.T. CineSync A+OBB ss300" = `et_v6only_staticA_obb12_ss_e300` last.ckpt.

The scripts expect the LatentCamVid repo and the CineSync data next to this repo, under the absolute paths they hardcode.
