# Reproducibility audit

This document maps the supplied code release to the computational-experiment
items in the reproducibility checklist. It distinguishes evidence present in
the repository from facts that cannot be recovered from the uploaded archive.

| Checklist item | Status | Repository evidence or remaining action |
| --- | --- | --- |
| 4.2 Parameter search and selection | Partial | Final settings are fixed, but development search ranges and selection criteria were not present in the archive. Add them from experiment notes. |
| 4.3 Pre-processing code | Yes | `scripts/prepare_ds500.py`, `scripts/convert_dreamstory.py`, `scripts/extract_prompt_engineer_inputs.py`, and `scripts/input_for_SDXL_PG.py`. |
| 4.4 Code for experiments and analysis | Partial | EntityStory generation, refinement, regeneration ablation, and Obj-P are present. The six-metric evaluator and bootstrap confidence intervals are present in `metric/`; exact frozen evaluation inputs, baseline runners, and user-study statistics still need auditing. |
| 4.5 Public source with research-friendly license | Yes for this code | MIT license is included. Third-party datasets, models, and APIs retain their own terms. |
| 4.6 Comments and paper mapping | Yes | Core agent, adapter, verifier, generation, and entry-point modules contain English paper-mapping comments; README maps components to files. |
| 4.7 Random seeds | Yes | `.env.example` fixes `IMAGE_SEED=42`; generation tools use a seeded `torch.Generator`; each run records constraints in `run_config.json`. |
| 4.8 Hardware and software | Documented with one platform limitation | The recorded AutoDL instance uses Ubuntu 22.04, Python 3.12, PyTorch 2.3.0, CUDA 12.1, two 32 GB vGPUs, 24 Intel Xeon Platinum 8260 vCPUs, and 124 GB RAM. AutoDL reports only `vGPU-32GB`, so the underlying physical GPU model is not available. |
| 4.9 Metrics and motivation | Partial | All six metrics are implemented in `metric/evaluate_metrics.py`; `evaluation/object_presence.py` also provides a lightweight Obj-P evaluator. Exact reproduction requires frozen images, annotations, thresholds, and weights. |
| 4.10 Number of runs | Documented | One seeded generation is performed per target scene in the supplied pipeline. Confirm the same statement in the paper. |
| 4.11 Variation or confidence | Implementation present | `metric/evaluate_metrics.py` implements story-level bootstrap; original outputs and frozen inputs are not bundled. |
| 4.12 Statistical tests | Missing code | The archive contains no Friedman, Wilcoxon, or Holm-correction script for the user study. |
| 4.13 Final hyperparameters | Yes for EntityStory | `.env.example`, `requirements.txt`, and README list image size, steps, guidance, seed, scene limit, and refinement limit. Exact third-party baseline settings still need separate documentation. |

## Fixed EntityStory experiment settings

| Setting | Value |
| --- | --- |
| Dataset subset | First 100 sorted real stories from DS-500 |
| Target scenes | 498, with at most 8 scenes per story |
| Image generator | Playground v2.5 |
| Resolution | 1024 x 1024 |
| Denoising steps | 30 |
| Guidance scale | 3.0 |
| Seed | 42 |
| Editing backend | Qwen Image Edit Plus |
| Maximum editing rounds | 2 |
| Images per scene/run | 1 |

## Required additions before claiming full paper reproduction

1. Audit the supplied six-metric evaluator against the final paper settings and
   add the complete frozen evaluation manifest, images, weights, and raw outputs.
2. Add baseline runners or frozen commands/configurations for SDXL,
   Playground v2.5, ConsiStory, and DreamStory.
3. Preserve the supplied bootstrap settings and add the user-study analysis
   script implementing Friedman followed by pairwise Wilcoxon signed-rank
   tests with Holm correction.
4. Record the NVIDIA driver version if it is available from the original
   instance; do not invent the physical GPU model hidden by AutoDL.
5. Document all parameter values tried during development and the criterion
   used to select the final configuration.

Until those five items are supplied, the repository is suitable for releasing
the EntityStory method implementation but not for claiming end-to-end
reproduction of every numerical table in the paper.

## Import validation

Source and prompt templates were imported from the supplied Code and Data
supplement. The embedded `.env` and original submission ZIPs are excluded
from Git; `.env.example` contains blank credentials and portable paths.
The technical PDF is included. The demonstration video is omitted.
The supplied dataset copy is included under `datasets/DS500/`; see DATASET.md.
No GPU generation or paid API calls were performed during repository preparation.
