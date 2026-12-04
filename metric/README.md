# EntityStory Metric Evaluation

This directory contains the evaluation pipeline used to measure text--image
alignment, cross-scene entity consistency, required-entity presence, entity
completeness, and image aesthetics for EntityStory and its baselines.

The evaluator is manifest-driven. Every method is evaluated with the same scene
captions and entity annotations. This design keeps the target scenes and metric
inputs explicit and prevents image-directory ordering from changing the
evaluation.

## Metrics

| Metric | Description |
| --- | --- |
| `CLIP-T` | Cosine similarity between the scene caption and generated image, computed with CLIP ViT-B/16. |
| `Main-DS` | Cross-scene visual consistency of recurring main characters. Required entities are detected with Grounding DINO, cropped with a 10% margin, and compared with DreamSim. |
| `Supp-DS` | The same consistency measurement for supporting characters. |
| `Obj-P` | Fraction of required objects detected in a scene. Scenes with no required object do not contribute to this metric. |
| `Entity-Comp` | Fraction of all required main characters, supporting characters, and objects detected in a scene. |
| `AES` | Image aesthetic score produced by the LAION aesthetic predictor with an OpenCLIP ViT-L/14 image encoder. |

For DS, all unordered pairs of scenes in which an entity is expected are
evaluated. If both method images are available but the entity is not detected
in either image, that pair receives a score of zero. This prevents detector
failures from artificially increasing consistency.

The final reported scores use the following aggregation:

1. Compute image-, entity-, and scene-level measurements.
2. Aggregate measurements within each story.
3. Macro-average the story-level scores across the dataset.

The 95% confidence intervals are estimated by bootstrapping story-level scores
with 2,000 repetitions and seed `2027` by default.

## Repository Layout

```text
metric/
├── evaluate_metrics.py
├── build_single_ablation_manifest.py
├── build_ablation_metric_manifest.py
├── extract_ablation_datasets.py
├── evaluation/
│   └── manifest.json
├── data/
│   └── evaluation_images/
├── weights/
│   └── sac+logos+ava1-l14-linearMSE.pth
└── results/
```

`evaluation/manifest.json` contains the fixed captions and entity annotations
used by the evaluator. Reusing its annotations for an ablation does not modify
the baseline manifest, baseline images, or baseline results. Each new
experiment should use a new manifest filename and a new result directory.

## Environment Setup

Python 3.10 or 3.11 and a CUDA-capable PyTorch installation are recommended.
Install PyTorch using the command appropriate for the CUDA version on the
machine, then install the remaining packages:

```bash
pip install numpy pillow scipy tqdm transformers safetensors \
  open_clip_torch dreamsim
```

The evaluator downloads the following pretrained models on first use unless
they are already cached:

- `openai/clip-vit-base-patch16`
- `IDEA-Research/grounding-dino-tiny`
- the default pretrained DreamSim model
- OpenCLIP ViT-L/14 with OpenAI weights

Place the aesthetic predictor checkpoint at:

```text
weights/sac+logos+ava1-l14-linearMSE.pth
```

Use `--cache-dir PATH` to place downloaded model files in a specific directory.

## Manifest Format

The manifest uses schema version 1. Relative image paths are resolved from the
directory containing the manifest.

```json
{
  "schema_version": 1,
  "methods": ["playground", "entitystory"],
  "stories": [
    {
      "story_id": "3212_short-stories-by-J-Goethe",
      "scenes": [
        {
          "scene_id": "S1",
          "caption": "The fixed scene description used for evaluation.",
          "images": {
            "playground": "../data/evaluation_images/playground/3212_short-stories-by-J-Goethe__S1.png",
            "entitystory": "../data/evaluation_images/entitystory/3212_short-stories-by-J-Goethe__S1.png"
          },
          "entities": [
            {
              "entity_id": "young_man",
              "role": "main",
              "query": "a young man in dark clothing"
            },
            {
              "entity_id": "letter",
              "role": "object",
              "query": "a handwritten letter"
            }
          ]
        }
      ]
    }
  ]
}
```

Required constraints:

- `schema_version` must be `1`.
- `methods` must contain unique method names.
- Each `(story_id, scene_id)` pair must be unique.
- Every scene requires a non-empty `caption` and at least one entity.
- Every entity requires a unique `entity_id`, a `query`, and one of the roles
  `main`, `support`, or `object`.
- By default, every scene must have one valid image for every listed method.
- Metric-ready flat image names follow `story_id__scene_id.png` (or JPG, JPEG,
  or WebP) when using the manifest-building scripts.

## Validate Before Evaluation

Always validate a manifest before loading the metric models:

```bash
python evaluate_metrics.py \
  --manifest evaluation/manifest.json \
  --output results/validation \
  --validate-only
```

On Windows PowerShell:

```powershell
python evaluate_metrics.py `
  --manifest "evaluation\manifest.json" `
  --output "results\validation" `
  --validate-only
```

Before a formal run, verify that every method reports the intended number of
available images. For the full EntityStory evaluation, the expected target set
is 498 scenes.

## Run the Full Evaluation

```bash
python evaluate_metrics.py \
  --manifest evaluation/manifest.json \
  --output results/full_metrics \
  --device cuda \
  --aes-checkpoint weights/sac+logos+ava1-l14-linearMSE.pth
```

Windows PowerShell:

```powershell
python evaluate_metrics.py `
  --manifest "evaluation\manifest.json" `
  --output "results\full_metrics" `
  --device cuda `
  --aes-checkpoint "weights\sac+logos+ava1-l14-linearMSE.pth"
```

To calculate only selected metrics, pass their command-line names:

```bash
python evaluate_metrics.py \
  --manifest evaluation/manifest.json \
  --output results/clip_and_aes \
  --device cuda \
  --metrics clip_t aes \
  --aes-checkpoint weights/sac+logos+ava1-l14-linearMSE.pth
```

Valid names are `clip_t`, `main_ds`, `supp_ds`, `obj_p`, `entity_comp`, and
`aes`.

## Evaluate a Single Ablation Dataset

An image directory alone is insufficient for the complete evaluation because
CLIP-T requires captions and the entity-aware metrics require fixed entity
annotations. `build_single_ablation_manifest.py` copies only those annotations
from the evaluation manifest, replaces the image mapping with the new ablation
dataset, and writes a separate JSON file. It does not alter the source manifest.

For the 498-scene regeneration dataset:

```powershell
python build_single_ablation_manifest.py `
  --dataset "data\evaluation_images\ablation_second_earliest" `
  --base-manifest "evaluation\manifest.json" `
  --output "data\ablation_manifest.json" `
  --method "ablation_second_earliest" `
  --scene-policy dataset-intersection
```

Validate and evaluate it in a new output directory:

```powershell
python evaluate_metrics.py `
  --manifest "data\ablation_manifest.json" `
  --output "results\ablation_validation" `
  --validate-only

python evaluate_metrics.py `
  --manifest "data\ablation_manifest.json" `
  --output "results\ablation_second_metrics" `
  --device cuda `
  --aes-checkpoint "weights\sac+logos+ava1-l14-linearMSE.pth"
```

Use `--scene-policy exact` when the new dataset must cover every annotated
scene. Use `dataset-intersection` only when evaluating an intentionally defined
subset. Images that do not match any annotated scene always cause an error.

## Build Initial and Regeneration Checkpoints

`extract_ablation_datasets.py` reads timestamped images from
`<story_id>/<S#>/`, selects the earliest and second-earliest images, and creates
two flat metric-ready directories:

```powershell
python extract_ablation_datasets.py `
  --source "data\ablation" `
  --output-root "data\evaluation_images" `
  --missing-second use-earliest `
  --overwrite
```

When a scene has only one timestamped image, `--missing-second use-earliest`
uses it for both checkpoints. This is appropriate only when the single image
means that refinement was not triggered. The script writes
`ablation_selection_manifest.csv` so every selection can be audited.

To evaluate both extracted datasets in one run, build a two-method manifest:

```powershell
python build_ablation_metric_manifest.py `
  --base-manifest "evaluation\manifest.json" `
  --evaluation-images "data\evaluation_images" `
  --output "data\two_checkpoint_ablation_manifest.json"
```

`build_ablation_metric_manifest.py` requires both method directories to cover
every scene in the source manifest exactly.

## Two-Round Editing Analysis

The `edit_first_of_two` dataset contains only scenes that ultimately underwent
two edit rounds. Its manifest can be generated as follows:

```powershell
python build_single_ablation_manifest.py `
  --dataset "data\evaluation_images\edit_first_of_two" `
  --base-manifest "evaluation\manifest.json" `
  --output "data\edit_first_of_two_manifest.json" `
  --method "edit_first_of_two" `
  --scene-policy dataset-intersection
```

This subset must not be compared directly with a 498-scene full-system result.
For a valid estimate of the second edit round's contribution, evaluate the
first-edit and final-edit images on exactly the same scene subset and report a
paired comparison. In the current experiment, `edit_first_of_two` contains 331
scenes, whereas the complete evaluation contains 498 scenes.

## Output Files

Each complete run writes:

| File | Contents |
| --- | --- |
| `paper_table.csv` | Final method-level scores and coverage counts used to populate a paper table. |
| `summary_with_ci.csv` | Metric means, 95% confidence intervals, story counts, and valid DS pair counts. |
| `story_metrics.csv` | Story-level scores used in the dataset macro-average. |
| `scene_metrics.csv` | Per-image CLIP-T, Obj-P, Entity-Comp, and AES values. |
| `detections.csv` | Grounding DINO detection decisions, scores, bounding boxes, and crop paths. |
| `entity_ds.csv` | Per-entity DS values, pair counts, and undetected-pair counts. |
| `run_metadata.json` | Models, thresholds, target set, image availability, and aggregation settings. |
| `crops/` | Detected main- and supporting-character crops used by DreamSim. |

Use `paper_table.csv` for the final mean values, but retain the other files for
reproducibility and error analysis.

## Default Evaluation Settings

| Option | Default |
| --- | --- |
| CLIP model | `openai/clip-vit-base-patch16` |
| Detector | `IDEA-Research/grounding-dino-tiny` |
| Detection box threshold | `0.30` |
| Detection text threshold | `0.25` |
| Duplicate-box IoU threshold | `0.70` |
| Maximum detection candidates per query | `5` |
| Entity crop margin | `0.10` |
| Bootstrap repetitions | `2000` |
| Bootstrap seed | `2027` |

Do not change these settings between methods in the same comparison.

## Missing Images and Target Sets

By default, missing image paths are treated as errors. The optional
`--allow-missing-images` flag skips missing method images rather than assigning
zero. When it is used with a multi-method manifest, `--target-method METHOD`
can define the fixed target scene set from one reference method.

These options should not be used casually: methods evaluated on different
scene subsets are not directly comparable. A paper table should report
`target_scenes`, `available_scenes`, and `availability_rate`, and formal method
comparisons should use the same target scenes.

## Reproducibility Checklist

Before reporting a result, confirm that:

- the intended manifest passed `--validate-only`;
- every compared method uses the same captions and entity annotations;
- every compared method uses the same target scene set;
- `availability_rate` is `1.0`, unless missing coverage is explicitly reported;
- model identifiers, thresholds, and the AES checkpoint are unchanged;
- a new result directory was used, so earlier baseline results were not
  overwritten;
- `paper_table.csv`, `summary_with_ci.csv`, and `run_metadata.json` are archived
  together;
- subset results such as the 331-scene two-round editing analysis are not mixed
  with the 498-scene main ablation table.

## Troubleshooting

### `FileNotFoundError` for an image

Check that the manifest image path is correct relative to the manifest file.
For a new flat dataset, rebuild its manifest with
`build_single_ablation_manifest.py`.

### Multiple compatible manifests were found

Pass the intended annotation source explicitly:

```text
--base-manifest evaluation/manifest.json
```

Do not use `example_manifest.json` or a preview manifest for a formal run.

### Manifest scenes have no matching images

First determine whether the images are truly missing or the filenames do not
follow `story_id__scene_id.ext`. Use `--scene-policy dataset-intersection` only
if the smaller dataset is intentional. Never insert unrelated placeholder
images to force the counts to match.

### CUDA out of memory

Run a smaller metric group separately with `--metrics`, or use another GPU via
the environment's CUDA device selection. Write each run to a separate output
directory. Do not average independently generated partial summaries; combine
results only through a controlled post-processing step at the story level.

### AES checkpoint not found

Pass the absolute checkpoint path with `--aes-checkpoint`, or place the file at
`weights/sac+logos+ava1-l14-linearMSE.pth` relative to the working directory.

