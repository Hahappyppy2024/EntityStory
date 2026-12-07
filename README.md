# EntityStory

EntityStory: Entity-Memory-Guided Multi-Agent Story Visualization with Character and Object Consistency


EntityStory is an entity-memory-guided framework for scene-dependent entity
consistency in story visualization. It constructs structured memory from a
complete story, generates one image per scene, verifies required entities and
relations, and refines failed scenes through targeted editing or complete
regeneration.

## Dataset

**[Browse the DS500 dataset →](https://github.com/Hahappyppy2024/EntityStory/tree/main/data)**

**Dataset source: [DreamStory](https://dream-xyz.github.io/dreamstory).**
DS-500 was introduced by the DreamStory authors. The dataset copy used by
EntityStory is included in `data/DS500/` and originates from the
[official DreamStory repository](https://github.com/hehuiguo/DreamStory).
The original dataset authors retain credit, and the dataset remains subject to
its original terms. See [DATASET.md](DATASET.md) for contents and preparation details.

## Method overview

[![EntityStory method overview: entity memory construction, agentic scene planning and generation, and entity consistency verification with feedback.](media/method.png)](media/method.png)

EntityStory combines entity memory construction, agentic scene planning and
generation, and entity consistency verification with feedback.
Click the diagram to view it at full resolution.

## Method-to-code map

| Paper component | Implementation |
| --- | --- |
| Entity Memory Architect | `agents/memory_architect.py` |
| Structured Entity Memory | `memory/entity_memory.py`, `memory/components.py` |
| MLLM Orchestrator | `agents/orchestrator.py` |
| Prompt Engineer | `agents/prompt_engineer.py` |
| Tool Adapter | `agents/tool_adapter.py`, `tools/` |
| Entity Consistency Verifier | `agents/scene_verifier.py` |
| End-to-end experiment | `scripts/run_pipeline.py` |
| Generation from saved prompts | `scripts/run_generation_from_prompts.py` |
| Regeneration-only ablation | `scripts/run_regeneration_ablation_from_prompts.py` |
| Object Presence metric | `evaluation/object_presence.py` |

The main loop is:

1. Construct Structured Entity Memory from the complete story.
2. Retrieve the current scene and its required entities.
3. Build the authoritative scene description and generation prompt.
4. Generate one image with Playground v2.5.
5. Verify entity identity, presence, attributes, actions, and relations.
6. If verification fails, apply one combined refinement request. The reported
   full setting uses no more than two editing rounds.

## Project root

Clone the repository and run commands from its root:

```bash
git clone https://github.com/Hahappyppy2024/EntityStory.git
cd EntityStory
```

Set local model paths in `.env`. The portable default is
`local_models/playground_v2_5` relative to the repository root.

## Repository layout

```text
EntityStory/
├── agents/                 # EntityStory agents and prompt templates
├── configs/                # Ablation configuration examples
├── data/                   # Supplied DS500 dataset (data/DS500/)
├── datasets/               # Raw-story dataset loader
├── download_model/         # Playground v2.5 downloader
├── evaluation/             # Object Presence evaluation
├── framework/              # Shared state, messages, and UserInput schema
├── local_models/           # Local model weights; not committed
├── memory/                 # Structured Entity Memory
├── models/                 # LLM, MLLM, and diffusion clients
├── scripts/                # Experiment and utility entry points
├── tests/                  # Lightweight tests
├── tools/                  # Generation, editing, and prompt-policy backends
├── .env.example
├── DATASET.md
├── REPRODUCIBILITY.md
├── environment.yml
└── requirements.txt
```

## 1. Environment

The recorded AutoDL experiment instance uses:

- Ubuntu 22.04
- Python 3.12
- PyTorch 2.3.0
- CUDA 12.1
- two 32 GB vGPUs
- 24 Intel Xeon Platinum 8260 vCPUs at 2.40 GHz
- 124 GB RAM

The supplied `environment.yml` is a portable reproduction environment using
Python 3.10 and PyTorch 2.5.1. It is not a claim that those versions were used
for the original reported runs.

### Conda installation

```bash
conda env create -f environment.yml
conda activate entitystory
```

If the PyTorch packages in `environment.yml` are unavailable on the server:

```bash
conda create -n entitystory python=3.10 -y
conda activate entitystory

pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Record the actual environment used for a run:

```bash
python scripts/collect_environment.py \
  --output experiment_results/environment_report.json
```

## 2. Prepare DS-500

The supplied DS-500 dataset copy is included in [`data/DS500/`](data/DS500/).
No separate dataset download is required for the run command below.

The release contains 678 files (about 4.8 MB): 202 text files, four synthetic
metadata JSON files, 467 converted synthetic inputs, and five supporting files.
The converted inputs contain 150/117/100/100 cases with zero/one/two/three
subjects, respectively. Their `manifest.jsonl` uses relative input paths.
Duplicate ZIP archives and Python bytecode caches are omitted.

DS-500 was introduced by the DreamStory authors; this is the dataset copy used
by this project, not a newly authored benchmark. Dataset files retain their
original terms and are not covered by this repository's MIT implementation license.

The included real-story directory is:

```text
data/DS500/Real-Stories-100/
```

See [DATASET.md](DATASET.md) for attribution and the selection rule. The reported
experiment evaluates the first 100 real stories, uses at most eight scenes per
story, and contains 498 target scenes in total.

## 3. Prepare Playground v2.5

If Playground is already stored at the expected path, do not download it again:

```text
local_models/playground_v2_5
```

Otherwise, download it from the project root:

```bash
python download_model/download_playground.py \
  --save-dir local_models
```

The directory must contain:

```text
local_models/playground_v2_5/
├── scheduler/
├── tokenizer/
├── tokenizer_2/
├── text_encoder/
├── text_encoder_2/
├── unet/
└── vae/
```

Model weights are not committed and remain subject to their original license.

## 4. Configure the models

Create the local configuration:

```bash
cp .env.example .env
```

Fill `ALIYUN_API_KEY` and `ALIYUN_WORKSPACE_ID` in `.env`. Never commit `.env`.

The reported configuration uses:

- Qwen3.6-27B for the LLM and MLLM agents;
- Playground v2.5 for initial generation;
- Qwen Image Edit Plus for targeted refinement;
- 1024 x 1024 images;
- 30 denoising steps;
- guidance scale 3.0;
- seed 42;
- at most two refinement rounds.

### GPU allocation

Qwen3.6-27B runs on physical GPU 0 through Ollama. Start Ollama in terminal 1:

```bash
CUDA_VISIBLE_DEVICES=0 ollama serve
```

Pull the model once in terminal 2:

```bash
ollama pull qwen3.6:27b
```

Playground is loaded by Python on physical GPU 1 through:

```env
PLAYGROUND_MODEL_PATH=local_models/playground_v2_5
PLAYGROUND_DEVICE=cuda:1
```

Keep both GPUs visible to the Python pipeline. If Python is launched with only
physical GPU 1 visible, that GPU is renumbered to `cuda:0`; therefore do not
combine `CUDA_VISIBLE_DEVICES=1` with `PLAYGROUND_DEVICE=cuda:1`.

## 5. Validate the installation

Run the checks from the repository root:

```bash
python -m compileall -q .
pytest -q
```

Test Playground without invoking the agents:

```bash
CUDA_VISIBLE_DEVICES=0,1 python scripts/test_playground_backend.py \
  --output-dir experiment_results/playground_smoke_test
```

## 6. Run EntityStory on the included DS-500 data

```bash
CUDA_VISIBLE_DEVICES=0,1 python scripts/run_pipeline.py \
  --dataset data/DS500/Real-Stories-100 \
  --output-root experiment_results/full_entitystory \
  --max-stories 100 \
  --max-scenes 8 \
  --max-refinement-rounds 2 \
  --continue-on-error
```

The pipeline writes `run_config.json` into the run directory. Retain it with
the images and logs because it records the dataset, experiment scope,
generation settings, and whether editing was enabled.

## 7. Run from saved prompts and memory

Use this entry point when memory construction and initial prompt generation
have already completed:

```bash
CUDA_VISIBLE_DEVICES=0,1 python scripts/run_generation_from_prompts.py \
  --prompt-result-root experiment_results/<prompt_run>/prompt_engineer_outputs \
  --raw-memory-root experiment_results/<memory_run> \
  --output-root experiment_results/from_prompts \
  --story-start 0 \
  --max-stories 100 \
  --max-scenes 8 \
  --max-refinement-rounds 2 \
  --continue-on-error
```

For four non-overlapping workers, use starts `0`, `25`, `50`, and `75`, with
`--max-stories 25` and a different `--output-root` for each worker.

To generate images without verification:

```bash
CUDA_VISIBLE_DEVICES=0,1 python scripts/run_generation_from_prompts.py \
  --prompt-result-root experiment_results/<prompt_run>/prompt_engineer_outputs \
  --output-root experiment_results/generation_only \
  --max-stories 1 \
  --max-scenes 1 \
  --skip-verification
```

## 8. Run the regeneration-only ablation

This ablation disables editing. A failed candidate is repaired by rewriting the
complete prompt and regenerating the entire scene:

```bash
CUDA_VISIBLE_DEVICES=0,1 python scripts/run_regeneration_ablation_from_prompts.py \
  --prompt-result-root experiment_results/<prompt_run>/prompt_engineer_outputs \
  --raw-memory-root experiment_results/<memory_run> \
  --output-root experiment_results/regeneration_ablation \
  --story-start 0 \
  --max-stories 100 \
  --max-scenes 8 \
  --max-refinement-rounds 2 \
  --continue-on-error
```

The wrapper forces `IMAGE_EDITOR=none`, even if `.env` enables Qwen editing.

## 9. User input support

`framework/user_input.py` defines text, image, reference-image, layout, spatial,
and generation-constraint fields. The current DS-500 experiment entry point
creates this object internally with no additional user override. This code
archive does not contain a separate `run_pipeline_with_user_input.py` command,
so the README does not claim a command-line user-input workflow that is absent
from the supplied runnable code.

## 10. Outputs

The raw-story entry point writes:

```text
experiment_results/<run>/
├── run_config.json
├── results.json
└── <story>/
    ├── input/
    ├── 01_memory_architect/
    ├── 02_prompt_engineer/
    ├── 03_tool_adapter/
    ├── 04_verification_results_and_editing_suggestions/
    ├── 05_orchestrator/
    ├── images/
    ├── scene_structure.json
    └── story_result.json
```

The saved-prompt entry point additionally maintains `final_images/`,
`scene_done/`, and `generation_completion_report.json`. For saved-prompt runs,
confirm that the completion report contains no missing final images.

## 11. Object Presence evaluation

```bash
python -m evaluation.object_presence \
  --scene-entity-matrix path/to/scene_entity_matrix.json \
  --detections path/to/object_detection_results.json \
  --output experiment_results/obj_p.json
```

## Evaluation and reproducibility

The release includes the six-metric evaluator in [`metric/`](metric/README.md),
including story-level bootstrap confidence intervals. Install its separate
requirements and supply your evaluation images, annotations, and model weights.
The example manifest illustrates the format; it is not the complete experimental
manifest. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for remaining limitations.

## Supplementary material

- [Technical supplement](docs/technical_supplement.pdf)
- Saved memory-construction examples are included under `memory/`.

## License

The supplied implementation is distributed under the included [MIT license](LICENSE).
Third-party datasets and model weights retain their own terms.
