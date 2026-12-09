# EntityStory: Entity-Memory-Guided Multi-Agent Story Visualization with Character and Object Consistency

**Cheng Cheng · Concordia University · AAAI 2027 (Accepted)**

EntityStory formulates story visualization as a **scene-dependent entity
consistency** problem. Given a complete story, it builds structured entity memory,
retrieves scene-relevant information, generates candidate images, verifies their
entities and relationships, and refines failed candidates through editing or
regeneration.

## Dataset

**[Browse the DS500 dataset →](https://github.com/Hahappyppy2024/EntityStory/tree/main/data)**

**Dataset source: [DreamStory](https://dream-xyz.github.io/dreamstory).**
DS-500 was introduced by the DreamStory authors. This repository includes the
dataset copy and converted inputs used by this project under
[`data/DS500/`](data/DS500/), originating from the
[official DreamStory repository](https://github.com/hehuiguo/DreamStory).
The original authors retain credit, and dataset files remain subject to their
original terms.

The paper selects the **first 80 of the 100 available real stories in the original
dataset ordering**, independently of generation results. It retains at most eight
scenes per story and all scenes for shorter stories, yielding **498 target scene
prompts**. The number of files bundled in this repository is not the number of
stories or scenes evaluated in the paper.

## Method overview

[![EntityStory method overview: entity memory construction, agentic scene planning and generation, and entity consistency verification with feedback.](media/method.png)](media/method.png)

The method has three stages: **entity memory construction**, **agentic scene
planning and generation**, and **entity consistency verification and feedback**.
Click the diagram to view it at full resolution.

### Structured entity memory

Memory is constructed once from the complete story and shared across scenes.
Characters are classified by narrative role; both human and non-human entities
can be main or supporting characters.

| Memory component | Information represented |
| --- | --- |
| Main Character Cards | Persistent identities, appearances, narrative roles, and distinctive visual cues. |
| Supporting Character Cards | Identities and visual attributes needed when supporting characters reappear. |
| Object Cards | Recurring or narratively important objects and their visual properties. |
| Entity Relations | Persistent relationships such as ownership, kinship, and association. |
| Scene Structure | Scene settings, events, temporal context, and visual focus. |
| Scene–Entity Matrix | Required entities and their scene-dependent actions, states, interactions, and spatial relationships. |

### Five specialized agents

The five agents share a foundation model and use task-specific instructions and
structured input/output schemas.

| Paper component | Responsibility | Implementation |
| --- | --- | --- |
| Entity Memory Architect | Decompose the complete story and construct structured entity memory. | `agents/memory_architect.py`, `memory/` |
| MLLM Orchestrator | Coordinate generation, prioritize corrections, and manage feedback. | `agents/orchestrator.py` |
| Prompt Engineer | Prompt Writing, Subscene Writing, Prompt Rewriting, and Prompt Selection. | `agents/prompt_engineer.py` |
| Tool Adapter | Adapt instructions to tool-specific inputs and execute generation or editing. | `agents/tool_adapter.py`, `tools/` |
| Scene Verifier | Evaluate candidates against scene-relevant memory, scene requirements, and prompts. | `agents/scene_verifier.py` |

The Scene Verifier checks main-character consistency, supporting-character
consistency, object presence, entity validity, entity completeness, and
image–text alignment and visual quality. It returns a pass/fail decision and
structured corrections describing the affected entity or region, detected
error, required change, and operation type.

### Generation–verification–refinement loop

1. Retrieve the target scene and its required entities from memory.
2. Construct a scene-specific generation prompt.
3. Generate an initial candidate through the Tool Adapter.
4. Verify the candidate against entity memory and scene requirements.
5. If verification fails, combine and prioritize corrections, removing redundant
   or conflicting operations. The framework can incorporate applicable user input.
6. Edit the candidate or regenerate the scene, then verify it again.

The loop stops when verification succeeds and no additional user refinement is
requested, or when the refinement budget is exhausted. The reported full
configuration allows **up to two refinement rounds**, using **Playground v2.5**
for generation/regeneration and **Qwen-Image-Edit-Plus** for editing.

The paper describes an extensible tool pool. The implementation used in the
reported experiments uses the generation and editing backends above; the pool's
representative tools should not be interpreted as additional evaluated backends.

## Paper experiments

The settings and tables in this section follow the submitted camera-ready
paper's main text.

### Experimental protocol

| Item | Paper setting |
| --- | --- |
| Evaluation subset | First 80 real stories in original dataset order; 498 target scenes. |
| Scene limit | At most 8 scenes per story. |
| Output | One 1024 × 1024 image per target scene. |
| Agent model | Qwen3.6-27B with task-specific instructions and JSON schemas. |
| Generation/regeneration | Playground v2.5; 30 inference steps; guidance scale 3.0. |
| Editing | Qwen-Image-Edit-Plus. |
| Refinement budget | Up to 2 rounds. |
| Random seed | 42 when supported. |
| Baselines | SDXL, Playground v2.5, ConsiStory, and DreamStory. |
| Baseline input protocol | The same fixed scene-specific prompt for every method; only model-specific formatting changes. |

The comparison evaluates generation and consistency-maintenance mechanisms
under fixed prompts. It does not give baselines semantically different prompts.

### Evaluation metrics and aggregation

| Metric | Definition in the paper |
| --- | --- |
| CLIP-T | Scene–image cosine similarity using CLIP ViT-B/16. |
| Main-DS | Main-character consistency using pairwise DreamSim similarities between detected character crops. |
| Supp-DS | The corresponding consistency metric for supporting characters. |
| Obj-P | Fraction of required objects detected; scenes without required objects are excluded. |
| Entity-Comp | Fraction of all required entities present, including main characters, supporting characters, and objects. |
| AES | Improved Aesthetic Predictor applied to normalized CLIP ViT-L/14 image features. |

For character consistency, detected boxes are expanded by 10% before cropping.
An available image in which a required character is not detected contributes
zero to the corresponding pair. An unavailable method output is excluded,
rather than scored as zero.

For Obj-P and Entity-Comp, GroundingDINO uses a box threshold of **0.30** and a
text threshold of **0.25**. Detections with IoU of at least **0.70** are grouped,
followed by one-to-one matching between required entities and detection groups.

CLIP-T, Obj-P, Entity-Comp, and AES are averaged within each story and then
macro-averaged across stories. Main-DS and Supp-DS first average scene pairs per
entity, then entities of the corresponding role per story, then stories.

### Quantitative comparison

Paper Table 2. Higher is better for every metric; bold denotes the best value.

| Method | CLIP-T ↑ | Main-DS ↑ | Supp-DS ↑ | Obj-P ↑ | Entity-Comp ↑ | AES ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SDXL | 0.303 | 0.405 | 0.388 | 0.895 | 0.934 | 6.366 |
| Playground v2.5 | 0.297 | 0.457 | 0.392 | 0.867 | 0.928 | **6.462** |
| ConsiStory | 0.293 | 0.480 | 0.395 | 0.910 | 0.938 | 6.284 |
| DreamStory | 0.293 | **0.516** | 0.372 | 0.898 | 0.940 | 6.389 |
| EntityStory | **0.320** | 0.514 | **0.488** | **0.973** | **0.985** | 6.329 |

Relative to the strongest baseline for each metric, EntityStory improves CLIP-T
by **5.6%**, Supp-DS by **23.5%**, Obj-P by **6.9%**, and Entity-Comp by **4.8%**.
Its Main-DS is 0.002 below the best baseline. It does not achieve the highest AES.

### Refinement ablation

Paper Table 3. All variants use Playground v2.5 for initial generation.

| Variant | Verifier | Refinement | CLIP-T ↑ | Main-DS ↑ | Supp-DS ↑ | Obj-P ↑ | Entity-Comp ↑ | AES ↑ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Playground v2.5 | No | None | 0.297 | 0.457 | 0.392 | 0.867 | 0.928 | **6.462** |
| w/ Regeneration | Yes | Regeneration | 0.310 | **0.514** | 0.476 | 0.921 | 0.961 | 6.439 |
| w/ Editing | Yes | Editing, 1 round | 0.312 | 0.511 | 0.481 | 0.966 | **0.985** | 6.344 |
| EntityStory | Yes | Editing, up to 2 rounds | **0.320** | **0.514** | **0.488** | **0.973** | **0.985** | 6.329 |

The full configuration improves the five task-oriented metrics over unrefined
Playground v2.5, with an approximately 2.1% decrease in AES.

### Human evaluation

Sixteen participants evaluated four complete stories containing 26 scenes.
Five methods produced 20 sequences and 130 images. The web interface anonymized
method identities and randomized story order and method-label mappings.
Participants rated each sequence on a five-point Likert scale and selected one
preferred method per story.

| Method | Visual quality | Character consistency | Text alignment | Entity completeness | Preference |
| --- | ---: | ---: | ---: | ---: | ---: |
| SDXL | 2.66 | 2.89 | 2.66 | 2.77 | 15/64 (23.4%) |
| Playground v2.5 | 2.59 | 2.48 | 2.48 | 2.44 | 6/64 (9.4%) |
| ConsiStory | 2.09 | 2.23 | 2.23 | 2.11 | 0/64 (0.0%) |
| DreamStory | 2.05 | 2.11 | 2.06 | 2.09 | 0/64 (0.0%) |
| EntityStory | **3.31** | **3.44** | **3.36** | **3.53** | **43/64 (67.2%)** |

The paper reports Friedman tests with p < 0.001 and Kendall's W = 0.696–0.794.
Pairwise Wilcoxon signed-rank tests with Holm correction favor EntityStory over
each baseline (adjusted p < 0.002).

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

The paper evaluates the first 80 real stories in the original dataset ordering,
with at most eight scenes per story and 498 target scenes in total. These are
paper-level selection criteria, not counts inferred from the bundled filenames.
See the evaluation protocol above for details.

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

The following is a runnable 80-story example. The current raw-story loader sorts
text filenames before applying `--max-stories`; this alone does not establish the
paper's original-order subset or its frozen 498-scene decomposition. Exact table
reproduction requires the selected story list, fixed scene prompts, entity
annotations, and method outputs used in the paper. Preserve those inputs rather
than assuming that a new story decomposition reproduces them.

```bash
CUDA_VISIBLE_DEVICES=0,1 python scripts/run_pipeline.py \
  --dataset data/DS500/Real-Stories-100 \
  --output-root experiment_results/full_entitystory \
  --max-stories 80 \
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
  --max-stories 80 \
  --max-scenes 8 \
  --max-refinement-rounds 2 \
  --continue-on-error
```

For four non-overlapping 20-story workers, use starts `0`, `20`, `40`, and `60`,
with `--max-stories 20` and a different `--output-root` for each worker.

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
  --max-stories 80 \
  --max-scenes 8 \
  --max-refinement-rounds 2 \
  --continue-on-error
```

The wrapper forces `IMAGE_EDITOR=none`, even if `.env` enables Qwen editing.

## 9. User input support

The paper's framework supports textual instructions, reference images, and
spatial constraints during refinement. `framework/user_input.py` defines these
input fields. The released DS-500 command creates this object internally and
does not expose a separate user-input command-line workflow.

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

The experimental settings and reported results above follow the paper's main
text. Auxiliary files may describe earlier release settings; use the paper's
80-story, 498-scene protocol when comparing reported results.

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
