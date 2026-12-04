# Dataset preparation

EntityStory evaluates the first 100 lexicographically sorted real stories from
the DS-500 benchmark introduced by DreamStory. The official repository contains
the `DS-500/Real-Stories-100` directory:

- Project and benchmark: https://dream-xyz.github.io/dreamstory
- Official repository: https://github.com/hehuiguo/DreamStory

Dataset files are not relicensed under the implementation MIT license.
Please follow the original dataset and underlying story terms.

The supplied dataset copy is included under `datasets/DS500/`. No separate download
is needed for the README run command. To prepare a separate 100-story copy
from an upstream checkout, use a different output directory:

```bash
git clone https://github.com/hehuiguo/DreamStory.git third_party/DreamStory
python scripts/prepare_ds500.py --dreamstory-root third_party/DreamStory \
  --output datasets/DS500/Real-Stories-100-upstream
```

The included real-story directory is:

```text
datasets/DS500/Real-Stories-100/
```

The supplied copy contains 202 `.txt` files, four synthetic metadata JSON
files, and 467 converted synthetic inputs. These counts describe the released
files rather than changing the original DS-500 subset names. The converted
inputs have 150/117/100/100 cases with zero/one/two/three subjects, respectively.
Their `manifest.jsonl` stores relative paths to the JSON inputs.
The duplicate synthetic ZIP archive and Python bytecode caches are omitted.

The loader sorts filenames before applying `--max-stories`; therefore
`--max-stories 100` fixes the evaluated story subset. The paper uses at most
eight scenes per story, yielding 498 target scenes after story decomposition.

Citation:

```bibtex
@article{he2025dreamstory,
  title={{DreamStory}: Open-Domain Story Visualization by LLM-Guided
         Multi-Subject Consistent Diffusion},
  author={He, Huiguo and Yang, Huan and Tuo, Zixi and Zhou, Yuan and
          Wang, Qiuyue and Zhang, Yuhang and Liu, Zeyu and Huang, Wenhao
          and Chao, Hongyang and Yin, Jian},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year={2025},
  volume={47},
  number={12},
  pages={11874--11891},
  doi={10.1109/TPAMI.2025.3600149}
}
```
