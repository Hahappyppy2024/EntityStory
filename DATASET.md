# Dataset preparation

EntityStory evaluates the first 100 lexicographically sorted real stories from
the DS-500 benchmark introduced by DreamStory. The official repository contains
the `DS-500/Real-Stories-100` directory:

- Project and benchmark: https://dream-xyz.github.io/dreamstory
- Official repository: https://github.com/hehuiguo/DreamStory

Dataset files are not relicensed by this repository. Obtain them from the
official source and follow its terms:

The submission dataset is kept locally and excluded from Git. Prepare it with:

```bash
git clone https://github.com/hehuiguo/DreamStory.git third_party/DreamStory
python scripts/prepare_ds500.py --dreamstory-root third_party/DreamStory
```

The prepared directory is:

```text
data/DS-500/Real-Stories-100/
```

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
