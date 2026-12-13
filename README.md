# GIFTBench — ForenScope

ForenScope is a modular image-manipulation localization model built on frozen
DINOv2 patch features. This repository contains the reference implementation
released with GIFTBench.

## Links

- **Paper:** [GIFTBench: From Multi-Axis Generalization Diagnosis to Model Design for Image Forgery Localization](https://arxiv.org/abs/2610.01778)
- **Dataset:** [Hugging Face — BaokeDou/GIFTBench](https://huggingface.co/datasets/BaokeDou/GIFTBench)
- **Code:** this repository
- **Project page:** [https://nice-prlab.github.io/GIFTBench/](https://nice-prlab.github.io/GIFTBench/)

## Layout

- [`forenscope/`](forenscope/): reference implementation of the model.
  See [`forenscope/README.md`](forenscope/README.md) for installation,
  training, and evaluation.

## Quick start

```bash
cd forenscope
python -m pip install -e .
python -m forenscope.cli list-strategies
```

## License

MIT; see [`LICENSE`](LICENSE). The GIFTBench dataset is distributed separately
under its own terms; see the dataset card.

## Citation

If you use GIFTBench or ForenScope, please cite:

```bibtex
@misc{dou2026giftbench,
  title         = {GIFTBench: From Multi-Axis Generalization Diagnosis to
                   Model Design for Image Forgery Localization},
  author        = {Dou, Baoke and Wang, Ziye and Wang, Hao and Chen, Huafeng
                   and Cai, Guoqing and Tan, Wende and Si, Chenyang and
                   Guo, Liucheng and Lyu, Yueming},
  year          = {2026},
  eprint        = {2610.01778},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```
