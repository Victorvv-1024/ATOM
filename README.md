# Decomposing Language Priors and Visual Contributions in 3DQA: Where Do Answers Come From?

**AAAI 2027** · Haodi Weng, Jingyao Zheng, Lik-Hang Lee · The Hong Kong Polytechnic University

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-1f6feb)](#citation)
[![arXiv](https://img.shields.io/badge/arXiv-2612.11495-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.11495)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-ATOM--3DQA-ffd21e)](https://huggingface.co/datasets/VictorWvv/ATOM-3DQA)
[![Checkpoint](https://img.shields.io/badge/%F0%9F%A4%97%20Checkpoint-ATOM-ffd21e)](https://huggingface.co/VictorWvv/ATOM)
[![License](https://img.shields.io/badge/License-Apache%202.0-2ea44f)](LICENSE)

![ATOM framework](figures/framework.png)

## Overview

Aggregate 3DQA accuracy hides where answers come from. ATOM is an additive model
whose answer logit is the exact sum of four branch logits:

```
z_f = z_lang + z_UP + z_UI + z_S
```

| Branch | Input | Role |
|---|---|---|
| `z_lang` | question (+ situation) only, stop-gradient | language-prior branch |
| `U_P` | point-stream features | point-only branch |
| `U_I` | image-stream features (back-projected to points) | image-only branch |
| `S` | both streams, co-attention | joint-input branch |

Each visual branch is pooled by question-guided visual pooling (QGV) with no
language residual, so the question selects visual evidence but does not inject
non-visual content into the visual classifiers. A squared-cosine divergence
loss (`L_div`) on the class-centered visual logits discourages the branches from
collapsing into the same predictor.

## Repository layout

| Path | Content |
|---|---|
| `embodiedqa/models/framework/atom.py` | ATOM model: point, image and question sources; branch wiring; training loss |
| `embodiedqa/models/framework/branches.py` | visual branch bodies: point-only / image-only residual MLPs, joint-input co-attention |
| `embodiedqa/models/heads/atom_head.py` | question-guided visual pooling, per-branch classifiers, language-prior branch, additive logits |
| `embodiedqa/models/losses/divergence.py` | divergence loss `L_div` |
| `embodiedqa/eval/metrics/sqa_metric.py` | EM@1, EM@10 and refined exact match (EM_R); optional per-branch logit dump |
| `embodiedqa/datasets`, `embodiedqa/models/backbones`, ... | data loading and encoders (PointNet++, Swin-B, SBERT) |
| `configs/atom_sqa3d.py` | training and SQA3D evaluation configuration |
| `configs/real3dqa/` | zero-shot evaluation on Real-3DQA (debiased test set and four rotation splits) |
| `tools/` | training, testing and Real-3DQA conversion scripts |

## Setup

- Installation: [docs/installation.md](docs/installation.md)
- Data preparation (ScanNet, SQA3D, Real-3DQA): [docs/dataset.md](docs/dataset.md)

PointNet++ is initialized from VoteNet trained on ScanNet. Download the VoteNet checkpoint
linked in the [DSPNet](https://github.com/LZ-CH/DSPNet) README, or train it with DSPNet's
`configs/scannet-det/scannet-votenet-12xb12.py`, and place it at
`work_dirs/scannet-det/scannet-votenet/epoch_12.pth` (or change `load_from` in
`configs/atom_sqa3d.py`).

## Training

ATOM is trained on SQA3D:

```bash
torchrun --nproc_per_node=<NUM_GPUS> tools/train.py configs/atom_sqa3d.py \
    --work-dir work_dirs/atom --launcher pytorch
```

## Evaluation

The trained checkpoint `atom_sqa3d.pth` is available on [Hugging Face](https://huggingface.co/VictorWvv/ATOM).

SQA3D test set:

```bash
python tools/test.py configs/atom_sqa3d.py <checkpoint.pth> --work-dir work_dirs/atom/sqa3d_test
```

Real-3DQA (zero-shot, no retraining), debiased test set and rotation splits:

```bash
python tools/test.py configs/real3dqa/atom_real3dqa_debiased_test.py <checkpoint.pth> \
    --work-dir work_dirs/atom/real3dqa/debiased_test
for rot in 0 90 180 270; do
  python tools/test.py configs/real3dqa/atom_real3dqa_rotation_${rot}.py <checkpoint.pth> \
      --work-dir work_dirs/atom/real3dqa/rotation_${rot}
done
```

The work directory receives `predictions.json` (top-10 answers per question). The
Real-3DQA configs also write `raw_scores.pkl`, which stores for every question the
answer probabilities and the four additive logit parts: `lang_logits` (`z_lang`) and
`branch_logits` (`U_P`, `U_I`, `S`), which sum to `z_f`.

## License

The code is released under the Apache License 2.0. It builds on
[DSPNet](https://github.com/LZ-CH/DSPNet), [EmbodiedScan](https://github.com/OpenRobotLab/EmbodiedScan)
and [MMDetection3D](https://github.com/open-mmlab/mmdetection3d); the ScanNet preparation
scripts are adapted from [VoteNet](https://github.com/facebookresearch/votenet).
Third-party code, datasets and pretrained encoders keep their own licenses.

## Citation

```bibtex
@inproceedings{weng2027decomposing,
  title     = {Decomposing Language Priors and Visual Contributions in {3DQA}: Where Do Answers Come From?},
  author    = {Weng, Haodi and Zheng, Jingyao and Lee, Lik-Hang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
