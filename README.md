# ProSEC: Prototype-Guided Self-Excluded Contrast Network for Video Summarization

<p align="center">
  <a href="https://prosec-sum.github.io/"><img src="https://img.shields.io/badge/Project-Page-1F568D?style=flat-square&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://github.com/prosec-sum/ProSEC/releases/tag/v1.0"><img src="https://img.shields.io/badge/Checkpoints-v1.0-2A7B67?style=flat-square&logo=github&logoColor=white" alt="Pretrained Checkpoints"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="MIT License"></a>
</p>

Official PyTorch implementation of **ProSEC: Prototype-Guided Self-Excluded Contrast Network for Video Summarization**.

<p align="center">
  <img src="assets/fig_architecture.png" alt="ProSEC Architecture" width="96%">
</p>

---

## Overview

ProSEC integrates duration-balanced global scene modeling with fine-grained temporal contrast for video summarization.

- **Balanced Prototype Context Module (`prosec/bpcm.py`)**: BPCM consolidates non-contiguous recurring scenes into compact directional prototypes and combines a uniformly weighted prototype reference with explicit duration encoding to mitigate frame-count dominance.
- **Self-Excluded Contrast Module (`prosec/secm.py`)**: SECM operates directly on unsmoothed frame features and excludes a local temporal window to construct temporally distant references. Guided by the resulting prototype context, SECM adaptively integrates appearance and temporal dynamics contrasts to distinguish informative visual changes from irrelevant fluctuations.

---

## Benchmark Results

| Benchmark | Feature Backbone | Split | Metric(s) | ProSEC |
| :--- | :--- | :--- | :--- | :---: |
| **SumMe** | GoogLeNet pool5 (1024-D) | 5-fold CV | τ / ρ | **0.299** / **0.334** |
| **TVSum** | GoogLeNet pool5 (1024-D) | 5-fold CV | τ / ρ | **0.214** / **0.280** |
| **VideoXum** | BLIP visual (768-D) | 4,000 test (15% budget) | F<sub>1</sub> / τ / ρ | **23.8%** / **0.206** / **0.272** |
| **Mr. HiSum** | Inception-v3 PCA (1024-D) | 1,909 test | τ / ρ / mAP<sub>50</sub> / mAP<sub>15</sub> | **0.175** / **0.250** / **65.40%** / **34.36%** |

Computational cost on a single NVIDIA Tesla V100-32GB (SumMe/TVSum 75-video mean): **9.47M** parameters, **14.71G** MACs, **18.59 ms/video** inference.

---

## Repository Structure

```text
ProSEC/
├── prosec/
│   ├── backbone.py          # CNN-based spatiotemporal attention encoder E(.)
│   ├── bpcm.py              # Balanced Prototype Context Module (BPCM)
│   ├── secm.py              # Self-Excluded Contrast Module (SECM)
│   └── model.py             # ProSEC model
├── data_utils/
│   ├── summe_tvsum.py       # SumMe & TVSum loaders and rank-correlation evaluation
│   ├── videoxum.py          # VideoXum loader and V2V-SUM evaluation
│   ├── mrhisum.py           # Mr. HiSum loader and highlight/summary evaluation
│   └── knapsack.py          # 0-1 knapsack solver
├── splits/
│   ├── SumMe_splits.txt     # 5-fold SumMe splits
│   └── TVSum_splits.txt     # 5-fold TVSum splits
├── scripts/
│   └── eval_stress_test.py  # Duration-imbalance stress test (1x-8x) & natural stratification
├── train_summe_tvsum.py     # Training on SumMe & TVSum
├── eval_summe_tvsum.py      # Evaluation on SumMe & TVSum
├── train_videoxum.py        # Training on VideoXum
├── eval_videoxum.py         # Evaluation on VideoXum
├── train_mrhisum.py         # Training on Mr. HiSum
└── eval_mrhisum.py          # Evaluation on Mr. HiSum
```

---

## Installation

Tested with PyTorch 2.2+ and CUDA 12.1:

```bash
conda create -n prosec python=3.10 -y
conda activate prosec
pip install -r requirements.txt
```

---

## Data Preparation

Place the standard pre-extracted benchmark features under `data/`:

```text
data/
├── eccv16_dataset_summe_google_pool5.h5    # SumMe (GoogLeNet pool5)
├── eccv16_dataset_tvsum_google_pool5.h5    # TVSum (GoogLeNet pool5)
├── ydata-anno.tsv                          # TVSum per-annotator ground truth
├── VideoXum/
│   ├── annotations/{train,val,test}_videoxum.json
│   └── features/<video_id>.npz             # 768-D BLIP visual features
└── MrHiSum/
    ├── mrhisum_feat_visual_inceptionv3.h5  # 1024-D Inception-v3 features
    ├── mrhisum_gt.h5                       # Ground-truth curves & summaries
    └── mrhisum_split.json                  # Train/val/test split
```

- **SumMe & TVSum**: Pre-extracted GoogLeNet pool5 HDF5 files and `ydata-anno.tsv` (e.g., from [CSTA](https://github.com/thswodnjs3/CSTA) / [VASNet](https://github.com/ok1zjf/VASNet)).
- **VideoXum**: Annotations and BLIP features from [VideoXum](https://github.com/jylins/videoxum).
- **Mr. HiSum**: Features and splits from [Mr. HiSum](https://github.com/MRHiSum/MR.HiSum).

---

## Pretrained Checkpoints

Pretrained checkpoints are available on [GitHub Releases (`v1.0`)](https://github.com/prosec-sum/ProSEC/releases/tag/v1.0):

- `ProSEC_SumMe_checkpoints.tar.xz` — 5-fold SumMe weights (`checkpoints/ProSEC/SumMe/split{1..5}.pt`)
- `ProSEC_TVSum_checkpoints.tar.xz` — 5-fold TVSum weights (`checkpoints/ProSEC/TVSum/split{1..5}.pt`)
- `ProSEC_VideoXum_checkpoint.tar.gz` — VideoXum checkpoint (`checkpoints/ProSEC/VideoXum/best.pt`)
- `ProSEC_MrHiSum_checkpoint.tar.gz` — Mr. HiSum checkpoint (`checkpoints/ProSEC/MrHiSum/best.pt`)

Extract the archives from the repository root:

```bash
tar -xJf ProSEC_SumMe_checkpoints.tar.xz
tar -xJf ProSEC_TVSum_checkpoints.tar.xz
tar -xzf ProSEC_VideoXum_checkpoint.tar.gz
tar -xzf ProSEC_MrHiSum_checkpoint.tar.gz
```

---

## Training & Evaluation

### SumMe & TVSum

```bash
# Train
python train_summe_tvsum.py

# Evaluate
python eval_summe_tvsum.py
```

### VideoXum

```bash
# Train
python train_videoxum.py

# Evaluate
python eval_videoxum.py
```

### Mr. HiSum

```bash
# Train
python train_mrhisum.py

# Evaluate
python eval_mrhisum.py
```

### Duration-Imbalance Stress Test & Stratification

```bash
python scripts/eval_stress_test.py
python scripts/eval_stress_test.py --mode inplace
```

Use `--device` (e.g., `--device cuda:1` or `--device cpu`) and `--data_dir` to override defaults if needed.

---

## Citation

If you find ProSEC useful for your research, please cite:

```bibtex
@article{prosec2026,
  title   = {ProSEC: Prototype-Guided Self-Excluded Contrast Network for Video Summarization},
  author  = {ProSEC Authors},
  journal = {Manuscript under review},
  year    = {2026}
}
```

---

## Acknowledgments

This repository builds upon the spatiotemporal attention encoder and canonical SumMe/TVSum evaluation pipeline of [CSTA](https://github.com/thswodnjs3/CSTA) (Son et al., CVPR 2024, MIT License). We also thank the authors of [VideoXum](https://github.com/jylins/videoxum) and [Mr. HiSum](https://github.com/MRHiSum/MR.HiSum) for releasing their datasets and evaluation protocols.
