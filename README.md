# DEAR-Net: Depth-Adaptive Elastic Ellipsoidal Query and Sample-Adaptive Routing for Embodied 4D Point-Cloud Action Recognition

[![Project Page](https://img.shields.io/badge/Project%20Page-DEAR--Net-0072B2?style=for-the-badge)](https://lpm1001.github.io/DEAR-Net/)

Official PyTorch implementation of **DEAR-Net** (built upon the hierarchical multi-granularity 4D point-cloud backbone of [ACTIVE-PC](https://github.com/wangzy01/ACTIVE-Action-from-Robotic-View)).

![DEAR-Net Overview](docs/assets/overview.png)

## DEAR-Net Full Recognition Pipeline Concept Demo

End-to-end 18-second walkthrough on a real 16-frame 4D ACTIVE *Waving* sequence showing (1) range-induced geometric information collapse, (2) **DA-EEQ** elastic ellipsoidal support tracking the moving waving arm, (3) **SA-MR** dynamic token grouping & real Layer-1 $96\times 96$ self-attention across temporal steps, and (4) multi-scale fusion predictions on ACTIVE:

![DEAR-Net Pipeline Concept Demo](docs/assets/dearnet_pipeline_demo.gif)

> Visit the **[Interactive Project Page](https://lpm1001.github.io/DEAR-Net/)** for the HD 16:9 MP4 video (`docs/assets/dearnet_pipeline_demo.mp4`), interactive DA-EEQ distance slider, and benchmark explorer.

## Overview

DEAR-Net addresses **effective geometric information collapse** in embodied 4D point-cloud action recognition under continuously changing sensor range, viewpoint, and surface sparsity by coupling three lightweight mechanisms:
- **DA-EEQ (Depth-Adaptive Elastic Ellipsoidal Query)**: input-conditioned, level-specific diagonal coordinate scaling (`18` scalar parameters) prior to ball querying.
- **SA-MR (Sample-Adaptive Mask Routing)**: unsupervised token grouping with straight-through Gumbel-Softmax and sample-conditioned attention bias modulation inside every transformer layer.
- **BSL (Branch Specialization Loss)**: training-only sample-level sharpness and batch-level balance regularization (zero inference parameters or latency overhead).

## Repository Structure

```text
DEAR-Net/
├── train.py                  # Main training & evaluation script (ACTIVE / HmPEAR / JRDB-Act)
├── scheduler.py              # WarmupMultiStepLR scheduler
├── utils.py                  # Logging, distributed & metric helpers
├── requirements.txt          # Minimal Python dependencies
├── assets/
│   └── overview.png          # DEAR-Net architecture overview
├── datasets/
│   ├── active.py             # ACTIVE dataset loader
│   ├── active.list           # Standard cross-subject split list
│   ├── hmpear.py             # HmPEAR outdoor LiDAR dataset loader
│   └── jrdb_act.py           # JRDB-Act multi-label dataset loader
├── models/
│   └── active_pc.py          # DEAR-Net (ACTIVEPC_MoE_v38_nogate_special_loss) & controls
└── modules/
    ├── multilevel_convolution.py  # DA-EEQ & hierarchical point-tube embedding
    ├── transformer_v1.py          # SA-MR masked spatiotemporal transformer
    ├── point_utils.py
    ├── pytorch_utils.py
    ├── setup.py                   # PointNet++ CUDA extension builder
    └── _ext_src/                  # PointNet++ C++/CUDA kernels
```

## Getting Started

### Prerequisites
- Python 3.8+
- PyTorch 1.12.0+ (tested on NVIDIA RTX 4090, CUDA 11.3+)

### Installation

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Compile custom CUDA operators (PointNet++ & kNN):**
   ```bash
   cd modules/
   python setup.py install
   cd ..
   pip install --upgrade https://github.com/unlimblue/KNN_CUDA/releases/download/0.2/KNN_CUDA-0.2-py3-none-any.whl
   ```

## Usage

### Training DEAR-Net on ACTIVE (12 × 768)

```bash
python train.py \
  --dataset active \
  --data-path /path/to/ACTIVE_PC_FINAL \
  --data-meta datasets/active.list \
  --model ACTIVEPC_MoE_v38_nogate_special_loss \
  --geometry full --routing sample --bsl \
  --clip-len 12 --num-points 768 --radius 0.2 --nsamples 32 \
  --dim 512 --depth 5 --heads 8 --dim-head 160 --mlp-dim 1024 \
  --num-tokens-1 16 --num-tokens-2 8 --num-tokens-3 4 \
  --batch-size 16 --epochs 50 --lr 0.01 \
  --lr-warmup-epochs 10 --lr-milestones 20 30 --lr-gamma 0.1 \
  --lb-weight 0.01 \
  --output-dir ./outputs/dear_net_active
```

### Training on HmPEAR / JRDB-Act

Switch `--dataset hmpear` (`--clip-len 12 --num-points 512`) or `--dataset jrdb_act` (`--clip-len 12 --num-points 128`) and point `--data-path` to the corresponding benchmark directory.

### Controlled Ablation Switches

- **Fixed ball**: `--geometry fixed_ball --routing none`
- **Static EEQ (ACTIVE-PC baseline)**: `--geometry static_eeq --routing none`
- **DA-EEQ only**: `--geometry full --routing none`
- **DA-EEQ + SA-MR (w/o BSL)**: `--geometry full --routing sample`
- **Full DEAR-Net**: `--geometry full --routing sample --bsl --lb-weight 0.01`

## Acknowledgements

This codebase builds directly upon [ACTIVE-PC](https://github.com/wangzy01/ACTIVE-Action-from-Robotic-View) and [P4Transformer](https://github.com/hehefan/P4Transformer). We thank the authors for releasing their implementations and benchmarks.
