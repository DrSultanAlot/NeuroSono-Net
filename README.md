# NeuroSono-Net: Federated Learning for Privacy-Preserving Multi-Institution Neonatal Brain Ultrasound Diagnosis

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

Official reproducibility package for the paper:

> **NeuroSono-Net: Federated Learning for Privacy-Preserving Multi-Institution Neonatal Brain Ultrasound Diagnosis**  
> *Computers, Materials & Continua (CMC), 2025*

---

## Overview

NeuroSono-Net is a federated learning framework for privacy-preserving neonatal brain ultrasound diagnosis. It classifies five conditions — Normal, IVH Grade I–II, IVH Grade III–IV, Periventricular Leukomalacia (PVL), and Hydrocephalus — across simulated multi-institutional data partitions without sharing raw patient data.

**Key results (5-partition federated simulation, 36,888 images):**

| Metric | Value |
|---|---|
| Accuracy | 94.8% |
| Sensitivity | 93.2% |
| Specificity | 95.8% |
| Weighted F1-Score | 94.1% |
| AUC-ROC | 0.947 |
| Communication reduction vs. FedAvg | 46.8% |
| Inference latency (A100 / T4) | 12.3 ms / 34.2 ms |
| Privacy guarantee | ε=1.0, δ=10⁻⁵ (DP-SGD, RDP accountant) |

---

## Repository Structure

```
NeuroSono-Net-Reproducibility/
├── README.md
├── requirements.txt
├── environment.yml
├── setup.py
├── LICENSE
├── CITATION.cff
├── .zenodo.json
├── REPRODUCIBILITY.md
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── model.py          # NeuroSono-Net architecture (Eqs. 2–8)
│   ├── federated.py      # FL algorithms (Alg. 1 & 2, Eq. 14)
│   ├── privacy.py        # DP-SGD, clipping, noise (Eqs. 10–13, 20)
│   ├── attention.py      # Spatial + channel attention (Eqs. 5–7)
│   ├── data_loader.py    # Dataset loaders for all sources
│   ├── preprocessing.py  # CLAHE + z-score normalization (Eq. 1)
│   ├── train.py          # Federated training loop
│   ├── evaluate.py       # Metrics: accuracy, sensitivity, AUC-ROC
│   └── utils.py          # Logging, seeding, helpers
│
├── config/
│   ├── config.yaml           # Main config (batch=32, lr=1e-3, Adam)
│   ├── hyperparameters.yaml  # Kernel sizes, reduction ratio, λ
│   ├── partition_config.yaml # 5-partition non-IID setup
│   └── privacy_config.yaml   # ε, δ, σ=1.1, clipping C
│
├── notebooks/
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_model_training.ipynb
│   ├── 03_evaluation.ipynb
│   └── 04_figure_generation.ipynb
│
├── scripts/
│   ├── run_experiment.py   # Full experiment entry point
│   ├── run_ablation.py     # Table 6 ablation study
│   ├── run_baselines.py    # All 6 baseline methods
│   └── generate_figures.py # Figures 1–9
│
├── data/
│   ├── README.md           # Data source descriptions + DOIs
│   ├── data_download.py    # Download from Zenodo/Kaggle
│   └── data_preprocessing.py # Partition creation
│
├── results/
│   ├── logs/
│   ├── checkpoints/
│   └── figures/
│
├── tests/
│   ├── test_model.py
│   ├── test_federated.py
│   └── test_data.py
│
├── docker/
│   └── Dockerfile
│
└── docs/
    └── API_REFERENCE.md
```

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/your-repo/NeuroSono-Net-Reproducibility.git
cd NeuroSono-Net-Reproducibility
pip install -r requirements.txt
```

### 2. Download datasets

```bash
python data/data_download.py --all
```

See `data/README.md` for manual download instructions and DOIs.

### 3. Preprocess and partition

```bash
python data/data_preprocessing.py --output_dir data/partitions/
```

### 4. Run full experiment

```bash
python scripts/run_experiment.py --config config/config.yaml
```

### 5. Run ablation study

```bash
python scripts/run_ablation.py --config config/config.yaml
```

### 6. Run baselines

```bash
python scripts/run_baselines.py --config config/config.yaml
```

### 7. Generate figures

```bash
python scripts/generate_figures.py --results_dir results/
```

---

## Docker (recommended for exact reproducibility)

```bash
docker build -t neurosono-net docker/
docker run --gpus all -v $(pwd)/data:/app/data -v $(pwd)/results:/app/results neurosono-net python scripts/run_experiment.py
```

---

## Hardware Requirements

| Component | Minimum | Recommended |
|---|---|---|
| GPU | NVIDIA T4 (16 GB) | NVIDIA A100 (40 GB) |
| RAM | 32 GB | 64 GB |
| Storage | 50 GB | 100 GB |
| Python | 3.9+ | 3.10 |

Expected runtimes (per federated round, 5 partitions):

- NVIDIA A100: ~2.8 min/round × 100 rounds ≈ 4.7 h total
- NVIDIA T4: ~4.5 min/round × 100 rounds ≈ 7.5 h total

---

## Citation

```bibtex
@article{neurosononet2025,
  title   = {NeuroSono-Net: Federated Learning for Privacy-Preserving Multi-Institution Neonatal Brain Ultrasound Diagnosis},
  journal = {Computers, Materials \& Continua},
  year    = {2025}
}
```

---

## License

MIT License. See [LICENSE](LICENSE).
