<div align="center">

# SAFE

### Enhancing Time Series Anomaly Detection<br>with Spectral-Anchor Guided Flow Matching

**Spectral anchors · Conditional generation · Complementary anomaly evidence**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-4465a8.svg)](LICENSE)
![Framework: PyTorch](https://img.shields.io/badge/Framework-PyTorch-ee6b45.svg)
![Task: Time Series Anomaly Detection](https://img.shields.io/badge/Task-Time%20Series%20Anomaly%20Detection-64748b.svg)

[Overview](#overview) · [Quick start](#quick-start) · [Code map](#code-map)

</div>

## Overview

SAFE (**S**pectral-**A**nchor guided **F**low matching **E**nhancement) is a plug-and-play framework for time series anomaly detection. It combines a detector that reconstructs dominant spectral anchors with a lightweight, anchor-conditioned flow-matching branch that models spectral dynamics. The two branches provide complementary anomaly scores.

<p align="center">
  <img src="docs/assets/framework.png" alt="SAFE framework: spectral-anchor reconstruction, frequency enhancement, spectral fluctuation masking, and conditional flow matching" width="100%">
  <br><sub>Framework overview, extracted from the SAFE manuscript.</sub>
</p>

## Quick start

Use a Python environment with CUDA-enabled PyTorch installed. The current implementation requires an NVIDIA GPU for sampling.

```bash
python -m pip install -r requirements-safe.txt
```

Download [TSB-AD-U](https://www.thedatum.org/datasets/TSB-AD-U.zip) or [TSB-AD-M](https://www.thedatum.org/datasets/TSB-AD-M.zip) and place the extracted CSV files in `Datasets/TSB-AD-U/` or `Datasets/TSB-AD-M/`. Dataset files are distributed separately; see [dataset notes](Datasets/README.md).

Run from the repository root:

```bash
# Univariate evaluation
python -m benchmark_exp.Run_Detector_U \
  --AD_Name FMTS \
  --dataset_dir Datasets/TSB-AD-U/ \
  --file_lsit Datasets/File_List/TSB-AD-U-Eva.csv \
  --save true

# Multivariate evaluation
python -m benchmark_exp.Run_Detector_M \
  --AD_Name FMTS \
  --dataset_dir Datasets/TSB-AD-M/ \
  --file_lsit Datasets/File_List/TSB-AD-M-Eva.csv \
  --save true
```

SAFE uses the implementation name **`FMTS`**. The current default backbone is **AnomalyTransformer**; backbone selection and training defaults are in `TSB_AD/models/FMTS.py`. Scores and metrics are written under `eval/`. The argument `--file_lsit` follows the spelling in the existing runners. To try one series first, supply a CSV with a `file_name` header and one dataset filename.

## Code map

| File | Purpose |
| :--- | :--- |
| [`TSB_AD/models/FMTS.py`](TSB_AD/models/FMTS.py) | SAFE training, conditional generation, and anomaly scoring |
| [`TSB_AD/models/LearnableFFT.py`](TSB_AD/models/LearnableFFT.py) | Learnable spectral-anchor extraction |
| [`TSB_AD/models/Freq.py`](TSB_AD/models/Freq.py) | Frequency-enhanced temporal representations |
| [`TSB_AD/models/MLP.py`](TSB_AD/models/MLP.py) | Conditional velocity network |
| [`benchmark_exp/`](benchmark_exp/) | Univariate and multivariate evaluation runners |
| [`Datasets/File_List/`](Datasets/File_List/) | Benchmark file lists |

## Acknowledgments

This implementation builds on [TSB-AD](https://github.com/TheDatumOrg/TSB-AD) and the detector implementations credited in the source files. Please also cite the TSB-AD benchmark when using its datasets or evaluation protocol: Qinghua Liu and John Paparrizos, *The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection Benchmark*, NeurIPS 2024.

Code is provided under the [Apache 2.0 license](LICENSE). Dataset terms are described in the [dataset notes](Datasets/README.md).
