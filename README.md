<p align="center">
  <img src="docs/assets/hero.svg" alt="SAFE — Accepted at AAAI 2027 — Spectral-Anchor Guided Flow Matching" width="100%">
</p>

<h1 align="center">SAFE: Enhancing Time Series Anomaly Detection<br>with Spectral-Anchor Guided Flow Matching</h1>

<p align="center">
  <strong>Yuxuan Li</strong> · <strong>Shengnan Tang</strong> · <strong>Chao Li<sup>†</sup></strong><br>
  College of Control Science and Engineering, Zhejiang University<br>
  <a href="mailto:yuxuan.li@zju.edu.cn">yuxuan.li@zju.edu.cn</a> &nbsp;·&nbsp;
  <a href="mailto:tsn@zju.edu.cn">tsn@zju.edu.cn</a><br>
  <sub>Hangzhou 310027, China &nbsp;·&nbsp; † Corresponding author</sub>
</p>

<p align="center">
  <a href="#citation"><img src="docs/assets/badge-aaai.svg" alt="Accepted at AAAI 2027"></a>
  <a href="https://pytorch.org/"><img src="docs/assets/badge-pytorch.svg" alt="PyTorch implementation"></a>
  <a href="LICENSE"><img src="docs/assets/badge-license.svg" alt="Apache 2.0 license"></a>
</p>

<p align="center">
  <a href="#overview"><b>Overview</b></a> &nbsp; / &nbsp;
  <a href="#results"><b>Results</b></a> &nbsp; / &nbsp;
  <a href="#quick-start"><b>Quick start</b></a> &nbsp; / &nbsp;
  <a href="#citation"><b>Citation</b></a>
</p>

> 🎉 **Accepted at AAAI 2027.** This repository contains the PyTorch implementation of SAFE.

## Overview

**One backbone. Two complementary views of anomalies.**

SAFE (**S**pectral-**A**nchor guided **F**low matching **E**nhancement) augments reconstruction-based time series anomaly detectors. The original backbone reconstructs dominant spectral anchors; a lightweight, anchor-conditioned flow-matching branch models spectral dynamics. Together, they reveal deviations in regular structures and irregular temporal behavior.

<table>
  <tr>
    <td width="33%" align="center"><br><strong>01 &nbsp; Spectral anchors</strong><br><sub>Learn dominant spectral structure<br>with the reconstruction backbone.</sub><br><br></td>
    <td width="34%" align="center"><br><strong>02 &nbsp; Conditional flow</strong><br><sub>Generate spectral dynamics<br>under anchor guidance.</sub><br><br></td>
    <td width="33%" align="center"><br><strong>03 &nbsp; Plug &amp; play</strong><br><sub>Combine reconstruction and generation<br>for complementary anomaly evidence.</sub><br><br></td>
  </tr>
</table>

<p align="center">
  <img src="docs/assets/framework.png" alt="SAFE framework: spectral-anchor reconstruction, frequency enhancement, spectral fluctuation masking, and conditional flow matching" width="100%"><br>
  <sub>The SAFE framework: spectral-anchor reconstruction and spectral-dynamics generation.</sub>
</p>

## Results

**VUS-PR improves across the dataset groups shown in the paper.** The figure reports the paper's average over six backbones within each dataset group: OmniAnomaly, AnomalyTransformer, Donut, TimesNet, FITS, and TimeMixer. Higher is better.

<p align="center">
  <img src="docs/assets/results.png" alt="Paper-reported VUS-PR: vanilla backbones and SAFE, averaged across six backbones for seven multivariate and seven univariate dataset groups" width="100%"><br>
  <sub>Paper-reported results on TSB-AD-M and TSB-AD-U. <a href="docs/results.md">View the numbers and aggregation details ↗</a></sub>
</p>

## Quick start

### 1 · Install

Use a Python environment with **CUDA-enabled PyTorch**; sampling currently requires an NVIDIA GPU.

```bash
git clone https://github.com/lovelyy0409/SAFE.git
cd SAFE
python -m pip install -r requirements-safe.txt
```

### 2 · Prepare data

Download [TSB-AD-U](https://www.thedatum.org/datasets/TSB-AD-U.zip) or [TSB-AD-M](https://www.thedatum.org/datasets/TSB-AD-M.zip). Place extracted CSV files in `Datasets/TSB-AD-U/` or `Datasets/TSB-AD-M/`. Dataset terms and file naming are described in the [dataset notes](Datasets/README.md).

### 3 · Run

Run from the repository root. SAFE uses the implementation name **`FMTS`**.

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

The current default backbone is **AnomalyTransformer**. Backbone selection and training defaults live in [`FMTS.py`](TSB_AD/models/FMTS.py); scores and metrics are saved under `eval/`. The `--file_lsit` spelling follows the existing runners. To try one series, supply a CSV containing a `file_name` header and one dataset filename.

<details>
<summary><strong>Explore the implementation</strong></summary>

| File | Role |
| :--- | :--- |
| [`TSB_AD/models/FMTS.py`](TSB_AD/models/FMTS.py) | Training, conditional generation, and anomaly scoring |
| [`TSB_AD/models/LearnableFFT.py`](TSB_AD/models/LearnableFFT.py) | Learnable spectral-anchor extraction |
| [`TSB_AD/models/Freq.py`](TSB_AD/models/Freq.py) | Frequency-enhanced temporal representations |
| [`TSB_AD/models/MLP.py`](TSB_AD/models/MLP.py) | Conditional velocity network |
| [`benchmark_exp/`](benchmark_exp/) | Univariate and multivariate evaluation runners |
| [`Datasets/File_List/`](Datasets/File_List/) | Benchmark file lists |

</details>

## Citation

If SAFE is useful to your research, please consider citing our paper:

```bibtex
@inproceedings{li2027safe,
  title     = {{SAFE}: Enhancing Time Series Anomaly Detection with Spectral-Anchor Guided Flow Matching},
  author    = {Li, Yuxuan and Tang, Shengnan and Li, Chao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  url       = {https://github.com/lovelyy0409/SAFE}
}
```

## Acknowledgments

Built on [TSB-AD](https://github.com/TheDatumOrg/TSB-AD) and the detector implementations credited in the source files. Please also cite Qinghua Liu and John Paparrizos, *The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection Benchmark*, NeurIPS 2024, when using its datasets or evaluation protocol.

Code is available under the [Apache 2.0 license](LICENSE). Dataset terms are described in the [dataset notes](Datasets/README.md).

---

<p align="center"><sub>SAFE · AAAI 2027 · Zhejiang University<br>If this project helps your research, a ⭐ is always appreciated.</sub></p>
