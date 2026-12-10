<p align="center">
  <a href="https://aaai.org/conference/aaai/aaai-27/"><img src="docs/assets/hero.svg" alt="SAFE — Accepted at AAAI 2027 — with the official AAAI-27 conference mark" width="100%"></a>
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
  <a href="https://aaai.org/conference/aaai/aaai-27/"><img src="docs/assets/badge-aaai.svg" alt="Accepted at AAAI 2027"></a>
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


<p align="center">
  <img src="docs/assets/framework.png" alt="SAFE framework: spectral-anchor reconstruction, frequency enhancement, spectral fluctuation masking, and conditional flow matching" width="100%"><br>
  <sub>The SAFE framework: spectral-anchor reconstruction and spectral-dynamics generation.</sub>
</p>

## Results

SAFE enhances six reconstruction backbones: **OmniAnomaly, AnomalyTransformer, Donut, TimesNet, FITS, and TimeMixer**. The two main plug-and-play tables report **VUS-PR** and relative improvements over each vanilla backbone. The numerical summaries below follow the camera-ready manuscript, including the corrected SAFE+TimesNet results in Table 2. [Full corrected Table 2 and source details](docs/results.md#table-2--univariate-plug-and-play-results).

### Multivariate · TSB-AD-M

<p align="center">
  <a href="docs/assets/table1-multivariate.png"><img src="docs/assets/table1-multivariate.png" alt="Original main-paper Table 1: vanilla versus SAFE across six backbones and seven multivariate dataset groups" width="100%"></a>
</p>

### Univariate · TSB-AD-U

The corrected **AVG row of Table 2** averages the six backbones within each dataset group:

| Dataset group | Vanilla | + SAFE | Relative improvement |
| :--- | ---: | ---: | ---: |
| CATSv2 | 0.1303 | **0.3083** | 136.7% |
| OPPORTUNITY | 0.1766 | **0.6450** | 265.3% |
| LTDB | 0.3130 | **0.4197** | 34.1% |
| MITDB | 0.0990 | **0.1758** | 77.5% |
| MSL | 0.2590 | **0.4077** | 57.4% |
| NAB | 0.1979 | **0.3036** | 53.4% |
| SMAP | 0.3010 | **0.4768** | 58.4% |

[View the full Table 2, including every backbone and the corrected TimesNet row →](docs/results.md#table-2--univariate-plug-and-play-results)

### Average gains across backbones

The macro-average VUS-PR equally averages the seven dataset groups and six backbones in each main table:

| Benchmark | Vanilla | + SAFE |
| :--- | ---: | ---: |
| TSB-AD-M | 0.3138 | **0.4998** |
| TSB-AD-U | 0.2110 | **0.3910** |

[View all dataset-group averages and structured data →](docs/results.md)

<details>
<summary><strong>Appendix · Overall benchmark comparisons </strong></summary>

The following original appendix tables compare SAFE variants with other detectors across five detection metrics and parameter counts. This overall comparison is a separate evaluation setting from the dataset-group plug-and-play study above.

**TSB-AD-U · Univariate**

<p align="center">
  <a href="docs/assets/table7-overall-univariate.png"><img src="docs/assets/table7-overall-univariate.png" alt="Original appendix Table 7: overall univariate TSB-AD-U comparison, including five detection metrics and parameter counts" width="100%"></a>
</p>

**TSB-AD-M · Multivariate**

<p align="center">
  <a href="docs/assets/table8-overall-multivariate.png"><img src="docs/assets/table8-overall-multivariate.png" alt="Original appendix Table 8: overall multivariate TSB-AD-M comparison" width="100%"></a>
</p>

</details>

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
