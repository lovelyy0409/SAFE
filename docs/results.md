# Paper results

These VUS-PR results follow Tables 1 and 2 of the camera-ready SAFE manuscript. Table 2 includes the corrected SAFE+TimesNet row and its dependent AVG values. This is a reporting correction, not a new evaluation of the repository.

The main tables evaluate dataset-group plug-and-play performance. The overall detector comparisons in appendix Tables 7 and 8 are a separate evaluation setting and are unchanged by this correction.

## Table 2 — Univariate plug-and-play results

Each cell lists **Vanilla → SAFE (relative improvement)**, preserving the values and percentages in the camera-ready table. The AVG row equally averages the six backbones within each dataset group. Its relative improvement is calculated from the means before display rounding.

| Backbone | CATSv2 | OPPORTUNITY | LTDB | MITDB | MSL | NAB | SMAP |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| OmniAnomaly | 0.1207 → **0.1711** (↑41.8%) | 0.6083 → **0.8223** (↑35.2%) | 0.3224 → **0.3799** (↑17.8%) | 0.0968 → **0.1506** (↑55.6%) | 0.2491 → **0.4051** (↑62.6%) | 0.1903 → **0.3029** (↑59.2%) | 0.1471 → **0.4101** (↑178.8%) |
| AnomalyTransformer | 0.0526 → **0.3640** (↑592.0%) | 0.0706 → **0.8045** (↑1039.5%) | 0.2654 → **0.4513** (↑70.0%) | 0.0853 → **0.2091** (↑145.1%) | 0.1414 → **0.3921** (↑177.3%) | 0.1362 → **0.2940** (↑115.9%) | 0.0943 → **0.4947** (↑424.6%) |
| Donut | 0.0829 → **0.2809** (↑238.8%) | 0.1793 → **0.6474** (↑261.1%) | 0.3122 → **0.4557** (↑46.0%) | 0.0953 → **0.1834** (↑92.4%) | 0.2036 → **0.4539** (↑122.9%) | 0.1827 → **0.3270** (↑79.0%) | 0.3137 → **0.4803** (↑53.1%) |
| TimesNet | 0.1044 → **0.3589** (↑243.8%) | 0.0531 → **0.6952** (↑1209.2%) | 0.2942 → **0.3893** (↑32.3%) | 0.0836 → **0.1764** (↑111.0%) | 0.3093 → **0.3385** (↑9.4%) | 0.2032 → **0.2945** (↑44.9%) | 0.3846 → **0.4516** (↑17.4%) |
| FITS | 0.1713 → **0.3486** (↑103.5%) | 0.0706 → **0.1882** (↑166.6%) | 0.3364 → **0.3953** (↑17.5%) | 0.0901 → **0.1713** (↑90.1%) | 0.3576 → **0.4567** (↑27.7%) | 0.2443 → **0.3295** (↑34.9%) | 0.4249 → **0.5743** (↑35.2%) |
| TimeMixer | 0.2496 → **0.3263** (↑30.7%) | 0.0776 → **0.7124** (↑818.0%) | 0.3476 → **0.4464** (↑28.4%) | 0.1431 → **0.1638** (↑14.5%) | 0.2929 → **0.3999** (↑36.5%) | 0.2306 → **0.2734** (↑18.6%) | 0.4416 → **0.4500** (↑1.9%) |
| **AVG** | 0.1303 → **0.3083** (↑136.7%) | 0.1766 → **0.6450** (↑265.3%) | 0.3130 → **0.4197** (↑34.1%) | 0.0990 → **0.1758** (↑77.5%) | 0.2590 → **0.4077** (↑57.4%) | 0.1979 → **0.3036** (↑53.4%) | 0.3010 → **0.4768** (↑58.4%) |

## Dataset-group averages

Each value is the AVG row across OmniAnomaly, AnomalyTransformer, Donut, TimesNet, FITS, and TimeMixer within one dataset group. These values are not training-seed averages or averages over every series in the full TSB-AD benchmark.

### TSB-AD-M

| Dataset group | Vanilla | + SAFE | Relative improvement |
| :--- | ---: | ---: | ---: |
| SMD | 0.1725 | **0.3607** | 109.1% |
| MSL | 0.1844 | **0.3022** | 63.9% |
| PSM | 0.1707 | **0.3445** | 101.8% |
| SMAP | 0.1128 | **0.2093** | 85.5% |
| TAO | 0.7809 | **0.8087** | 3.6% |
| SWaT | 0.2002 | **0.4979** | 148.7% |
| Exathlon | 0.5748 | **0.9750** | 69.6% |

### TSB-AD-U

| Dataset group | Vanilla | + SAFE | Relative improvement |
| :--- | ---: | ---: | ---: |
| CATSv2 | 0.1303 | **0.3083** | 136.7% |
| OPPORTUNITY | 0.1766 | **0.6450** | 265.3% |
| LTDB | 0.3130 | **0.4197** | 34.1% |
| MITDB | 0.0990 | **0.1758** | 77.5% |
| MSL | 0.2590 | **0.4077** | 57.4% |
| NAB | 0.1979 | **0.3036** | 53.4% |
| SMAP | 0.3010 | **0.4768** | 58.4% |

## Main-table macro-averages

Each value equally averages the seven dataset groups and six backbones in the corresponding main table, before display rounding.

| Benchmark | Vanilla | + SAFE |
| :--- | ---: | ---: |
| TSB-AD-M | 0.3138 | **0.4998** |
| TSB-AD-U | 0.2110 | **0.3910** |

## Source details

- The corrected SAFE+TimesNet row, in dataset order CATSv2, OPPORTUNITY, LTDB, MITDB, MSL, NAB, SMAP, is **0.3589, 0.6952, 0.3893, 0.1764, 0.3385, 0.2945, 0.4516**.
- The corresponding corrected SAFE AVG values are **0.3083, 0.6450, 0.4197, 0.1758, 0.4077, 0.3036, 0.4768**.
- Values and relative improvements were transcribed from the camera-ready LaTeX and the AVG values were independently checked against its six displayed model rows. VUS-PR is displayed to four decimal places and improvements to one decimal place.
- [Structured AVG data and correction provenance](assets/results.json).
- [Unchanged Table 1 — Multivariate plug-and-play study](assets/table1-multivariate.png).
- [Unchanged Table 7 — Overall TSB-AD-U comparison](assets/table7-overall-univariate.png).
- [Unchanged Table 8 — Overall TSB-AD-M comparison](assets/table8-overall-multivariate.png).

The original PDF crop metadata remains in [paper-tables.json](assets/paper-tables.json). The `table2-univariate.png` screenshot has been refreshed from the corrected camera-ready PDF. The retained `results.png` chart predates the correction and is not displayed in the README.
