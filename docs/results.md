# Paper results

## Original manuscript tables

The README shows direct, 288-DPI PDF crops with the original captions and table entries:

- [Table 1 — Multivariate plug-and-play study](assets/table1-multivariate.png), main manuscript, page 5.
- [Table 2 — Univariate plug-and-play study](assets/table2-univariate.png), main manuscript, page 5.
- [Aggregate chart](assets/results.png), visualizing the AVG rows of Tables 1 and 2.
- [Table 7 — Overall TSB-AD-U comparison](assets/table7-overall-univariate.png), extended manuscript, page 13; collapsed in the README.
- [Table 8 — Overall TSB-AD-M comparison](assets/table8-overall-multivariate.png), extended manuscript, page 13; collapsed in the README.

The overall benchmark comparisons and the dataset-group plug-and-play study are separate experiments in the paper. Their numbers should be read within their own evaluation setting. Crop locations and source document checksums are recorded in [paper-tables.json](assets/paper-tables.json).

## Aggregate chart data

These are the VUS-PR values in the **AVG rows** of the SAFE manuscript's multivariate and univariate comparison tables. Each value averages the six backbones within one dataset group: OmniAnomaly, AnomalyTransformer, Donut, TimesNet, FITS, and TimeMixer. Higher is better.

These are paper-reported results. They are not a new evaluation of this repository, and they are not averages over every series in the full TSB-AD benchmark.

## TSB-AD-M

| Dataset group | Vanilla | + SAFE |
| :--- | ---: | ---: |
| SMD | 0.1725 | **0.3607** |
| MSL | 0.1844 | **0.3022** |
| PSM | 0.1707 | **0.3445** |
| SMAP | 0.1128 | **0.2093** |
| TAO | 0.7809 | **0.8087** |
| SWaT | 0.2002 | **0.4979** |
| Exathlon | 0.5748 | **0.9750** |

## TSB-AD-U

| Dataset group | Vanilla | + SAFE |
| :--- | ---: | ---: |
| CATSv2 | 0.1303 | **0.3029** |
| OPPORTUNITY | 0.1766 | **0.6479** |
| LTDB | 0.3130 | **0.4292** |
| MITDB | 0.0990 | **0.1737** |
| MSL | 0.2590 | **0.4046** |
| NAB | 0.1979 | **0.3000** |
| SMAP | 0.3010 | **0.4766** |

The structured values are also available in [results.json](assets/results.json).
