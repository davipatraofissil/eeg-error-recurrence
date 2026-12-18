# Neurophysiology of Error Recurrence

**Stepwise Collapse of Midfrontal Theta Oscillations and Temporal Horizon Overrun Across Two Independent Human EEG Cohorts**

Author: **Davi Santos** (Independent Researcher, Computational Neuroscience)  
Manuscript (Portuguese + English Abstract): [`Artigo_Neurofisiologia_Reincidencia_Erro.md`](Artigo_Neurofisiologia_Reincidencia_Erro.md)

## Overview

This repository provides reproducible Python pipelines, aggregated subject-level tables, waveform/time-frequency summaries, and publication figures investigating why humans repeat consecutive errors (`Err->Err`) immediately after an initial error even when early error detection (`ERN`) remains intact.

Analyses span **460 human participants** and **399,536 trials** across two open-access CC0 OpenNeuro cohorts recorded on distinct EEG platforms:

- **Cohort 1 (Discovery):** OpenNeuro [`ds007139`](https://doi.org/10.18112/openneuro.ds007139.v1.0.0) (32-channel BrainProducts, ERP CORE Flanker; n = 288 behavioral, n = 62 ERP, n = 58 continuous TFR/PLV).
- **Cohort 2 (External Replication):** OpenNeuro [`ds004883`](https://doi.org/10.18112/openneuro.ds004883.v1.0.1) (129-channel EGI Geodesic Sensor Net, three Flanker variants across two sites; n = 172 behavioral, n = 38 EEG `task-ffb`, n = 24 EEG `task-ffc`).

## Key Findings

- **Post-error behavioral split:** Corrected errors (`Err->Cor`) induced post-error slowing in both cohorts (`+19.3 ms`, `p = 4.15e-23`; `+12.5 ms`, `p = 2.73e-17`), while repeated errors (`Err->Err`) followed premature acceleration (`-42.6 ms`, `p = 5.61e-13`; `-71.1 ms`, `p = 1.02e-36`).
- **Intact early alarm, collapsed control:** Early `ERN` remained preserved (`Fz p = 0.295`; `Cz p = 0.153`), while `Err->Err` showed a 76% drop in `FM-Theta Cz` (`+1.22` vs `+0.29 dB`, `d = +0.77`, `p = 2.49e-7`, `FDR = 3.74e-6`), reduced `Pe CPz` (`p = 0.0019`), and reduced `PLV Fz-Pz` (`p = 0.0047`).
- **Three-state cascade & cross-platform replication:** `FM-Theta Cz` halved at recurrence onset (`S2`, `d = +0.56`, `p = 1.30e-4`) and dropped below baseline in sustained cascades (`S3`, `+1.08` to `-0.82 dB`, `d = +1.23`, `p = 1.54e-5`). Paced `task-ffc` in `ds004883` independently replicated the `S3` `FM-Theta Cz (E129)` collapse (`+1.56` to `-0.10 dB`, `d = +0.82`, `p = 0.0051`).

## Repository Contents

| Scripts | Purpose |
| :--- | :--- |
| `01_auditoria_comportamental_ds007139.py` | Behavioral audit and sequential error metrics for `ds007139` |
| `02_replicacao_comportamental_ds004883.py` | Behavioral replication across three Flanker tasks in `ds004883` |
| `03_eeg_ds007139_pipeline.py` | ERP (`ERN`/`Pe`), congruence matching, and linear decoding (`ds007139`) |
| `04_eeg_replicacao_ds004883.py` | External EEG replication (`ds004883`, `task-ffb`) |
| `05_tfr_conectividade_ds007139.py` | Continuous Morlet TFR and trial-count-matched `PLV` (`ds007139`) |
| `06_figuras_coorte1.py` | Generates `Fig1`, `Fig2`, and `Fig3` from cached CSV/NPZ outputs |
| `07_tres_estados_cascata_ds007139.py` | Three-state cascade decomposition (`S1`, `S2`, `S3`) in `ds007139` |
| `08_replicacao_ffc_ds004883.py` | Three-state cascade replication in `ds004883` (`task-ffc`) |
| `09_figura4_cascata_replicacao.py` | Generates `Fig4` from cached CSV/NPZ outputs |

Aggregated outputs (`*.csv`, `*.npz`), literature metadata (`referencias_pubmed.json`), and figures (`Fig1_*.png` to `Fig4_*.png`) are included so figures can be regenerated directly without re-downloading raw EEG recordings.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Regenerate all figures directly from included summary outputs:
python3 06_figuras_coorte1.py
python3 09_figura4_cascata_replicacao.py
```

Running scripts `01` through `05`, `07`, and `08` fetches raw BIDS files directly from the public OpenNeuro S3 buckets (`ds007139` and `ds004883`) and requires `curl` and network access.

## Data Sources & License

- **Upstream EEG datasets:** Creative Commons Zero (CC0) via OpenNeuro (`ds007139` v1.0.0 and `ds004883` v1.0.1). No raw participant recordings are redistributed in this repository.
- **Code & analysis:** MIT License (see [`LICENSE`](LICENSE)).
