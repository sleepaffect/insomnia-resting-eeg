# Resting EEG processing and analysis

**English** | [中文](README.zh-TW.md)

Stages 1–3 convert NeuroGuide EEG recordings to EDF, preprocess the recordings
and extract spectral features. The repository contains code only. The
preprocessing and the statistical analyses of the *Sleep Medicine* manuscript
are in [`04_manuscript_sleepmed_r1/`](04_manuscript_sleepmed_r1/README.md).

---

## Processing stages

| Stage | Language | Input | Output |
|-------|----------|-------|--------|
| `01_ng2edf` | Python | folder of `.ng` | `.edf` |
| `02_preprocess_eeglab` | MATLAB + EEGLAB | `.edf` | `psd_<ID>.mat`, band-power CSV |
| `03_features` | Python | `psd_*.mat` | feature CSVs (traditional power + FOOOF) |

See each stage's `README.md` for full detail.

---

## Repository structure

```
.
├── README.md                 # this file (English)
├── README.zh-TW.md           # 中文版
├── LICENSE                   # BSD 3-Clause
├── requirements.txt          # pinned Python dependencies
├── .gitignore                # excludes all data + caches
├── CHANGELOG.md
├── 01_ng2edf/                # Python, NeuroGuide .ng to EDF
│   ├── ng2edf.py
│   ├── NG_FORMAT.md              # byte-level description of the .ng format
│   ├── tests/                    # unit tests on synthetic .ng files
│   └── README.md
├── 02_preprocess_eeglab/     # MATLAB, preprocessing and PSD export
│   ├── run_pipeline_auto.m       # fully automated entry
│   ├── run_pipeline_manual.m     # human-in-the-loop entry
│   ├── master_pipeline.m         # orchestrator (step1 … step5)
│   ├── step1_preprocess.m … step5_export_bandpower.m
│   ├── review_ica_smart.m / review_epochs_smart.m   # manual confirmation
│   ├── config/                   # paths, thresholds, bands, pipeline version
│   ├── helpers/                  # shared functions (bad-channel, rank, RNG, QC …)
│   ├── chan_locs/                # bundled 10-20 channel-location file
│   └── README.md
├── 03_features/              # Python, band power and FOOOF from PSD
│   ├── compute_features.py
│   └── README.md
└── 04_manuscript_sleepmed_r1/   # study-specific code for the Sleep Medicine manuscript
    ├── matlab_pipeline_v2.3/     # preprocessing as run for the analysed data
    ├── analysis/                 # statistical analyses (Python)
    └── README.md
```

---

## Requirements

### Python (stages 1 & 3)

```bash
pip install -r requirements.txt
```

- Stage 1 (conversion) needs only `numpy`.
- Stage 3 (features) needs `numpy / scipy / pandas / fooof`.
- FOOOF 1.x requires `numpy < 2` (pinned in `requirements.txt`).

### MATLAB (stage 2)

- MATLAB R2020a or newer.
- [EEGLAB](https://sccn.ucsd.edu/eeglab/) (2021 or newer), installed separately and added to the MATLAB path.
- EEGLAB plugins: `clean_rawdata`, `ICLabel`, `firfilt`, `CleanLine`, `Picard`. To use
  extended Infomax instead of Picard, set `thr.ica.algorithm = 'runica'` in
  `config/config_thresholds.m`; the pipeline does not switch method by itself.
- EEGLAB is **not** bundled here. Add it yourself (`addpath('/path/to/eeglab'); eeglab nogui;`); the pipeline auto-detects its location.

---

## Quick start

```bash
# 1) Convert NeuroGuide files to EDF   (add --events for a per-file table of recording splices)
python 01_ng2edf/ng2edf.py --input /path/to/raw_ng --output /path/to/raw_edf
```

Stage 1 prints a warning for every recording that contains a *splice*, a
discontinuity most likely left by an acquisition pause. The EDF does not mark
it, so keep epochs and filters from spanning it (see
[`01_ng2edf/README.md`](01_ng2edf/README.md#events-recording-splices)).

```matlab
% 2) MATLAB preprocessing (inside an interactive MATLAB session)
addpath('/path/to/eeglab');  eeglab nogui;
cd 02_preprocess_eeglab
run_pipeline_manual('/path/to/raw_edf')   % human-confirmed
% or run_pipeline_auto('/path/to/raw_edf') % fully automated
```

```bash
# 3) Extract features from PSD files
python 03_features/compute_features.py \
    --psd-dir /path/to/outputs/psd_mat --out-dir /path/to/features
```

---

## Preprocessing: two modes (automated vs. manual confirmation)

Stage 2 offers two equivalent one-command entry points that share identical
step1–step5 logic and parameters; they differ only in how the *ambiguous*
decisions are made:

- **`run_pipeline_auto`** — every ICA component and epoch is decided
  automatically (ICLabel + rule-based rejection). Best for fast batch processing.
- **`run_pipeline_manual`** — the machine runs the
  heavy steps, then a human confirms two ambiguous decisions: mid-confidence
  ICA components (`review_ica_smart`, showing topography / spectrum / activation)
  and epoch rejection for low-quality subjects (`review_epochs_smart`).
  High/low-confidence cases are auto-handled; human decisions are saved to
  `outputs/decisions/<ID>_ica_decisions.json` and reused on re-runs.

The data in the *Sleep Medicine* manuscript were preprocessed with the version in
`04_manuscript_sleepmed_r1/matlab_pipeline_v2.3`, run automatically with the same
thresholds, and its output was then checked by eye.

---

## Design principles

- Each run uses fixed seeds, records the Git revision and tool versions, and
  writes JSON manifests and CSV logs. The seed for each recording is derived
  from its subject ID and the global seed.
- Stage 3 computes traditional band power and FOOOF from the same PSD using the
  same band definitions.
- `master_methods_export` (stage 2) auto-generates a
  COBIDAS-style Methods paragraph draft from the actual settings.

### Frequency bands (literature standard)

- **Primary bands** (continuous, non-overlapping; the denominator of relative
  power): Delta 1–4, Theta 4–8, Alpha 8–13, Beta 13–30, Gamma 30–45 Hz.
- **Derived sub-bands** (reported as a share of the same total, not in the
  denominator): Alpha1 8–10, Alpha2 10–13, Beta1 13–18, Beta2 18–24,
  Beta3 24–30, HighBeta 30–40 Hz.
- Relative power = band absolute power / sum of the 5 primary bands
  (= a single continuous 1–45 Hz integral) × 100.

---

## Data privacy

No raw EEG files, participant-level clinical data, database files, identifier
mappings, or study-specific subject codes are included in this repository.
Access to participant-level data is restricted by institutional ethics approval,
participant consent, and privacy regulations.

Stage 1 writes a de-identified case code from the input folder name into the EDF
patient field. It does not copy identifiers from the NeuroGuide header
(see [`01_ng2edf/NG_FORMAT.md`](01_ng2edf/NG_FORMAT.md#13-privacy)).

---

## License

This repository contains de-identified and generalized research code derived
from an internal EEG analysis pipeline developed for the associated manuscript.
The code is released under the **BSD 3-Clause License** (see `LICENSE`).

This public release was prepared by extracting, de-identifying, and generalizing
the reusable analysis components from the laboratory's internal study-specific
pipeline.

---

## Authorship and de-identification

The authors designed the analyses, developed the code and are responsible for it.
To avoid releasing participant data, the scripts were re-edited with Claude
(Anthropic) before release to remove participant identifiers, participant-level
filenames and local paths. Claude was also used for coding assistance.
Identifiers and paths are read from private local settings or replaced with
examples. The authors reviewed the de-identified code before its initial release.

The released analysis scripts were rerun from the exported spectra, and their
output matches the results used in the manuscript.

---

## Citation

The released code supports reproducibility of the EEG conversion, preprocessing,
PSD extraction, and feature-generation workflow. Please cite the associated
manuscript and this repository when reusing or adapting the code.

Archived version for the first revision of the manuscript: v2.0.2,
https://doi.org/10.5281/zenodo.24415381. The statistical analyses were added
after that version and will be archived with the second revision (v2.1.0).

**Suggested Data/Code Availability statement (for the manuscript):**

> The de-identified code for EEG conversion, preprocessing and spectral
> extraction, and for the statistical analyses, is available at
> https://github.com/sleepaffect/insomnia-resting-eeg. Raw EEG recordings,
> participant-level clinical data, database files, and identifier mappings are
> not publicly available because the ethics approval and participant consent for
> this study did not include public sharing of participant-level data and
> because the data are subject to institutional privacy restrictions.

---

## Maintainers

**Sleep and Affective Science Lab** (睡眠與情緒科學研究室)
Division of Clinical Psychology, Department of Psychology, Asia University
Website: https://sleepaffect.org

## Acknowledgements

Built on [EEGLAB](https://sccn.ucsd.edu/eeglab/) (preprocessing/ICA), the
[ICLabel](https://github.com/sccn/ICLabel) and `clean_rawdata` plugins, and
[FOOOF / specparam](https://fooof-tools.github.io/fooof/) (spectral
parameterization).
