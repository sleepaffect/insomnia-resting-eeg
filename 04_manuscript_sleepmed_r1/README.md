# Code for the Sleep Medicine manuscript

> Language: **English** · [繁體中文](README.zh-TW.md)

Study-specific code for the revised manuscript on insomnia symptom severity and
waking periodic beta activity (manuscript SLEEP-D-26-02563). The folders
`01_ng2edf`, `02_preprocess_eeglab` and `03_features` in this repository are the
general, reusable pipeline; this folder holds the preprocessing as it was run
for the manuscript and the statistical analyses.

**No participant data are included.** Raw recordings, questionnaire data,
participant identifiers and all analysis outputs stay with the research team, as
required by the ethics approval. The code therefore cannot be re-run without
access to the data, but each step can be read here.

```
04_manuscript_sleepmed_r1/
├── matlab_pipeline_v2.3/   # MATLAB + EEGLAB: preprocessing as run for the analysed data
└── analysis/               # Python: statistical analyses
```

The MATLAB code is annotated in Traditional Chinese; the Python comments are in
English.

## `matlab_pipeline_v2.3/` — preprocessing

Automated, with one set of fixed thresholds for all participants
(`config/config_thresholds.m`): band-pass filter, bad-channel detection and
interpolation, CleanLine, ICA with PICARD, ICLabel-based component removal,
average reference, epoching and epoch rejection, then spectral export. A trained
researcher also checked the flagged components and the retained epochs by eye.
All EEG results in the revised manuscript come from this version, apart from the
comparison with the earlier run in Supplementary Table S4.

| File | Purpose |
|---|---|
| `run_all_v23.m` | Entry point: steps 1–5 for all recordings |
| `run_step6_v23.m` | Entry point: step 6 only |
| `step1_preprocess.m` … `step3_epoch_reject.m` | Filtering, channels, ICA, epochs |
| `step4_export_psd.m` | Power spectra averaged over 60 epochs |
| `step5_export_epoch_psd.m` | Power spectra for each epoch |
| `step6_export_psd_laplacian.m` | Spectra after a spherical-spline surface Laplacian |
| `validation_runica_vs_picard.m`, `validation_test_retest.m` | Checks of the ICA algorithm and of run-to-run reproducibility |
| `review_ica_smart.m`, `review_epochs_smart.m` | Optional keyboard review, not part of the automated run |
| `config/` | Paths, pipeline settings, thresholds, frequency bands |
| `CHANGELOG_v2.3.md` | Changes from the previous pipeline version |

`config/config_paths.m` is a template: data locations are read from the
environment variables `EEG_RAW_EDF_DIR`, `EEG_RAW_NG_DIR` and `EEGLAB_DIR`.
Participants excluded before preprocessing are listed in a local file,
`config/excluded_subjects.txt`, which is not part of the repository.

## `analysis/` — statistical analyses

The scripts start from the spectra written by `step4_export_psd.m` and the
questionnaire database. Each one is run on its own and writes its tables to a
folder under `outputs/analysis/`. `r1` and `r2` in the file names mark the
revision round in which a script was written.

| Script | Content | Reported in |
|---|---|---|
| **Spectral measures** | | |
| `task_b_fooof_full.py` | Spectral parameterisation (FOOOF 1.1.1) of each channel; parameters averaged over the scalp and by region | all analyses |
| `task_f_recompute_relpower.py` | Relative and absolute band power | all analyses |
| **Symptom dimensions and severity groups** | | |
| `task_r1w_pc_interpretation.py` | Principal component analysis of the seven ISI items, parallel analysis, bootstrap congruence of the loadings | main text, Table S1 |
| `task_r2a_dimension_correlates.py` | The two dimensions: correlates outside the ISI, and the 16 EEG measures | main text, Table S1 |
| `task_e2_bootstrap_selectK.py`, `task_r1b_k234_comparison.py` | K-means solutions with two to six clusters: bootstrap stability and validity indices | main text |
| `task_r1e_clustering_robustness.py` | Gap statistic; agreement among nine clustering methods | main text, Table S1 |
| **Group contrasts** | | |
| `task_r2c_group_contrasts.py` | Sample characteristics; contrasts between the severity groups and healthy controls without and with covariates (Models 1 and 2); equivalence test and Bayes factors | main text |
| `task_r1i_mood_adjustment.py` | Contrasts before and after adjustment for BDI-II and BAI, including the central measures | main text |
| **Form of the severity association** | | |
| `task_r1a_severity_form.py` | Effect sizes by ISI band; functional forms; scan for the largest step with permutation test and bootstrap | main text, Table S2 |
| `task_r1u_shape_robust.py` | Spline against a linear association, overall association, HC3 standard errors, wild bootstrap for the step; pooled effect sizes by minimum ISI total | main text, Table S2 |
| `task_r1g_followup.py` | Slopes and hinge model, regrouping with a minimum ISI total of 10–12, largest step for each measure; detection of the beta peak, narrower fitting ranges, adjustment for the aperiodic parameters | Tables S2, S4 |
| **Frequency range and scalp distribution** | | |
| `task_r1h_beta_characterisation.py` | Cluster-based permutation tests across frequency; effect sizes at each electrode | main text, Table S3 |
| `task_r1n_beta_subbands.py` | Beta sub-bands and 30–45 Hz power | main text, Table S3 |
| **Muscle activity, preprocessing and vigilance** | | |
| `task_r1c_sensitivity_emg_vigilance.py` | High-frequency power, vigilance markers and the aperiodic exponent as covariates; regions | Tables S3, S4 |
| `task_r1d_preproc_qc.py` | Preprocessing summary by group, preprocessing metrics as covariates, restricted samples | main text, Table S4 |
| `task_r1t_surface_laplacian.py` | Average reference and surface Laplacian | main text, Table S4 |
| `task_r1s_vigilance_epochs.py` | Vigilance markers for each epoch; periodic beta without the flagged epochs | main text, Table S4 |
| `task_r2b_theta.py` | Periodic theta without the flagged epochs, and aperiodic-adjusted 4–8 Hz power | main text, Table S4 |
| `task_r1p_picard_comparison.py` | Agreement between the analysed and the earlier preprocessing run | Table S4 |
| **Heart rate variability (exploratory)** | | |
| `task_r1q_hrv_recompute.py` | Heart rate variability from the raw electrocardiograms, with quality control | Table S5 |
| `task_r1m_hrv_convergence.py` | Associations with the EEG measures | Table S5 |
| **Shared code** | | |
| `_dynamic_n.py`, `_r1_common.py` | Sample definition, data loading, the two K-means groups, effect sizes | |
| `_r1_spectra.py` | Aperiodic-adjusted spectra by channel | |

Order: `task_b` and `task_f` first. `task_e2` comes before `task_r1b` and
`task_r1e`, `task_r1g` before `task_r1u`, and `task_r1q` before `task_r1m`. The
others can be run in any order.

Not included: the scripts that only lay out tables and figures, and the reader
for the electrocardiogram files (BioGraph Infiniti format) that `task_r1q`
imports.

### Inputs

- `outputs/analysis/S10_fooof_psd_input/psd_<ID>.mat`: the spectra from step 4.
- A SQLite database of questionnaire data; the columns read are listed in the
  `SELECT` statements.
- The `outputs/` folder of the MATLAB pipeline, for the preprocessing manifests
  (`task_r1d`), the spectra of each epoch (`task_r1s`, `task_r2b`) and the
  Laplacian spectra (`task_r1t`).
- The raw electrocardiograms (`task_r1q`).

Paths and the identifiers of excluded participants are read from
`local_settings.json`, which is kept on the local machine;
`local_settings.example.json` shows the format. The environment variables
`PSYML_DB`, `EEG_PIPELINE_ROOT` and `PSYML_HRV_RAW` take precedence.
`PSYML_ALT_PSD` gives the folder with the spectra of the earlier preprocessing
run (`task_r1p`).

### Environment

Python 3.12; package versions are in `analysis/requirements.txt`.
