"""Fit the spectral parameterisation model to each channel and average the parameters by region.

Reads the power spectra exported by the MATLAB pipeline (step 4)."""

from __future__ import annotations

import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from fooof import FOOOFGroup
from scipy.io import loadmat

from _dynamic_n import EXCLUDED

BASE_DIR = Path(__file__).parent
PSD_DIR = BASE_DIR / "outputs" / "analysis" / "S10_fooof_psd_input"
OUT_DIR = BASE_DIR / "outputs" / "analysis" / "S10_fooof_full"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Settings of Bai et al. (2025)
FREQ_RANGE = (1.0, 45.0)
PEAK_WIDTH_LIMITS = (1.0, 12.0)
MAX_N_PEAKS = 8
MIN_PEAK_HEIGHT = 0.1
PEAK_THRESHOLD = 2.0
APERIODIC_MODE = "fixed"

# The data use the older 10–20 labels, so T7/T8/P7/P8 are renamed.
CH_RENAME = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}

BRAIN_REGIONS = {
    "FRONTAL": ["FP1", "FP2", "F3", "F4", "F7", "F8", "FZ"],
    "CENTRAL": ["C3", "C4", "CZ"],
    "PARIETAL": ["P3", "P4", "PZ"],
    "TEMPORAL": ["T3", "T4", "T5", "T6"],
    "OCCIPITAL": ["O1", "O2"],
}

PEAK_BANDS = {
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}


def load_psd_mat(path):
    m = loadmat(str(path), squeeze_me=True)
    freqs = np.asarray(m["freqs"], dtype=float).ravel()
    psd = np.asarray(m["psd"], dtype=float)  # [n_ch × n_freqs]
    ch_raw = m["ch_names"]
    if isinstance(ch_raw, np.ndarray):
        ch_names = [str(c).strip() for c in ch_raw]
    else:
        ch_names = [str(ch_raw).strip()]
    ch_names = [CH_RENAME.get(c.upper(), c.upper()) for c in ch_names]
    n_ep = int(np.atleast_1d(m.get("n_ep", 60))[0])
    return freqs, psd, ch_names, n_ep


def extract_peak_in_band(peaks, band):
    if peaks is None or len(peaks) == 0:
        return (np.nan, np.nan, np.nan)
    in_band = [(cf, pw, bw) for cf, pw, bw in peaks if band[0] <= cf <= band[1]]
    if not in_band:
        return (np.nan, np.nan, np.nan)
    return max(in_band, key=lambda x: x[1])


def fit_subject(subject_id, freqs, psd, ch_names, n_ep):
    fg = FOOOFGroup(
        peak_width_limits=PEAK_WIDTH_LIMITS,
        max_n_peaks=MAX_N_PEAKS,
        min_peak_height=MIN_PEAK_HEIGHT,
        peak_threshold=PEAK_THRESHOLD,
        aperiodic_mode=APERIODIC_MODE,
        verbose=False,
    )
    fg.fit(freqs, psd, FREQ_RANGE)
    rows = []
    for ci, ch in enumerate(ch_names):
        try:
            fm = fg.get_fooof(ci)
            offset, exponent = fm.aperiodic_params_[0], fm.aperiodic_params_[1]
            peaks = fm.peak_params_
            r2 = fm.r_squared_
            err = fm.error_
        except Exception:
            offset = exponent = r2 = err = np.nan
            peaks = None
        row = {
            "subject": subject_id,
            "channel": ch,
            "n_epochs": n_ep,
            "exponent": exponent,
            "offset": offset,
            "r2": r2,
            "fit_error": err,
        }
        for band, rng in PEAK_BANDS.items():
            cf, pw, bw = extract_peak_in_band(peaks, rng)
            row[f"{band}_cf"] = cf
            row[f"{band}_pw"] = pw
            row[f"{band}_bw"] = bw
        rows.append(row)
    return rows


def aggregate_features(df_long):
    feat_cols = [
        c for c in df_long.columns if c not in ("subject", "channel", "n_epochs", "r2", "fit_error")
    ]
    rows = []
    for sid, g in df_long.groupby("subject"):
        row = {"subject": sid, "n_epochs": int(g["n_epochs"].iloc[0])}
        for f in feat_cols:
            row[f"{f}_BRAIN"] = g[f].dropna().mean()
        for region, chs in BRAIN_REGIONS.items():
            gr = g[g["channel"].isin(chs)]
            for f in feat_cols:
                row[f"{f}_{region}"] = gr[f].dropna().mean()
        row["r2_BRAIN_mean"] = g["r2"].mean()
        row["r2_BRAIN_min"] = g["r2"].min()
        row["fit_error_BRAIN_mean"] = g["fit_error"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    psd_files = sorted(PSD_DIR.glob("psd_*.mat"))
    psd_files = [p for p in psd_files if p.stem.replace("psd_", "") not in EXCLUDED]
    print(f"Found {len(psd_files)} PSD .mat files")

    long_rows = []
    failed = []
    for i, p in enumerate(psd_files, 1):
        sid = p.stem.replace("psd_", "")
        try:
            freqs, psd, ch_names, n_ep = load_psd_mat(p)
            rows = fit_subject(sid, freqs, psd, ch_names, n_ep)
            long_rows.extend(rows)
            if i % 25 == 0 or i == len(psd_files):
                print(f"  [{i:3d}/{len(psd_files)}] {sid} ok (n_ep={n_ep})")
        except Exception as e:
            failed.append((sid, str(e)))
            print(f"  [{i:3d}/{len(psd_files)}] {sid} FAILED: {e}")

    df_long = pd.DataFrame(long_rows)
    df_long.to_csv(OUT_DIR / "01_specparam_features.csv", index=False)
    print(f"\nLong-format: {df_long.shape}")

    fq = (
        df_long.groupby("subject")
        .agg(
            r2_mean=("r2", "mean"),
            r2_min=("r2", "min"),
            fit_error_mean=("fit_error", "mean"),
            n_epochs=("n_epochs", "first"),
        )
        .reset_index()
    )
    fq.to_csv(OUT_DIR / "02_fit_quality.csv", index=False)
    print(f"Fit quality: mean R² = {fq['r2_mean'].mean():.4f} | min R² = {fq['r2_min'].min():.4f}")
    print(
        f"Epochs used: mean = {fq['n_epochs'].mean():.1f}, min = {fq['n_epochs'].min()}, max = {fq['n_epochs'].max()}"
    )

    df_subj = aggregate_features(df_long)
    df_subj.to_csv(OUT_DIR / "03_subject_brain_avg.csv", index=False)
    print(f"Subject-level features: {df_subj.shape}")


if __name__ == "__main__":
    main()
