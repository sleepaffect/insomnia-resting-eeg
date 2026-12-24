"""Relative band power from the same power spectra as task_b."""

from __future__ import annotations

import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.io import loadmat

from _dynamic_n import EXCLUDED

BASE_DIR = Path(__file__).parent
PSD_DIR = BASE_DIR / "outputs" / "analysis" / "S10_fooof_psd_input"
OUT_DIR = BASE_DIR / "outputs" / "analysis" / "S17_relative_power"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# The five primary bands are contiguous and cover 1–45 Hz; their sum is the denominator.
PRIMARY_BANDS = {
    "Delta": (1.0, 4.0),
    "Theta": (4.0, 8.0),
    "Alpha": (8.0, 13.0),
    "Beta": (13.0, 30.0),
    "Gamma": (30.0, 45.0),
}
DERIVED_BANDS = {  # numerators only
    "Alpha1": (8.0, 10.0),
    "Alpha2": (10.0, 13.0),
    "Beta1": (13.0, 18.0),
    "Beta2": (18.0, 24.0),
    "Beta3": (24.0, 30.0),
    "HighBeta": (30.0, 40.0),
}
ALL_BANDS = {**PRIMARY_BANDS, **DERIVED_BANDS}

CH_RENAME = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
BRAIN_REGIONS = {
    "FRONTAL": ["FP1", "FP2", "F3", "F4", "F7", "F8", "FZ"],
    "CENTRAL": ["C3", "C4", "CZ"],
    "PARIETAL": ["P3", "P4", "PZ"],
    "TEMPORAL": ["T3", "T4", "T5", "T6"],
    "OCCIPITAL": ["O1", "O2"],
}
ALL_19 = sorted({c for chs in BRAIN_REGIONS.values() for c in chs})


def band_abs_power(freqs, psd_1d, lo, hi):
    """Trapezoidal integral of the PSD over [lo, hi]."""
    m = (freqs >= lo) & (freqs <= hi)
    if m.sum() < 2:
        return np.nan
    return np.trapz(psd_1d[m], freqs[m])


def load_psd(path):
    m = loadmat(str(path), squeeze_me=True)
    freqs = np.asarray(m["freqs"], dtype=float).ravel()
    psd = np.asarray(m["psd"], dtype=float)  # [n_ch × n_freq]
    ch = m["ch_names"]
    ch = [str(c).strip() for c in ch] if isinstance(ch, np.ndarray) else [str(ch)]
    ch = [CH_RENAME.get(c.upper(), c.upper()) for c in ch]
    return freqs, psd, ch


def compute_subject(sid, freqs, psd, ch_names):
    """Relative power by band for one participant (whole scalp and regions), and band ratios."""
    ch_abs = {}  # ch -> {band: abs}
    for ci, ch in enumerate(ch_names):
        p = psd[ci]
        bp = {b: band_abs_power(freqs, p, lo, hi) for b, (lo, hi) in ALL_BANDS.items()}
        total = np.nansum([bp[b] for b in PRIMARY_BANDS])
        ch_abs[ch] = {"_total": total, **bp}

    def region_rel(chs, band):
        """Mean band power over the channels divided by their mean total power, in per cent."""
        absvals, totvals = [], []
        for ch in chs:
            if ch in ch_abs and not np.isnan(ch_abs[ch][band]) and ch_abs[ch]["_total"] > 0:
                absvals.append(ch_abs[ch][band])
                totvals.append(ch_abs[ch]["_total"])
        if not absvals:
            return np.nan
        return float(np.mean(absvals) / np.mean(totvals) * 100)

    def region_abs(chs, band):
        vals = [ch_abs[ch][band] for ch in chs if ch in ch_abs and not np.isnan(ch_abs[ch][band])]
        return float(np.mean(vals)) if vals else np.nan

    row = {"subject": sid}
    for band in ALL_BANDS:
        row[f"{band}_rel_BRAIN"] = region_rel(ALL_19, band)
        row[f"{band}_abs_BRAIN"] = region_abs(ALL_19, band)
    for region, chs in BRAIN_REGIONS.items():
        row[f"Beta_rel_{region}"] = region_rel(chs, band="Beta")
    # ratios of absolute power
    a = {b: region_abs(ALL_19, b) for b in ALL_BANDS}

    def safe(n, d):
        return float(n / d) if (d and not np.isnan(n) and not np.isnan(d) and d != 0) else np.nan

    row["TBR_BRAIN"] = safe(a["Theta"], a["Beta"])
    row["ABR_BRAIN"] = safe(a["Alpha"], a["Beta"])
    row["TAR_BRAIN"] = safe(a["Theta"], a["Alpha"])
    row["BAR_BRAIN"] = safe(a["Beta"], a["Alpha"])
    row["BDR_BRAIN"] = safe(a["Beta"], a["Delta"])
    row["DBR_BRAIN"] = safe(a["Delta"], a["Beta"])
    row["DTABR_BRAIN"] = safe(a["Delta"] + a["Theta"], a["Alpha"] + a["Beta"])
    return row


def main():
    psd_files = sorted(PSD_DIR.glob("psd_*.mat"))
    psd_files = [p for p in psd_files if p.stem.replace("psd_", "") not in EXCLUDED]
    print(f"PSD .mat: {len(psd_files)}")

    rows = []
    for i, p in enumerate(psd_files, 1):
        sid = p.stem.replace("psd_", "")
        try:
            f, psd, ch = load_psd(p)
            rows.append(compute_subject(sid, f, psd, ch))
        except Exception as e:
            print(f"  {sid} FAIL: {e}")
        if i % 50 == 0:
            print(f"  [{i}/{len(psd_files)}]")
    sub = pd.DataFrame(rows)
    sub.to_csv(OUT_DIR / "01_relpower_subject.csv", index=False)
    print(f"Subject-level: {sub.shape}")


if __name__ == "__main__":
    main()
