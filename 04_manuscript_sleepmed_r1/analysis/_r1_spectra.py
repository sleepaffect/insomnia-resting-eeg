"""Aperiodic-adjusted spectra (1–45 Hz) by participant and channel.

Uses the offsets and exponents fitted in task_b; nothing is refitted here."""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.io import loadmat

from _r1_common import AN

PSD_DIR = AN / "S10_fooof_psd_input"
CH_RENAME = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}


def load_spectra(subjects):
    """Returns the frequencies, channel names, and adjusted and raw log10 power (participant x channel x frequency)."""
    chp = pd.read_csv(AN / "S10_fooof_full" / "01_specparam_features.csv").set_index(
        ["subject", "channel"]
    )
    adj, raw, chn, freq = [], [], None, None
    for sid in subjects:
        m = loadmat(str(PSD_DIR / f"psd_{sid}.mat"), squeeze_me=True)
        f = np.asarray(m["freqs"], float)
        sel = (f >= 1.0) & (f <= 45.0)
        names = [
            CH_RENAME.get(str(c).upper(), str(c).upper()) for c in np.atleast_1d(m["ch_names"])
        ]
        lp = np.log10(np.asarray(m["psd"], float)[:, sel])
        ff = f[sel]
        ap = np.array([[chp.loc[(sid, c), "offset"], chp.loc[(sid, c), "exponent"]] for c in names])
        fl = lp - (ap[:, [0]] - ap[:, [1]] * np.log10(ff)[None, :])
        order = np.argsort(names)
        if chn is None:
            chn, freq = [names[i] for i in order], ff
        adj.append(fl[order])
        raw.append(lp[order])
    return freq, chn, np.asarray(adj), np.asarray(raw)


def band_mean(spec, freq, lo, hi):
    """Mean over [lo, hi) and then over channels: one value per participant."""
    sel = (freq >= lo) & (freq < hi) if hi < 45 else (freq >= lo) & (freq <= hi)
    return spec[:, :, sel].mean(2).mean(1)
