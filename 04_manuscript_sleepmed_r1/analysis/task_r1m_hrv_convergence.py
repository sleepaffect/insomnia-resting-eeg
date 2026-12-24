"""Resting EEG measures and heart rate variability (exploratory).

HRV comes from the recordings that passed the quality control in task_r1q."""

from __future__ import annotations
import sqlite3

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

from _dynamic_n import DB_PATH
from _r1_common import AN, COV, COV_COLS, OUTCOME, load_all
from _r1_spectra import band_mean, load_spectra

OUT = AN / "S_R1m_hrv"
OUT.mkdir(parents=True, exist_ok=True)
HRV = [
    ("lnRMSSD", "ln RMSSD"),
    ("lnHF", "ln HF power"),
    ("lnSDNN", "ln SDNN"),
    ("HR", "Heart rate"),
    ("lnLFHF", "ln LF/HF"),
]
EEG = [
    (OUTCOME, "Periodic beta peak power"),
    ("adj_13_30", "Aperiodic-adjusted beta power, 13–30 Hz"),
    ("adj_13_20", "Aperiodic-adjusted power, 13–20 Hz"),
    ("adj_20_30", "Aperiodic-adjusted power, 20–30 Hz"),
    ("Beta_rel_BRAIN", "Relative beta power"),
    ("logBeta_abs", "Absolute beta power (log)"),
    ("exponent_BRAIN", "Aperiodic exponent"),
    ("offset_BRAIN", "Aperiodic offset"),
    ("alpha_pw_BRAIN", "Periodic alpha peak power"),
    ("Alpha_rel_BRAIN", "Relative alpha power"),
    ("Theta_rel_BRAIN", "Relative theta power"),
    ("adj_30_45", "Aperiodic-adjusted power, 30–45 Hz"),
    ("raw_30_45", "Raw log power, 30–45 Hz"),
]


def z(s):
    return (s - s.mean()) / s.std(ddof=1)


def std_beta(d, y, x, extra="", boot=0):
    """Standardised coefficient of x, with ordinary and HC3 p values. With boot > 0, also a
    percentile interval from resampling participants."""
    dd = d.dropna(subset=[y, x]).copy()
    dd["_y"], dd["_x"] = z(dd[y]), z(dd[x])
    f = f"_y ~ _x + {COV}{extra}"
    m = smf.ols(f, dd).fit()
    ci = m.conf_int().loc["_x"]
    r = m.get_robustcov_results("HC3")
    i = list(m.params.index).index("_x")
    out = dict(
        n=int(m.nobs),
        beta=m.params["_x"],
        ci_low=ci[0],
        ci_high=ci[1],
        p=m.pvalues["_x"],
        p_hc3=float(r.pvalues[i]),
    )
    if boot:
        g = np.random.default_rng(20261117)
        bs = []
        for _ in range(boot):
            try:
                bs.append(smf.ols(f, dd.iloc[g.integers(0, len(dd), len(dd))]).fit().params["_x"])
            except Exception:
                pass
        out.update(boot_low=float(np.percentile(bs, 2.5)), boot_high=float(np.percentile(bs, 97.5)))
    return out


def main():
    df = load_all()
    with sqlite3.connect(DB_PATH) as con:
        h = pd.read_sql(
            "SELECT NEW_NUMBER AS subject, HRV_RMSSD_MS, HRV_RESP_RATE FROM isi_raw_data WHERE NEW_NUMBER IS NOT NULL",
            con,
        )
    for c in h.columns[1:]:
        h[c] = pd.to_numeric(h[c], errors="coerce")
    pos = lambda s: np.log(s.where(s > 0))
    # Values recomputed in task_r1q from recordings that passed quality control. The value from the
    # acquisition software (HRV_RMSSD_MS) is used only as a check.
    q = pd.read_csv(AN / "S_R1q_hrv_recompute" / "_subject_level_internal.csv")
    q = q[q["ok"].astype(bool)]
    h = h.merge(q[["subject", "RMSSD", "HF", "SDNN", "LFHF", "HR"]], on="subject", how="left")
    h["lnRMSSD"], h["lnHF"], h["lnSDNN"], h["lnLFHF"] = (
        pos(h.RMSSD),
        pos(h.HF),
        pos(h.SDNN),
        pos(h.LFHF),
    )
    h["sw_lnRMSSD"] = pos(h.HRV_RMSSD_MS)
    h["RESP"] = h.HRV_RESP_RATE.where(h.HRV_RESP_RATE.between(4, 40))  # breaths per minute
    d = df.merge(h, on="subject", how="left").dropna(subset=COV_COLS).reset_index(drop=True)
    freq, chn, adj, raw = load_spectra(d["subject"])
    d["adj_13_30"], d["adj_13_20"], d["adj_20_30"] = (
        band_mean(adj, freq, 13, 30),
        band_mean(adj, freq, 13, 20),
        band_mean(adj, freq, 20, 30),
    )
    d["adj_30_45"], d["raw_30_45"] = band_mean(adj, freq, 30, 45), band_mean(raw, freq, 30, 45)
    d["logBeta_abs"] = np.log10(d["Beta_abs_BRAIN"])
    dh = d.dropna(subset=["lnRMSSD"]).reset_index(drop=True)

    # EEG measures and HRV indices
    Bt = []
    for hv, hlab in HRV:
        for ev, elab in EEG:
            r = std_beta(dh, ev, hv)
            s = dh[[ev, hv]].dropna()
            rho, prho = stats.spearmanr(s[ev], s[hv])
            Bt.append(dict(hrv=hlab, eeg=elab, **r, spearman_rho=rho, spearman_p=prho))
    Bt = pd.DataFrame(Bt)
    Bt["q_within_hrv"] = np.nan
    for hlab in Bt.hrv.unique():
        i = Bt.hrv == hlab
        Bt.loc[i, "q_within_hrv"] = multipletests(Bt.loc[i, "p"], method="fdr_bh")[1]
    Bt.to_csv(OUT / "02_associations.csv", index=False)

    # Periodic beta and ln RMSSD under alternative models
    y, x = OUTCOME, "lnRMSSD"
    Ct = []

    def add(label, dd, extra="", ylab=y, xlab=x):
        Ct.append(dict(model=label, **std_beta(dd, ylab, xlab, extra, boot=2000)))

    add("Age, sex, education", dh)
    add("+ ISI total", dh, " + ISI_T1")
    add("+ ISI total, BDI-II, BAI", dh, " + ISI_T1 + BDI_T1 + BAI_T1")
    add("+ severity cluster (HC / lower / higher)", dh, " + C(k2)")
    add("+ respiration rate", dh, " + RESP")
    add("+ heart rate", dh, " + HR")
    add("+ 30–45 Hz power (raw log)", dh, " + raw_30_45")
    rk = dh.dropna(subset=[y, x]).copy()
    rk["ry"], rk["rx"] = rk[y].rank(), rk[x].rank()
    add("Rank-transformed", rk, ylab="ry", xlab="rx")
    zz = dh.dropna(subset=[y, x])
    keep = (np.abs(z(zz[y])) <= 3) & (np.abs(z(zz[x])) <= 3)
    add(f"Excluding |z| > 3 (n removed = {int((~keep).sum())})", zz[keep])
    for g in ["HC", "Lower", "Higher"]:
        add(f"Within {g}", dh[dh.k2 == g])
    add("Acquisition-software values, recordings passing signal QC", dh, xlab="sw_lnRMSSD")
    add("Acquisition-software values, all with a recorded value", d, xlab="sw_lnRMSSD")
    Ct = pd.DataFrame(Ct)
    Ct.to_csv(OUT / "03_robustness.csv", index=False)


if __name__ == "__main__":
    main()
