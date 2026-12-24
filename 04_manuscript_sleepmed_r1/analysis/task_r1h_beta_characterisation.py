"""Frequency range and scalp distribution of the difference in beta activity.

Age, sex and education are regressed out of the aperiodic-adjusted spectra first; the peak power
at each electrode is unadjusted. Frequency-wise comparisons use cluster-based permutation tests."""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from scipy.io import loadmat
from statsmodels.stats.multitest import multipletests

from _r1_common import AN, COV_COLS, hedges_g, load_all, mwu_p

THR = 18
B = 5000
OUT = AN / "S_R1h_beta_characterisation"
OUT.mkdir(parents=True, exist_ok=True)
PSD_DIR = AN / "S10_fooof_psd_input"
CH_RENAME = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
CORE = ["F3", "F4", "FZ", "C3", "C4", "CZ", "P3", "P4", "PZ"]
BANDS = {
    "theta 4–8 Hz": (4, 8),
    "alpha 8–13 Hz": (8, 13),
    "low beta 13–20 Hz": (13, 20),
    "high beta 20–30 Hz": (20, 30),
    "beta 13–30 Hz": (13, 30),
    "30–45 Hz": (30, 45),
}
rng = np.random.default_rng(20261116)


df = load_all().dropna(subset=COV_COLS).reset_index(drop=True)
chp = pd.read_csv(AN / "S10_fooof_full" / "01_specparam_features.csv").set_index(
    ["subject", "channel"]
)

# Aperiodic-adjusted spectra: offsets and exponents from task_b, no refitting
flat_all, flat_core, raw_all, flat_ch, CHN, FREQ = [], [], [], [], None, None
for sid in df["subject"]:
    m = loadmat(str(PSD_DIR / f"psd_{sid}.mat"), squeeze_me=True)
    f = np.asarray(m["freqs"], float)
    sel = (f >= 1.0) & (f <= 45.0)
    names = [CH_RENAME.get(str(c).upper(), str(c).upper()) for c in np.atleast_1d(m["ch_names"])]
    lp = np.log10(np.asarray(m["psd"], float)[:, sel])
    ff = f[sel]
    ap = np.array([[chp.loc[(sid, c), "offset"], chp.loc[(sid, c), "exponent"]] for c in names])
    fl = lp - (ap[:, [0]] - ap[:, [1]] * np.log10(ff)[None, :])
    order = np.argsort(names)
    if CHN is None:
        CHN, FREQ = [names[i] for i in order], ff
    fl = fl[order]
    lp = lp[order]
    flat_all.append(fl.mean(0))
    raw_all.append(lp.mean(0))
    flat_ch.append(fl)
    flat_core.append(fl[[CHN.index(c) for c in CORE]].mean(0))
flat_all, flat_core, raw_all, flat_ch = map(np.asarray, (flat_all, flat_core, raw_all, flat_ch))

C = np.column_stack(
    [
        np.ones(len(df)),
        df["AGE"].to_numpy(float),
        df["SEX"].to_numpy(float),
        df["EDU"].to_numpy(float),
    ]
)


def resid(M):
    M2 = M.reshape(len(M), -1)
    out = M2 - C @ np.linalg.lstsq(C, M2, rcond=None)[0] + M2.mean(0)
    return out.reshape(M.shape)


R_all, R_core, R_raw, R_ch = resid(flat_all), resid(flat_core), resid(raw_all), resid(flat_ch)
isHC = (df["group"] == "HC").to_numpy()
isIns = ~isHC
# The two ISI >= 18 contrasts are not reported. They stay because all permutations below draw on
# one random stream.
MASK = {
    "Higher vs HC": (df["k2"] == "Higher").to_numpy(),
    "Lower vs HC": (df["k2"] == "Lower").to_numpy(),
    f"ISI >={THR} vs HC": isIns & (df["ISI_T1"] >= THR).to_numpy(),
    f"ISI 9-{THR - 1} vs HC": isIns & (df["ISI_T1"] < THR).to_numpy(),
}


def tstat(A, Bm):
    return (A.mean(0) - Bm.mean(0)) / np.sqrt(
        A.var(0, ddof=1) / len(A) + Bm.var(0, ddof=1) / len(Bm)
    )


def gvec(A, Bm):
    n1, n2 = len(A), len(Bm)
    sp = np.sqrt(((n1 - 1) * A.var(0, ddof=1) + (n2 - 1) * Bm.var(0, ddof=1)) / (n1 + n2 - 2))
    return (A.mean(0) - Bm.mean(0)) / sp * (1 - 3 / (4 * (n1 + n2) - 9))


def clusters(t, thr):
    out, start = [], None
    sgn = np.where(t > thr, 1, np.where(t < -thr, -1, 0))
    for i in range(len(t) + 1):
        s = sgn[i] if i < len(t) else 0
        if start is not None and s != sgn[start]:
            out.append((start, i - 1, float(np.abs(t[start:i]).sum()), int(sgn[start])))
            start = None
        if start is None and s != 0:
            start = i
    return out


def cluster_test(M, mask, label, measure):
    X = np.vstack([M[mask], M[isHC]])
    n1 = int(mask.sum())
    thr = stats.t.ppf(0.975, len(X) - 2)
    t = tstat(X[:n1], X[n1:])
    obs = clusters(t, thr)
    null = np.empty(B)
    for b in range(B):
        p = rng.permutation(len(X))
        cl = clusters(tstat(X[p[:n1]], X[p[n1:]]), thr)
        null[b] = max([c[2] for c in cl], default=0.0)
    g = gvec(X[:n1], X[n1:])
    rows = []
    for s, e, mass, sg in obs:
        j = s + int(np.argmax(np.abs(g[s : e + 1])))
        rows.append(
            dict(
                measure=measure,
                contrast=label,
                direction="higher than HC" if sg > 0 else "lower than HC",
                from_Hz=round(FREQ[s], 2),
                to_Hz=round(FREQ[e], 2),
                n_bins=e - s + 1,
                cluster_mass=round(mass, 1),
                p_cluster=round((np.sum(null >= mass) + 1) / (B + 1), 4),
                peak_g=round(float(g[j]), 3),
                peak_Hz=round(FREQ[j], 2),
            )
        )
    return g, rows


# 1. Group difference at each frequency
G, rows = {}, []
for meas, M in [
    ("aperiodic-adjusted, whole-scalp", R_all),
    ("aperiodic-adjusted, core 9 electrodes", R_core),
    ("raw log power, whole-scalp", R_raw),
]:
    for lab, mk in MASK.items():
        g, r = cluster_test(M, mk, lab, meas)
        G[(meas, lab)] = g
        rows += r
cl = pd.DataFrame(rows).sort_values(["measure", "contrast", "from_Hz"])
cl.to_csv(OUT / "01_frequency_clusters.csv", index=False, encoding="utf-8-sig")
pd.DataFrame({"freq_Hz": FREQ, **{f"g | {m} | {l}": v for (m, l), v in G.items()}}).round(4).to_csv(
    OUT / "02_g_by_frequency.csv", index=False, encoding="utf-8-sig"
)

# 2. Band averages
rows = []
for bn, (lo, hi) in BANDS.items():
    sel = (FREQ >= lo) & (FREQ <= hi)
    for meas, M in [("aperiodic-adjusted", R_all), ("raw log power", R_raw)]:
        v = M[:, sel].mean(1)
        for lab in ["Higher vs HC", "Lower vs HC"]:
            g, l, h, n1, n2 = hedges_g(v[MASK[lab]], v[isHC])
            rows.append(
                dict(
                    band=bn,
                    measure=meas,
                    contrast=lab,
                    n_a=n1,
                    n_HC=n2,
                    g=round(g, 3),
                    ci_low=round(l, 3),
                    ci_high=round(h, 3),
                    p=round(mwu_p(v[MASK[lab]], v[isHC]), 4),
                )
            )
bd = pd.DataFrame(rows)
bd.to_csv(OUT / "03_band_averages.csv", index=False, encoding="utf-8-sig")

# 3. Effect size at each electrode
selb = (FREQ >= 13) & (FREQ <= 30)
chb = R_ch[:, :, selb].mean(2)  # participant x channel, 13–30 Hz
pkw = chp["beta_pw"].unstack("channel").reindex(df["subject"])[CHN].to_numpy()
rows = []
for lab in ["Higher vs HC", "Lower vs HC"]:
    tmp = []
    for j, c in enumerate(CHN):
        g1, l1, h1, n1, _ = hedges_g(chb[MASK[lab], j], chb[isHC, j])
        g2, l2, h2, n2, _ = hedges_g(pkw[MASK[lab], j], pkw[isHC, j])
        tmp.append(
            dict(
                contrast=lab,
                channel=c,
                g_band=round(g1, 3),
                p_band=mwu_p(chb[MASK[lab], j], chb[isHC, j]),
                g_peak=round(g2, 3),
                n_with_peak=n2,
                p_peak=mwu_p(pkw[MASK[lab], j], pkw[isHC, j]),
            )
        )
    t = pd.DataFrame(tmp)
    t["q_band"] = multipletests(t["p_band"], method="fdr_bh")[1]
    t["q_peak"] = multipletests(t["p_peak"], method="fdr_bh")[1]
    rows.append(t)
tp = pd.concat(rows).round(4)
tp.to_csv(OUT / "05_topography.csv", index=False, encoding="utf-8-sig")
