"""Residual muscle activity, vigilance and the aperiodic component, from participant-level data.

Epoch-level vigilance is analysed in task_r1s."""

from __future__ import annotations
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from _r1_common import AN, COV, COV_COLS, OUTCOME, hedges_g, load_all, mwu_p

Y = OUTCOME
OUT = AN / "S_R1c_sensitivity"
OUT.mkdir(parents=True, exist_ok=True)


df = load_all()
df["logGamma_abs"] = np.log10(df["Gamma_abs_BRAIN"])
df["logHighBeta_abs"] = np.log10(df["HighBeta_abs_BRAIN"])
hc = df[df["group"] == "HC"]
ins = df[df["group"] != "HC"]

CONTRASTS = {
    "Lower": ins[ins["k2"] == "Lower"],
    "Higher": ins[ins["k2"] == "Higher"],
    "All insomnia symptoms": ins,
}


def contrast_table(features):
    rows = []
    for f in features:
        for name, d in CONTRASTS.items():
            g, lo, hi, n1, n2 = hedges_g(d[f], hc[f])
            rows.append(
                dict(
                    feature=f,
                    contrast=f"{name} vs HC",
                    n_a=n1,
                    n_HC=n2,
                    mean_a=round(d[f].mean(), 4),
                    mean_HC=round(hc[f].mean(), 4),
                    g=round(g, 3),
                    ci_low=round(lo, 3),
                    ci_high=round(hi, 3),
                    MWU_p=round(mwu_p(d[f], hc[f]), 4),
                )
            )
    return pd.DataFrame(rows)


# 1. High-frequency power, a proxy for muscle activity
EMG = ["Gamma_rel_BRAIN", "logGamma_abs", "HighBeta_rel_BRAIN", "logHighBeta_abs"]
emg = contrast_table(EMG)
cor = []
for f in EMG:
    for label, d in [("full sample", df), ("insomnia only", ins), ("HC only", hc)]:
        dd = d.dropna(subset=[Y, f])
        r, p = stats.spearmanr(dd[Y], dd[f])
        cor.append(
            dict(
                feature=f,
                contrast=f"Spearman with periodic beta ({label})",
                n_a=len(dd),
                g=round(r, 3),
                MWU_p=round(p, 4),
            )
        )
emg = pd.concat([emg, pd.DataFrame(cor)], ignore_index=True)
emg.to_csv(OUT / "02_emg_indices.csv", index=False, encoding="utf-8-sig")

# 2. Main contrasts with high-frequency power or the aperiodic exponent as a covariate
d = df.dropna(subset=[Y] + COV_COLS).copy()
d["k2c"] = pd.Categorical(d["k2"], categories=["HC", "Lower", "Higher"])
SETS = {
    "none (age, sex, education only)": "",
    "+ 30–45 Hz relative power": " + Gamma_rel_BRAIN",
    "+ log10 30–45 Hz absolute power": " + logGamma_abs",
    "+ 30–40 Hz relative power": " + HighBeta_rel_BRAIN",
    "+ aperiodic exponent (whole-brain)": " + exponent_BRAIN",
    "+ log10 30–45 Hz absolute power + exponent": " + logGamma_abs + exponent_BRAIN",
}
TARGETS = [
    ("k2c", "C(k2c)[T.Higher]", "Higher vs HC"),
    ("k2c", "C(k2c)[T.Lower]", "Lower vs HC"),
]
sd_hc = d.loc[d["group"] == "HC", Y].std(ddof=1)


def cov_table(sets):
    rows = []
    for sname, extra in sets.items():
        for fac, term, label in TARGETS:
            m = smf.ols(f"{Y} ~ {COV}{extra} + C({fac})", d).fit()
            ci = m.conf_int().loc[term]
            rows.append(
                dict(
                    added_covariate=sname,
                    contrast=label,
                    n=int(m.nobs),
                    b=round(m.params[term], 4),
                    ci_low=round(ci[0], 4),
                    ci_high=round(ci[1], 4),
                    b_in_HC_SD=round(m.params[term] / sd_hc, 3),
                    p=round(m.pvalues[term], 4),
                )
            )
    return pd.DataFrame(rows)


ec = cov_table(SETS)
ec.to_csv(OUT / "03_emg_covariate.csv", index=False, encoding="utf-8-sig")

# 3. Regions
REG = [
    f"beta_pw_{r}"
    for r in ["BRAIN", "FRONTAL", "CENTRAL", "PARIETAL", "TEMPORAL", "OCCIPITAL", "MIDLINE"]
]
reg = contrast_table(REG)
reg.to_csv(OUT / "04_regional.csv", index=False, encoding="utf-8-sig")

# 4. Vigilance markers
VIG = [
    "Theta_rel_BRAIN",
    "Alpha_rel_BRAIN",
    "Delta_rel_BRAIN",
    "TAR_BRAIN",
    "theta_pw_BRAIN",
    "alpha_pw_BRAIN",
    "alpha_cf_BRAIN",
]
vig = contrast_table(VIG)
VSETS = {
    "none (age, sex, education only)": "",
    "+ theta/alpha ratio": " + TAR_BRAIN",
    "+ theta relative power": " + Theta_rel_BRAIN",
    "+ alpha peak frequency": " + alpha_cf_BRAIN",
    "+ theta/alpha ratio + alpha peak frequency": " + TAR_BRAIN + alpha_cf_BRAIN",
}
vc = cov_table(VSETS)
vig.to_csv(OUT / "05_vigilance.csv", index=False, encoding="utf-8-sig")
vc.to_csv(OUT / "05b_vigilance_covariate.csv", index=False, encoding="utf-8-sig")

# 5. Aperiodic parameters
AP = [
    "exponent_BRAIN",
    "offset_BRAIN",
    "exponent_CENTRAL",
    "offset_CENTRAL",
    "exponent_FRONTAL",
    "offset_FRONTAL",
    "exponent_PARIETAL",
    "offset_PARIETAL",
    "exponent_TEMPORAL",
    "offset_TEMPORAL",
    "exponent_OCCIPITAL",
    "offset_OCCIPITAL",
]
ap = contrast_table(AP)
ap.to_csv(OUT / "06_aperiodic.csv", index=False, encoding="utf-8-sig")
