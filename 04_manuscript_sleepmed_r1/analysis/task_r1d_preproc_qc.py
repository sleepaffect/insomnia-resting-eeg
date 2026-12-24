"""Preprocessing quality by group, from the pipeline's manifests and ICLabel decisions.

beta_pct_change reflects line-noise removal, component removal and re-referencing together.
The participant-level table stays on the local machine."""

from __future__ import annotations
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from _dynamic_n import local_path
from _r1_common import AN, COV, COV_COLS, OUTCOME, hedges_g, load_all, mwu_p

Y = OUTCOME
PIPE = Path(local_path("eeg_pipeline_root", "EEG_PIPELINE_ROOT"))
MAN = PIPE / "outputs" / "manifests"
DEC = PIPE / "outputs" / "decisions"
OUT = AN / "S_R1d_preproc_qc"
OUT.mkdir(parents=True, exist_ok=True)


def flat(x):
    """jsonencode writes one element as a scalar and several as nested lists; return a flat list."""
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        out = []
        for v in x:
            out += flat(v)
        return out
    return [x]


def read_subject(sid):
    r = dict(subject=sid)
    fm = MAN / f"{sid}.json"
    if not fm.exists():
        return r
    m = json.loads(fm.read_text())
    s1, s2, s2b, s3 = (m.get(k, {}) or {} for k in ("step1", "step2", "step2b", "step3"))
    r.update(
        n_bad_ch=s1.get("n_bad"),
        n_ic=s2.get("n_components"),
        n_ic_removed=s2b.get("n_removed"),
        beta_pct_change=s2b.get("beta_pct_change"),
        overcorr_flag=s2b.get("overcorr_flag"),
        n_epochs_total=s3.get("n_total"),
        n_after_reject=s3.get("n_after_layerC"),
        reject_rate=s3.get("reject_rate"),
        n_final=s3.get("n_final"),
    )
    removed = [int(v) for v in flat(s2b.get("final_remove"))]
    fi = DEC / f"{sid}_iclabel.json"
    if fi.exists():
        ic = json.loads(fi.read_text())
        classes = [str(c) for c in flat(ic.get("classes"))]
        sc = np.array(ic.get("scores"), dtype=float)
        if sc.ndim == 1:
            sc = sc.reshape(1, -1)
        if "Muscle" in classes and sc.shape[1] == len(classes):
            im, ie = classes.index("Muscle"), classes.index("Eye")
            keep = np.array([i + 1 not in removed for i in range(sc.shape[0])])
            top = sc.argmax(axis=1)
            r.update(
                n_ret_muscle_dom=int(np.sum(keep & (top == im))),
                max_ret_muscle_p=float(sc[keep, im].max()) if keep.any() else np.nan,
                n_ret_brain_dom=int(np.sum(keep & (top == classes.index("Brain")))),
            )
            rem = np.array([i for i in removed if 1 <= i <= sc.shape[0]], dtype=int) - 1
            r.update(
                n_removed_muscle=int(np.sum(top[rem] == im)) if len(rem) else 0,
                n_removed_eye=int(np.sum(top[rem] == ie)) if len(rem) else 0,
            )
        reasons = " ".join(str(v) for v in flat(ic.get("flag_reason")))
        r["n_flag_muscle"] = len(re.findall(r"Muscle=", reasons))
        r["n_flag_eye"] = len(re.findall(r"Eye=", reasons))
    return r


df = load_all()
qc = pd.DataFrame([read_subject(s) for s in df["subject"]])
for c in qc.columns:
    if c != "subject":
        qc[c] = pd.to_numeric(
            qc[c].astype(float) if qc[c].dtype == bool else qc[c], errors="coerce"
        )
df = df.merge(qc, on="subject", how="left")
df["any_ret_muscle"] = (
    (df["n_ret_muscle_dom"] > 0).astype(float).where(df["n_ret_muscle_dom"].notna())
)
df["abs_beta_pct_change"] = df["beta_pct_change"].abs()
keep_cols = ["subject", "group", "k2", "ISI_T1", Y] + [c for c in qc.columns if c != "subject"]
df[keep_cols].to_csv(OUT / "_subject_level_internal.csv", index=False, encoding="utf-8-sig")

hc = df[df["group"] == "HC"]
ins = df[df["group"] != "HC"]

# 1. Metrics by group
METRICS = [
    "n_bad_ch",
    "n_ic",
    "n_ic_removed",
    "n_removed_eye",
    "n_removed_muscle",
    "n_ret_muscle_dom",
    "any_ret_muscle",
    "max_ret_muscle_p",
    "n_ret_brain_dom",
    "beta_pct_change",
    "abs_beta_pct_change",
    "overcorr_flag",
    "n_epochs_total",
    "reject_rate",
]
METRICS = [m for m in METRICS if m in df.columns and df[m].notna().any()]
GROUPS = {"HC": hc, "Lower": ins[ins["k2"] == "Lower"], "Higher": ins[ins["k2"] == "Higher"]}
rows = []
for m in METRICS:
    try:
        H, pk = stats.kruskal(*[GROUPS[g][m].dropna() for g in ["HC", "Lower", "Higher"]])
    except ValueError:
        H, pk = np.nan, np.nan
    r = dict(
        metric=m,
        KW_H=round(H, 2) if H == H else np.nan,
        KW_p=round(pk, 4) if pk == pk else np.nan,
    )
    for g, d in GROUPS.items():
        r[f"{g} mean"] = round(d[m].mean(), 3)
        r[f"{g} sd"] = round(d[m].std(ddof=1), 3)
    for g in ["Lower", "Higher"]:
        gg = hedges_g(GROUPS[g][m], hc[m])[0]
        r[f"g {g} vs HC"] = round(gg, 3) if gg == gg else np.nan
        r[f"p {g} vs HC"] = round(mwu_p(GROUPS[g][m], hc[m]), 4)
    rows.append(r)
gq = pd.DataFrame(rows)
gq.to_csv(OUT / "01_group_qc.csv", index=False, encoding="utf-8-sig")


# 2. Main contrasts with each metric as a covariate
d = df.dropna(subset=[Y] + COV_COLS).copy()
d["k2c"] = pd.Categorical(d["k2"], categories=["HC", "Lower", "Higher"])
TARGETS = [
    ("k2c", "C(k2c)[T.Higher]", "Higher vs HC"),
    ("k2c", "C(k2c)[T.Lower]", "Lower vs HC"),
]
SETS = {"none (age, sex, education only)": []}
for m in [
    "n_bad_ch",
    "n_ic_removed",
    "n_removed_muscle",
    "n_ret_muscle_dom",
    "max_ret_muscle_p",
    "beta_pct_change",
    "reject_rate",
]:
    if m in METRICS and d[m].nunique() > 1:
        SETS[f"+ {m}"] = [m]
allq = [
    m
    for m in [
        "n_bad_ch",
        "n_ic_removed",
        "n_ret_muscle_dom",
        "max_ret_muscle_p",
        "beta_pct_change",
        "reject_rate",
    ]
    if m in METRICS and d[m].nunique() > 1
]
SETS["+ all of the above QC metrics"] = allq
sd_hc = d.loc[d["group"] == "HC", Y].std(ddof=1)


def fit_rows(data, label, extra_cols):
    out = []
    dd = data.dropna(subset=extra_cols)
    extra = "".join(f" + {c}" for c in extra_cols)
    for fac, term, cname in TARGETS:
        m = smf.ols(f"{Y} ~ {COV}{extra} + C({fac})", dd).fit()
        if term not in m.params.index:
            continue
        ci = m.conf_int().loc[term]
        out.append(
            dict(
                setting=label,
                contrast=cname,
                n=int(m.nobs),
                b=round(m.params[term], 4),
                ci_low=round(ci[0], 4),
                ci_high=round(ci[1], 4),
                b_in_HC_SD=round(m.params[term] / sd_hc, 3),
                p=round(m.pvalues[term], 4),
            )
        )
    return out


cv = pd.DataFrame(sum((fit_rows(d, k, v) for k, v in SETS.items()), []))
cv.to_csv(OUT / "02_qc_covariate.csv", index=False, encoding="utf-8-sig")

# 3. Restricted samples
SUBS = {"full sample": d}
if "n_ret_muscle_dom" in d:
    SUBS["no retained muscle-dominant component"] = d[d["n_ret_muscle_dom"] == 0]
if "max_ret_muscle_p" in d:
    SUBS["max retained muscle probability < 0.50"] = d[d["max_ret_muscle_p"] < 0.50]
    SUBS["max retained muscle probability < 0.20"] = d[d["max_ret_muscle_p"] < 0.20]
if "overcorr_flag" in d:
    SUBS["no over-correction flag (|beta change| <= 20%)"] = d[d["overcorr_flag"] == 0]
if "n_bad_ch" in d:
    SUBS["no interpolated channel"] = d[d["n_bad_ch"] == 0]
    SUBS["<= 2 interpolated channels"] = d[d["n_bad_ch"] <= 2]
if "reject_rate" in d:
    SUBS["epoch rejection rate <= 10%"] = d[d["reject_rate"] <= 0.10]
rs = []
for label, dd in SUBS.items():
    h = dd.loc[dd["group"] == "HC", Y]
    for cname, mask in [
        ("Higher vs HC", dd["k2"] == "Higher"),
        ("Lower vs HC", dd["k2"] == "Lower"),
    ]:
        g, lo, hi, n1, n2 = hedges_g(dd.loc[mask, Y], h)
        rs.append(
            dict(
                subsample=label,
                contrast=cname,
                n_a=n1,
                n_HC=n2,
                g=round(g, 3) if g == g else np.nan,
                ci_low=round(lo, 3) if lo == lo else np.nan,
                ci_high=round(hi, 3) if hi == hi else np.nan,
                MWU_p=round(mwu_p(dd.loc[mask, Y], h), 4),
            )
        )
rs = pd.DataFrame(rs)
rs.to_csv(OUT / "03_restricted_samples.csv", index=False, encoding="utf-8-sig")
