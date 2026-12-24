"""The two ISI symptom dimensions: correlates outside the ISI, and the 16 EEG measures.

In the adjusted models for the second dimension the dimension score is the outcome. All 11
variables other than sex and age are entered one at a time, and q is computed over the 11 tests."""

from __future__ import annotations
import sqlite3

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from _dynamic_n import DB_PATH, ISI_ITEMS
from _r1_common import AN, COV, COV_COLS, load_all

OUT = AN / "S_R2a_dimensions"
DIMS = ["dim1", "dim2"]
PSQI = [f"PSQI_T1_C{i}" for i in range(1, 8)]
EXTERNAL = {
    "AGE": "Age",
    "SEX": "Sex (0 = female, 1 = male)",
    "EDU": "Education (years)",
    "BDI_T1": "BDI-II",
    "BAI_T1": "BAI",
    "DBAS": "DBAS (dysfunctional beliefs about sleep)",
    "PSQI_T1_C1": "PSQI subjective sleep quality",
    "PSQI_T1_C2": "PSQI sleep latency",
    "PSQI_T1_C3": "PSQI sleep duration (higher = shorter)",
    "PSQI_T1_C4": "PSQI habitual sleep efficiency",
    "PSQI_T1_C5": "PSQI sleep disturbances",
    "PSQI_T1_C6": "PSQI use of sleep medication",
    "PSQI_T1_C7": "PSQI daytime dysfunction",
}
EEG = {
    "beta_pw_BRAIN": "Periodic beta peak power, whole scalp",
    "beta_pw_CENTRAL": "Periodic beta peak power, central",
    "beta_pw_MIDLINE": "Periodic beta peak power, midline",
    "Beta_rel_BRAIN": "Relative beta power, whole scalp",
    "Beta_rel_CENTRAL": "Relative beta power, central",
    "theta_pw_BRAIN": "Periodic theta peak power",
    "alpha_pw_BRAIN": "Periodic alpha peak power",
    "alpha_cf_BRAIN": "Alpha peak frequency",
    "Delta_rel_BRAIN": "Relative delta power",
    "Theta_rel_BRAIN": "Relative theta power",
    "Alpha_rel_BRAIN": "Relative alpha power",
    "Gamma_rel_BRAIN": "Relative 30–45 Hz power",
    "exponent_BRAIN": "Aperiodic exponent, whole scalp",
    "exponent_CENTRAL": "Aperiodic exponent, central",
    "offset_BRAIN": "Aperiodic offset, whole scalp",
    "offset_CENTRAL": "Aperiodic offset, central",
}


def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    return (s - s.mean()) / s.std(ddof=1)


def load_dimensions():
    """Full sample, and the participants with ISI >= 9 with standardised scores on the two
    retained components (dim1, dim2)."""
    df = load_all()
    with sqlite3.connect(DB_PATH) as con:
        scales = pd.read_sql(
            f"SELECT NEW_NUMBER AS subject, DBAS, {', '.join(PSQI)} "
            "FROM isi_raw_data WHERE NEW_NUMBER IS NOT NULL",
            con,
        )
    df = df.merge(scales, on="subject", how="left")
    ins = df[df["ISI_T1"] >= 9].copy()
    items = SimpleImputer(strategy="median").fit_transform(ins[ISI_ITEMS])
    X = StandardScaler().fit_transform(items)
    scores = PCA(3).fit(X).transform(X)[:, :2]
    # component signs are arbitrary: dim1 towards a higher ISI total, dim2 towards items 2 and 3
    for j, ref in enumerate([ins["ISI_T1"].to_numpy(float), X[:, 1] + X[:, 2]]):
        if np.corrcoef(scores[:, j], ref)[0, 1] < 0:
            scores[:, j] *= -1
    ins["dim1"], ins["dim2"] = scores[:, 0], scores[:, 1]
    ins[DIMS] = ins[DIMS].apply(zscore)
    return df, ins


def external_correlates(ins):
    """Spearman correlations with 13 variables outside the ISI; q within each dimension."""
    rows = []
    for v, name in EXTERNAL.items():
        d = ins.dropna(subset=[v])
        row = dict(variable=name, n=len(d))
        for dim in DIMS:
            row[f"{dim}_rho"], row[f"{dim}_p"] = stats.spearmanr(d[dim], pd.to_numeric(d[v]))
        rows.append(row)
    t = pd.DataFrame(rows)
    for dim in DIMS:
        t[f"{dim}_q"] = multipletests(t[f"{dim}_p"], method="fdr_bh")[1]
    return t


def adjusted_dimension2(ins):
    """Second-dimension score ~ variable + sex + age, both standardised within the complete cases."""
    rows = []
    for v, name in EXTERNAL.items():
        if v in ("AGE", "SEX"):
            continue
        d = ins.dropna(subset=[v, "AGE", "SEX"])
        d = d.assign(y=zscore(d["dim2"]), x=zscore(d[v]))
        m = smf.ols("y ~ x + C(SEX) + AGE", d).fit()
        lo, hi = m.conf_int().loc["x"]
        rows.append(dict(variable=name, n=len(d), beta=m.params["x"], ci_low=lo, ci_high=hi, p=m.pvalues["x"]))
    t = pd.DataFrame(rows)
    t["q"] = multipletests(t["p"], method="fdr_bh")[1]
    return t


def dimensions_by_eeg(ins):
    """Both dimensions entered together with age, sex and education; q over the 16 measures
    within each dimension."""
    rows = []
    for f, name in EEG.items():
        d = ins.dropna(subset=[f] + COV_COLS)
        d = d.assign(y=zscore(d[f]))
        m = smf.ols(f"y ~ dim1 + dim2 + {COV}", d).fit()
        hc3 = m.get_robustcov_results(cov_type="HC3", use_t=True)
        row = dict(measure=name, n=int(m.nobs))
        for dim in DIMS:
            lo, hi = m.conf_int().loc[dim]
            row.update(
                {
                    f"{dim}_beta": m.params[dim],
                    f"{dim}_ci_low": lo,
                    f"{dim}_ci_high": hi,
                    f"{dim}_p": m.pvalues[dim],
                    f"{dim}_p_hc3": hc3.pvalues[list(m.params.index).index(dim)],
                }
            )
        rows.append(row)
    t = pd.DataFrame(rows)
    for dim in DIMS:
        t[f"{dim}_q"] = multipletests(t[f"{dim}_p"], method="fdr_bh")[1]
    return t


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _, ins = load_dimensions()
    for name, t in [
        ("01_external_correlates.csv", external_correlates(ins)),
        ("02_dimension2_adjusted.csv", adjusted_dimension2(ins)),
        ("03_dimensions_by_eeg.csv", dimensions_by_eeg(ins)),
    ]:
        t.to_csv(OUT / name, index=False, encoding="utf-8-sig")
        print(f"\n{name}\n{t.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
