"""Tests of the form of the severity association, and pooled effect sizes by minimum ISI total.

The spline and the wild bootstrap test departure from a linear association. The permutation
test in task_r1a tests for any association; the two answer different questions."""

from __future__ import annotations
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import dmatrix
from statsmodels.stats.power import TTestIndPower

from _r1_common import AN, COV, OUTCOME, hedges_g, load_all
from _r1_spectra import band_mean, load_spectra

OUT = AN / "S_R1u_shape_robust"
OUT.mkdir(parents=True, exist_ok=True)
Y = OUTCOME
SEED = 20261117
B = 4999
CAND = range(11, 23)
MIN_SIDE = 10
THR = 18  # location selected in task_r1a

df = load_all()
df["k2"] = pd.Categorical(df["k2"], ["HC", "Lower", "Higher"])
ins_all = df[df["ISI_T1"] >= 9].copy()
MOOD = "BDI_T1 + BAI_T1"


# 1. Main regressions with ordinary and HC3 standard errors
def both_se(formula, data, term, label, scope):
    m = smf.ols(formula, data).fit()
    r = m.get_robustcov_results(cov_type="HC3", use_t=True)
    i = list(m.params.index).index(term)
    lo, hi = r.conf_int()[i]
    return dict(
        result=label,
        scope=scope,
        n=int(m.nobs),
        b=m.params[term],
        se_ols=m.bse[term],
        p_ols=m.pvalues[term],
        se_hc3=r.bse[i],
        ci_low_hc3=lo,
        ci_high_hc3=hi,
        p_hc3=r.pvalues[i],
    )


rows = []
full_m2 = df.dropna(subset=["BDI_T1", "BAI_T1"])
ins_m2 = ins_all.dropna(subset=["BDI_T1", "BAI_T1"])
for g in ["Higher", "Lower"]:
    rows.append(both_se(f"{Y} ~ {COV} + C(k2)", df, f"C(k2)[T.{g}]", f"{g} vs HC, M1", "full"))
    rows.append(
        both_se(f"{Y} ~ {COV} + {MOOD} + C(k2)", full_m2, f"C(k2)[T.{g}]", f"{g} vs HC, M2", "full")
    )
ins_all["thr"] = (ins_all["ISI_T1"] >= THR).astype(int)
ins_m2 = ins_m2.assign(thr=(ins_m2["ISI_T1"] >= THR).astype(int))
rows.append(
    both_se(f"{Y} ~ {COV} + ISI_T1", ins_all, "ISI_T1", "ISI total (per point), M1", "insomnia")
)
rows.append(both_se(f"{Y} ~ {COV} + thr", ins_all, "thr", f"Step at ISI >= {THR}, M1", "insomnia"))
rows.append(
    both_se(f"{Y} ~ {COV} + {MOOD} + thr", ins_m2, "thr", f"Step at ISI >= {THR}, M2", "insomnia")
)
rows.append(
    both_se(
        f"{Y} ~ {COV} + ISI_T1 + thr",
        ins_all,
        "thr",
        f"Step at ISI >= {THR} added to linear, M1 (uncorrected for selection)",
        "insomnia",
    )
)
rows.append(
    both_se(
        f"{Y} ~ {COV} + ISI_T1 + thr",
        ins_all,
        "ISI_T1",
        f"ISI total added to step at {THR}, M1",
        "insomnia",
    )
)
rows.append(
    both_se(
        f"{Y} ~ {COV} + {MOOD} + ISI_T1", ins_m2, "ISI_T1", "ISI total (per point), M2", "insomnia"
    )
)
# Sensitivity analysis: groups split at the conventional clinical cut-off
df["g15"] = pd.Categorical(
    np.where(df["ISI_T1"] < 9, "HC", np.where(df["ISI_T1"] >= 15, "Higher", "Lower")),
    ["HC", "Lower", "Higher"],
)
full_m2 = df.dropna(subset=["BDI_T1", "BAI_T1"])
for g in ["Higher", "Lower"]:
    rows.append(
        both_se(
            f"{Y} ~ {COV} + C(g15)",
            df,
            f"C(g15)[T.{g}]",
            f"ISI >= 15 grouping: {g} vs HC, M1",
            "full",
        )
    )
    rows.append(
        both_se(
            f"{Y} ~ {COV} + {MOOD} + C(g15)",
            full_m2,
            f"C(g15)[T.{g}]",
            f"ISI >= 15 grouping: {g} vs HC, M2",
            "full",
        )
    )
t1 = pd.DataFrame(rows)
t1.to_csv(OUT / "01_robust_se.csv", index=False, encoding="utf-8-sig")


# 2. Spline and step against a linear association
def design(data, mood):
    f = COV + (f" + {MOOD}" if mood else "")
    return np.asarray(dmatrix(f, data, return_type="dataframe"))


def perp(Z, X):
    """Part of Z orthogonal to X, without the directions X already contains (the spline basis
    includes the straight line)."""
    Q = np.linalg.qr(X, mode="reduced")[0]
    R = Z - Q @ (Q.T @ Z)
    u, s, _ = np.linalg.svd(R, full_matrices=False)
    keep = s > 1e-8 * s.max()
    return u[:, keep]


def spline_vs_linear(data, mood):
    y = data[Y].to_numpy()
    isi = data["ISI_T1"].to_numpy(float)
    X = np.column_stack([design(data, mood), isi])
    S = np.asarray(dmatrix("cr(x, df=3, constraints='center') - 1", {"x": isi}))
    Z = perp(S, X)
    m0 = sm.OLS(y, X).fit()
    m1 = sm.OLS(y, np.column_stack([X, Z])).fit()
    k = Z.shape[1]
    R = np.zeros((k, X.shape[1] + k))
    R[:, -k:] = np.eye(k)
    w = m1.get_robustcov_results(cov_type="HC3", use_t=True).f_test(R)
    return dict(
        test="spline (3 df) vs linear",
        added_df=k,
        p_hc3=float(w.pvalue),
        p_ols=float(m1.compare_f_test(m0)[1]),
        delta_r2=m1.rsquared - m0.rsquared,
        aic_linear=m0.aic,
        aic_alternative=m1.aic,
    )


def step_vs_linear(data, mood, cand=CAND):
    """Largest step beyond the linear association. The wild bootstrap repeats the scan in every
    resample generated under the linear model."""
    y = data[Y].to_numpy()
    isi = data["ISI_T1"].to_numpy(float)
    X = np.column_stack([design(data, mood), isi])
    n, p = X.shape
    Q = np.linalg.qr(X, mode="reduced")[0]
    cs, Z = [], []
    for c in cand:
        z = (isi >= c).astype(float)
        if min(z.sum(), n - z.sum()) < MIN_SIDE:
            continue
        z = z - Q @ (Q.T @ z)
        Z.append(z / np.linalg.norm(z))
        cs.append(c)
    Z = np.column_stack(Z)

    def fmax(Ymat):
        E = Ymat - Q @ (Q.T @ Ymat)
        ss = (Z.T @ E) ** 2
        mx = ss.max(axis=0)
        return mx / ((np.sum(E * E, axis=0) - mx) / (n - p - 1)), ss.argmax(axis=0)

    obs, arg = fmax(y[:, None])
    m0 = sm.OLS(y, X).fit()
    h = np.sum(Q * Q, axis=1)
    e = m0.resid / np.sqrt(1 - h)
    rng = np.random.default_rng(SEED)
    sims = []
    for start in range(0, B, 500):
        k = min(500, B - start)
        Yb = m0.fittedvalues[:, None] + e[:, None] * rng.choice([-1.0, 1.0], size=(n, k))
        sims.append(fmax(Yb)[0])
    sims = np.concatenate(sims)
    return dict(
        test=f"selected step vs linear (candidates {min(cs)}-{max(cs)}; wild bootstrap, B = {B})",
        selected_cutoff=int(cs[int(arg[0])]),
        f_max=float(obs[0]),
        p_selection_corrected=float((1 + np.sum(sims >= obs[0])) / (B + 1)),
    )


rows = []
for scope, d0 in [("insomnia", ins_all), ("full", df)]:
    for mood in (False, True):
        d = d0.dropna(subset=["BDI_T1", "BAI_T1"]) if mood else d0
        tag = "M2" if mood else "M1"
        rows.append(dict(scope=scope, adjustment=tag, n=len(d), **spline_vs_linear(d, mood)))
        rows.append(dict(scope=scope, adjustment=tag, n=len(d), **step_vs_linear(d, mood)))
        if scope == "full":  # wider range of candidates
            rows.append(
                dict(scope=scope, adjustment=tag, n=len(d), **step_vs_linear(d, mood, range(5, 23)))
            )
t2 = pd.DataFrame(rows)
t2.to_csv(OUT / "02_shape_tests.csv", index=False, encoding="utf-8-sig")


# 3. Pooled effect size and required sample size by minimum ISI total
curve = pd.read_csv(AN / "S_R1g_followup" / "05a_cutoff_dilution_curve.csv", encoding="utf-8-sig")
# recomputed because the table of task_r1g is rounded to three decimals
hc_y = df.loc[df["ISI_T1"] < 9, Y]
cuts = curve["cutoff"].str.extract(r"(\d+)")[0].astype(int)
est = [hedges_g(df.loc[df["ISI_T1"] >= c, Y], hc_y) for c in cuts]
assert np.allclose([e[0] for e in est], curve["g"], atol=6e-4), "effect sizes differ from task_r1g"
curve["g"], curve["ci_low"], curve["ci_high"] = (
    [e[0] for e in est],
    [e[1] for e in est],
    [e[2] for e in est],
)
exc = [
    hedges_g(df.loc[(df["ISI_T1"] >= 9) & (df["ISI_T1"] < c), Y], hc_y)
    if c > 9
    else (np.nan, np.nan, np.nan, 0, 0)
    for c in cuts
]
curve["n_excluded"], curve["g_excluded"] = [e[3] for e in exc], [e[0] for e in exc]
curve["ci_low_excluded"], curve["ci_high_excluded"] = [e[1] for e in exc], [e[2] for e in exc]
pw = TTestIndPower()
curve["n_per_group_80pct_power"] = [
    int(np.ceil(pw.solve_power(effect_size=g, alpha=0.05, power=0.80))) for g in curve["g"]
]
curve["share_of_symptom_group"] = (curve["n_a"] / curve["n_a"].iloc[0]).round(3)
t3 = curve[
    [
        "cutoff",
        "n_a",
        "share_of_symptom_group",
        "g",
        "ci_low",
        "ci_high",
        "p",
        "n_excluded",
        "g_excluded",
        "ci_low_excluded",
        "ci_high_excluded",
        "n_per_group_80pct_power",
    ]
]
t3.to_csv(OUT / "03_pooling_cost.csv", index=False, encoding="utf-8-sig")


# 4. Upper range of severity
upper = []
for lab, mask in [
    ("17-18", (df["ISI_T1"] >= 17) & (df["ISI_T1"] <= 18)),
    ("19-20", (df["ISI_T1"] >= 19) & (df["ISI_T1"] <= 20)),
    ("21-22", (df["ISI_T1"] >= 21) & (df["ISI_T1"] <= 22)),
    (">=23", df["ISI_T1"] >= 23),
]:
    g_, lo_, hi_, n_, _ = hedges_g(df.loc[mask, Y], hc_y)
    upper.append(
        dict(
            ISI_range=lab,
            n=n_,
            mean_beta=df.loc[mask, Y].mean(),
            g_vs_HC=g_,
            ci_low=lo_,
            ci_high=hi_,
        )
    )
t5 = pd.DataFrame(upper)
t5.to_csv(OUT / "05_upper_range.csv", index=False, encoding="utf-8-sig")
sub22 = ins_all[ins_all["ISI_T1"] <= 22]
ex23 = dict(
    scope="insomnia, ISI <= 22", adjustment="M1", n=len(sub22), **spline_vs_linear(sub22, False)
)
pd.DataFrame([ex23]).to_csv(
    OUT / "06_spline_excluding_isi23plus.csv", index=False, encoding="utf-8-sig"
)


# 5. Upper range with measures that do not require a detected peak
_freq, _chn, _adj, _raw = load_spectra(df["subject"])
df["adj_13_30"] = band_mean(_adj, _freq, 13, 30)
alt = []
for lab, mask in [
    ("9-16", (df["ISI_T1"] >= 9) & (df["ISI_T1"] <= 16)),
    ("17-18", (df["ISI_T1"] >= 17) & (df["ISI_T1"] <= 18)),
    ("19-22", (df["ISI_T1"] >= 19) & (df["ISI_T1"] <= 22)),
    (">=23", df["ISI_T1"] >= 23),
]:
    r = dict(ISI_range=lab, n=int(mask.sum()))
    for col, name in [
        (Y, "peak_power"),
        ("adj_13_30", "aperiodic_adjusted_13_30"),
        ("Beta_rel_BRAIN", "relative_beta"),
    ]:
        g_, lo_, hi_, _, _ = hedges_g(df.loc[mask, col], df.loc[df["ISI_T1"] < 9, col])
        r[f"g_{name}"], r[f"ci_low_{name}"], r[f"ci_high_{name}"] = g_, lo_, hi_
    alt.append(r)
t7 = pd.DataFrame(alt)
t7.to_csv(OUT / "07_upper_range_other_measures.csv", index=False, encoding="utf-8-sig")


# 6. Spline against linear for each beta measure
df["raw_13_30"] = band_mean(_raw, _freq, 13, 30)
ins_m = df[df["ISI_T1"] >= 9]


def _spl(d, col):
    d = d.dropna(subset=[col])
    return spline_vs_linear(d.rename(columns={col: "__y"}).assign(**{Y: d[col].to_numpy()}), False)


by_measure = []
for col, name in [
    (Y, "periodic beta peak power (primary)"),
    ("adj_13_30", "aperiodic-adjusted beta power, 13-30 Hz"),
    ("Beta_rel_BRAIN", "relative beta power"),
    ("raw_13_30", "absolute beta power (log), 13-30 Hz"),
]:
    a_ = _spl(ins_m, col)
    b_ = _spl(ins_m[ins_m["ISI_T1"] <= 22], col)
    by_measure.append(
        dict(
            measure=name,
            n=int(ins_m[col].notna().sum()),
            spline_vs_linear_p_hc3=a_["p_hc3"],
            excluding_isi23plus_p_hc3=b_["p_hc3"],
        )
    )
t8m = pd.DataFrame(by_measure)
t8m.to_csv(OUT / "08_shape_by_measure.csv", index=False, encoding="utf-8-sig")


# 7. Overall association: linear and spline terms tested jointly
def isi_overall(data, mood):
    y = data[Y].to_numpy()
    isi = data["ISI_T1"].to_numpy(float)
    C = design(data, mood)
    X = np.column_stack([C, isi])
    S = np.asarray(dmatrix("cr(x, df=3, constraints='center') - 1", {"x": isi}))
    Z = perp(S, X)
    full = np.column_stack([X, Z])
    k = 1 + Z.shape[1]  # linear term and nonlinear spline terms
    R = np.zeros((k, full.shape[1]))
    R[:, C.shape[1]:] = np.eye(k)
    m1 = sm.OLS(y, full).fit()
    w = m1.get_robustcov_results(cov_type="HC3", use_t=True).f_test(R)
    m0 = sm.OLS(y, C).fit()
    return dict(
        test="ISI overall (linear + spline terms = 0)",
        df_isi=k,
        p_hc3=float(w.pvalue),
        p_ols=float(m1.compare_f_test(m0)[1]),
        delta_r2=m1.rsquared - m0.rsquared,
    )


rows9 = []
for scope, d0 in [("insomnia", ins_all), ("insomnia, ISI <= 22", ins_all[ins_all["ISI_T1"] <= 22])]:
    for mood in (False, True):
        d = d0.dropna(subset=["BDI_T1", "BAI_T1"]) if mood else d0
        rows9.append(dict(scope=scope, adjustment="M2" if mood else "M1", n=len(d), **isi_overall(d, mood)))
t9 = pd.DataFrame(rows9)
t9.to_csv(OUT / "09_isi_overall.csv", index=False, encoding="utf-8-sig")
