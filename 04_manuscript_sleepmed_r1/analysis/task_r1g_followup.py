"""Slopes and functional forms, beta-peak detection, fitting range, minimum ISI total, and
conventional beta power.

Groups are defined from the ISI items only."""

from __future__ import annotations
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from fooof import FOOOFGroup
from scipy import stats
from scipy.io import loadmat
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from _r1_common import AN, COV, COV_COLS, ISI_ITEMS, OUTCOME, SEED, hedges_g, load_all, mwu_p

Y = OUTCOME
THR = 18
B = 5000
OUT = AN / "S_R1g_followup"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261116)


def gci(a, b):
    g, lo, hi, n1, n2 = hedges_g(a, b)
    return dict(
        n_a=n1,
        n_HC=n2,
        g=round(g, 3),
        ci_low=round(lo, 3),
        ci_high=round(hi, 3),
        p=round(mwu_p(a, b), 4),
    )


df = load_all()
df["logBeta_abs_BRAIN"] = np.log10(df["Beta_abs_BRAIN"])
ch = pd.read_csv(AN / "S10_fooof_full" / "01_specparam_features.csv")
hc = df[df["group"] == "HC"]
ins = df[df["group"] != "HC"]
GR = {
    "Lower": ins[ins["k2"] == "Lower"],
    "Higher": ins[ins["k2"] == "Higher"],
}
d_all = df.dropna(subset=COV_COLS).copy()
d_all["k2c"] = pd.Categorical(d_all["k2"], categories=["HC", "Lower", "Higher"])


# Fast scan for the largest step: the covariates are partialled out of the outcome and of the
# step terms (Frisch-Waugh), so each F follows from a correlation.
def cmat(d):
    return np.column_stack(
        [
            np.ones(len(d)),
            d["AGE"].to_numpy(float),
            d["SEX"].to_numpy(float),
            d["EDU"].to_numpy(float),
        ]
    )


def resid(M, C):
    return M - C @ np.linalg.lstsq(C, M, rcond=None)[0]


def scan_fast(y, isi, C, cands, min_n=10):
    D = np.column_stack([(isi >= c).astype(float) for c in cands])
    ok = (D.sum(0) >= min_n) & ((1 - D).sum(0) >= min_n)
    ry = resid(y[:, None], C)[:, 0]
    rD = resid(D, C)
    den = np.sqrt((rD**2).sum(0) * (ry**2).sum())
    r = np.where(ok & (den > 0), (rD.T @ ry) / np.where(den > 0, den, 1), 0.0)
    F = r**2 * (len(y) - C.shape[1] - 1) / (1 - r**2)
    j = int(np.argmax(F))
    return cands[j], float(F[j]), float(np.sign(r[j]))


# 1. Slopes below and above the largest step, and functional forms
di = ins.dropna(subset=[Y] + COV_COLS).copy()
sd_hc = hc[Y].std(ddof=1)
rows = []
for label, d in [
    ("all insomnia (ISI 9-26)", di),
    (f"below threshold (ISI 9-{THR - 1})", di[di["ISI_T1"] < THR]),
    (f"at/above threshold (ISI >={THR})", di[di["ISI_T1"] >= THR]),
    ("K=2 lower-severity cluster", di[di["k2"] == "Lower"]),
    ("K=2 higher-severity cluster", di[di["k2"] == "Higher"]),
]:
    m = smf.ols(f"{Y} ~ {COV} + ISI_T1", d).fit()
    c = m.conf_int().loc["ISI_T1"]
    rows.append(
        dict(
            segment=label,
            n=int(m.nobs),
            slope_per_ISI_point=round(m.params["ISI_T1"], 4),
            ci_low=round(c[0], 4),
            ci_high=round(c[1], 4),
            p=round(m.pvalues["ISI_T1"], 4),
            slope_in_HC_SD_per_5_points=round(5 * m.params["ISI_T1"] / sd_hc, 3),
            ci_low_SD5=round(5 * c[0] / sd_hc, 3),
            ci_high_SD5=round(5 * c[1] / sd_hc, 3),
        )
    )
slopes = pd.DataFrame(rows)


def best(d, make, cands):
    out = None
    for c in cands:
        dd = d.assign(**make(d, c))
        if (dd["ISI_T1"] >= c).sum() < 10 or (dd["ISI_T1"] < c).sum() < 10:
            continue
        m = smf.ols(f"{Y} ~ {COV} + " + " + ".join(make(d, c).keys()), dd).fit()
        if out is None or m.aic < out[1].aic:
            out = (c, m)
    return out


def forms(d, cands, scope):
    r = []

    def add(name, m, extra=0, c=""):
        r.append(
            dict(
                scope=scope,
                model=name,
                selected_c=c,
                n=int(m.nobs),
                k=int(m.df_model) - 3 + extra,
                R2=round(m.rsquared, 4),
                AIC=round(m.aic + 2 * extra, 2),
                BIC=round(m.bic + np.log(m.nobs) * extra, 2),
            )
        )

    add("linear", smf.ols(f"{Y} ~ {COV} + ISI_T1", d).fit())
    add("spline df=4", smf.ols(f"{Y} ~ {COV} + cr(ISI_T1, df=4)", d).fit())
    c, m = best(d, lambda x, c: {"step": (x["ISI_T1"] >= c).astype(float)}, cands)
    add("step (flat, jump, flat)", m, 1, c)
    c, m = best(d, lambda x, c: {"hinge": np.clip(x["ISI_T1"] - c, 0, None)}, cands)
    add("hinge (flat, then linear rise)", m, 1, c)
    c, m = best(
        d, lambda x, c: {"lin": x["ISI_T1"], "hinge": np.clip(x["ISI_T1"] - c, 0, None)}, cands
    )
    add("broken stick (two slopes, continuous)", m, 1, c)
    c, m = best(
        d, lambda x, c: {"lin": x["ISI_T1"], "step": (x["ISI_T1"] >= c).astype(float)}, cands
    )
    add("linear + step", m, 1, c)
    c, m = best(
        d,
        lambda x, c: {
            "step": (x["ISI_T1"] >= c).astype(float),
            "lo": np.where(x["ISI_T1"] < c, x["ISI_T1"] - c, 0.0),
            "hi": np.where(x["ISI_T1"] >= c, x["ISI_T1"] - c, 0.0),
        },
        cands,
    )
    add("step + separate slopes", m, 1, c)
    return r


fm = pd.DataFrame(
    forms(di, range(11, 23), "insomnia only")
    + forms(df.dropna(subset=[Y] + COV_COLS), range(5, 23), "full sample (HC included)")
)
slopes.to_csv(OUT / "01a_segment_slopes.csv", index=False, encoding="utf-8-sig")
fm.to_csv(OUT / "01b_functional_forms.csv", index=False, encoding="utf-8-sig")

# 2. Detection and parameters of the beta peak
pk = (
    ch.groupby("subject")
    .agg(
        n_ch=("channel", "size"),
        n_beta_peak=("beta_pw", lambda s: s.notna().sum()),
        beta_pw_zero_imputed=("beta_pw", lambda s: s.fillna(0).mean()),
    )
    .reset_index()
)
pk["prop_beta_peak"] = pk["n_beta_peak"] / pk["n_ch"]
d2 = df.merge(pk, on="subject", how="left")
h2 = d2[d2["group"] == "HC"]
rows = []
for f in ["prop_beta_peak", "beta_cf_BRAIN", "beta_bw_BRAIN", "beta_pw_zero_imputed", Y]:
    H, pkw = stats.kruskal(
        *[d2.loc[d2["k2"] == g_, f].dropna() for g_ in ["HC", "Lower", "Higher"]]
    )
    r = dict(
        feature=f,
        HC_mean=round(h2[f].mean(), 3),
        Lower_mean=round(d2.loc[d2["k2"] == "Lower", f].mean(), 3),
        Higher_mean=round(d2.loc[d2["k2"] == "Higher", f].mean(), 3),
        KW_H=round(H, 2),
        KW_p=round(pkw, 4),
    )
    for g_ in ["Lower", "Higher"]:
        x = gci(d2.loc[d2["k2"] == g_, f], h2[f])
        r.update(
            {f"g_{g_}": x["g"], f"ci_{g_}": f"[{x['ci_low']}, {x['ci_high']}]", f"p_{g_}": x["p"]}
        )
    rows.append(r)
g2 = pd.DataFrame(rows)
g2.to_csv(OUT / "02_beta_peak_detection.csv", index=False, encoding="utf-8-sig")

# 3. Spectral parameterisation refitted with lower upper bounds; other settings as in task_b
AP = ["exponent_BRAIN", "offset_BRAIN", "exponent_CENTRAL", "offset_CENTRAL"]
PSD_DIR = AN / "S10_fooof_psd_input"
CH_RENAME = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
CENTRAL = ["C3", "C4", "CZ"]


def refit(freq_range):
    out = []
    for sid in df["subject"]:
        m = loadmat(str(PSD_DIR / f"psd_{sid}.mat"), squeeze_me=True)
        freqs = np.asarray(m["freqs"], float).ravel()
        psd = np.asarray(m["psd"], float)
        names = [
            CH_RENAME.get(str(c).strip().upper(), str(c).strip().upper())
            for c in np.atleast_1d(m["ch_names"])
        ]
        fg = FOOOFGroup(
            peak_width_limits=(1.0, 12.0),
            max_n_peaks=8,
            min_peak_height=0.1,
            peak_threshold=2.0,
            aperiodic_mode="fixed",
            verbose=False,
        )
        fg.fit(freqs, psd, freq_range)
        rec = []
        for i, c in enumerate(names):
            fmod = fg.get_fooof(i)
            pks = (
                [(cf, pw) for cf, pw, bw in fmod.peak_params_ if 13.0 <= cf <= 30.0]
                if len(fmod.peak_params_)
                else []
            )
            rec.append(
                (
                    c,
                    fmod.aperiodic_params_[1],
                    fmod.aperiodic_params_[0],
                    max(pks, key=lambda t: t[1])[1] if pks else np.nan,
                    fmod.r_squared_,
                )
            )
        t = pd.DataFrame(rec, columns=["channel", "exponent", "offset", "beta_pw", "r2"])
        tc = t[t["channel"].isin(CENTRAL)]
        out.append(
            dict(
                subject=sid,
                exponent_BRAIN=t["exponent"].mean(),
                offset_BRAIN=t["offset"].mean(),
                beta_pw_BRAIN=t["beta_pw"].dropna().mean(),
                exponent_CENTRAL=tc["exponent"].mean(),
                offset_CENTRAL=tc["offset"].mean(),
                beta_pw_CENTRAL=tc["beta_pw"].dropna().mean(),
                r2=t["r2"].mean(),
            )
        )
    return pd.DataFrame(out)


rows = []
for rngHz in [(1.0, 45.0), (1.0, 35.0), (1.0, 30.0)]:
    rf = refit(rngHz).merge(df[["subject", "k2"]], on="subject")
    lab = f"{rngHz[0]:.0f}–{rngHz[1]:.0f} Hz"
    for f in ["beta_pw_BRAIN", "beta_pw_CENTRAL"] + AP:
        pair = pd.DataFrame(
            {"new": rf.set_index("subject")[f], "orig": df.set_index("subject")[f]}
        ).dropna()
        r = dict(
            fit_range=lab,
            feature=f,
            mean_R2=round(rf["r2"].mean(), 3),
            r_with_original=round(float(np.corrcoef(pair["new"], pair["orig"])[0, 1]), 3),
        )
        for g_ in ["Higher", "Lower"]:
            x = gci(rf.loc[rf["k2"] == g_, f], rf.loc[rf["k2"] == "HC", f])
            r.update(
                {
                    f"g_{g_}": x["g"],
                    f"ci_{g_}": f"[{x['ci_low']}, {x['ci_high']}]",
                    f"p_{g_}": x["p"],
                }
            )
        rows.append(r)
g4c = pd.DataFrame(rows)
g4c.to_csv(OUT / "04c_refit_frequency_range.csv", index=False, encoding="utf-8-sig")

# 4. Minimum ISI total for insomnia symptoms (healthy controls always ISI < 9)
hcv = hc[Y].dropna()
rows = []
for c in range(9, 21):
    a = ins[ins["ISI_T1"] >= c]
    b_ = ins[ins["ISI_T1"] < c]
    r = dict(cutoff=f"ISI >= {c}", **{k: v for k, v in gci(a[Y], hcv).items() if k != "n_HC"})
    if len(b_) >= 10:
        x = gci(b_[Y], hcv)
        r.update(n_below=x["n_a"], g_below=x["g"], ci_below=f"[{x['ci_low']}, {x['ci_high']}]")
    rows.append(r)
g5a = pd.DataFrame(rows)
rows = []
for c in [9, 10, 11, 12]:
    s = ins[ins["ISI_T1"] >= c]
    X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(s[ISI_ITEMS]))
    lab = KMeans(n_clusters=2, random_state=SEED, n_init=100).fit_predict(X)
    hi_lab = s.groupby(lab)["ISI_T1"].mean().idxmax()
    for nm, mask in [("Higher", lab == hi_lab), ("Lower", lab != hi_lab)]:
        rows.append(
            dict(
                insomnia_definition=f"ISI >= {c}",
                cluster=nm,
                ISI_mean=round(s.loc[mask, "ISI_T1"].mean(), 2),
                **gci(s.loc[mask, Y], hcv),
            )
        )
g5b = pd.DataFrame(rows)
g5a.to_csv(OUT / "05a_cutoff_dilution_curve.csv", index=False, encoding="utf-8-sig")
g5b.to_csv(OUT / "05b_recluster_by_cutoff.csv", index=False, encoding="utf-8-sig")

# 5. Conventional and periodic beta, and the largest step for each measure
FE = [
    "beta_pw_BRAIN",
    "Beta_rel_BRAIN",
    "logBeta_abs_BRAIN",
    "beta_pw_CENTRAL",
    "Beta_rel_CENTRAL",
    "exponent_BRAIN",
    "offset_BRAIN",
    "exponent_CENTRAL",
    "offset_CENTRAL",
]


def boot_diff(trad, peri, grp):
    a = grp[[trad, peri]].dropna().to_numpy()
    h = hc[[trad, peri]].dropna().to_numpy()
    obs = hedges_g(a[:, 0], h[:, 0])[0] - hedges_g(a[:, 1], h[:, 1])[0]
    bs = np.empty(B)
    for i in range(B):
        x = a[rng.integers(0, len(a), len(a))]
        z = h[rng.integers(0, len(h), len(h))]
        bs[i] = hedges_g(x[:, 0], z[:, 0])[0] - hedges_g(x[:, 1], z[:, 1])[0]
    return dict(
        n=len(a),
        g_traditional=round(hedges_g(a[:, 0], h[:, 0])[0], 3),
        g_periodic=round(hedges_g(a[:, 1], h[:, 1])[0], 3),
        difference=round(obs, 3),
        ci_low=round(np.percentile(bs, 2.5), 3),
        ci_high=round(np.percentile(bs, 97.5), 3),
    )


rows = []
for trad, peri, reg in [
    ("Beta_rel_BRAIN", "beta_pw_BRAIN", "whole-scalp"),
    ("Beta_rel_CENTRAL", "beta_pw_CENTRAL", "central"),
    ("logBeta_abs_BRAIN", "beta_pw_BRAIN", "whole-scalp (absolute power)"),
]:
    for g_ in ["Lower", "Higher"]:
        rows.append(dict(region=reg, traditional=trad, group=g_, **boot_diff(trad, peri, GR[g_])))
g6b = pd.DataFrame(rows)

rows = []
for f in FE:
    d = df.dropna(subset=[f] + COV_COLS).copy()
    d["z"] = (d[f] - d[f].mean()) / d[f].std(ddof=1)
    y_, isi, Cm = d["z"].to_numpy(), d["ISI_T1"].to_numpy(float), cmat(d)
    c_hat, F_hat, sgn = scan_fast(y_, isi, Cm, list(range(5, 23)))
    nullF = np.array(
        [scan_fast(y_, rng.permutation(isi), Cm, list(range(5, 23)))[1] for _ in range(2000)]
    )
    rows.append(
        dict(
            feature=f,
            n=len(d),
            selected_threshold=c_hat,
            direction="+" if sgn > 0 else "−",
            perm_p=round((np.sum(nullF >= F_hat) + 1) / 2001, 4),
        )
    )
g6c = pd.DataFrame(rows)

rows = []
for trad, exps, reg in [
    ("Beta_rel_BRAIN", " + exponent_BRAIN + offset_BRAIN", "whole-scalp"),
    ("Beta_rel_CENTRAL", " + exponent_CENTRAL + offset_CENTRAL", "central"),
    ("beta_pw_BRAIN", " + exponent_BRAIN + offset_BRAIN", "whole-scalp"),
    ("beta_pw_CENTRAL", " + exponent_CENTRAL + offset_CENTRAL", "central"),
]:
    d = d_all.dropna(subset=[trad])
    sdh = hc[trad].std(ddof=1)
    for name, extra in [("age, sex, education", ""), ("+ aperiodic exponent and offset", exps)]:
        m = smf.ols(f"{trad} ~ {COV}{extra} + C(k2c)", d).fit()
        r = dict(outcome=trad, region=reg, covariates=name, n=int(m.nobs))
        for g_ in ["Lower", "Higher"]:
            t = f"C(k2c)[T.{g_}]"
            r[f"{g_}_b_in_HC_SD"] = round(m.params[t] / sdh, 3)
            r[f"{g_}_p"] = round(m.pvalues[t], 4)
        rows.append(r)
g6d = pd.DataFrame(rows)

for nm, t in [
    ("06b_traditional_minus_periodic.csv", g6b),
    ("06c_shape_by_measure.csv", g6c),
    ("06d_adjust_for_aperiodic.csv", g6d),
]:
    t.to_csv(OUT / nm, index=False, encoding="utf-8-sig")
