"""Form of the association between insomnia severity and periodic beta.

Effect sizes by ISI band, comparison of functional forms, and the scan for the largest
step. The step is located from the data, so the permutation test and the bootstrap repeat
the scan in every resample."""

from __future__ import annotations
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from _r1_common import (
    AN,
    COV,
    COV_COLS,
    ISI_ITEMS,
    OUTCOME,
    fmt_p,
    hedges_g,
    load_all,
    mwu_p,
)

Y = OUTCOME
SEED = 20261112
B = 5000
OUT = AN / "S_R1a_severity_form"
OUT.mkdir(parents=True, exist_ok=True)


df = load_all()
hc = df[df["group"] == "HC"].copy()
ins_all = df[df["group"] != "HC"].copy()
ins = ins_all.dropna(subset=[Y] + COV_COLS).copy()
hcv = hc[Y].dropna()

# 1. Scores on the first two principal components of the ISI items
Z = StandardScaler().fit_transform(ins_all[ISI_ITEMS])
S = PCA().fit_transform(Z)
if np.corrcoef(S[:, 0], ins_all["ISI_T1"])[0, 1] < 0:  # orient towards higher severity
    S[:, 0] *= -1
ins_all["PC1"], ins_all["PC2"] = S[:, 0], S[:, 1]
ins = ins.merge(ins_all[["subject", "PC1", "PC2"]], on="subject", how="left")


# 2. ISI bands
def bin_table(bins, scheme):
    out = []
    for lo, hi in bins:
        s = ins[(ins["ISI_T1"] >= lo) & (ins["ISI_T1"] <= hi)]
        g, l, h, n1, _ = hedges_g(s[Y], hcv)
        out.append(
            dict(
                scheme=scheme,
                ISI_range=f"{lo}-{hi}" if hi < 28 else f">={lo}",
                n=n1,
                mean_beta=round(s[Y].mean(), 3),
                g_vs_HC=round(g, 3),
                ci_low=round(l, 3),
                ci_high=round(h, 3),
                MWU_p=round(mwu_p(s[Y], hcv), 4),
            )
        )
    return out


bins = pd.DataFrame(
    bin_table([(9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 28)], "2-point bins")
    + bin_table([(9, 14), (15, 21), (22, 28)], "conventional ISI bands")
    + bin_table([(9, 28)], "all insomnia (pooled)")
)
bins.to_csv(OUT / "03_isi_bins.csv", index=False, encoding="utf-8-sig")


# 3. Functional forms
def scan_threshold(d, cands, min_n=10):
    best = None
    for c in cands:
        hi = d["ISI_T1"] >= c
        if hi.sum() < min_n or (~hi).sum() < min_n:
            continue
        m = smf.ols(f"{Y} ~ {COV} + thr", d.assign(thr=hi.astype(int))).fit()
        F = float(m.tvalues["thr"] ** 2)
        if best is None or F > best[1]:
            best = (c, F, m)
    return best


CANDS = list(range(11, 23))
c_hat, F_hat, _ = scan_threshold(ins, CANDS)
ins["thr_hat"] = (ins["ISI_T1"] >= c_hat).astype(int)
ins["thr15"] = (ins["ISI_T1"] >= 15).astype(int)
ins["k2_high"] = (ins["k2"] == "Higher").astype(int)

forms = {
    "covariates only": COV,
    "linear ISI total": f"{COV} + ISI_T1",
    "quadratic ISI total": f"{COV} + ISI_T1 + I(ISI_T1**2)",
    "spline df=3": f"{COV} + cr(ISI_T1, df=3)",
    "spline df=4": f"{COV} + cr(ISI_T1, df=4)",
    "spline df=5": f"{COV} + cr(ISI_T1, df=5)",
    f"single threshold ISI>={c_hat} (data-selected)": f"{COV} + thr_hat",
    "single threshold ISI>=15 (conventional)": f"{COV} + thr15",
    "K=2 higher-severity cluster": f"{COV} + k2_high",
    "PC1": f"{COV} + PC1",
    "PC1 + PC2": f"{COV} + PC1 + PC2",
}
mc = []
for k, f in forms.items():
    m = smf.ols(f"{Y} ~ {f}", ins).fit()
    extra = 1 if "data-selected" in k else 0  # a scanned cut-point counts as one more parameter
    mc.append(
        dict(
            scope="insomnia only",
            model=k,
            n=int(m.nobs),
            k_severity=int(m.df_model) - 3 + extra,
            R2=round(m.rsquared, 4),
            adj_R2=round(m.rsquared_adj, 4),
            AIC=round(m.aic + 2 * extra, 2),
            BIC=round(m.bic + np.log(m.nobs) * extra, 2),
        )
    )

# The same comparison in the full sample, healthy controls included
full = df.dropna(subset=[Y] + COV_COLS).copy()
cF, FF, _ = scan_threshold(full, list(range(5, 23)))
full["thr_hat"] = (full["ISI_T1"] >= cF).astype(int)
full["ins"] = (full["ISI_T1"] >= 9).astype(int)
full["k2_high"] = (full["k2"] == "Higher").astype(int)
forms_full = {
    "covariates only": COV,
    "linear ISI total": f"{COV} + ISI_T1",
    "spline df=3": f"{COV} + cr(ISI_T1, df=3)",
    "spline df=4": f"{COV} + cr(ISI_T1, df=4)",
    "spline df=5": f"{COV} + cr(ISI_T1, df=5)",
    "insomnia vs HC (ISI>=9; pooled contrast)": f"{COV} + ins",
    f"single threshold ISI>={cF} (data-selected)": f"{COV} + thr_hat",
    "K=2 higher-severity cluster vs rest": f"{COV} + k2_high",
}
for k, f in forms_full.items():
    m = smf.ols(f"{Y} ~ {f}", full).fit()
    extra = 1 if "data-selected" in k else 0
    mc.append(
        dict(
            scope="full sample (HC included)",
            model=k,
            n=int(m.nobs),
            k_severity=int(m.df_model) - 3 + extra,
            R2=round(m.rsquared, 4),
            adj_R2=round(m.rsquared_adj, 4),
            AIC=round(m.aic + 2 * extra, 2),
            BIC=round(m.bic + np.log(m.nobs) * extra, 2),
        )
    )
mc = pd.DataFrame(mc)
mc.to_csv(OUT / "04_model_comparison.csv", index=False, encoding="utf-8-sig")

# 4. Largest step: with the linear term, permutation test, bootstrap of its location
thr_rows = []
m_stp = smf.ols(f"{Y} ~ {COV} + thr_hat", ins).fit()
m_both = smf.ols(f"{Y} ~ {COV} + ISI_T1 + thr_hat", ins).fit()
thr_rows.append(
    dict(
        quantity=f"data-selected threshold (scan ISI {CANDS[0]}–{CANDS[-1]}, >=10 per side)",
        value=c_hat,
        note=f"n above = {int(ins['thr_hat'].sum())}, n below = {int((1 - ins['thr_hat']).sum())}",
    )
)
thr_rows.append(
    dict(
        quantity="step coefficient (b, SE, p) in step-only model",
        value=f"{m_stp.params['thr_hat']:.3f}, {m_stp.bse['thr_hat']:.3f}, {fmt_p(m_stp.pvalues['thr_hat'])}",
        note="p not corrected for the selected location; see the permutation test",
    )
)
thr_rows.append(
    dict(
        quantity="step added to linear model: p for step",
        value=fmt_p(m_both.pvalues["thr_hat"]),
        note=f"b = {m_both.params['thr_hat']:.3f}",
    )
)
thr_rows.append(
    dict(
        quantity="linear added to step model: p for linear ISI",
        value=fmt_p(m_both.pvalues["ISI_T1"]),
        note=f"b = {m_both.params['ISI_T1']:.4f}",
    )
)

rng = np.random.default_rng(SEED)
isi = ins["ISI_T1"].to_numpy()
null_F = np.empty(B)
for b in range(B):  # permuted ISI totals: no association
    d = ins.assign(ISI_T1=rng.permutation(isi))
    r = scan_threshold(d, CANDS)
    null_F[b] = r[1] if r else np.nan
p_perm = (np.nansum(null_F >= F_hat) + 1) / (np.sum(~np.isnan(null_F)) + 1)
thr_rows.append(
    dict(
        quantity="max-scanned step F: observed",
        value=round(F_hat, 3),
        note=f"permutation p (B = {B}, corrects for cut-point selection) = {p_perm:.4f}",
    )
)

boot_c = np.empty(B)
n = len(ins)
for b in range(B):
    d = ins.iloc[rng.integers(0, n, n)]
    r = scan_threshold(d, CANDS)
    boot_c[b] = r[0] if r else np.nan
bc = pd.Series(boot_c).dropna()
dist = bc.value_counts(normalize=True).sort_index()
thr_rows.append(
    dict(
        quantity="bootstrap distribution of selected threshold",
        value=f"median {bc.median():.0f}; 2.5–97.5 pct {bc.quantile(0.025):.0f}–{bc.quantile(0.975):.0f}",
        note="; ".join(f"{int(k)}: {v:.1%}" for k, v in dist.items()),
    )
)
thr_rows.append(
    dict(
        quantity="full-sample data-selected threshold (scan ISI 5–22)",
        value=cF,
        note=f"F = {FF:.2f}",
    )
)
thr = pd.DataFrame(thr_rows)
thr.to_csv(OUT / "05_threshold.csv", index=False, encoding="utf-8-sig")
