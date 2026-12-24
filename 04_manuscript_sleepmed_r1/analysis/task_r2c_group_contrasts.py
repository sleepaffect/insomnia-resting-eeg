"""Sample characteristics and the contrasts between the severity groups and healthy controls.

Unadjusted differences are Hedges' g. The regression coefficients of Models 1 and 2 are divided by
the standard deviation of healthy controls, so that all contrasts are in standard-deviation units.
The lower-severity group is also compared with healthy controls by an equivalence test and a
Bayes factor."""

from __future__ import annotations
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from scipy.integrate import quad
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.weightstats import ttost_ind

from _r1_common import AN, COV, OUTCOME, hedges_g, load_all, mwu_p

OUT = AN / "S_R2c_group_contrasts"
# equivalence bound: meta-analytic effect size for waking beta power (Zhao et al., 2021)
SESOI = 0.37
MODELS = {"M1": f" + {COV}", "M2": f" + {COV} + BDI_T1 + BAI_T1"}
VARIABLES = {
    "AGE": "Age, years",
    "EDU": "Education, years",
    "ISI_T1": "ISI total",
    "ISI_T1_Q1": "1. Difficulty falling asleep",
    "ISI_T1_Q2": "2. Difficulty staying asleep",
    "ISI_T1_Q3": "3. Early-morning awakening",
    "ISI_T1_Q4": "4. Dissatisfaction with sleep",
    "ISI_T1_Q5": "5. Interference with daytime functioning",
    "ISI_T1_Q6": "6. Noticeability to others",
    "ISI_T1_Q7": "7. Worry or distress",
    "PSQI_T1": "PSQI global score",
    "BDI_T1": "BDI-II",
    "BAI_T1": "BAI",
}
MEASURES = {
    OUTCOME: "Periodic beta peak power",
    "Beta_rel_BRAIN": "Relative beta power",
    "logBeta_abs_BRAIN": "Absolute beta power (log)",
    "exponent_BRAIN": "Aperiodic exponent, whole scalp",
    "exponent_CENTRAL": "Aperiodic exponent, central",
    "offset_BRAIN": "Aperiodic offset, whole scalp",
    "offset_CENTRAL": "Aperiodic offset, central",
}


def characteristics(df):
    """Mann-Whitney test for controls against all participants with symptoms; Kruskal-Wallis test
    across the three groups with BH correction over the 13 variables; chi-squared test for sex."""
    hc, lower, higher = (df[df["k2"] == g] for g in ("HC", "Lower", "Higher"))
    groups = {"HC": hc, "All": df[df["k2"] != "HC"], "Lower": lower, "Higher": higher}
    rows = []
    for v, name in VARIABLES.items():
        H, p = stats.kruskal(*[g[v].dropna() for g in (hc, lower, higher)])
        n = df[v].notna().sum()
        row = dict(variable=name)
        for g, d in groups.items():
            row[f"{g}_mean"], row[f"{g}_sd"] = d[v].mean(), d[v].std(ddof=1)
        row.update(p_HC_vs_all=mwu_p(hc[v], groups["All"][v]), H=H, p=p, eta2=(H - 2) / (n - 3))
        rows.append(row)
    t = pd.DataFrame(rows)
    t["q"] = multipletests(t["p"], method="fdr_bh")[1]
    chi2, p3, _, _ = stats.chi2_contingency(pd.crosstab(df["k2"], df["SEX"]))
    p2 = stats.chi2_contingency(pd.crosstab(df["k2"] == "HC", df["SEX"]))[1]
    sex = dict(variable="Female, %", p_HC_vs_all=p2, H=chi2, p=p3)
    sex.update({f"{g}_mean": 100 * (d["SEX"] == 0).mean() for g, d in groups.items()})
    return pd.concat([pd.DataFrame([sex]), t], ignore_index=True)


def group_contrasts(df):
    rows = []
    for col, name in MEASURES.items():
        sd = df.loc[df["k2"] == "HC", col].std(ddof=1)
        for a, b in [("Higher", "HC"), ("Lower", "HC"), ("Higher", "Lower")]:
            x, y = df.loc[df["k2"] == a, col], df.loc[df["k2"] == b, col]
            g, lo, hi, n1, n2 = hedges_g(x, y)
            row = dict(measure=name, contrast=f"{a} vs {b}", n1=n1, n2=n2)
            row.update(g=g, g_low=lo, g_high=hi, p=mwu_p(x, y))
            for tag, terms in MODELS.items():
                m = smf.ols(f"{col} ~ C(k2, Treatment('{b}')){terms}", df).fit()
                k = f"C(k2, Treatment('{b}'))[T.{a}]"
                lo, hi = m.conf_int().loc[k] / sd
                row.update(
                    {
                        f"{tag}_diff": m.params[k] / sd,
                        f"{tag}_low": lo,
                        f"{tag}_high": hi,
                        f"{tag}_p": m.pvalues[k],
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


def jzs_bf01(x, y, r=0.707):
    """JZS Bayes factor BF01 for two independent samples (Rouder et al., 2009, eq. 5); r is the
    width of the Cauchy prior."""
    t = stats.ttest_ind(x, y).statistic
    n, v = len(x) * len(y) / (len(x) + len(y)), len(x) + len(y) - 2

    def integrand(g):
        a = 1 + n * g * r**2
        likelihood = a**-0.5 * (1 + t**2 / (a * v)) ** (-(v + 1) / 2)
        return likelihood * (2 * np.pi) ** -0.5 * g**-1.5 * np.exp(-1 / (2 * g))

    return (1 + t**2 / v) ** (-(v + 1) / 2) / quad(integrand, 0, np.inf)[0]


def pooled_and_equivalence(df):
    hc, lower, higher = (df.loc[df["k2"] == g, OUTCOME].dropna() for g in ("HC", "Lower", "Higher"))
    everyone = df.loc[df["k2"] != "HC", OUTCOME].dropna()
    g, lo, hi, n1, n2 = hedges_g(everyone, hc)
    p = mwu_p(everyone, hc)
    rows = [dict(analysis="All with symptoms vs HC, g [95% CI]", n1=n1, n2=n2, estimate=g, low=lo, high=hi, p=p)]
    g, _, _, n1, n2 = hedges_g(lower, hc)
    se = np.sqrt((n1 + n2) / (n1 * n2) + g**2 / (2 * (n1 + n2)))
    pooled_var = ((n1 - 1) * lower.var(ddof=1) + (n2 - 1) * hc.var(ddof=1)) / (n1 + n2 - 2)
    bound = SESOI * np.sqrt(pooled_var)
    p = ttost_ind(lower, hc, -bound, bound, usevar="pooled")[0]
    label = f"Lower vs HC, equivalence within ±{SESOI}, g [90% CI]"
    lo, hi = g - 1.645 * se, g + 1.645 * se
    rows.append(dict(analysis=label, n1=n1, n2=n2, estimate=g, low=lo, high=hi, p=p))
    # for the Bayes factor, low and high are the values for prior widths of 0.5 and 1.0
    bf = [jzs_bf01(lower, hc, r) for r in (0.707, 0.5, 1.0)]
    rows.append(dict(analysis="Lower vs HC, BF01", n1=n1, n2=n2, estimate=bf[0], low=bf[1], high=bf[2]))
    rows.append(dict(analysis="Higher vs HC, BF10", n1=len(higher), n2=n2, estimate=1 / jzs_bf01(higher, hc)))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_all()
    df["logBeta_abs_BRAIN"] = np.log10(df["Beta_abs_BRAIN"])
    for name, t in [
        ("01_sample_characteristics.csv", characteristics(df)),
        ("02_group_contrasts.csv", group_contrasts(df)),
        ("03_pooled_equivalence_bayes.csv", pooled_and_equivalence(df)),
    ]:
        t.to_csv(OUT / name, index=False, encoding="utf-8-sig")
        print(f"\n{name}\n{t.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
