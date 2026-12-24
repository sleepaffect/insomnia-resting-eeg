"""Beta sub-bands, and a direct test of the difference between 20–30 Hz and 13–20 Hz power.

An effect that is significant in one band and not in another does not show that the bands
differ, so the within-person difference is tested as well."""

from __future__ import annotations
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from _r1_common import AN, COV, COV_COLS, hedges_g, load_all, mwu_p
from _r1_spectra import band_mean, load_spectra

OUT = AN / "S_R1n_beta_subbands"
OUT.mkdir(parents=True, exist_ok=True)
BANDS = [
    ("13–20 Hz", 13, 20),
    ("20–30 Hz", 20, 30),
    ("13–18 Hz", 13, 18),
    ("18–24 Hz", 18, 24),
    ("24–30 Hz", 24, 30),
    ("13–30 Hz", 13, 30),
    ("30–45 Hz", 30, 45),
]


def main():
    df = load_all().dropna(subset=COV_COLS).reset_index(drop=True)
    freq, chn, adj, raw = load_spectra(df["subject"])
    for kind, spec in [("adj", adj), ("raw", raw)]:
        for lab, lo, hi in BANDS:
            df[f"{kind}_{lo}_{hi}"] = band_mean(spec, freq, lo, hi)
    df["adj_hi_minus_lo"] = df["adj_20_30"] - df["adj_13_20"]
    df["raw_hi_minus_lo"] = df["raw_20_30"] - df["raw_13_20"]
    hc = df[df["k2"] == "HC"]

    def contrast(col):
        rows = []
        m = smf.ols(f"{col} ~ C(k2, Treatment('HC')) + {COV}", df).fit()
        sd = hc[col].std(ddof=1)
        m2 = smf.ols(
            f"{col} ~ C(k2, Treatment('HC')) + {COV} + BDI_T1 + BAI_T1", df
        ).fit()
        for g in ["Higher", "Lower"]:
            a = df.loc[df["k2"] == g, col]
            gg, lo, hi, n1, n2 = hedges_g(a, hc[col])
            k = [c for c in m.params.index if g in c][0]
            rows.append(
                dict(
                    contrast=f"{g} vs HC",
                    n=n1,
                    n_hc=n2,
                    g=gg,
                    ci_low=lo,
                    ci_high=hi,
                    p_mwu=mwu_p(a, hc[col]),
                    adj_diff_in_HC_SD=m.params[k] / sd,
                    p_adjusted=m.pvalues[k],
                    m2_diff_in_HC_SD=m2.params[k] / sd,
                    p_m2=m2.pvalues[k],
                    retained_pct=100 * m2.params[k] / m.params[k],
                )
            )
        return rows

    # Each band
    A = []
    for kind, klab in [("adj", "aperiodic-adjusted"), ("raw", "raw log power")]:
        for lab, lo, hi in BANDS:
            for r in contrast(f"{kind}_{lo}_{hi}"):
                A.append(dict(band=lab, measure=klab, **r))
    A = pd.DataFrame(A)
    A.to_csv(OUT / "01_subband_contrasts.csv", index=False)

    # 20–30 Hz minus 13–20 Hz
    Bt = []
    for col, klab in [
        ("adj_hi_minus_lo", "aperiodic-adjusted"),
        ("raw_hi_minus_lo", "raw log power"),
    ]:
        for r in contrast(col):
            Bt.append(dict(measure=f"20–30 minus 13–20 Hz, {klab}", **r))
    gg, lo, hi, n1, n2 = hedges_g(
        df.loc[df["k2"] == "Higher", "adj_hi_minus_lo"],
        df.loc[df["k2"] == "Lower", "adj_hi_minus_lo"],
    )
    Bt.append(
        dict(
            measure="20–30 minus 13–20 Hz, aperiodic-adjusted",
            contrast="Higher vs Lower",
            n=n1,
            n_hc=n2,
            g=gg,
            ci_low=lo,
            ci_high=hi,
            p_mwu=mwu_p(
                df.loc[df["k2"] == "Higher", "adj_hi_minus_lo"],
                df.loc[df["k2"] == "Lower", "adj_hi_minus_lo"],
            ),
            adj_diff_in_HC_SD=np.nan,
            p_adjusted=np.nan,
            m2_diff_in_HC_SD=np.nan,
            p_m2=np.nan,
            retained_pct=np.nan,
        )
    )
    Bt = pd.DataFrame(Bt)
    Bt.to_csv(OUT / "02_high_minus_low.csv", index=False)


if __name__ == "__main__":
    main()
