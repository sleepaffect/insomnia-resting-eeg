"""Periodic theta peak power and the severity dimension: two sensitivity analyses.

The spectra are refitted without the flagged epochs (criteria and minimum number of epochs as in
task_r1s), and theta is measured as aperiodic-adjusted 4–8 Hz power, which needs no detected peak.
The model is the one in task_r2a."""

from __future__ import annotations
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.io import loadmat

from _r1_common import AN, COV, COV_COLS
from _r1_spectra import band_mean, load_spectra
from task_b_fooof_full import CH_RENAME, aggregate_features, fit_subject
from task_r1s_vigilance_epochs import EPD, MIN_KEEP, POST, band
from task_r2a_dimension_correlates import load_dimensions, zscore

OUT = AN / "S_R2b_theta"
THETA = "theta_pw_BRAIN"


def refit(sid):
    """Theta peak power of one participant from all epochs and after three kinds of exclusion."""
    m = loadmat(str(EPD / f"psdep_{sid}.mat"), squeeze_me=True)
    f = np.asarray(m["freqs"], float)
    # epoch x channel x frequency
    psd = np.asarray(m["psd_ep"], float)
    names = [str(c).strip().upper() for c in np.atleast_1d(m["ch_names"])]
    names = [CH_RENAME.get(c, c) for c in names]
    posterior = psd[:, [names.index(c) for c in POST], :]
    theta = band(posterior, f, 4, 8).mean(1)
    alpha = band(posterior, f, 8, 13).mean(1)
    # A: posterior theta >= alpha; B: alpha below half of the participant's own median
    flag_a, flag_b = theta >= alpha, alpha < 0.5 * np.median(alpha)
    out = dict(subject=sid)
    for tag, keep in [
        ("all", np.ones(len(psd), bool)),
        ("excl_a", ~flag_a),
        ("excl_b", ~flag_b),
        ("excl_ab", ~(flag_a | flag_b)),
    ]:
        out[tag] = np.nan
        if keep.sum() >= MIN_KEEP:
            fit = fit_subject(sid, f, psd[keep].mean(0), names, int(keep.sum()))
            out[tag] = aggregate_features(pd.DataFrame(fit))[THETA].iloc[0]
    return out


def severity_slope(d, col):
    d = d.dropna(subset=[col] + COV_COLS)
    m = smf.ols(f"y ~ dim1 + dim2 + {COV}", d.assign(y=zscore(d[col]))).fit()
    lo, hi = m.conf_int().loc["dim1"]
    return dict(n=int(m.nobs), beta=m.params["dim1"], ci_low=lo, ci_high=hi, p=m.pvalues["dim1"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _, ins = load_dimensions()
    epochs = pd.DataFrame([refit(s) for s in ins["subject"] if (EPD / f"psdep_{s}.mat").exists()])
    d = ins.merge(epochs, on="subject", how="left")
    freq, _, adj, _ = load_spectra(d["subject"])
    d["theta_adjusted"] = band_mean(adj, freq, 4, 8)
    # refitting all 60 epochs must reproduce the main estimate
    dev = (d[THETA] - d["all"]).abs().max()
    print(f"Largest difference between the refit and the main theta estimate: {dev:.2g}")

    rows = [dict(analysis="Periodic theta peak power, all 60 epochs", **severity_slope(d, THETA))]
    for tag, label in [
        ("excl_a", "excluding epochs with theta ≥ alpha"),
        ("excl_b", "excluding epochs with alpha attenuation"),
        ("excl_ab", "excluding epochs meeting either criterion"),
    ]:
        # participants with a theta estimate before and after the exclusion; the coefficient from all
        # epochs in the same participants separates a change of spectrum from one of sample
        both = d.dropna(subset=[tag, THETA])
        same = severity_slope(both, THETA)
        rows.append(
            dict(
                analysis=f"Periodic theta peak power, {label}",
                **severity_slope(both, tag),
                beta_same_participants_all_epochs=same["beta"],
                p_same_participants_all_epochs=same["p"],
            )
        )
    rows.append(dict(analysis="Aperiodic-adjusted power, 4–8 Hz", **severity_slope(d, "theta_adjusted")))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "01_theta_sensitivity.csv", index=False, encoding="utf-8-sig")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
