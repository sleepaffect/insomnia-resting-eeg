"""Heart rate variability from the raw electrocardiograms.

NeuroKit2 filters the signal, detects R peaks and corrects abnormal beats (Lipponen and
Tarvainen, 2019). The quality-control thresholds below were set on the electrocardiogram alone.
The participant-level file stays on the local machine."""

from __future__ import annotations
import sqlite3
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from _dynamic_n import DB_PATH, local_path
from _r1_common import AN, load_all

warnings.filterwarnings("ignore")
RAW = Path(local_path("hrv_raw", "PSYML_HRV_RAW"))
# read_session_dat.py, the reader for the BioGraph files, is not included in this repository
sys.path.insert(0, str(RAW.parent / "scripts"))
OUT = AN / "S_R1q_hrv_recompute"
OUT.mkdir(parents=True, exist_ok=True)
FS = 2048
QC = dict(
    tpl_med=0.90, tpl_frac80=0.95, art_pct=5.0, hr=(40, 120), rr=(300, 2000)
)  # quality control
POWERLINE = 60


def recompute(sess):
    import neurokit2 as nk
    from read_session_dat import read_session_dat, read_statistics_dat

    s = read_session_dat(str(sess / "Session.dat"))
    cand = [c for c in s["channels"] if c["sample_rate"] == FS and c["sensor_type"] == 5]
    out = dict(duration=s["info"]["duration_sec"], has_ecg=bool(cand))
    if cand:
        try:
            x = np.asarray(cand[0]["data"], float)
            clean = nk.ecg_clean(x, sampling_rate=FS, method="neurokit", powerline=POWERLINE)
            _, info = nk.ecg_peaks(
                clean, sampling_rate=FS, method="neurokit", correct_artifacts=False
            )
            pk = np.asarray(info["ECG_R_Peaks"])
            art, fixed = nk.signal_fixpeaks(pk, sampling_rate=FS, iterative=True, method="Kubios")
            fixed = np.asarray(fixed)
            n_art = sum(len(art[k]) for k in ["ectopic", "missed", "extra", "longshort"])
            rr = np.diff(fixed) / FS * 1000
            a, b = int(0.25 * FS), int(0.40 * FS)
            keep = pk[(pk > a) & (pk < len(clean) - b)]
            beats = np.stack([clean[q - a : q + b] for q in keep])
            tpl = np.median(beats, 0)
            cc = np.array([np.corrcoef(bt, tpl)[0, 1] for bt in beats])
            t = nk.hrv_time({"ECG_R_Peaks": fixed}, sampling_rate=FS)
            f = nk.hrv_frequency({"ECG_R_Peaks": fixed}, sampling_rate=FS)
            out.update(
                n_beats=len(pk),
                art_pct=100 * n_art / len(pk),
                tpl_med=float(np.median(cc)),
                tpl_frac80=float(np.mean(cc >= 0.80)),
                rr_min=float(rr.min()),
                rr_max=float(rr.max()),
                HR=60000 / rr.mean(),
                SDNN=float(t["HRV_SDNN"][0]),
                RMSSD=float(t["HRV_RMSSD"][0]),
                pNN50=float(t["HRV_pNN50"][0]),
                LF=float(f["HRV_LF"][0]),
                HF=float(f["HRV_HF"][0]),
                LFHF=float(f["HRV_LFHF"][0]),
            )
        except Exception as e:
            out["error"] = str(e)[:80]
    st = sess / "Statistics.dat"
    if st.exists():
        try:
            out["software_HR"] = read_statistics_dat(str(st))["HR"]
        except Exception:
            pass
    return out


def qc_reasons(r):
    """Reasons for failing quality control (empty if passed)."""
    if not r.get("has_ecg", False) or pd.isna(r.get("RMSSD", np.nan)):
        return "no usable ECG channel"
    bad = []
    if r["tpl_med"] < QC["tpl_med"] or r["tpl_frac80"] < QC["tpl_frac80"]:
        bad.append("inconsistent beat morphology")
    if r["art_pct"] > QC["art_pct"]:
        bad.append("corrected beats > 5%")
    if not (QC["hr"][0] <= r["HR"] <= QC["hr"][1]):
        bad.append("mean heart rate outside 40–120 bpm")
    if r["rr_min"] < QC["rr"][0] or r["rr_max"] > QC["rr"][1]:
        bad.append("RR interval outside 300–2000 ms")
    return "; ".join(bad)


def main():
    df = load_all()
    with sqlite3.connect(DB_PATH) as con:
        h = pd.read_sql(
            "SELECT NEW_NUMBER AS subject, HRV_EKG_HR, HRV_SDNN_MS, HRV_RMSSD_MS FROM isi_raw_data WHERE NEW_NUMBER IS NOT NULL",
            con,
        )
    for c in h.columns[1:]:
        h[c] = pd.to_numeric(h[c], errors="coerce")
    rows = []
    for sid in df["subject"]:
        sess = RAW / sid / "Sess0001"
        if not (sess / "Session.dat").exists():
            continue
        r = dict(subject=sid)
        r.update(recompute(sess))
        rows.append(r)
    rc = pd.DataFrame(rows)
    rc["qc_fail"] = [qc_reasons(r) for r in rc.to_dict("records")]
    rc["ok"] = rc["qc_fail"] == ""
    d = df.merge(rc, on="subject", how="left").merge(h, on="subject", how="left")
    d["has_raw"] = d["duration"].notna()
    d["ok"] = d["ok"].fillna(False).astype(bool)
    cols = [
        "subject",
        "has_raw",
        "ok",
        "qc_fail",
        "n_beats",
        "art_pct",
        "tpl_med",
        "tpl_frac80",
        "rr_min",
        "rr_max",
        "HR",
        "SDNN",
        "RMSSD",
        "pNN50",
        "LF",
        "HF",
        "LFHF",
        "software_HR",
        "HRV_EKG_HR",
        "HRV_SDNN_MS",
        "HRV_RMSSD_MS",
    ]
    d[cols].to_csv(OUT / "_subject_level_internal.csv", index=False)

    # Quality control by group
    qrows = []
    for g in ["HC", "Lower", "Higher", "All"]:
        x = d if g == "All" else d[d.k2 == g]
        raw = x[x.has_raw]
        row = dict(
            group=g,
            n_sample=len(x),
            n_with_raw_file=len(raw),
            n_pass=int(raw.ok.sum()),
            pct_pass_of_raw=100 * raw.ok.mean(),
        )
        for reason in [
            "no usable ECG channel",
            "inconsistent beat morphology",
            "corrected beats > 5%",
            "mean heart rate outside 40–120 bpm",
            "RR interval outside 300–2000 ms",
        ]:
            row[reason] = int(raw.qc_fail.fillna("").str.contains(reason, regex=False).sum())
        qrows.append(row)
    qc = pd.DataFrame(qrows)
    qc.to_csv(OUT / "01_qc.csv", index=False)
    okd = d[d.ok]

    # Agreement with the values exported by the acquisition software
    ag = []
    for new_, old, lab in [
        ("HR", "HRV_EKG_HR", "Heart rate, bpm"),
        ("SDNN", "HRV_SDNN_MS", "SDNN, ms"),
        ("RMSSD", "HRV_RMSSD_MS", "RMSSD, ms"),
    ]:
        x = okd[[new_, old]].dropna()
        x = x[x[old] > 0]
        a, b = x[old].to_numpy(), x[new_].to_numpy()
        df_ = b - a
        ag.append(
            dict(
                measure=lab,
                n=len(x),
                spearman_rho=spearmanr(a, b)[0],
                pearson_r_log=pearsonr(np.log(a), np.log(b))[0],
                median_software=float(np.median(a)),
                median_computed=float(np.median(b)),
                median_abs_diff=float(np.median(np.abs(df_))),
                n_within_10pct=int((np.abs(df_) <= 0.1 * a).sum()),
                n_diff_gt_10pct=int((np.abs(df_) > 0.1 * a).sum()),
            )
        )
    ag = pd.DataFrame(ag)
    ag.to_csv(OUT / "02_agreement.csv", index=False)


if __name__ == "__main__":
    main()
