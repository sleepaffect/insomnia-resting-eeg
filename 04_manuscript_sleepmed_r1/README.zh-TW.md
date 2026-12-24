# Sleep Medicine 稿件的程式

> 語言：**繁體中文** · [English](README.md)

本資料夾為失眠症狀嚴重度與清醒週期性 beta 活動之修訂稿（稿件編號 SLEEP-D-26-02563）專用的程式。本倉庫的 `01_ng2edf`、`02_preprocess_eeglab` 與 `03_features` 是通用、可重複使用的流程；本資料夾收錄稿件實際執行的前處理，以及統計分析。

**不含任何受試者資料。** 依研究倫理審查的規定，原始記錄、問卷資料、受試者編號與所有分析輸出均由研究團隊保存。因此，沒有資料無法重新執行這些程式，但每一個步驟都可以在此閱讀。

```
04_manuscript_sleepmed_r1/
├── matlab_pipeline_v2.3/   # MATLAB + EEGLAB：分析資料實際使用的前處理
└── analysis/               # Python：統計分析
```

MATLAB 程式的註解使用繁體中文，Python 程式的註解使用英文。

## `matlab_pipeline_v2.3/`：前處理

自動執行，所有參與者使用同一組固定門檻（`config/config_thresholds.m`）：帶通濾波、壞通道偵測與內插、CleanLine、以 PICARD 估計 ICA、依 ICLabel 移除成分、平均參考、切分 epoch 並剔除，最後輸出頻譜。自動標記的成分與保留的 epoch 另由受過訓練的研究人員目視確認。修訂稿的 EEG 結果都來自這一版，只有補充表 S4 為了對照列出先前那次執行的結果。

| 檔案 | 用途 |
|---|---|
| `run_all_v23.m` | 入口：對所有記錄執行步驟 1–5 |
| `run_step6_v23.m` | 入口：只執行步驟 6 |
| `step1_preprocess.m` … `step3_epoch_reject.m` | 濾波、通道、ICA、epoch |
| `step4_export_psd.m` | 60 個 epoch 平均的功率譜 |
| `step5_export_epoch_psd.m` | 每個 epoch 的功率譜 |
| `step6_export_psd_laplacian.m` | 球面樣條表面拉普拉斯轉換後的頻譜 |
| `validation_runica_vs_picard.m`、`validation_test_retest.m` | ICA 演算法與重複執行一致性的檢查 |
| `review_ica_smart.m`、`review_epochs_smart.m` | 選用的鍵盤審查工具，不在自動流程內 |
| `config/` | 路徑、流程設定、門檻、頻段 |
| `CHANGELOG_v2.3.md` | 相對於前一版流程的變更 |

`config/config_paths.m` 為範本：資料位置由環境變數 `EEG_RAW_EDF_DIR`、`EEG_RAW_NG_DIR` 與 `EEGLAB_DIR` 讀取。前處理之前即排除的參與者列於本機檔案 `config/excluded_subjects.txt`，不包含在倉庫中。

## `analysis/`：統計分析

腳本從 `step4_export_psd.m` 輸出的頻譜與問卷資料庫開始，逐支執行，各自把表格寫到 `outputs/analysis/` 底下的資料夾。檔名中的 `r1`、`r2` 表示該腳本是在第幾輪修訂時寫的。

| 腳本 | 內容 | 用於 |
|---|---|---|
| **頻譜指標** | | |
| `task_b_fooof_full.py` | 逐通道的頻譜參數化（FOOOF 1.1.1），參數再對全頭皮與各腦區平均 | 所有分析 |
| `task_f_recompute_relpower.py` | 相對與絕對頻段功率 | 所有分析 |
| **症狀向度與嚴重度分組** | | |
| `task_r1w_pc_interpretation.py` | 七個 ISI 題項的主成分分析、平行分析、負荷量的重抽樣一致性 | 主文、表 S1 |
| `task_r2a_dimension_correlates.py` | 兩個向度與 ISI 以外變項、16 個 EEG 指標的關聯 | 主文、表 S1 |
| `task_e2_bootstrap_selectK.py`、`task_r1b_k234_comparison.py` | K-means 二至六群的重抽樣穩定度與內部效度指標 | 主文 |
| `task_r1e_clustering_robustness.py` | gap statistic、九種分群方法之間的一致性 | 主文、表 S1 |
| **組間差異** | | |
| `task_r2c_group_contrasts.py` | 樣本特徵；兩個嚴重度組與健康對照的差異，未校正與校正後（Model 1、Model 2）；等效檢定與貝氏因子 | 主文 |
| `task_r1i_mood_adjustment.py` | 加入 BDI-II、BAI 前後的組間差異，含中央區指標 | 主文 |
| **嚴重度關聯的型態** | | |
| `task_r1a_severity_form.py` | 各 ISI 分段的效果量、函數形式比較、掃描落差最大處（置換檢定、重抽樣） | 主文、表 S2 |
| `task_r1u_shape_robust.py` | 樣條對直線、整體關聯、HC3 標準誤、階梯項的 wild bootstrap；不同最低納入分數的合併效果量 | 主文、表 S2 |
| `task_r1g_followup.py` | 分段斜率與折線模型、最低納入分數改為 10–12 分後重新分組、各指標落差最大處；beta 峰的偵測、較窄的擬合範圍、校正非週期性參數 | 表 S2、S4 |
| **頻率範圍與頭皮分布** | | |
| `task_r1h_beta_characterisation.py` | 逐頻率的叢集置換檢定、各電極的效果量 | 主文、表 S3 |
| `task_r1n_beta_subbands.py` | beta 子頻段與 30–45 Hz 功率 | 主文、表 S3 |
| **肌肉活動、前處理與清醒度** | | |
| `task_r1c_sensitivity_emg_vigilance.py` | 以高頻功率、清醒度指標與非週期性 exponent 為共變項；各腦區 | 表 S3、S4 |
| `task_r1d_preproc_qc.py` | 各組的前處理摘要、以前處理指標為共變項、限制樣本 | 主文、表 S4 |
| `task_r1t_surface_laplacian.py` | 平均參考與表面拉普拉斯 | 主文、表 S4 |
| `task_r1s_vigilance_epochs.py` | 逐 epoch 的清醒度指標、剔除標記 epoch 後的週期性 beta | 主文、表 S4 |
| `task_r2b_theta.py` | 剔除標記 epoch 後的週期性 theta、4–8 Hz 去背景功率 | 主文、表 S4 |
| `task_r1p_picard_comparison.py` | 分析資料與先前那次前處理的一致性 | 表 S4 |
| **心率變異（探索性）** | | |
| `task_r1q_hrv_recompute.py` | 由原始心電訊號計算心率變異，含訊號品管 | 表 S5 |
| `task_r1m_hrv_convergence.py` | 與 EEG 指標的關聯 | 表 S5 |
| **共用程式** | | |
| `_dynamic_n.py`、`_r1_common.py` | 樣本定義、資料讀取、K-means 兩組、效果量 | |
| `_r1_spectra.py` | 逐通道的去背景頻譜 | |

執行順序：先跑 `task_b` 與 `task_f`。`task_e2` 要在 `task_r1b`、`task_r1e` 之前，`task_r1g` 在 `task_r1u` 之前，`task_r1q` 在 `task_r1m` 之前，其餘沒有先後。

未收錄：只負責排版圖表的腳本，以及 `task_r1q` 匯入的心電檔讀取程式（BioGraph Infiniti 格式）。

### 輸入

- `outputs/analysis/S10_fooof_psd_input/psd_<ID>.mat`：步驟 4 的頻譜。
- 問卷資料的 SQLite 資料庫，讀取的欄位見各腳本的 `SELECT`。
- MATLAB 流程的 `outputs/` 資料夾：前處理紀錄（`task_r1d`）、逐 epoch 的頻譜（`task_r1s`、`task_r2b`）、拉普拉斯轉換後的頻譜（`task_r1t`）。
- 原始心電記錄（`task_r1q`）。

路徑與排除參與者的編號由只留在本機的 `local_settings.json` 讀取，格式見 `local_settings.example.json`。環境變數 `PSYML_DB`、`EEG_PIPELINE_ROOT`、`PSYML_HRV_RAW` 優先。`PSYML_ALT_PSD` 指定先前那次前處理的頻譜資料夾（`task_r1p`）。

### 環境

Python 3.12；套件版本見 `analysis/requirements.txt`。
