# -*- coding: utf-8 -*-
"""
Kiểm tra chất lượng (QC) SAU KHI chạy xong tiền xử lý đa vũ trụ.

Đọc toàn bộ Cleaned_{dataset}_{epoch}_{ref}/<nhóm>/*_clean-epo.fif của 4
nhánh x 2 dataset và kiểm tra 5 nhóm vấn đề:

  1. KIỂM KÊ: mỗi nhánh có đủ file không (so với hợp tập mọi nhánh), có file
     rơi vào "Uncategorized" không, và các cặp PD_ON/PD_OFF còn đủ cặp không
     (quan trọng: kiểm định paired chỉ dùng được subject còn CẢ HAI phiên).
  2. TOÀN VẸN DỮ LIỆU từng file: NaN, kênh phẳng, số kênh bất thường so với
     phần còn lại của nhánh, số epoch còn lại quá thấp, biên độ quá lớn.
  3. THAM CHIẾU: độ lệch của trung bình-kênh (chỉ mang tính tham khảo sau
     ICA/nội suy), và kiểm tra nhánh "orig" không còn giữ kênh tham chiếu phẳng.
  4. PHỔ: nhiễu điện lưới 60Hz còn sót, trôi tần số thấp, năng lượng > 45Hz
     (bộ lọc có hiệu lực không), có đỉnh alpha không (chỉ thông tin).
  5. NHẤT QUÁN CHÉO GIỮA CÁC NHÁNH: cùng 1 file, phổ toàn cục của các nhánh
     phải tương quan cao với nhánh gốc (strict_avg); nhánh loose phải giữ
     >= epoch so với strict; ngoại lệ biên độ theo MAD trong từng nhánh.

Mỗi file nhận trạng thái PASS / WARN / FAIL (FAIL = không nên dùng cho phân
tích tiếp theo cho tới khi xem xét). Ngưỡng nằm ở khối CẤU HÌNH bên dưới.

Đầu ra (QC_OUT_DIR):
  qc_per_file.csv        - mọi chỉ số + trạng thái + lý do, mỗi (nhánh, file) 1 dòng
  qc_branch_summary.csv  - tổng hợp theo dataset x nhánh x nhóm
  qc_inventory.csv       - file thiếu/thừa theo nhánh
  qc_pairing.csv         - số cặp ON/OFF đầy đủ theo nhánh
  qc_cross_branch.csv    - tương quan phổ + chênh số epoch strict/loose
  qc_flags.csv           - chỉ các file WARN/FAIL kèm lý do (để soi nhanh)
  qc_overview.png        - biểu đồ tổng quan (nếu có matplotlib)
"""

import os
import glob
import numpy as np
import pandas as pd
from scipy import signal

# ==========================================
# CẤU HÌNH
# ==========================================
PREPRO_ROOT = r"C:\Users\PC\Documents\NCKH\Parkinson\Data"
QC_OUT_DIR = os.path.join(PREPRO_ROOT, "Multiverse_QC")
os.makedirs(QC_OUT_DIR, exist_ok=True)

DATASETS = ["UNM", "UCSD"]
EPOCH_MODES = ["strict", "loose"]
REF_MODES = ["avg", "orig"]
BASELINE_BRANCH = ("strict", "avg")  # nhánh gốc để đối chiếu chéo

# Ngưỡng
MIN_EPOCHS_FAIL = 5          # < ngưỡng: FAIL (gần như không dùng được)
MIN_EPOCHS_WARN = 20         # < ngưỡng: WARN (UNM/UCSD gốc ~30 epoch 2s/60s)
FLAT_REL_STD = 1e-3          # kênh phẳng: std < 1e-3 * median std các kênh
NOISY_REL_STD = 5.0          # kênh ồn: std > 5 * median std các kênh
MAX_NOISY_CH_FRAC = 0.10     # > 10% kênh ồn -> WARN
MAX_ABS_UV_WARN = 300.0      # biên độ tuyệt đối tối đa (uV) -> WARN
LINE_TO_ALPHA_WARN = 0.05    # P(58-62Hz)/P(8-13Hz) > ngưỡng -> WARN (còn nhiễu lưới)
HF_TO_ALPHA_WARN = 0.05      # P(46-58Hz)/P(8-13Hz) > ngưỡng -> WARN (lọc 45Hz kém)
LF_TO_ALPHA_WARN = 0.5       # P(0.5-1Hz)/P(8-13Hz) > ngưỡng -> WARN (trôi)
PSD_CORR_WARN = 0.95         # tương quan log-PSD giữa nhánh và nhánh gốc
AMP_OUTLIER_Z = 3.5          # robust z (MAD) của log tổng công suất
REF_RESID_INFO = 1e-2        # chỉ ghi thông tin, KHÔNG dùng để FAIL


# ==========================================
# NẠP DỮ LIỆU (tách riêng để dễ thay thế khi kiểm thử)
# ==========================================
def load_epochs_array(path):
    """Trả về (data [n_ep, n_ch, n_t] đơn vị V, sfreq, ch_names)."""
    import mne  # import trễ: phần tính chỉ số bên dưới không cần mne
    ep = mne.read_epochs(path, preload=True, verbose=False)
    picks = mne.pick_types(ep.info, eeg=True, eog=False, exclude=[])
    ep = ep.copy().pick(picks)
    return ep.get_data(), float(ep.info["sfreq"]), list(ep.ch_names)


# ==========================================
# TÍNH CHỈ SỐ CHO 1 FILE (thuần numpy/scipy)
# ==========================================
COMMON_FREQS = np.arange(1.0, 41.0)  # lưới chung 1-40Hz cho tương quan chéo


def band_mean(freqs, psd, lo, hi):
    m = (freqs >= lo) & (freqs < hi)
    return float(psd[m].mean()) if m.any() else np.nan


def compute_file_metrics(data, sfreq, ch_names):
    n_ep, n_ch, n_t = data.shape
    m = dict(n_epochs=n_ep, n_channels=n_ch, sfreq=sfreq,
             epoch_len_s=n_t / sfreq)
    m["has_nan"] = bool(np.isnan(data).any())
    d = np.nan_to_num(data)

    ch_std = d.std(axis=(0, 2))
    med = np.median(ch_std) + 1e-30
    m["n_flat_channels"] = int((ch_std < FLAT_REL_STD * med).sum())
    m["n_noisy_channels"] = int((ch_std > NOISY_REL_STD * med).sum())
    m["median_ch_std_uV"] = float(med * 1e6)
    m["max_abs_uV"] = float(np.abs(d).max() * 1e6)

    # Tham chiếu: trung bình-kênh theo thời gian so với SD tín hiệu (tham khảo)
    scale = d.std() + 1e-30
    m["ref_resid_ratio"] = float(np.abs(d.mean(axis=1)).mean() / scale)

    # PSD toàn cục (trung bình qua epoch & kênh); cửa sổ 1s như Giai đoạn 4
    nperseg = min(int(round(sfreq)), n_t)
    freqs, psd = signal.welch(d, fs=sfreq, window="hamming", nperseg=nperseg,
                              noverlap=nperseg // 2, axis=-1)
    psd_g = psd.mean(axis=(0, 1))
    p_alpha = band_mean(freqs, psd_g, 8, 13)
    sel = (freqs >= 1) & (freqs <= 40)
    _trap = getattr(np, "trapezoid", None) or np.trapz
    m["total_power_1_40"] = float(_trap(psd_g[sel], freqs[sel]))
    m["line60_to_alpha"] = band_mean(freqs, psd_g, 58, 62) / p_alpha
    m["hf_to_alpha"] = band_mean(freqs, psd_g, 46, 58) / p_alpha
    m["lf_to_alpha"] = band_mean(freqs, psd_g, 0.5, 1.0) / p_alpha
    flank = np.nanmean([band_mean(freqs, psd_g, 6, 8), band_mean(freqs, psd_g, 13, 15)])
    m["alpha_peak_ratio"] = p_alpha / flank if flank > 0 else np.nan

    logp = np.log10(np.interp(COMMON_FREQS, freqs, psd_g) + 1e-300)
    return m, logp


# ==========================================
# QUÉT & ĐÁNH GIÁ
# ==========================================
def scan_branch(dataset, epoch_mode, ref_mode):
    d = os.path.join(PREPRO_ROOT, f"Cleaned_{dataset}_{epoch_mode}_{ref_mode}")
    files = glob.glob(os.path.join(d, "**", "*_clean-epo.fif"), recursive=True)
    rows, spectra = [], {}
    for fp in sorted(files):
        fname = os.path.basename(fp)
        group = os.path.basename(os.path.dirname(fp))
        parts = fname.replace("_clean-epo.fif", "").split("_")
        subject, session = parts[0], (parts[1] if len(parts) > 1 else "NA")
        key = (subject, session)
        base = dict(dataset=dataset, epoch_mode=epoch_mode, ref_mode=ref_mode,
                    branch=f"{epoch_mode}_{ref_mode}", group=group,
                    subject=subject, session=session, file=fname)
        try:
            data, sfreq, ch_names = load_epochs_array(fp)
            m, logp = compute_file_metrics(data, sfreq, ch_names)
            m["ref_channel_leftover"] = any(
                c in ch_names for c in ["CPz_REF", "EXG1", "EXG2"])
            base.update(m)
            spectra[key] = logp
            base["load_error"] = ""
        except Exception as e:
            base["load_error"] = str(e)
        rows.append(base)
    return rows, spectra


def robust_z(x):
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) * 1.4826
    return (x - med) / mad if mad > 0 else np.zeros_like(x)


def judge(df):
    """Gắn status + reasons cho từng dòng của df (đã có cột chéo)."""
    fails, warns = [], []
    # số kênh phổ biến nhất trong mỗi dataset x nhánh
    mode_ch = df.groupby(["dataset", "branch"])["n_channels"].agg(
        lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
    for i, r in df.iterrows():
        f, w = [], []
        if r["load_error"]:
            f.append(f"không đọc được: {r['load_error']}")
        else:
            if r["has_nan"]: f.append("có NaN")
            if r["n_flat_channels"] > 0: f.append(f"{r['n_flat_channels']} kênh phẳng")
            if r["n_epochs"] < MIN_EPOCHS_FAIL: f.append(f"chỉ {r['n_epochs']} epoch")
            elif r["n_epochs"] < MIN_EPOCHS_WARN: w.append(f"ít epoch ({r['n_epochs']})")
            exp_ch = mode_ch.get((r["dataset"], r["branch"]), np.nan)
            if not np.isnan(exp_ch) and r["n_channels"] != exp_ch:
                f.append(f"số kênh {r['n_channels']} ≠ phổ biến {int(exp_ch)}")
            if r.get("ref_channel_leftover"): f.append("còn kênh tham chiếu/mastoid")
            if r["n_noisy_channels"] / max(r["n_channels"], 1) > MAX_NOISY_CH_FRAC:
                w.append(f"{r['n_noisy_channels']} kênh ồn")
            if r["max_abs_uV"] > MAX_ABS_UV_WARN: w.append(f"biên độ max {r['max_abs_uV']:.0f}uV")
            if r["line60_to_alpha"] > LINE_TO_ALPHA_WARN: w.append("còn nhiễu 60Hz")
            if r["hf_to_alpha"] > HF_TO_ALPHA_WARN: w.append("năng lượng >45Hz cao")
            if r["lf_to_alpha"] > LF_TO_ALPHA_WARN: w.append("trôi tần thấp")
            if r.get("amp_outlier"): w.append("ngoại lệ biên độ trong nhánh")
            pc = r.get("psd_corr_vs_baseline", np.nan)
            if not np.isnan(pc) and pc < PSD_CORR_WARN: w.append(f"phổ lệch nhánh gốc (r={pc:.2f})")
            if r.get("missing_in_other_branch"): w.append("thiếu ở nhánh khác")
        fails.append("; ".join(f)); warns.append("; ".join(w))
    df["fail_reasons"], df["warn_reasons"] = fails, warns
    df["status"] = np.where(df["fail_reasons"] != "", "FAIL",
                             np.where(df["warn_reasons"] != "", "WARN", "PASS"))
    return df


def main():
    all_rows, all_spectra = [], {}
    for ds in DATASETS:
        for em in EPOCH_MODES:
            for rm in REF_MODES:
                print(f"Quét {ds} | {em}/{rm} ...")
                rows, spectra = scan_branch(ds, em, rm)
                print(f"  {len(rows)} file")
                all_rows.extend(rows)
                for k, v in spectra.items():
                    all_spectra[(ds, f"{em}_{rm}") + k] = v

    df = pd.DataFrame(all_rows)
    if df.empty:
        raise SystemExit("Không tìm thấy file epoch nào - kiểm tra PREPRO_ROOT.")
    df["uid"] = df["subject"] + "|" + df["session"]

    # ---- 1. Kiểm kê: file thiếu theo nhánh so với hợp tập ----
    inv_rows = []
    for ds in DATASETS:
        sub = df[df.dataset == ds]
        union = set(sub["uid"])
        for br, g in sub.groupby("branch"):
            have = set(g["uid"])
            missing = sorted(union - have)
            inv_rows.append(dict(dataset=ds, branch=br, n_files=len(have),
                                 n_union=len(union), n_missing=len(missing),
                                 missing=", ".join(missing),
                                 n_uncategorized=int((g["group"] == "Uncategorized").sum())))
    df_inv = pd.DataFrame(inv_rows)
    miss_map = {(r.dataset, r.branch): set(r.missing.split(", ")) if r.missing else set()
                for r in df_inv.itertuples()}
    df["missing_in_other_branch"] = False
    for ds in DATASETS:
        sub = df[df.dataset == ds]
        for uid in sub["uid"].unique():
            absent = [b for (d, b), s in miss_map.items() if d == ds and uid in s]
            if absent:
                df.loc[(df.dataset == ds) & (df.uid == uid), "missing_in_other_branch"] = True

    # ---- 2. Cặp ON/OFF còn đủ ----
    pair_rows = []
    for (ds, br), g in df.groupby(["dataset", "branch"]):
        on = set(g.loc[g.group == "PD_ON", "subject"])
        off = set(g.loc[g.group == "PD_OFF", "subject"])
        pair_rows.append(dict(dataset=ds, branch=br, n_on=len(on), n_off=len(off),
                              n_complete_pairs=len(on & off),
                              unpaired_subjects=", ".join(sorted(on ^ off)),
                              n_control=int((g.group == "Control").sum())))
    df_pair = pd.DataFrame(pair_rows)

    # ---- 3. Ngoại lệ biên độ (MAD) trong từng dataset x nhánh ----
    df["amp_outlier"] = False
    for (ds, br), g in df.groupby(["dataset", "branch"]):
        ok = g["total_power_1_40"].notna()
        if ok.sum() >= 5:
            z = robust_z(np.log10(g.loc[ok, "total_power_1_40"]))
            df.loc[g.index[ok], "amp_outlier"] = np.abs(z) > AMP_OUTLIER_Z

    # ---- 4. Nhất quán chéo giữa nhánh (tương quan phổ + epoch strict/loose) ----
    base_br = f"{BASELINE_BRANCH[0]}_{BASELINE_BRANCH[1]}"
    df["psd_corr_vs_baseline"] = np.nan
    for i, r in df.iterrows():
        if r["load_error"] or r["branch"] == base_br:
            continue
        a = all_spectra.get((r["dataset"], base_br, r["subject"], r["session"]))
        b = all_spectra.get((r["dataset"], r["branch"], r["subject"], r["session"]))
        if a is not None and b is not None:
            df.at[i, "psd_corr_vs_baseline"] = np.corrcoef(a, b)[0, 1]

    piv = df.pivot_table(index=["dataset", "subject", "session", "group"],
                          columns="branch", values="n_epochs").reset_index()
    cross = piv.copy()
    for ref in REF_MODES:
        s, l = f"strict_{ref}", f"loose_{ref}"
        if s in cross and l in cross:
            cross[f"delta_loose_minus_strict_{ref}"] = cross[l] - cross[s]
            cross[f"loose_fewer_than_strict_{ref}"] = cross[l] < cross[s]
    cross.to_csv(os.path.join(QC_OUT_DIR, "qc_cross_branch.csv"), index=False)

    df = judge(df)

    # ---- Xuất ----
    df.drop(columns=["uid"]).to_csv(os.path.join(QC_OUT_DIR, "qc_per_file.csv"), index=False)
    df_inv.to_csv(os.path.join(QC_OUT_DIR, "qc_inventory.csv"), index=False)
    df_pair.to_csv(os.path.join(QC_OUT_DIR, "qc_pairing.csv"), index=False)
    df[df.status != "PASS"][["dataset", "branch", "group", "subject", "session",
                              "status", "fail_reasons", "warn_reasons"]].to_csv(
        os.path.join(QC_OUT_DIR, "qc_flags.csv"), index=False)

    summ = df.groupby(["dataset", "branch", "group"]).agg(
        n_files=("file", "count"),
        n_pass=("status", lambda s: (s == "PASS").sum()),
        n_warn=("status", lambda s: (s == "WARN").sum()),
        n_fail=("status", lambda s: (s == "FAIL").sum()),
        epochs_median=("n_epochs", "median"), epochs_min=("n_epochs", "min"),
        ch_median=("n_channels", "median"),
        alpha_peak_ratio_median=("alpha_peak_ratio", "median"),
        psd_corr_median=("psd_corr_vs_baseline", "median")).reset_index()
    summ.to_csv(os.path.join(QC_OUT_DIR, "qc_branch_summary.csv"), index=False)

    # ---- In tóm tắt ----
    print("\n" + "=" * 70 + "\nTÓM TẮT QC ĐA VŨ TRỤ\n" + "=" * 70)
    print(df.groupby(["dataset", "branch"])["status"].value_counts().unstack(fill_value=0).to_string())
    print("\nKiểm kê (file thiếu / Uncategorized theo nhánh):")
    print(df_inv.drop(columns=["missing"]).to_string(index=False))
    print("\nSố cặp ON/OFF đầy đủ theo nhánh:")
    print(df_pair.drop(columns=["unpaired_subjects"]).to_string(index=False))
    for col in [c for c in cross.columns if c.startswith("loose_fewer_than_strict_")]:
        print(f"\n{col}: {int(cross[col].sum())} file (bất thường nếu > 0)")
    n_bad = (df.status == "FAIL").sum()
    print(f"\nTỔNG: {n_bad} dòng FAIL, {(df.status=='WARN').sum()} dòng WARN, "
          f"{(df.status=='PASS').sum()} dòng PASS. Chi tiết: qc_flags.csv")

    failed_log = os.path.join(PREPRO_ROOT, "multiverse_qc_log_failures.csv")
    if os.path.exists(failed_log):
        print(f"\nCó log lỗi lúc chạy: {failed_log} "
              f"({len(pd.read_csv(failed_log))} file từng lỗi) - đối chiếu với qc_inventory.csv")

    # ---- Biểu đồ tổng quan ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(DATASETS), 2, figsize=(12, 4.2 * len(DATASETS)))
        axes = np.atleast_2d(axes)
        branches = [f"{e}_{r}" for e in EPOCH_MODES for r in REF_MODES]
        for i, ds in enumerate(DATASETS):
            sub = df[(df.dataset == ds) & (~df.load_error.astype(bool))]
            axes[i, 0].boxplot([sub.loc[sub.branch == b, "n_epochs"].dropna() for b in branches])
            axes[i, 0].set_xticklabels(branches)
            axes[i, 0].axhline(MIN_EPOCHS_WARN, ls="--", c="grey")
            axes[i, 0].set_title(f"{ds}: số epoch còn lại theo nhánh")
            axes[i, 0].tick_params(axis="x", rotation=20)
            others = [b for b in branches if b != base_br]
            axes[i, 1].boxplot([sub.loc[sub.branch == b, "psd_corr_vs_baseline"].dropna()
                                 for b in others])
            axes[i, 1].set_xticklabels(others)
            axes[i, 1].axhline(PSD_CORR_WARN, ls="--", c="grey")
            axes[i, 1].set_title(f"{ds}: tương quan log-PSD với {base_br}")
            axes[i, 1].tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(os.path.join(QC_OUT_DIR, "qc_overview.png"), dpi=130)
        print(f"Đã lưu biểu đồ: {os.path.join(QC_OUT_DIR, 'qc_overview.png')}")
    except Exception as e:
        print(f"(Bỏ qua biểu đồ: {e})")

    print(f"\nĐã lưu toàn bộ kết quả QC vào: {QC_OUT_DIR}")


if __name__ == "__main__":
    main()
