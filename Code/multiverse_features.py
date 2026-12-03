# -*- coding: utf-8 -*-
"""
Giai đoạn 5.2: Trích xuất đặc trưng cho 8 nhánh ĐA VŨ TRỤ.

8 nhánh = 4 nhánh tiền xử lý (từ multiverse_prepro.py: strict/loose x
avg/orig) x 2 dải tần fit specparam (1-40Hz / 3-40Hz).

Band power KHÔNG phụ thuộc dải tần specparam -> chỉ cần tính 1 lần cho mỗi
trong 4 nhánh tiền xử lý (không lặp lại cho 2 dải tần), tiết kiệm thời gian.
Specparam (fixed-mode, giống quyết định ở Giai đoạn 4: fixed là nhánh chính
dùng cho suy luận thống kê) được fit riêng cho từng kết hợp (4 tiền xử lý x
2 dải tần = 8 lần).

Output: 1 bộ band_power_global_*.csv cho mỗi nhánh tiền xử lý (4 x 2 dataset
= 8 file), và 1 bộ specparam_fixed_*.csv cho mỗi nhánh đầy đủ (8 x 2 dataset
= 16 file), đặt tên theo quy ước:
  band_power_global_{dataset}_{epoch_mode}_{ref_mode}.csv
  specparam_fixed_{dataset}_{epoch_mode}_{ref_mode}_{freq_tag}.csv
  (freq_tag = "1-40" hoặc "3-40")

Thay đổi so với bản trước: (1) kiểm tra số file mỗi nhánh (75 UNM / 46 UCSD); (2) file lỗi
được ghi vào extraction_failures.csv, specparam lỗi vẫn có dòng (passed_quality=False) để
số dòng các nhánh bằng nhau; (3) thêm 2 cột hf_30_45_abs, hf_to_total_ratio chỉ để kiểm tra
độ nhạy với nhiễu tần số cao (không thay đổi các đặc trưng chính). Không loại subject nào.

Giữ nguyên toàn bộ tham số band power / specparam khác (BAND_DEFS, Welch,
peak width, ngưỡng chất lượng R²/fit_error) giống hệt Features_with_knee_strict.py
để kết quả giữa các nhánh chỉ khác nhau đúng 3 yếu tố đang kiểm định, không
lẫn khác biệt nào khác.
"""

import os
import glob
import numpy as np
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid
import pandas as pd
import mne

try:
    from specparam import SpectralModel
except ImportError:
    from fooof import FOOOF as SpectralModel

# ==========================================
# CẤU HÌNH
# ==========================================
OUT_ROOT = r"C:\Users\PC\Documents\NCKH\Parkinson"
PREPRO_ROOT = r"C:\Users\PC\Documents\NCKH\Parkinson\Data" # chứa Cleaned_{dataset}_{epoch}_{ref}/
FEATURES_OUT_DIR = os.path.join(OUT_ROOT, "Features_Multiverse")
os.makedirs(FEATURES_OUT_DIR, exist_ok=True)

DATASETS = ["UNM", "UCSD"]
EPOCH_MODES = ["strict", "loose"]
REF_MODES = ["avg", "orig"]
SPECPARAM_FREQ_RANGES = {"1-40": [1.0, 40.0], "3-40": [3.0, 40.0]}

BAND_DEFS = {
    "delta": (1.0, 4.0), "theta_slow": (4.0, 5.5), "theta_fast": (5.5, 8.0),
    "alpha": (8.0, 13.0), "beta_low": (13.0, 20.0), "beta_high": (20.0, 30.0),
}
WELCH_WIN_SEC = 1.0
WELCH_OVERLAP_FRAC = 0.5
WELCH_WINDOW = "hamming"

SPECPARAM_APERIODIC_MODE = "fixed"  # giữ fixed-mode làm chính, theo quyết định Giai đoạn 4
SPECPARAM_PEAK_WIDTH_LIMITS = [1.0, 8.0]
SPECPARAM_MAX_N_PEAKS = 6
SPECPARAM_MIN_PEAK_HEIGHT = 0.05
R_SQUARED_MIN = 0.90
FIT_ERROR_MAX = 0.10

# Số file mong đợi mỗi nhánh (kiểm kê từ multiverse_qc: 75 UNM, 46 UCSD). None = bỏ qua kiểm tra.
EXPECTED_N_FILES = {"UNM": 75, "UCSD": 46}
HF_BAND = (30.0, 45.0)   # CHỈ để làm biến kiểm tra độ nhạy (nhiễu cơ/tần số cao), KHÔNG vào suy luận chính


def compute_welch_psd(epochs):
    sfreq = epochs.info["sfreq"]
    n_fft = int(round(WELCH_WIN_SEC * sfreq))
    n_fft = min(n_fft, epochs.get_data().shape[-1])
    n_overlap = int(round(n_fft * WELCH_OVERLAP_FRAC))
    psd = epochs.compute_psd(method="welch", fmin=0.5, fmax=45.0,
                              n_fft=n_fft, n_overlap=n_overlap,
                              window=WELCH_WINDOW, average="mean", verbose=False)
    data = psd.get_data()
    freqs = psd.freqs
    return freqs, data.mean(axis=0)


def band_power_from_psd(freqs, psd_1d, band_defs):
    abs_power = {}
    for name, (lo, hi) in band_defs.items():
        mask = (freqs >= lo) & (freqs < hi)
        abs_power[name] = np.trapz(psd_1d[mask], freqs[mask]) if mask.sum() >= 2 else np.nan
    return abs_power


def fit_specparam_fixed(freqs, psd_1d, freq_range):
    sm = SpectralModel(
        peak_width_limits=SPECPARAM_PEAK_WIDTH_LIMITS,
        max_n_peaks=SPECPARAM_MAX_N_PEAKS,
        min_peak_height=SPECPARAM_MIN_PEAK_HEIGHT,
        aperiodic_mode="fixed", verbose=False,
    )
    sm.fit(freqs, psd_1d, freq_range)
    r_sq, fit_err = sm.r_squared_, sm.error_
    aperiodic = sm.aperiodic_params_
    offset, exponent = (aperiodic[0], aperiodic[1]) if aperiodic is not None and len(aperiodic) >= 2 else (np.nan, np.nan)
    peak_params = sm.peak_params_
    passed_quality = bool(r_sq is not None and not np.isnan(r_sq)
                           and r_sq >= R_SQUARED_MIN and fit_err <= FIT_ERROR_MAX)
    result = {"exponent": exponent, "offset": offset, "r_squared": r_sq,
              "fit_error": fit_err, "n_peaks": len(peak_params),
              "passed_quality": passed_quality}
    alpha_peaks = [p for p in peak_params if 8.0 <= p[0] < 13.0]
    if alpha_peaks:
        best = max(alpha_peaks, key=lambda p: p[1])
        result["alpha_peak_cf"], result["alpha_peak_pw"], result["alpha_peak_bw"] = best
    else:
        result["alpha_peak_cf"] = result["alpha_peak_pw"] = result["alpha_peak_bw"] = np.nan
    return result


def extract_band_power_for_branch(dataset, epoch_mode, ref_mode):
    """Chạy 1 lần cho mỗi nhánh tiền xử lý; trả về (rows, psd_cache) để
    specparam ở 2 dải tần tái dùng lại PSD đã tính, khỏi tính lại Welch."""
    cleaned_dir = os.path.join(PREPRO_ROOT, f"Cleaned_{dataset}_{epoch_mode}_{ref_mode}")
    files = glob.glob(os.path.join(cleaned_dir, "**", "*_clean-epo.fif"), recursive=True)
    print(f"[{dataset} | {epoch_mode}/{ref_mode}] {len(files)} file epoch sạch.")

    exp = EXPECTED_N_FILES.get(dataset)
    if exp is not None and len(files) != exp:
        print(f"  !!! CẢNH BÁO: tìm thấy {len(files)} file, mong đợi {exp} (thiếu/thừa file?)")

    rows_global = []
    failures = []
    psd_cache = {}  # key: (subject, session) -> (freqs, psd_global, group)

    for fp in files:
        fname = os.path.basename(fp)
        group_folder = os.path.basename(os.path.dirname(fp))
        parts = fname.replace("_clean-epo.fif", "").split("_")
        subject, session = parts[0], parts[1] if len(parts) > 1 else "NA"

        try:
            epochs = mne.read_epochs(fp, preload=True, verbose=False)
            picks_eeg = mne.pick_types(epochs.info, eeg=True, eog=False, exclude=[])
            epochs_eeg = epochs.copy().pick(picks_eeg)

            freqs, psd_per_channel = compute_welch_psd(epochs_eeg)
            psd_global = psd_per_channel.mean(axis=0)
            psd_cache[(subject, session)] = (freqs, psd_global, group_folder, len(epochs_eeg), len(epochs_eeg.ch_names))

            abs_global = band_power_from_psd(freqs, psd_global, BAND_DEFS)
            total_power = np.nansum(list(abs_global.values()))
            row = {"dataset": dataset, "subject": subject, "session": session,
                   "group": group_folder, "epoch_mode": epoch_mode, "ref_mode": ref_mode,
                   "n_epochs_used": len(epochs_eeg), "n_channels": len(epochs_eeg.ch_names)}
            for name, p_abs in abs_global.items():
                row[f"{name}_abs"] = p_abs
                row[f"{name}_rel"] = p_abs / total_power if total_power > 0 else np.nan
            row["total_power_1_30Hz"] = total_power
            # Biến kiểm tra độ nhạy (không dùng làm đặc trưng chính)
            hf = np.trapz(psd_global[(freqs >= HF_BAND[0]) & (freqs <= HF_BAND[1])],
                          freqs[(freqs >= HF_BAND[0]) & (freqs <= HF_BAND[1])])
            row["hf_30_45_abs"] = hf
            row["hf_to_total_ratio"] = hf / total_power if total_power > 0 else np.nan
            rows_global.append(row)

        except Exception as e:
            print(f"  LỖI (band power) ở {fname}: {e}")
            failures.append(dict(dataset=dataset, epoch_mode=epoch_mode, ref_mode=ref_mode,
                                 file=fname, stage="band_power", error=str(e)))
            continue

    return rows_global, psd_cache, failures


def extract_specparam_for_branch(dataset, epoch_mode, ref_mode, freq_tag, psd_cache):
    freq_range = SPECPARAM_FREQ_RANGES[freq_tag]
    rows = []
    for (subject, session), (freqs, psd_global, group_folder, n_ep, n_ch) in psd_cache.items():
        try:
            res = fit_specparam_fixed(freqs, psd_global, freq_range)
            row = {"dataset": dataset, "subject": subject, "session": session,
                   "group": group_folder, "epoch_mode": epoch_mode, "ref_mode": ref_mode,
                   "specparam_freq_range": freq_tag}
            row.update(res)
            rows.append(row)
        except Exception as e:
            print(f"  LỖI (specparam {freq_tag}) ở {subject}-{session}: {e}")
            # Ghi dòng rỗng (passed_quality=False) để số dòng giữa các nhánh luôn bằng nhau
            rows.append({"dataset": dataset, "subject": subject, "session": session,
                         "group": group_folder, "epoch_mode": epoch_mode, "ref_mode": ref_mode,
                         "specparam_freq_range": freq_tag, "passed_quality": False,
                         "fit_error_msg": str(e)[:120]})
            continue
    return rows


if __name__ == "__main__":
    all_failures = []
    for dataset in DATASETS:
        for epoch_mode in EPOCH_MODES:
            for ref_mode in REF_MODES:
                rows_global, psd_cache, failures = extract_band_power_for_branch(dataset, epoch_mode, ref_mode)
                all_failures.extend(failures)
                df_global = pd.DataFrame(rows_global)
                bp_path = os.path.join(
                    FEATURES_OUT_DIR,
                    f"band_power_global_{dataset}_{epoch_mode}_{ref_mode}.csv")
                df_global.to_csv(bp_path, index=False)
                print(f"  -> {bp_path} ({len(df_global)} dòng)")

                for freq_tag in SPECPARAM_FREQ_RANGES:
                    rows_sp = extract_specparam_for_branch(
                        dataset, epoch_mode, ref_mode, freq_tag, psd_cache)
                    df_sp = pd.DataFrame(rows_sp)
                    sp_path = os.path.join(
                        FEATURES_OUT_DIR,
                        f"specparam_fixed_{dataset}_{epoch_mode}_{ref_mode}_{freq_tag}.csv")
                    df_sp.to_csv(sp_path, index=False)
                    n_poor = (~df_sp["passed_quality"]).sum() if len(df_sp) else 0
                    print(f"  -> {sp_path} ({len(df_sp)} dòng, {n_poor} POOR)")

    if all_failures:
        fp_fail = os.path.join(FEATURES_OUT_DIR, "extraction_failures.csv")
        pd.DataFrame(all_failures).to_csv(fp_fail, index=False)
        print(f"\n!!! {len(all_failures)} file đọc/tính band power LỖI -> {fp_fail}")
    else:
        print("\nKhông có file nào lỗi khi tính band power.")
    print(f"\nHOÀN THÀNH TRÍCH XUẤT ĐẶC TRƯNG CHO 8 NHÁNH ĐA VŨ TRỤ.")
    print(f"Toàn bộ file nằm tại: {FEATURES_OUT_DIR}")
