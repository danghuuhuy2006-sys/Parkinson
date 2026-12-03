import os
import glob
import numpy as np
if not hasattr(np, 'trapz'):
    np.trapz = np.trapezoid
import pandas as pd
import mne

# specparam là tên thư viện mới của FOOOF (Donoghue et al. 2020).
# Thử import specparam trước, nếu máy chưa cài thì dùng fooof (API giống hệt).
try:
    from specparam import SpectralModel
    SPECPARAM_BACKEND = "specparam"
except ImportError:
    try:
        from fooof import FOOOF as SpectralModel
        SPECPARAM_BACKEND = "fooof"
    except ImportError:
        raise ImportError(
            "Chưa cài thư viện specparam hoặc fooof. Chạy: "
            "pip install specparam   (hoặc)   pip install fooof"
        )

print(f"Dùng backend specparam: {SPECPARAM_BACKEND}")

# ==========================================
# 1. CẤU HÌNH
# ==========================================
DATASETS = {
    "UNM": r"C:\Users\PC\Downloads\Parkinson\Cleaned_UNM",
    "UCSD": r"C:\Users\PC\Downloads\Parkinson\Cleaned_UCSD",
}
OUT_DIR = r"C:\Users\PC\Downloads\Parkinson\Features"
os.makedirs(OUT_DIR, exist_ok=True)

# --- 4.1 Band-power ---
BAND_DEFS = {
    "delta": (1.0, 4.0),
    "theta_slow": (4.0, 5.5),
    "theta_fast": (5.5, 8.0),
    "alpha": (8.0, 13.0),
    "beta_low": (13.0, 20.0),
    "beta_high": (20.0, 30.0),
}
WELCH_WIN_SEC = 1.0          # cửa sổ Welch 1 giây -> ~3 đoạn chồng lấn/epoch 2s
WELCH_OVERLAP_FRAC = 0.5     # chồng lấn 50%
WELCH_WINDOW = "hamming"

# --- 4.2 Specparam ---
SPECPARAM_FREQ_RANGE = [1.0, 40.0]
SPECPARAM_APERIODIC_MODE = "fixed"   # 'fixed' (exponent+offset) hoặc 'knee'
SPECPARAM_PEAK_WIDTH_LIMITS = [1.0, 8.0]
SPECPARAM_MAX_N_PEAKS = 6
SPECPARAM_MIN_PEAK_HEIGHT = 0.05
# Ngưỡng chất lượng BẮT BUỘC lọc bỏ nếu không đạt (dùng chung cho cả 2 nhánh)
R_SQUARED_MIN = 0.90
FIT_ERROR_MAX = 0.10
FIT_SPECPARAM_PER_CHANNEL = False  # bật True nếu cần đặc trưng specparam
                                    # theo từng kênh (chạy lâu hơn nhiều)

# ======================================================================
# BỔ SUNG: Bounds-checking cho nhánh KNEE (lọc nghiệm suy biến/phi vật lý)
# ======================================================================
# Lý do: R²/fit_error của specparam KHÔNG phát hiện được 2 kiểu nghiệm suy
# biến quan sát thấy khi so sánh fixed vs knee trên dữ liệu UNM/UCSD:
#   (a) "Kẹt biên tối ưu hóa": exponent ~ 0 (đôi khi ~1e-5) đi kèm knee ~ -1
#       (cả hai bị kẹp sát biên cho phép của optimizer). Vì knee+f^exponent
#       tiến gần 0 (điểm kỳ dị của log10), offset phải bung ra cực âm
#       (-15 đến -16.4, so với dải bình thường ~ -8 đến -13) để bù trừ.
#       Ví dụ thực tế: sub-037 (UNM) exponent=0.0002, knee=-0.9999,
#       offset=-15.69, R²=0.80.
#   (b) "Chạy trốn số học": knee lớn bất thường (hàng trăm đến hàng trăm tỷ)
#       đi kèm exponent bị đẩy lên rất cao (>5) và offset bị đẩy lên bất
#       thường (gần 0, ví dụ -1.3) để bù trừ.
#       Ví dụ thực tế: sub-hc32 (UCSD) knee≈1.96e11, exponent=7.65,
#       offset=-1.34, R²=0.95.
# Cả hai kiểu đều có thể đạt R² cao -> "qua mặt" bộ lọc chất lượng hiện tại.
#
# LƯU Ý QUAN TRỌNG (đã sửa so với bản đầu tiên): KHÔNG được coi "knee âm"
# là suy biến một cách mặc định. Về mặt toán học, knee âm vừa phải (vd.
# knee=-0.86 đi kèm exponent=0.39, offset=-12.3, R²=0.99) là nghiệm hoàn
# toàn hợp lệ — nó chỉ đổi dạng đường cong aperiodic ở tần số thấp, không
# phải dấu hiệu suy biến. Lọc thẳng theo "knee<=0" (như bản đầu tiên) sẽ
# loại oan hàng loạt fit tốt và làm giảm giả tạo mức nhất quán với fixed.
# Dấu hiệu suy biến đáng tin cậy hơn là OFFSET bất thường (biểu hiện của
# việc bù trừ cho điểm gần kỳ dị log10 hoặc overfit exponent quá cao),
# kết hợp với exponent nằm ngoài khoảng sinh lý hợp lý và (khi knee > 0)
# tần số knee suy ra nằm ngoài xa dải tần đã fit.
#
# Suy ra "tần số knee" (Hz) từ tham số knee thô, theo đúng công thức
# aperiodic của specparam/FOOOF: L(f) = offset - log10(knee + f^exponent)
#   => tại điểm "gãy" (knee point): knee = f_knee^exponent
#   => f_knee = knee ** (1/exponent)   (chỉ có nghĩa khi knee > 0, exponent > 0)
KNEE_EXPONENT_MIN = 0.1       # exponent < ngưỡng này -> nghi kẹt biên tối ưu hóa
KNEE_EXPONENT_MAX = 5.0       # exponent > ngưỡng này -> nghi chạy trốn/overfit
KNEE_OFFSET_MIN = -14.0       # offset thấp bất thường (so với dải fixed-mode
                               # quan sát được ~ -8 đến -13) -> bù trừ kỳ dị log10
KNEE_OFFSET_MAX = -6.0        # offset cao bất thường -> thường đi kèm exponent/
                               # knee bị đẩy chạy trốn để overfit
KNEE_FREQ_MAX_HZ = 100.0      # f_knee suy ra (khi knee>0) > ngưỡng này -> vượt xa
                               # dải fit (1-40Hz), không còn được dữ liệu ràng buộc


def knee_frequency_from_params(knee, exponent):
    """Suy ra tần số knee (Hz) từ tham số knee thô + exponent của specparam.
    Trả về NaN nếu không tính được (knee<=0, exponent<=0, hoặc input NaN) —
    knee<=0 nghĩa là không có điểm gãy thực trong dải tần dương, KHÔNG có
    nghĩa là fit suy biến (xem ghi chú ở is_knee_degenerate)."""
    if knee is None or exponent is None:
        return np.nan
    if np.isnan(knee) or np.isnan(exponent):
        return np.nan
    if knee <= 0 or exponent <= 0:
        return np.nan
    try:
        return float(knee) ** (1.0 / float(exponent))
    except (ValueError, OverflowError):
        return np.nan


def is_knee_degenerate(exponent, knee, offset):
    """True nếu fit knee-mode mang tham số suy biến/phi vật lý.

    Tiêu chí (KHÔNG dùng dấu của knee làm tiêu chí trực tiếp):
      1. exponent nằm ngoài [KNEE_EXPONENT_MIN, KNEE_EXPONENT_MAX]
      2. offset nằm ngoài [KNEE_OFFSET_MIN, KNEE_OFFSET_MAX]
      3. (chỉ khi knee > 0) tần số knee suy ra > KNEE_FREQ_MAX_HZ
    """
    if (exponent is None or offset is None
            or (isinstance(exponent, float) and np.isnan(exponent))
            or (isinstance(offset, float) and np.isnan(offset))):
        return True
    if exponent < KNEE_EXPONENT_MIN or exponent > KNEE_EXPONENT_MAX:
        return True
    if offset < KNEE_OFFSET_MIN or offset > KNEE_OFFSET_MAX:
        return True
    if knee is not None and not (isinstance(knee, float) and np.isnan(knee)) and knee > 0:
        f_knee = knee_frequency_from_params(knee, exponent)
        if np.isnan(f_knee) or f_knee > KNEE_FREQ_MAX_HZ:
            return True
    return False
# ======================================================================


def compute_welch_psd(epochs):
    """PSD Welch trên toàn bộ epoch sạch, Hamming, chồng lấn 50%, rồi trung
    bình qua các epoch -> trả về (freqs, psd_per_channel [n_ch, n_freq])."""
    sfreq = epochs.info['sfreq']
    n_fft = int(round(WELCH_WIN_SEC * sfreq))
    n_fft = min(n_fft, epochs.get_data().shape[-1])  # không vượt quá độ dài epoch
    n_overlap = int(round(n_fft * WELCH_OVERLAP_FRAC))

    psd = epochs.compute_psd(
        method='welch',
        fmin=0.5, fmax=45.0,
        n_fft=n_fft, n_overlap=n_overlap,
        window=WELCH_WINDOW,
        average='mean',       # giữ riêng từng epoch trước, tự trung bình sau
        verbose=False,
    )
    data = psd.get_data()          # shape: (n_epochs, n_channels, n_freqs)
    freqs = psd.freqs
    psd_mean = data.mean(axis=0)   # trung bình qua các epoch -> (n_channels, n_freqs)
    return freqs, psd_mean


def band_power_from_psd(freqs, psd_1d, band_defs):
    """Tích phân PSD (hình thang) trong từng dải; trả về dict abs power."""
    abs_power = {}
    for band_name, (f_lo, f_hi) in band_defs.items():
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if mask.sum() < 2:
            abs_power[band_name] = np.nan
            continue
        abs_power[band_name] = np.trapz(psd_1d[mask], freqs[mask])
    return abs_power

def fit_specparam(freqs, psd_1d, mode="fixed"):
    """Fit specparam/FOOOF trên 1 phổ với chế độ tùy chọn (fixed/knee)."""
    sm = SpectralModel(
        peak_width_limits=SPECPARAM_PEAK_WIDTH_LIMITS,
        max_n_peaks=SPECPARAM_MAX_N_PEAKS,
        min_peak_height=SPECPARAM_MIN_PEAK_HEIGHT,
        aperiodic_mode=mode,  # Đã chuyển thành tham số động
        verbose=False,
    )
    sm.fit(freqs, psd_1d, SPECPARAM_FREQ_RANGE)

    r_sq = sm.r_squared_
    fit_err = sm.error_
    aperiodic = sm.aperiodic_params_

    # Trích xuất linh hoạt chống sập (bất kể trả về 2 hay 3 thông số)
    if aperiodic is None or len(aperiodic) < 2:
        offset, knee, exponent = np.nan, np.nan, np.nan
    elif len(aperiodic) == 3:
        offset, knee, exponent = aperiodic[0], aperiodic[1], aperiodic[2]
    else:
        offset, exponent = aperiodic[0], aperiodic[1]
        knee = np.nan

    peak_params = sm.peak_params_

    passed_quality = False
    if r_sq is not None and not np.isnan(r_sq):
        passed_quality = (r_sq >= R_SQUARED_MIN) and (fit_err <= FIT_ERROR_MAX)

    result = {
        "exponent": exponent, "offset": offset, "knee": knee,
        "r_squared": r_sq, "fit_error": fit_err,
        "n_peaks": len(peak_params), "passed_quality": passed_quality,
    }

    # ---- BỔ SUNG: bounds-checking riêng cho nhánh knee ----
    if mode == "knee":
        f_knee = knee_frequency_from_params(knee, exponent)
        degenerate = is_knee_degenerate(exponent, knee, offset)
        result["knee_frequency_hz"] = f_knee
        result["knee_degenerate"] = degenerate
        # passed_quality_strict = đạt R²/fit_error GỐC *và* không suy biến
        result["passed_quality_strict"] = passed_quality and (not degenerate)
    # ---------------------------------------------------------

    alpha_peaks = [p for p in peak_params if 8.0 <= p[0] < 13.0]
    if len(alpha_peaks) > 0:
        best = max(alpha_peaks, key=lambda p: p[1])
        result["alpha_peak_cf"], result["alpha_peak_pw"], result["alpha_peak_bw"] = best[0], best[1], best[2]
    else:
        result["alpha_peak_cf"], result["alpha_peak_pw"], result["alpha_peak_bw"] = np.nan, np.nan, np.nan

    return result, peak_params


# ==========================================
# 2. VÒNG LẶP CHÍNH
# ==========================================
for dataset_name, cleaned_dir in DATASETS.items():
    print(f"\n{'='*60}\nXử lý dataset: {dataset_name}\n{'='*60}")

    files = glob.glob(os.path.join(cleaned_dir, "**", "*_clean-epo.fif"),
                       recursive=True)
    print(f"Tìm thấy {len(files)} file epoch sạch.")

    band_power_rows_global = []
    band_power_rows_channel = []
    specparam_fixed_rows = []
    specparam_knee_rows = []
    specparam_peaks_rows = []

    for fp in files:
        fname = os.path.basename(fp)
        group_folder = os.path.basename(os.path.dirname(fp))
        parts = fname.replace("_clean-epo.fif", "").split("_")
        subject = parts[0]
        session = parts[1] if len(parts) > 1 else "NA"

        try:
            epochs = mne.read_epochs(fp, preload=True, verbose=False)
            picks_eeg = mne.pick_types(epochs.info, eeg=True, eog=False, exclude=[])
            epochs_eeg = epochs.copy().pick(picks_eeg)
            ch_names = epochs_eeg.ch_names

            freqs, psd_per_channel = compute_welch_psd(epochs_eeg)
            # Tổng/ trung bình qua kênh -> phổ toàn cục cho specparam + band
            # power mức subject-session
            psd_global = psd_per_channel.mean(axis=0)

            # ---- 4.1a Band power MỨC TOÀN CỤC ----
            abs_global = band_power_from_psd(freqs, psd_global, BAND_DEFS)
            total_power = np.nansum(list(abs_global.values()))
            row_global = {
                "dataset": dataset_name, "subject": subject, "session": session,
                "group": group_folder, "n_epochs_used": len(epochs_eeg),
                "n_channels": len(ch_names),
            }
            for band_name, p_abs in abs_global.items():
                row_global[f"{band_name}_abs"] = p_abs
                row_global[f"{band_name}_rel"] = (
                    p_abs / total_power if total_power > 0 else np.nan)
            row_global["total_power_1_30Hz"] = total_power
            band_power_rows_global.append(row_global)

            # ---- 4.1b Band power MỨC TỪNG KÊNH (dài, phục vụ phân tích
            # không gian sau này) ----
            for ch_idx, ch_name in enumerate(ch_names):
                abs_ch = band_power_from_psd(freqs, psd_per_channel[ch_idx], BAND_DEFS)
                total_ch = np.nansum(list(abs_ch.values()))
                row_ch = {
                    "dataset": dataset_name, "subject": subject, "session": session,
                    "group": group_folder, "channel": ch_name,
                }
                for band_name, p_abs in abs_ch.items():
                    row_ch[f"{band_name}_abs"] = p_abs
                    row_ch[f"{band_name}_rel"] = (
                        p_abs / total_ch if total_ch > 0 else np.nan)
                band_power_rows_channel.append(row_ch)

            # ---- 4.2 Specparam MỨC TOÀN CỤC ----
            row_base = {
                "dataset": dataset_name, "subject": subject,
                "session": session, "group": group_folder,
            }

            # Nhánh 1: Chạy mô hình Fixed (tuyến tính)
            sp_res_fixed, _ = fit_specparam(freqs, psd_global, mode="fixed")
            row_fixed = row_base.copy()
            row_fixed.update(sp_res_fixed)
            specparam_fixed_rows.append(row_fixed)

            # Nhánh 2: Chạy mô hình Knee (có điểm uốn) + bounds-checking
            sp_res_knee, peak_params = fit_specparam(freqs, psd_global, mode="knee")
            row_knee = row_base.copy()
            row_knee.update(sp_res_knee)
            specparam_knee_rows.append(row_knee)

            q_fixed = "OK" if sp_res_fixed["passed_quality"] else "POOR"
            q_knee = "OK" if sp_res_knee["passed_quality"] else "POOR"
            q_knee_strict = "OK" if sp_res_knee["passed_quality_strict"] else "POOR"
            deg_flag = "DEGEN" if sp_res_knee["knee_degenerate"] else "ok"
            print(f"  [{dataset_name}] {subject}-{session}: "
                  f"Fixed(R²={sp_res_fixed['r_squared']:.2f} -> {q_fixed}) | "
                  f"Knee(R²={sp_res_knee['r_squared']:.2f} -> {q_knee}, "
                  f"strict -> {q_knee_strict} [{deg_flag}])")

            for pk_idx, (cf, pw, bw) in enumerate(peak_params):
                specparam_peaks_rows.append({
                    "dataset": dataset_name, "subject": subject, "session": session,
                    "group": group_folder, "peak_idx": pk_idx,
                    "center_freq": cf, "power": pw, "bandwidth": bw,
                })

        except Exception as e:
            import traceback
            print(f"  ❌ LỖI ở {fname}:")
            traceback.print_exc()
            break  # Tạm dừng ngay ở file lỗi đầu tiên để dễ nhìn

    # ---- XUẤT FILE ----
    df_global = pd.DataFrame(band_power_rows_global)
    df_channel = pd.DataFrame(band_power_rows_channel)
    df_sp_fixed = pd.DataFrame(specparam_fixed_rows)
    df_sp_knee = pd.DataFrame(specparam_knee_rows)
    df_peaks = pd.DataFrame(specparam_peaks_rows)

    df_global.to_csv(os.path.join(OUT_DIR, f"band_power_global_{dataset_name}.csv"),
                      index=False)
    df_channel.to_csv(os.path.join(OUT_DIR, f"band_power_channel_{dataset_name}.csv"),
                       index=False)
    df_sp_fixed.to_csv(os.path.join(OUT_DIR, f"specparam_fixed_{dataset_name}.csv"), index=False)
    df_sp_knee.to_csv(os.path.join(OUT_DIR, f"specparam_knee_{dataset_name}.csv"), index=False)
    df_peaks.to_csv(os.path.join(OUT_DIR, f"specparam_peaks_{dataset_name}.csv"),
                     index=False)

    # Bảng riêng các phiên KHÔNG đạt chất lượng, trích xuất cho cả 2 nhánh
    if len(df_sp_fixed) > 0:
        df_poor_fixed = df_sp_fixed[~df_sp_fixed["passed_quality"]]
        df_poor_knee = df_sp_knee[~df_sp_knee["passed_quality"]]

        df_poor_fixed.to_csv(os.path.join(OUT_DIR, f"specparam_fixed_EXCLUDED_{dataset_name}.csv"), index=False)
        df_poor_knee.to_csv(os.path.join(OUT_DIR, f"specparam_knee_EXCLUDED_{dataset_name}.csv"), index=False)

        # ======================================================================
        # BỔ SUNG: lọc chặt (strict) nhánh knee = R²/fit_error GỐC + bounds-checking
        # ======================================================================
        df_poor_knee_strict = df_sp_knee[~df_sp_knee["passed_quality_strict"]]
        df_poor_knee_strict.to_csv(
            os.path.join(OUT_DIR, f"specparam_knee_STRICT_EXCLUDED_{dataset_name}.csv"),
            index=False)
        df_sp_knee.to_csv(
            os.path.join(OUT_DIR, f"specparam_knee_STRICT_{dataset_name}.csv"),
            index=False)  # giống file knee gốc nhưng có thêm cột knee_frequency_hz/knee_degenerate/passed_quality_strict

        # Bao nhiêu phiên ĐẠT R² gốc nhưng bị gắn cờ suy biến (chỉ bị loại
        # thêm vì bounds-checking, không phải vì fit kém)
        passed_rsq_but_degenerate = df_sp_knee[
            df_sp_knee["passed_quality"] & df_sp_knee["knee_degenerate"]
        ]

        print(f"\n[{dataset_name}] Tổng kết chất lượng:")
        print(f" - Nhánh Fixed             : {len(df_poor_fixed)} phiên bị loại (POOR).")
        print(f" - Nhánh Knee (gốc, R² only): {len(df_poor_knee)} phiên bị loại (POOR).")
        print(f" - Nhánh Knee (STRICT)      : {len(df_poor_knee_strict)} phiên bị loại "
              f"(POOR hoặc suy biến tham số).")
        print(f"   -> trong đó {len(passed_rsq_but_degenerate)} phiên ĐẠT R²/fit_error gốc "
              f"nhưng bị gắn cờ suy biến (exponent/knee phi vật lý) và chỉ bị loại "
              f"thêm bởi bounds-checking.")

        # ---- So sánh mức độ nhất quán giữa Fixed và Knee-STRICT ----
        merged = df_sp_fixed.merge(
            df_sp_knee, on=["dataset", "subject", "session", "group"],
            suffixes=("_fixed", "_knee"))
        both_pass = merged[merged["passed_quality_fixed"] & merged["passed_quality_strict"]]
        if len(both_pass) >= 3:
            corr_exp = both_pass["exponent_fixed"].corr(both_pass["exponent_knee"])
            corr_off = both_pass["offset_fixed"].corr(both_pass["offset_knee"])
            print(f" - Trong {len(both_pass)} phiên ĐẠT cả fixed và knee-strict: "
                  f"tương quan exponent(fixed, knee) = {corr_exp:.3f}, "
                  f"tương quan offset(fixed, knee) = {corr_off:.3f}.")
        agree_pass_fail = (merged["passed_quality_fixed"] == merged["passed_quality_strict"]).mean()
        print(f" - Tỉ lệ đồng thuận PASS/FAIL giữa fixed và knee-strict: "
              f"{agree_pass_fail*100:.1f}% ({len(merged)} phiên so sánh được).")
        # ======================================================================

    print(f"[{dataset_name}] Đã lưu toàn bộ file đặc trưng vào {OUT_DIR}")

print("\n🎉 HOÀN THÀNH TRÍCH XUẤT ĐẶC TRƯNG CHO CẢ UNM VÀ UCSD!")
print(f"Toàn bộ file đầu ra nằm tại: {OUT_DIR}")