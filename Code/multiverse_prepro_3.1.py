# -*- coding: utf-8 -*-
"""
Tiền xử lý đa vũ trụ (v8) — phân đoạn theo CHUỖI marker.

CẤU TRÚC FILE UNM (đã xác nhận từ marker thật): sau 'boundary' tại 0s, mỗi điều kiện
là 1 chuỗi marker nhịp 1s kéo dài ~60s: S3/S4 xen kẽ (EC, ~26-90s), S1/S2 xen kẽ
(EO, ~130-190s), sau đó là tác vụ oddball (S200-S202, từ ~250-360s). Bản v7 trước đây
lấy từ marker S2 tới HẾT file -> lẫn cả tác vụ oddball vào "EO" (SAI).

v8: EO = đoạn từ marker S1/S2 đầu tiên tới marker S1/S2 cuối cùng của chuỗi (+1s)
=> ~60s (30 epoch 2s); KHÔNG đặt giới hạn độ dài tùy ý (độ dài do marker quyết định).
Chuỗi bị ngắt >3s sẽ tách thành nhiều đoạn, epoch cắt riêng từng đoạn.
EC (S3/S4) chỉ dùng kiểm tra chéo: alpha chẩm EC phải cao hơn EO.
Các quy tắc khác giữ nguyên: lọc 1-45Hz + notch trên bản ghi liên tục trước khi cắt;
nhánh orig bỏ CPz sau tham chiếu; ICA 1 lần/(file,tham chiếu) dùng chung strict/loose;
KHÔNG loại file nào (chỉ ghi OK/WARN/QC_FAIL); ICA/AutoReject lỗi -> giữ bản trước đó
và ghi fallback_note; QC ngay sau mỗi file; dừng nếu 4 tác vụ lỗi liên tiếp;
thư mục kết quả cũ được ĐỔI TÊN (*_OLD), không xóa.
"""

import os
import glob

# --- Cấu hình song song: đặt TRƯỚC khi import numpy để tránh quá tải luồng ---
_CPU = os.cpu_count() or 4
N_WORKERS = max(1, min(4, _CPU // 2))          # số file xử lý cùng lúc
_THREADS = max(1, _CPU // N_WORKERS)           # số luồng BLAS mỗi tiến trình
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, str(_THREADS))

import numpy as np
import mne
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from mne.preprocessing import ICA
import autoreject
from mne_icalabel import label_components

# ==========================================
# CẤU HÌNH CHUNG
# ==========================================
UNM_RAW_DIR = r"C:\Users\PC\Documents\NCKH\Parkinson\Data\UNM dataset"
UCSD_RAW_DIR = r"C:\Users\PC\Documents\NCKH\Parkinson\Data\UCSD dataset"
OUT_ROOT = r"C:\Users\PC\Documents\NCKH\Parkinson\Data"

DATASETS_TO_RUN = ["UNM"]         # chạy riêng từng dataset; UNM đã xong (không chạy lại)
UCSD_START_S = 10.0                # UCSD: lấy đoạn [10s, 10s+UCSD_DURATION_S]
UCSD_DURATION_S = 60.0             # (khớp EO UNM = 60s) None = lấy từ UCSD_START_S tới hết file (không giới hạn)
EXCLUDE_SUBJECTS = {"UNM": [], "UCSD": []}   # KHÔNG loại file nào; chỉ ghi trạng thái QC

EPOCH_MODES = ["strict", "loose"]
REF_MODES = ["avg", "orig"]

CONSENSUS_LOOSE = np.linspace(0.5, 1.0, 6)   # strict: để AutoReject tự tìm (mặc định)
UNM_ORIG_REF_CHANNEL = "CPz"
UCSD_MASTOID_CHANNELS = ["EXG1", "EXG2"]

N_INTERPOLATE = [1, 2, 3, 4]
AR_RANDOM_STATE = 42
# 0.99 = giữ nguyên như bản bạn đang chạy. Dữ liệu UNM nay chỉ còn 60s nên nếu
# ICA chậm/không ổn, thử đặt 15 (con số của pipeline gốc Giai đoạn 2-4).
ICA_N_COMPONENTS = 0.99

TICK_GAP_S = 3.0                   # khoảng cách marker > mức này -> tách thành chuỗi mới
TICK_END_PAD_S = 1.0               # cộng thêm 1s sau marker cuối (chu kỳ marker = 1s)
EXPECTED_EO_S = 60.0               # độ dài EO mong đợi (chỉ để cảnh báo, không cắt/loại)
EO_TOL_S = 10.0
MIN_BLOCK_FOR_CHECK_S = 20.0       # khối ngắn hơn không dùng cho kiểm tra alpha EC/EO
ALPHA_RATIO_WEAK_THRESHOLD = 1.3   # alpha EC/EO < ngưỡng -> phân biệt EC/EO yếu (WARN)
REF_TOL_RATIO = 1e-6
RUN_LOG_PATH = os.path.join(OUT_ROOT, "multiverse_qc_live.csv")   # TẤT CẢ file + chỉ số + trạng thái
QC_FLAGS_PATH = os.path.join(OUT_ROOT, "multiverse_qc_flags_live.csv")
PILOT_N_FILES = 0                  # >0: chỉ chạy N file đầu để kiểm tra nhanh rồi dừng

# ---- Ngưỡng QC ngay sau mỗi file ----
EXPECTED_N_CHANNELS = {"UNM": 63, "UCSD": 32}   # sau khi bỏ X/Y/Z, CPz, EXG...; None = bỏ qua
MIN_EPOCHS_FAIL = 5          # < ngưỡng -> QC_FAIL (vẫn lưu, chỉ ghi cờ)
MIN_EPOCHS_WARN = 20         # < ngưỡng -> WARN
FLAT_REL_STD = 1e-3          # kênh phẳng: std < 1e-3 * median std
NOISY_REL_STD = 5.0          # kênh ồn: std > 5 * median std
MAX_NOISY_CH_FRAC = 0.10
MAX_ABS_UV_WARN = 300.0
LINE_TO_ALPHA_WARN = 0.05    # P(58-62Hz)/P(8-13Hz)
LF_TO_ALPHA_WARN = 0.5       # P(0.5-1Hz)/P(8-13Hz)
MAX_ICA_EXCLUDED_FRAC_WARN = 0.30
MIN_KEEP_FRAC_WARN = 0.50    # AutoReject giữ < 50% epoch -> WARN
MAX_CONSECUTIVE_BAD = 4      # số tác vụ lỗi/QC_FAIL liên tiếp -> dừng toàn bộ
V2_MARKER = ".v8_tickruns"        # đánh dấu thư mục UNM đã theo cách mới (S1+S2); thư mục
                                   # cũ (150s / 1 khối 60s) sẽ tự được đổi tên, không bị dùng lại
UCSD_MARKER = ".v8_dur60"


# ==========================================
# HÀM DÙNG CHUNG
# ==========================================
def run_autoreject(epochs, epoch_mode):
    if epoch_mode == "strict":
        ar = autoreject.AutoReject(n_interpolate=N_INTERPOLATE,
                                   random_state=AR_RANDOM_STATE, verbose=False)
    elif epoch_mode == "loose":
        ar = autoreject.AutoReject(n_interpolate=N_INTERPOLATE,
                                   consensus=CONSENSUS_LOOSE,
                                   random_state=AR_RANDOM_STATE, verbose=False)
    else:
        raise ValueError(f"epoch_mode không hợp lệ: {epoch_mode}")
    return ar.fit_transform(epochs, return_log=True)


# ==========================================
# QC NGAY SAU MỖI FILE
# ==========================================
def _band_mean(freqs, psd, lo, hi):
    m = (freqs >= lo) & (freqs < hi)
    return float(psd[m].mean()) if m.any() else np.nan


def qc_epochs(epochs_clean, dataset, n_before, n_ica_excluded, n_ica_components):
    """Tính chỉ số QC cho epoch sạch -> (metrics, fail_reasons, warn_reasons)."""
    from scipy import signal
    data = epochs_clean.get_data(picks="eeg")
    sfreq = float(epochs_clean.info["sfreq"])
    n_ep, n_ch, n_t = data.shape
    m = dict(qc_n_epochs=n_ep, qc_n_channels=n_ch)
    m["qc_has_nan"] = bool(np.isnan(data).any())
    d = np.nan_to_num(data)

    ch_std = d.std(axis=(0, 2))
    med = np.median(ch_std) + 1e-30
    m["qc_n_flat_ch"] = int((ch_std < FLAT_REL_STD * med).sum())
    m["qc_n_noisy_ch"] = int((ch_std > NOISY_REL_STD * med).sum())
    m["qc_max_abs_uV"] = float(np.abs(d).max() * 1e6)

    nper = min(int(round(sfreq)), n_t)
    f, psd = signal.welch(d, fs=sfreq, window="hamming", nperseg=nper,
                          noverlap=nper // 2, axis=-1)
    pg = psd.mean(axis=(0, 1))
    p_alpha = _band_mean(f, pg, 8, 13)
    m["qc_line60_to_alpha"] = _band_mean(f, pg, 58, 62) / p_alpha
    m["qc_lf_to_alpha"] = _band_mean(f, pg, 0.5, 1.0) / p_alpha
    flank = np.nanmean([_band_mean(f, pg, 6, 8), _band_mean(f, pg, 13, 15)])
    m["qc_alpha_peak_ratio"] = p_alpha / flank if flank > 0 else np.nan
    m["qc_keep_frac"] = n_ep / n_before if n_before else np.nan
    m["qc_ica_excluded_frac"] = n_ica_excluded / max(n_ica_components, 1)

    fails, warns = [], []
    if m["qc_has_nan"]: fails.append("có NaN")
    if m["qc_n_flat_ch"] > 0: fails.append(f"{m['qc_n_flat_ch']} kênh phẳng")
    if n_ep < MIN_EPOCHS_FAIL: fails.append(f"chỉ {n_ep} epoch")
    elif n_ep < MIN_EPOCHS_WARN: warns.append(f"ít epoch ({n_ep})")
    exp = EXPECTED_N_CHANNELS.get(dataset)
    if exp is not None and n_ch != exp:
        fails.append(f"số kênh {n_ch} != mong đợi {exp}")
    if n_ch and m["qc_n_noisy_ch"] / n_ch > MAX_NOISY_CH_FRAC:
        warns.append(f"{m['qc_n_noisy_ch']} kênh ồn")
    if m["qc_max_abs_uV"] > MAX_ABS_UV_WARN: warns.append(f"biên độ max {m['qc_max_abs_uV']:.0f}uV")
    if m["qc_line60_to_alpha"] > LINE_TO_ALPHA_WARN: warns.append("còn nhiễu 60Hz")
    if m["qc_lf_to_alpha"] > LF_TO_ALPHA_WARN: warns.append("trôi tần thấp")
    if m["qc_ica_excluded_frac"] > MAX_ICA_EXCLUDED_FRAC_WARN:
        warns.append(f"loại {n_ica_excluded}/{n_ica_components} IC")
    if m["qc_keep_frac"] < MIN_KEEP_FRAC_WARN:
        warns.append(f"AutoReject chỉ giữ {m['qc_keep_frac']*100:.0f}% epoch")
    return m, fails, warns


def verify_reference(raw, ref_chs=None):
    """Báo lỗi ngay nếu tham chiếu thực tế chưa được áp dụng đúng."""
    eeg = raw.get_data(picks="eeg")
    scale = float(np.std(eeg)) + 1e-30
    if ref_chs is None:
        resid = float(np.abs(eeg.mean(axis=0)).max())
    else:
        resid = float(np.abs(raw.get_data(picks=ref_chs).mean(axis=0)).max())
    if resid / scale > REF_TOL_RATIO:
        raise RuntimeError(f"Kiểm tra tham chiếu THẤT BẠI: {resid/scale:.2e} "
                           f"(ref_chs={ref_chs})")


def apply_reference(raw, dataset_name, ref_mode):
    if ref_mode == "avg":
        raw.set_eeg_reference("average")
        verify_reference(raw)
        return raw

    if dataset_name == "UNM":
        if UNM_ORIG_REF_CHANNEL not in raw.ch_names:
            raw = mne.add_reference_channels(raw, [UNM_ORIG_REF_CHANNEL])
        raw.set_eeg_reference(ref_channels=[UNM_ORIG_REF_CHANNEL])
        verify_reference(raw, [UNM_ORIG_REF_CHANNEL])
        # Sau khi tham chiếu về chính nó CPz là kênh phẳng (=0) -> xóa luôn,
        # trước ICA/AutoReject, để không làm méo ICA và trung bình toàn cục.
        raw.drop_channels([UNM_ORIG_REF_CHANNEL])
        return raw

    if dataset_name == "UCSD":
        missing = [c for c in UCSD_MASTOID_CHANNELS if c not in raw.ch_names]
        if missing:
            raise RuntimeError(f"Không thấy kênh mastoid {missing}; ch_names={raw.ch_names}")
        raw.set_eeg_reference(ref_channels=UCSD_MASTOID_CHANNELS)
        verify_reference(raw, UCSD_MASTOID_CHANNELS)
        return raw

    raise ValueError(f"dataset_name không hợp lệ: {dataset_name}")


# ==========================================
# UNM
# ==========================================
def unm_group_folder(df_meta, sub_id, session_id):
    try:
        info = df_meta[df_meta["participant_id"] == sub_id].iloc[0]
        group = info["Group"]
        if group == "CTL":
            return "Control"
        if group == "PD":
            med = (info["sess1_Med"] if session_id == "ses-01"
                   else info["sess2_Med"] if session_id == "ses-02" else "UNKNOWN")
            return {"ON": "PD_ON", "OFF": "PD_OFF"}.get(med, "Uncategorized")
    except (IndexError, KeyError):
        pass
    return "Uncategorized"


def occipital_alpha_power(raw_segment):
    occ = ["O1", "O2", "Oz", "POz", "PO3", "PO4", "PO7", "PO8"]
    picks = [c for c in occ if c in raw_segment.ch_names]
    fallback = False
    if not picks:
        picks, fallback = raw_segment.ch_names, True
    psd = raw_segment.compute_psd(method="welch", fmin=8.0, fmax=13.0,
                                  picks=picks, verbose=False)
    return float(psd.get_data().mean()), fallback


def run_ica_safe(epochs):
    """ICA + ICLabel; nếu lỗi -> dùng epoch chưa qua ICA (ghi chú), KHÔNG loại file."""
    try:
        ica = ICA(n_components=ICA_N_COMPONENTS, method="infomax",
                  fit_params=dict(extended=True), random_state=42)
        ica.fit(epochs, verbose=False)
        labels = label_components(epochs, ica, method="iclabel")["labels"]
        ica.exclude = [i for i, l in enumerate(labels) if l in ("eye blink", "heart beat")]
        epochs_ica = ica.apply(epochs.copy(), verbose=False)
        return epochs_ica, len(ica.exclude), int(ica.n_components_), ""
    except Exception as e:
        return epochs.copy(), 0, 0, f"ICA lỗi, dùng epoch không ICA ({str(e)[:80]})"


def run_autoreject_safe(epochs, epoch_mode):
    """AutoReject; nếu lỗi/loại hết epoch -> giữ epoch trước AutoReject (ghi chú)."""
    try:
        ep_clean, _ = run_autoreject(epochs.copy(), epoch_mode)
        if len(ep_clean) == 0:
            return epochs.copy(), "AutoReject loại hết epoch, giữ epoch gốc"
        return ep_clean, ""
    except Exception as e:
        return epochs.copy(), f"AutoReject lỗi, giữ epoch gốc ({str(e)[:80]})"


# ---------- Phân đoạn theo CHUỖI marker (S1/S2 = EO, S3/S4 = EC) ----------
def marker_runs(raw, codes):
    """Gom các marker S<k> (k trong codes) thành các CHUỖI liên tục (khoảng cách
    giữa 2 marker kế nhau <= TICK_GAP_S). Mỗi chuỗi -> (t_đầu, t_cuối + TICK_END_PAD_S).
    Trong UNM mỗi điều kiện là 1 chuỗi marker nhịp 1s (S1,S2,S1,S2,... hoặc S3,S4,...)."""
    ann = raw.annotations
    want = {f"S{k}" for k in codes}
    t = np.sort([o for o, d in zip(ann.onset, ann.description)
                 if str(d).replace(" ", "") in want])
    if len(t) == 0:
        return []
    cut = np.where(np.diff(t) > TICK_GAP_S)[0]
    starts = np.r_[0, cut + 1]
    ends = np.r_[cut, len(t) - 1]
    t_file = float(raw.times[-1])
    runs = []
    for s, e in zip(starts, ends):
        t0 = float(t[s]) - float(raw.first_time)
        t1 = min(float(t[e]) - float(raw.first_time) + TICK_END_PAD_S, t_file)
        if t1 - t0 >= 2.0:
            runs.append((max(t0, 0.0), t1))
    return runs


def fmt_runs(tag, runs):
    return ";".join(f"{tag}:{a:.1f}-{b:.1f}" for a, b in runs)


def eo_ec_alpha_check(raw, eo_runs, ec_runs):
    """Alpha chẩm EC phải > EO (hiệu ứng Berger). Dùng đoạn đã lọc, trước khi cắt epoch."""
    info = dict(eo_check="NO_EC_BLOCK", alpha_ec_over_eo=np.nan, used_fallback_channels=False)

    def mean_alpha(runs):
        vals, fb_any = [], False
        for a, b in runs:
            if b - a < MIN_BLOCK_FOR_CHECK_S:
                continue
            p, fb = occipital_alpha_power(raw.copy().crop(tmin=a, tmax=min(b, raw.times[-1])))
            vals.append(p)
            fb_any = fb_any or fb
        return (float(np.mean(vals)) if vals else None), fb_any

    eo_a, fb1 = mean_alpha(eo_runs)
    ec_a, fb2 = mean_alpha(ec_runs)
    info["used_fallback_channels"] = bool(fb1 or fb2)
    if eo_a is None or ec_a is None:
        return info
    ratio = ec_a / (eo_a + 1e-30)
    info["alpha_ec_over_eo"] = round(float(ratio), 3)
    info["eo_check"] = ("SUSPECT_EO_HAS_HIGHER_ALPHA" if ratio < 1.0
                        else "WEAK_EC_EO_SEPARATION" if ratio < ALPHA_RATIO_WEAK_THRESHOLD else "ok")
    return info


def unm_out_dir(epoch_mode, ref_mode):
    return os.path.join(OUT_ROOT, f"Cleaned_UNM_{epoch_mode}_{ref_mode}")


def unm_task(args):
    """1 tác vụ = 1 file UNM x 1 tham chiếu. ICA chạy 1 lần; AutoReject chạy cho
    strict và loose. LUÔN lưu; chỉ ghi trạng thái QC. Trả về danh sách dòng log."""
    file_path, ref_mode = args
    file_name = os.path.basename(file_path)
    prefix = os.path.splitext(file_name)[0]
    parts = file_name.split("_")
    sub_id, session_id = parts[0], parts[1]
    base = dict(dataset="UNM", file=prefix, ref_mode=ref_mode)

    try:
        df_meta = pd.read_csv(os.path.join(UNM_RAW_DIR, "participants.tsv"), sep="\t")
        group = unm_group_folder(df_meta, sub_id, session_id)

        save_paths = {}
        for em in EPOCH_MODES:
            d = os.path.join(unm_out_dir(em, ref_mode), group)
            os.makedirs(d, exist_ok=True)
            save_paths[em] = os.path.join(d, f"{prefix}_clean-epo.fif")
        todo = [em for em in EPOCH_MODES if not os.path.exists(save_paths[em])]
        if not todo:
            return [dict(base, epoch_mode="both", status="SKIPPED_EXISTS")]

        raw = mne.io.read_raw_eeglab(file_path, preload=True, verbose=False)
        eo_runs = marker_runs(raw, (1, 2))     # EO = chuỗi S1/S2
        ec_runs = marker_runs(raw, (3, 4))     # EC = chuỗi S3/S4 (chỉ để kiểm tra chéo)
        if not eo_runs:
            raise ValueError("Không có chuỗi marker EO (S1/S2) nào!")
        eo_total = float(sum(b - a for a, b in eo_runs))
        eo_note = []
        if len(eo_runs) != 1:
            eo_note.append(f"EO có {len(eo_runs)} chuỗi marker (mong đợi 1)")
        if abs(eo_total - EXPECTED_EO_S) > EO_TOL_S:
            eo_note.append(f"tổng EO {eo_total:.0f}s lệch so với {EXPECTED_EO_S:.0f}s mong đợi")

        raw.drop_channels(["X", "Y", "Z"], on_missing="ignore")
        try:
            raw.set_channel_types({"VEOG": "eog"})
        except ValueError:
            pass

        raw = apply_reference(raw, "UNM", ref_mode)
        raw.set_montage(mne.channels.make_standard_montage("standard_1020"),
                        on_missing="ignore")
        # Lọc trên bản ghi LIÊN TỤC rồi mới cắt (tránh hiệu ứng biên)
        raw.filter(l_freq=1.0, h_freq=45.0, fir_design="firwin", verbose=False)
        raw.notch_filter(freqs=60.0, verbose=False)

        eo_info = eo_ec_alpha_check(raw, eo_runs, ec_runs)
        eo_info.update(eo_blocks=fmt_runs("EO", eo_runs) + "|" + fmt_runs("EC", ec_runs),
                       eo_total_s=round(eo_total, 1), eo_note="; ".join(eo_note))

        ep_list = []
        for a, b in eo_runs:
            seg = raw.copy().crop(tmin=a, tmax=min(b, raw.times[-1]))
            if seg.times[-1] < 2.0:
                continue
            ep_list.append(mne.make_fixed_length_epochs(seg, duration=2.0, overlap=0.0,
                                                        preload=True, verbose=False))
        if not ep_list:
            raise ValueError("Không tạo được epoch nào từ đoạn EO")
        epochs = mne.concatenate_epochs(ep_list, verbose=False) if len(ep_list) > 1 else ep_list[0]

        epochs_ica, n_ica_excl, n_ica_comp, ica_note = run_ica_safe(epochs)

        rows = []
        for em in todo:
            try:
                ep_clean, ar_note = run_autoreject_safe(epochs_ica, em)
                qm, fails, warns = qc_epochs(ep_clean, "UNM", len(epochs),
                                             n_ica_excl, n_ica_comp)
                fb = "; ".join(x for x in (ica_note, ar_note) if x)
                warns += [x for x in (ica_note, ar_note) if x]
                if eo_info["eo_check"] in ("SUSPECT_EO_HAS_HIGHER_ALPHA", "WEAK_EC_EO_SEPARATION"):
                    warns.append(f"kiểm tra EO/EC: {eo_info['eo_check']} "
                                 f"(alpha EC/EO={eo_info['alpha_ec_over_eo']})")
                if eo_info.get("eo_note"):
                    warns.append(eo_info["eo_note"])
                row = dict(base, epoch_mode=em, group=group,
                           n_epochs_before=len(epochs), n_epochs_after=len(ep_clean),
                           n_ica_excluded=n_ica_excl, n_ica_components=n_ica_comp,
                           fallback_note=fb, **eo_info, **qm,
                           qc_fail_reasons="; ".join(fails), qc_warn_reasons="; ".join(warns))
                ep_clean.save(save_paths[em], overwrite=True, verbose=False)  # LUÔN lưu
                row["status"] = ("QC_FAIL (đã lưu): " + "; ".join(fails)) if fails \
                                else ("WARN" if warns else "OK")
                rows.append(row)
            except Exception as e:
                rows.append(dict(base, epoch_mode=em, group=group, status=f"FAIL: {e}"))
        return rows

    except Exception as e:
        return [dict(base, epoch_mode="both", status=f"FAIL: {e}")]


def archive_old_dirs(dataset, marker):
    """Đổi tên (KHÔNG xóa) thư mục cũ chưa có marker phiên bản; tạo thư mục mới + marker."""
    for em in EPOCH_MODES:
        for rm in REF_MODES:
            d = os.path.join(OUT_ROOT, f"Cleaned_{dataset}_{em}_{rm}")
            if os.path.isdir(d) and not os.path.exists(os.path.join(d, marker)):
                if glob.glob(os.path.join(d, "**", "*.fif"), recursive=True):
                    target, k = d + "_OLD", 1
                    while os.path.exists(target):
                        k += 1
                        target = f"{d}_OLD{k}"
                    os.rename(d, target)
                    print(f"  Đã đổi tên thư mục cũ: {os.path.basename(d)} -> {os.path.basename(target)}")
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, marker), "w").close()


def archive_old_unm_dirs():
    archive_old_dirs("UNM", V2_MARKER)


def is_bad_status(st):
    st = str(st)
    return st.startswith("FAIL") or st.startswith("QC_FAIL")


def append_flags(rows, flags_path=None):
    flags_path = flags_path or QC_FLAGS_PATH
    flagged = [r for r in rows if r.get("status") not in ("OK", "SKIPPED_EXISTS")]
    if flagged:
        cols = ["dataset", "file", "ref_mode", "epoch_mode", "group", "status",
                "qc_fail_reasons", "qc_warn_reasons"]
        pd.DataFrame(flagged).reindex(columns=cols).to_csv(
            flags_path, mode="a", index=False, header=not os.path.exists(flags_path))


def print_qc_summary(df, log_path=None, flags_path=None):
    log_path = log_path or RUN_LOG_PATH
    flags_path = flags_path or QC_FLAGS_PATH
    print("\n" + "=" * 70 + "\nTÓM TẮT QC (ngay sau xử lý)\n" + "=" * 70)
    st = df["status"].astype(str).str.split(" ").str[0].str.replace(":", "")
    print(pd.crosstab([df["epoch_mode"], df["ref_mode"]], st).to_string())
    for col, lab in [("qc_n_epochs", "số epoch"), ("qc_n_channels", "số kênh")]:
        if col in df:
            print(f"{lab}: median={df[col].median():.0f}, min={df[col].min():.0f}, max={df[col].max():.0f}")
    if "eo_check" in df:
        d1 = df.drop_duplicates("file")
        print("Kiểm tra EO/EC theo marker (mỗi file 1 lần):")
        print(d1["eo_check"].value_counts(dropna=False).to_string())
        print(f"-> chi tiết các file SUSPECT/WEAK: cột eo_check, alpha_ec_over_eo trong {log_path}")
    bad = df[df["status"].map(is_bad_status)]
    print(f"Tác vụ FAIL/QC_FAIL: {len(bad)}; chi tiết: {log_path}, cờ: {flags_path}")


def log_paths(dataset):
    """Mỗi dataset ghi QC vào file RIÊNG -> chạy UCSD không đụng tới QC của UNM."""
    if dataset == "UNM":
        return RUN_LOG_PATH, QC_FLAGS_PATH
    return (RUN_LOG_PATH.replace(".csv", f"_{dataset}.csv"),
            QC_FLAGS_PATH.replace(".csv", f"_{dataset}.csv"))


def backup_logs(dataset):
    """Sao lưu log cũ của ĐÚNG dataset này (kèm thời gian, không ghi đè bản .bak trước)."""
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    for p in log_paths(dataset):
        if os.path.exists(p):
            os.replace(p, f"{p}.{stamp}.bak")


def run_dataset(dataset, files, task_fn):
    log_path, flags_path = log_paths(dataset)
    backup_logs(dataset)
    files = [f for f in files
             if os.path.basename(f).split("_")[0] not in EXCLUDE_SUBJECTS[dataset]]
    if PILOT_N_FILES > 0:
        files = files[:PILOT_N_FILES]
        print(f"*** PILOT: chỉ chạy {len(files)} file đầu ***")
    tasks = [(f, rm) for f in files for rm in REF_MODES]
    print(f"[{dataset}] {len(files)} file x {len(REF_MODES)} tham chiếu = {len(tasks)} tác vụ, "
          f"{N_WORKERS} tiến trình song song. QC -> {log_path}")

    all_rows, done, consecutive_bad = [], 0, 0
    ex = ProcessPoolExecutor(max_workers=N_WORKERS)
    try:
        futs = {ex.submit(task_fn, t): t for t in tasks}
        for fut in as_completed(futs):
            rows = fut.result()
            all_rows.extend(rows)
            append_flags(rows, flags_path)
            done += 1
            r0 = rows[0]
            bad = [r for r in rows if is_bad_status(r["status"])]
            warn = [r for r in rows if r["status"] == "WARN"]
            msg = ("LỖI: " + bad[0]["status"]) if bad else \
                  ("WARN: " + "; ".join(sorted({r.get("qc_warn_reasons", "") for r in warn if r.get("qc_warn_reasons")}))) if warn else "OK"
            print(f"  [{done}/{len(tasks)}] {r0['file']} ({r0['ref_mode']}): {msg}", flush=True)
            pd.DataFrame(all_rows).to_csv(log_path, index=False)

            consecutive_bad = consecutive_bad + 1 if bad else 0
            if consecutive_bad >= MAX_CONSECUTIVE_BAD:
                print(f"\nDỪNG: {consecutive_bad} tác vụ liên tiếp lỗi/QC_FAIL "
                      f"(lỗi cuối: {bad[0]['status']}). Khả năng cao là lỗi hệ thống - "
                      f"sửa rồi chạy lại (file đã đạt được giữ nguyên, không chạy lại).")
                ex.shutdown(wait=False, cancel_futures=True)
                try:
                    for pr in ex._processes.values():
                        pr.terminate()
                except Exception:
                    pass
                break
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(log_path, index=False)
    if len(df):
        print_qc_summary(df, log_path, flags_path)
    if consecutive_bad >= MAX_CONSECUTIVE_BAD:
        raise SystemExit(1)
    if PILOT_N_FILES > 0:
        print("\nĐÂY LÀ LƯỢT PILOT: xem QC ở trên; nếu ổn, đặt PILOT_N_FILES = 0 rồi chạy lại "
              "(file pilot đã đạt được tái dùng).")


def run_unm():
    archive_old_unm_dirs()
    files = sorted(glob.glob(os.path.join(UNM_RAW_DIR, "**", "*.set"), recursive=True))
    run_dataset("UNM", files, unm_task)


# ==========================================
# UCSD (cùng cơ chế như UNM: 1 tác vụ = 1 file x 1 tham chiếu, ICA dùng chung strict/loose)
# ==========================================
def ucsd_out_dir(epoch_mode, ref_mode):
    return os.path.join(OUT_ROOT, f"Cleaned_UCSD_{epoch_mode}_{ref_mode}")


def ucsd_task(args):
    file_path, ref_mode = args
    file_name = os.path.basename(file_path)
    prefix = os.path.splitext(file_name)[0]
    base = dict(dataset="UCSD", file=prefix, ref_mode=ref_mode)
    fnl = file_name.lower()
    group = ("Control" if "hc" in fnl else "PD_ON" if "on" in fnl
             else "PD_OFF" if "off" in fnl else "Uncategorized")
    try:
        save_paths = {}
        for em in EPOCH_MODES:
            d = os.path.join(ucsd_out_dir(em, ref_mode), group)
            os.makedirs(d, exist_ok=True)
            save_paths[em] = os.path.join(d, f"{prefix}_clean-epo.fif")
        todo = [em for em in EPOCH_MODES if not os.path.exists(save_paths[em])]
        if not todo:
            return [dict(base, epoch_mode="both", status="SKIPPED_EXISTS")]

        raw = mne.io.read_raw_bdf(file_path, preload=True, verbose=False)
        keep = set(UCSD_MASTOID_CHANNELS) if ref_mode == "orig" else set()
        bads = [c for c in raw.ch_names if ("EXG" in c and c not in keep) or "Status" in c]
        raw.drop_channels(bads, on_missing="ignore")
        raw.rename_channels({c: c.replace("EEG ", "").strip() for c in raw.ch_names})
        raw = apply_reference(raw, "UCSD", ref_mode)
        raw.set_montage(mne.channels.make_standard_montage("standard_1020"), on_missing="ignore")
        if ref_mode == "orig":
            raw.drop_channels([c for c in UCSD_MASTOID_CHANNELS if c in raw.ch_names],
                              on_missing="ignore")
        # Lọc trên bản ghi LIÊN TỤC rồi mới cắt (giống UNM)
        raw.filter(l_freq=1.0, h_freq=45.0, fir_design="firwin", verbose=False)
        raw.notch_filter(freqs=60.0, verbose=False)
        t_file = float(raw.times[-1])
        t_end = t_file if UCSD_DURATION_S is None else min(UCSD_START_S + UCSD_DURATION_S, t_file)
        if t_end - UCSD_START_S < 4.0:
            raise ValueError(f"File quá ngắn ({t_file:.2f}s)")
        raw.crop(tmin=UCSD_START_S, tmax=t_end)
        epochs = mne.make_fixed_length_epochs(raw, duration=2.0, overlap=0.0,
                                              preload=True, verbose=False)
        epochs_ica, n_ica_excl, n_ica_comp, ica_note = run_ica_safe(epochs)

        rows = []
        for em in todo:
            try:
                ep_clean, ar_note = run_autoreject_safe(epochs_ica, em)
                qm, fails, warns = qc_epochs(ep_clean, "UCSD", len(epochs), n_ica_excl, n_ica_comp)
                fb = "; ".join(x for x in (ica_note, ar_note) if x)
                warns += [x for x in (ica_note, ar_note) if x]
                row = dict(base, epoch_mode=em, group=group,
                           n_epochs_before=len(epochs), n_epochs_after=len(ep_clean),
                           n_ica_excluded=n_ica_excl, n_ica_components=n_ica_comp,
                           fallback_note=fb, segment_s=f"{UCSD_START_S:.0f}-{t_end:.0f}", **qm,
                           qc_fail_reasons="; ".join(fails), qc_warn_reasons="; ".join(warns))
                ep_clean.save(save_paths[em], overwrite=True, verbose=False)  # LUÔN lưu
                row["status"] = ("QC_FAIL (đã lưu): " + "; ".join(fails)) if fails \
                                else ("WARN" if warns else "OK")
                rows.append(row)
            except Exception as e:
                rows.append(dict(base, epoch_mode=em, group=group, status=f"FAIL: {e}"))
        return rows
    except Exception as e:
        return [dict(base, epoch_mode="both", group=group, status=f"FAIL: {e}")]


def run_ucsd():
    archive_old_dirs("UCSD", UCSD_MARKER)
    files = sorted(glob.glob(os.path.join(UCSD_RAW_DIR, "**", "*.bdf"), recursive=True))
    run_dataset("UCSD", files, ucsd_task)


if __name__ == "__main__":
    if "UNM" in DATASETS_TO_RUN:
        run_unm()
    if "UCSD" in DATASETS_TO_RUN:
        run_ucsd()
    print("\nHOÀN THÀNH.")
