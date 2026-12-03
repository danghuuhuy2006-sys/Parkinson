import os
import glob
import mne
import numpy as np
import pandas as pd
from mne.preprocessing import ICA
from pyprep import NoisyChannels          # pip install pyprep
import autoreject
from mne_icalabel import label_components

# ==========================================
# 1. CẤU HÌNH THƯ MỤC & ĐỌC METADATA
# ==========================================
data_dir_unm = r"C:\Users\PC\Downloads\Parkinson\UNM dataset"
out_dir_unm = r"C:\Users\PC\Downloads\Parkinson\Cleaned_UNM"
os.makedirs(out_dir_unm, exist_ok=True)

MIN_CLEAN_EPOCHS = 20       # UNM chỉ có ~60s/2s = tối đa 30 epoch trước AR,
                            # nên ngưỡng 40 (dùng cho UCSD) là bất khả thi ở đây.
N_ICA_COMPONENTS = 15       # cố định thay vì giữ 99% phương sai (dữ liệu ngắn)
ALPHA_RATIO_WEAK_THRESHOLD = 1.3   # tỉ lệ alpha occipital EC/EO dưới mức này
                                    # coi là phân biệt không rõ ràng, cần soi thủ công

participants_file = os.path.join(data_dir_unm, "participants.tsv")
df_meta = pd.read_csv(participants_file, sep='\t')

# In tên cột thật để xác nhận trước khi tra cứu, tránh KeyError âm thầm
print("Các cột có trong participants.tsv (UNM):", df_meta.columns.tolist())

all_files = glob.glob(os.path.join(data_dir_unm, "**", "*.set"), recursive=True)
print(f"Tổng cộng tìm thấy: {len(all_files)} file UNM cần xử lý.\n")


def occipital_alpha_power(raw_segment):
    """Công suất alpha (8-13Hz) trung bình tại các kênh chẩm.
    Nếu không tìm thấy kênh chẩm chuẩn, dùng toàn bộ kênh làm phương án dự phòng
    (kém chính xác hơn nhưng vẫn cho một ước lượng)."""
    occ_candidates = ['O1', 'O2', 'Oz', 'POz', 'PO3', 'PO4', 'PO7', 'PO8']
    picks = [ch for ch in occ_candidates if ch in raw_segment.ch_names]
    used_fallback = False
    if len(picks) == 0:
        picks = raw_segment.ch_names
        used_fallback = True
    psd = raw_segment.compute_psd(method='welch', fmin=8.0, fmax=13.0,
                                   picks=picks, verbose=False)
    return float(psd.get_data().mean()), used_fallback


# ==========================================
# 2. VÒNG LẶP XỬ LÝ VÀ PHÂN LUỒNG TỰ ĐỘNG
# ==========================================
qc_log = []
success_count, fail_count = 0, 0

for file_path in all_files:
    file_name = os.path.basename(file_path)
    file_prefix = os.path.splitext(file_name)[0]

    parts = file_name.split('_')
    sub_id = parts[0]
    session_id = parts[1] if len(parts) > 1 else "UNKNOWN"

    # ---------------------------------------------------------
    # TRA CỨU CHÉO TỪ BẢNG THỐNG KÊ
    # ---------------------------------------------------------
    group_folder = "Uncategorized"
    try:
        patient_info = df_meta[df_meta['participant_id'] == sub_id].iloc[0]
        group = patient_info['Group']

        if group == 'CTL':
            group_folder = "Control"
        elif group == 'PD':
            if session_id == 'ses-01':
                med_status = patient_info['sess1_Med']
            elif session_id == 'ses-02':
                med_status = patient_info['sess2_Med']
            else:
                med_status = "UNKNOWN"

            if med_status == 'ON':
                group_folder = "PD_ON"
            elif med_status == 'OFF':
                group_folder = "PD_OFF"
    except (IndexError, KeyError) as e:
        print(f"⚠️ Cảnh báo: Không tra cứu được metadata cho {sub_id} ({e})")

    save_dir = os.path.join(out_dir_unm, group_folder)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{file_prefix}_clean-epo.fif")

    if os.path.exists(save_path):
        print(f"⏭️ Bỏ qua {file_prefix} (đã phân vào {group_folder}).")
        continue

    print(f"\n{'='*50}")
    print(f"ĐANG XỬ LÝ: {file_prefix} -> Xếp vào mục: {group_folder}")
    print(f"{'='*50}")

    row = {"subject": sub_id, "session": session_id, "group": group_folder,
           "file": file_prefix, "status": "FAIL"}

    try:
        # NẠP DỮ LIỆU VÀ TÌM MỐC MARKER
        raw = mne.io.read_raw_eeglab(file_path, preload=True)
        sfreq = raw.info['sfreq']

        events, event_dict = mne.events_from_annotations(raw)
        if 'S  1' in event_dict:
            s1_id = event_dict['S  1']
            s1_first_sample = events[events[:, 2] == s1_id][0][0]
            tmin_dynamic = s1_first_sample / sfreq
        else:
            raise ValueError("Không tìm thấy marker 'S 1'!")

        total_duration = raw.times[-1]
        if total_duration < tmin_dynamic + 120.0:
            raise ValueError("File không đủ dài để chứa cả EC lẫn EO sau marker!")

        # ------------------------------------------------------------------
        # XÁC ĐỊNH ĐOẠN EO (MẮT MỞ) BẰNG CÔNG SUẤT ALPHA CHẨM (HIỆU ỨNG BERGER)
        # Cấu trúc ghi của Cavanagh et al. 2018 là EC 60s rồi tới EO 60s ngay
        # sau marker 'S 1', nhưng để không phụ thuộc hoàn toàn vào giả định thứ
        # tự này, ta đo công suất alpha (8-13Hz) tại vùng chẩm của CẢ HAI đoạn
        # 60s và chọn đoạn có alpha THẤP HƠN làm đoạn EO (mắt mở có alpha chẩm
        # thấp hơn mắt nhắm rõ rệt).
        # ------------------------------------------------------------------
        seg1 = raw.copy().crop(tmin=tmin_dynamic, tmax=tmin_dynamic + 60.0)
        seg2 = raw.copy().crop(tmin=tmin_dynamic + 60.0, tmax=tmin_dynamic + 120.0)

        alpha1, fb1 = occipital_alpha_power(seg1)
        alpha2, fb2 = occipital_alpha_power(seg2)
        used_fallback_channels = fb1 or fb2

        if alpha1 > alpha2:
            raw = seg2
            ec_eo_order = "EC_first_EO_second"
        else:
            raw = seg1
            ec_eo_order = "EO_first_EC_second"

        alpha_ratio = max(alpha1, alpha2) / (min(alpha1, alpha2) + 1e-20)
        weak_separation = alpha_ratio < ALPHA_RATIO_WEAK_THRESHOLD
        if weak_separation:
            print(f"⚠️ {file_prefix}: tỉ lệ alpha EC/EO chỉ {alpha_ratio:.2f} "
                  f"(< {ALPHA_RATIO_WEAK_THRESHOLD}) -> phân biệt EC/EO KHÔNG rõ "
                  f"ràng, nên soi thủ công (vẽ PSD) trước khi tin kết quả.")
        if used_fallback_channels:
            print(f"⚠️ {file_prefix}: không tìm thấy kênh chẩm chuẩn (O1/O2/Oz...), "
                  f"đã dùng toàn bộ kênh để ước lượng alpha (kém chính xác hơn).")

        # XỬ LÝ KÊNH VÀ TỌA ĐỘ
        raw.drop_channels(['X', 'Y', 'Z'], on_missing='ignore')
        # set_channel_types() ở một số bản MNE cũ không có tham số on_missing
        # -> tự kiểm tra kênh tồn tại trước khi gọi, tránh lỗi cứng
        if 'VEOG' in raw.ch_names:
            raw.set_channel_types({'VEOG': 'eog'})

        # "colin27_1020" không tồn tại trong MNE -> dùng standard_1020
        montage = mne.channels.make_standard_montage('standard_1020')
        raw.set_montage(montage, on_missing='ignore')

        # Phát hiện + nội suy kênh xấu TOÀN CỤC trước khi tham chiếu và trước ICA
        nd = NoisyChannels(raw, random_state=42)
        nd.find_all_bads()
        raw.info['bads'] = nd.get_bads()
        n_bad_channels = len(raw.info['bads'])
        if n_bad_channels > 0:
            raw.interpolate_bads(reset_bads=True)

        raw.set_eeg_reference('average')

        # LỌC VÀ BĂM EPOCH
        raw.filter(l_freq=1.0, h_freq=45.0, fir_design='firwin')
        raw.notch_filter(freqs=60.0)
        epochs = mne.make_fixed_length_epochs(raw, duration=2.0, overlap=0.0, preload=True)
        n_epochs_before = len(epochs)

        # LÀM SẠCH BẰNG ICA & ICLABEL
        ica = ICA(n_components=N_ICA_COMPONENTS, method='infomax',
                  fit_params=dict(extended=True), random_state=42)
        ica.fit(epochs)

        ic_labels = label_components(epochs, ica, method='iclabel')
        bad_idx = [i for i, label in enumerate(ic_labels['labels'])
                   if label in ['eye blink', 'heart beat']]
        ica.exclude = bad_idx
        epochs_clean = ica.apply(epochs.copy())

        # AUTOREJECT
        ar = autoreject.AutoReject(n_interpolate=[1, 2, 3, 4], random_state=42, verbose=False)
        epochs_clean, reject_log = ar.fit_transform(epochs_clean, return_log=True)

        # Loại kênh VEOG trước khi lưu: kênh này không dùng cho phân tích phổ
        # công suất/specparam, chỉ phục vụ gán type='eog' để tự động bị loại
        # khỏi ICA.fit(). Để VEOG lại trong file lưu từng gây std/min/max
        # toàn-kênh bị kéo lệch nghiêm trọng (VEOG có biên độ tự nhiên lớn
        # hơn EEG nhiều lần, và ở một số subject có artifact bão hòa điện cực
        # biên độ tới vài Volt) khiến các bước kiểm tra chất lượng dựa trên
        # std toàn-kênh bị hiểu sai.
        if 'VEOG' in epochs_clean.ch_names:
            epochs_clean.drop_channels(['VEOG'])

        # LƯU KẾT QUẢ (chặn lưu nếu epoch rỗng)
        n_epochs_after = len(epochs_clean)
        if n_epochs_after == 0:
            raise ValueError("Sau AutoReject không còn epoch nào sạch -> không lưu file rỗng!")

        epochs_clean.save(save_path, overwrite=True)

        below_threshold = n_epochs_after < MIN_CLEAN_EPOCHS
        if below_threshold:
            print(f"⚠️ {file_prefix}: chỉ còn {n_epochs_after} epoch sạch, "
                  f"dưới ngưỡng tối thiểu {MIN_CLEAN_EPOCHS}!")

        print(f"✅ Đã lưu {file_prefix} vào {group_folder} "
              f"(Giữ lại {n_epochs_after}/{n_epochs_before} Epochs, "
              f"đoạn dùng: {ec_eo_order}, tỉ lệ alpha EC/EO={alpha_ratio:.2f})")

        row.update({
            "status": "OK",
            "n_bad_channels": n_bad_channels,
            "n_ica_excluded": len(bad_idx),
            "n_epochs_before_ar": n_epochs_before,
            "n_epochs_after_ar": n_epochs_after,
            "below_min_epoch_threshold": below_threshold,
            "ec_eo_order": ec_eo_order,
            "alpha_ratio_ec_eo": round(alpha_ratio, 3),
            "weak_ec_eo_separation": weak_separation,
            "used_fallback_channels_for_alpha": used_fallback_channels,
        })
        success_count += 1

    except Exception as e:
        print(f"❌ LỖI Ở {file_prefix}: {e}")
        row["status"] = f"FAIL: {e}"
        fail_count += 1

    qc_log.append(row)

# Xuất log QC có cấu trúc ra CSV + thống kê tổng kết
qc_df = pd.DataFrame(qc_log)
qc_log_path = os.path.join(out_dir_unm, "qc_log_UNM.csv")
qc_df.to_csv(qc_log_path, index=False)

print(f"\n🎉 HOÀN THÀNH TOÀN BỘ QUÁ TRÌNH TIỀN XỬ LÝ CHO UNM!")
print(f"Thành công: {success_count}/{len(all_files)} | Thất bại: {fail_count}/{len(all_files)}")
print(f"Log QC đã lưu tại: {qc_log_path}")
if success_count > 0:
    n_weak = qc_df['weak_ec_eo_separation'].sum() if 'weak_ec_eo_separation' in qc_df.columns else 0
    print(f"Số file có phân biệt EC/EO không rõ ràng (cần soi thủ công): {n_weak}")