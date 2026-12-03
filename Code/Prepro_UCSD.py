import os
import glob
import mne
import pandas as pd
from mne.preprocessing import ICA
from pyprep import NoisyChannels          # pip install pyprep
import autoreject
from mne_icalabel import label_components

# ==========================================
# 1. CẤU HÌNH THƯ MỤC & METADATA
# ==========================================
data_dir_ucsd = r"C:\Users\PC\Downloads\Parkinson\UCSD dataset"
out_dir_ucsd = r"C:\Users\PC\Downloads\Parkinson\Cleaned_UCSD"
os.makedirs(out_dir_ucsd, exist_ok=True)

MIN_CLEAN_EPOCHS = 40      # UCSD có dữ liệu dài hơn nhiều nên ngưỡng cao hơn UNM
N_ICA_COMPONENTS = 15      # cố định thay vì giữ 99% phương sai

# QUYẾT ĐỊNH TƯỜNG MINH: mặc định dùng TỐI ĐA dữ liệu khả dụng của UCSD
# (thường ~195s) thay vì cắt cứng xuống 60s, để không bỏ phí lợi thế dữ liệu
# dài hơn (ổn định hơn cho ICA và ước lượng phổ/specparam). Nếu muốn ép về
# đúng 60s để khớp UNM (kiểm soát biến "độ dài dữ liệu" giữa hai tập), đổi
# USE_MAX_AVAILABLE = False.
# ĐÂY LÀ QUYẾT ĐỊNH PHƯƠNG PHÁP LUẬN, cần ghi vào phần đăng ký trước/phương
# pháp, và KHÔNG được đổi qua lại sau khi đã thấy kết quả.
USE_MAX_AVAILABLE = True
MARGIN_START = 10.0
MARGIN_END = 5.0
FIXED_DURATION = 60.0           # chỉ dùng khi USE_MAX_AVAILABLE = False
MIN_USABLE_DURATION = 60.0      # luôn cần ít nhất chừng này sau khi trừ margin

participants_file = os.path.join(data_dir_ucsd, "participants.tsv")
df_meta = None
if os.path.exists(participants_file):
    df_meta = pd.read_csv(participants_file, sep='\t')
    print("Các cột có trong participants.tsv (UCSD):", df_meta.columns.tolist())
else:
    print("⚠️ Không tìm thấy participants.tsv cho UCSD, sẽ dùng tên file để gán nhãn.")

all_files = glob.glob(os.path.join(data_dir_ucsd, "**", "*.bdf"), recursive=True)
print(f"Tổng cộng tìm thấy: {len(all_files)} file UCSD cần xử lý.\n")

# ==========================================
# 2. VÒNG LẶP XỬ LÝ HÀNG LOẠT
# ==========================================
qc_log = []
success_count, fail_count = 0, 0

for file_path in all_files:
    file_name = os.path.basename(file_path)
    file_prefix = os.path.splitext(file_name)[0]
    file_name_lower = file_name.lower()

    # ------------------------------------------------------------------
    # ĐỐI CHIẾU participants.tsv TRƯỚC, DÙNG TÊN FILE LÀM DỰ PHÒNG
    # ------------------------------------------------------------------
    group_folder = "Uncategorized"
    parts = file_prefix.split('_')
    sub_id = parts[0] if len(parts) >= 1 else None
    session_id = parts[1] if len(parts) >= 2 else None
    label_source = "none"

    if df_meta is not None and sub_id is not None:
        try:
            patient_info = df_meta[df_meta['participant_id'] == sub_id].iloc[0]
            group = patient_info.get('Group', None)
            if group == 'CTL':
                group_folder = "Control"
                label_source = "participants_tsv"
            elif group == 'PD' and session_id:
                if 'on' in session_id.lower():
                    group_folder = "PD_ON"
                    label_source = "participants_tsv"
                elif 'off' in session_id.lower():
                    group_folder = "PD_OFF"
                    label_source = "participants_tsv"
        except (IndexError, KeyError) as e:
            print(f"⚠️ Cảnh báo: Không tra cứu được metadata cho {sub_id} ({e})")

    if group_folder == "Uncategorized":
        # Phương án dự phòng dựa trên tên file
        if 'hc' in file_name_lower:
            group_folder = "Control"
            label_source = "filename_fallback"
        elif 'on' in file_name_lower:
            group_folder = "PD_ON"
            label_source = "filename_fallback"
        elif 'off' in file_name_lower:
            group_folder = "PD_OFF"
            label_source = "filename_fallback"

    save_dir = os.path.join(out_dir_ucsd, group_folder)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{file_prefix}_clean-epo.fif")

    if os.path.exists(save_path):
        print(f"⏭️ Bỏ qua {file_prefix} (đã có sẵn file sạch).")
        continue

    print(f"\n{'='*50}")
    print(f"ĐANG XỬ LÝ: {file_prefix}")
    print(f"{'='*50}")

    row = {"subject": sub_id, "session": session_id, "group": group_folder,
           "file": file_prefix, "status": "FAIL", "label_source": label_source}

    try:
        # NẠP DỮ LIỆU THÔ BIOSEMI
        raw = mne.io.read_raw_bdf(file_path, preload=True)

        # XỬ LÝ HỆ TỌA ĐỘ VÀ KÊNH
        bads_aux = [ch for ch in raw.ch_names if 'EXG' in ch or 'Status' in ch]
        raw.drop_channels(bads_aux, on_missing='ignore')

        rename_dict = {ch: ch.replace('EEG ', '').strip() for ch in raw.ch_names}
        raw.rename_channels(rename_dict)

        # "colin27_1020" không tồn tại trong MNE -> dùng layout BioSemi 32 kênh
        # đúng với hệ thống ghi gốc của UCSD
        montage = mne.channels.make_standard_montage('biosemi32')
        raw.set_montage(montage, on_missing='ignore')

        # Cắt động theo độ dài khả dụng, thay vì cắt cứng 10-70s
        total_duration = raw.times[-1]
        if USE_MAX_AVAILABLE:
            usable_duration = total_duration - MARGIN_START - MARGIN_END
            if usable_duration < MIN_USABLE_DURATION:
                raise ValueError(
                    f"File quá ngắn, chỉ còn {usable_duration:.1f}s sau khi trừ "
                    f"margin (cần tối thiểu {MIN_USABLE_DURATION}s)!")
            raw.crop(tmin=MARGIN_START, tmax=total_duration - MARGIN_END)
            duration_used = usable_duration
        else:
            if total_duration < MARGIN_START + FIXED_DURATION:
                raise ValueError(f"File quá ngắn ({total_duration:.2f}s)!")
            raw.crop(tmin=MARGIN_START, tmax=MARGIN_START + FIXED_DURATION)
            duration_used = FIXED_DURATION

        # Phát hiện + nội suy kênh xấu TOÀN CỤC trước khi tham chiếu và trước ICA
        nd = NoisyChannels(raw, random_state=42)
        nd.find_all_bads()
        raw.info['bads'] = nd.get_bads()
        n_bad_channels = len(raw.info['bads'])
        if n_bad_channels > 0:
            raw.interpolate_bads(reset_bads=True)

        raw.set_eeg_reference('average')

        # LỌC BĂNG THÔNG VÀ BĂM EPOCH
        raw.filter(l_freq=1.0, h_freq=45.0, fir_design='firwin')
        raw.notch_filter(freqs=60.0)
        epochs = mne.make_fixed_length_epochs(raw, duration=2.0, overlap=0.0, preload=True)
        n_epochs_before = len(epochs)

        # LÀM SẠCH BẰNG ICA VÀ AI (ICLABEL)
        ica = ICA(n_components=N_ICA_COMPONENTS, method='infomax',
                  fit_params=dict(extended=True), random_state=42)
        ica.fit(epochs)

        ic_labels = label_components(epochs, ica, method='iclabel')
        bad_idx = [i for i, label in enumerate(ic_labels['labels'])
                   if label in ['eye blink', 'heart beat']]

        ica.exclude = bad_idx
        epochs_clean = ica.apply(epochs.copy())

        # DỌN RÁC CƠ HỌC BẰNG AUTOREJECT
        ar = autoreject.AutoReject(n_interpolate=[1, 2, 3, 4], random_state=42, verbose=False)
        epochs_clean, reject_log = ar.fit_transform(epochs_clean, return_log=True)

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
              f"độ dài dùng = {duration_used:.1f}s, nguồn nhãn = {label_source})")

        row.update({
            "status": "OK",
            "n_bad_channels": n_bad_channels,
            "n_ica_excluded": len(bad_idx),
            "n_epochs_before_ar": n_epochs_before,
            "n_epochs_after_ar": n_epochs_after,
            "below_min_epoch_threshold": below_threshold,
            "duration_used_s": duration_used,
        })
        success_count += 1

    except Exception as e:
        print(f"❌ LỖI Ở {file_prefix}: {e}")
        row["status"] = f"FAIL: {e}"
        fail_count += 1

    qc_log.append(row)

# Xuất log QC có cấu trúc ra CSV + thống kê tổng kết
qc_df = pd.DataFrame(qc_log)
qc_log_path = os.path.join(out_dir_ucsd, "qc_log_UCSD.csv")
qc_df.to_csv(qc_log_path, index=False)

print(f"\n🎉 HOÀN THÀNH TOÀN BỘ QUÁ TRÌNH TIỀN XỬ LÝ CHO UCSD!")
print(f"Thành công: {success_count}/{len(all_files)} | Thất bại: {fail_count}/{len(all_files)}")
print(f"Log QC đã lưu tại: {qc_log_path}")