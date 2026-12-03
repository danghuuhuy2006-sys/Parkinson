# Phổ công suất EEG lúc nghỉ theo trạng thái Levodopa ở bệnh Parkinson: Phân tích đa vũ trụ trên hai bộ dữ liệu mở

* **Tác giả:** Đặng Hữu Huy, Tạ Thùy Trang

## 1. Mục tiêu dự án (Objectives)
Đề tài xây dựng một quy trình phân tích khoa học mở, có khả năng tái lập hoàn toàn nhằm đánh giá sự khác biệt của phổ công suất điện não đồ (EEG) lúc nghỉ (mắt mở) giữa bệnh nhân Parkinson (`PD_OFF`, `PD_ON`) và người khỏe mạnh (`Control`), cũng như giữa hai trạng thái dùng thuốc levodopa (`ON`) và ngừng thuốc (`OFF`) trên hai bộ dữ liệu mở độc lập. Bốn mục tiêu cụ thể gồm:
1. Xây dựng quy trình mã nguồn Python tái lập được từ dữ liệu thô đến bảng kết quả thống kê, có kiểm soát chất lượng từng bản ghi và không loại bỏ bất kỳ tệp hay đối tượng nào khỏi phân tích chính.
2. Xác định các khác biệt bền vững về công suất tương đối 6 dải tần (`delta`, `theta_slow`, `theta_fast`, `alpha`, `beta_low`, `beta_high`) và thành phần phổ không tuần hoàn (`exponent`, `offset` từ `specparam`); chỉ coi là bền vững khi đạt ý nghĩa thống kê ($q_{BH} < 0,05$) với cùng dấu ở tối thiểu $75\%$ số nhánh xử lý.
3. Định lượng rõ ý nghĩa của các kết quả âm tính (`ON` so với `OFF`) thông qua kiểm định tương đương TOST (quét ngưỡng từ $0,1$ đến $1,0$ độ lệch chuẩn toàn phần) và tính toán hiệu ứng nhỏ nhất phát hiện được (MDE) theo cỡ mẫu thực tế.
4. Thăm dò (post hoc) khả năng phân biệt `ON` và `OFF` bằng các đặc trưng phi tuyến, kết nối chức năng (PLI/wPLI) và mô hình phân loại từng cá nhân có kiểm định chéo loại một đối tượng (LOSO).

## 2. Mô tả dữ liệu (Dataset Description)
Dự án sử dụng hai bộ dữ liệu EEG trạng thái nghỉ công khai chuẩn BIDS trên nền tảng OpenNeuro:

| Thuộc tính | Bộ dữ liệu UNM (`ds003490`, v1.1.0) | Bộ dữ liệu UCSD (`ds002778`, v1.0.5) |
| :--- | :--- | :--- |
| **DOI / Nguồn** | `10.18112/openneuro.ds003490.v1.1.0` | `10.18112/openneuro.ds002778.v1.0.5` |
| **Số kênh EEG sau làm sạch** | 63 kênh | 32 kênh |
| **Tổng số tệp / Đối tượng** | 75 tệp / 50 đối tượng | 46 tệp / 31 đối tượng |
| **Nhóm đối chứng (`Control`)** | 25 người ($69,3 \pm 9,6$ tuổi; 16 nam, 9 nữ) | 16 người ($63,5 \pm 9,7$ tuổi; 7 nam, 9 nữ) |
| **Nhóm bệnh (`PD` cặp ON/OFF)** | 25 bệnh nhân ($69,7 \pm 8,7$ tuổi; 16 nam, 9 nữ; ngừng thuốc $\ge 15$ giờ; 13 ON trước, 12 OFF trước) | 15 bệnh nhân ($63,3 \pm 8,2$ tuổi; 7 nam, 8 nữ; ngừng thuốc $\ge 12$ giờ; MMSE $\approx 29$; mắc bệnh $4,5 \pm 3,5$ năm) |
| **Tham chiếu gốc** | `CPz` | Mastoid (`EXG1`, `EXG2`) |
| **Đoạn phân tích chính** | Mắt mở (EO) $\sim 60\text{ s}$ theo chuỗi marker `S1/S2` (mắt nhắm `S3/S4` dùng kiểm tra chéo QC) | Mắt mở (EO) $60\text{ s}$ tính từ giây thứ 10 |

* **Bản quyền & Ẩn danh:** Dữ liệu mở phục vụ nghiên cứu học thuật trên OpenNeuro; toàn bộ định danh cá nhân (PII/PHI) đã được ẩn danh hóa theo mã `sub-xxx`.

## 3. Quy trình làm việc (Workflow)
Quy trình gồm 7 giai đoạn tuần tự, trao đổi dữ liệu qua tệp trung gian `.fif` và `.csv`:

```text
Đầu vào: 121 tệp EEG thô (UNM: 75 tệp, UCSD: 46 tệp)
   │
   ▼ [1. Tiền xử lý đa nhánh: Prepro_UNM.py, Prepro_UCSD.py, multiverse_prepro.py]
Lọc FIR 1–45 Hz + Notch 60 Hz + ICA (Extended Infomax) & ICLabel + AutoReject
4 nhánh/bộ dữ liệu: (strict vs. loose) × (avg vs. orig reference), seed = 42
   │
   ▼ [2. Kiểm soát chất lượng: multiverse_qc.py]
Tính chỉ số QC và gắn cờ (PASS / WARN / FAIL); giữ nguyên 121/121 tệp
   │
   ▼ [3. Trích xuất đặc trưng: multiverse_features.py]
Welch PSD (1s Hamming, 50% overlap) -> 6 dải tần (4 nhánh) + Specparam fixed 1–40 Hz & 3–40 Hz (8 nhánh)
   │
   ▼ [4 & 5. Thống kê LMM & Tổng hợp độ bền: multiverse_stats.py, stats_analysis.py, plot_spec_curve.py]
LMM (hiệu chỉnh tuổi, giới, random intercept theo người) + BH-FDR -> Đếm nhánh bền (≥3/4 hoặc ≥6/8)
   │
   ▼ [6. Kiểm tra bổ sung Giai đoạn 6: stage6_*.py & stage6_lme4_check.R]
Cụm hoán vị (5000 lần), TOST (SESOI 0.1–1.0), LRT, Freedman-Lane/đảo dấu, LOSO, S1–S4, 4 biến thể PSD, đối chiếu R
   │
   ▼ [7. Phân tích thăm dò Giai đoạn 7: stage7_*.py]
6 đặc trưng phi tuyến + 6 đặc trưng kết nối (PLI/wPLI) + Phân loại ON/OFF bằng hồi quy Ridge (nested LOSO)
```

## 4. Hướng dẫn cài đặt & Thực thi (Setup Instructions)
* **Môi trường phần mềm:**
  * **Python 3.12** (Windows 11): `mne==1.12.1`, `mne-icalabel==0.10.0`, `autoreject==0.5.1`, `pyprep==0.9.0`, `fooof==1.0.0`, `statsmodels==0.15.0`, `numpy==2.5.4`, `scipy==1.18.1`, `pandas==3.0.6`, `scikit-learn==1.9.1`.
  * **R 4.6.2:** Gói `lme4==2.1.0` (dùng để kiểm chứng chéo kết quả LMM).
* **Cài đặt thư viện Python:**
  ```bash
  pip install -r requirements.txt
  ```
* **Thứ tự thực thi từng giai đoạn:**
  ```bash
  # Giai đoạn 1 & 2: Tiền xử lý đa nhánh và kiểm soát chất lượng
  python notebooks/Prepro_UNM.py
  python notebooks/Prepro_UCSD.py
  python notebooks/multiverse_prepro.py
  python notebooks/multiverse_qc.py

  # Giai đoạn 3, 4 & 5: Trích xuất đặc trưng, LMM và tổng hợp đa vũ trụ
  python notebooks/multiverse_features.py
  python notebooks/multiverse_stats.py
  python notebooks/stats_analysis.py
  python notebooks/plot_spec_curve.py

  # Giai đoạn 6: Kiểm định bổ sung, độ nhạy và đối chiếu chéo với R
  python notebooks/stage6_lmm.py
  python notebooks/stage6_export_primary.py
  Rscript notebooks/stage6_lme4_check.R Stage6_Outputs
  python notebooks/stage6_compare_R.py
  python notebooks/stage6_cluster.py
  python notebooks/stage6_tost.py
  python notebooks/stage6_perm_lrt.py
  python notebooks/stage6_sensitivity.py data/multiverse_qc_live.csv
  python notebooks/stage6_psd_variants.py
  python notebooks/stage6_simtest.py

  # Giai đoạn 7: Phân tích thăm dò phi tuyến, kết nối và phân loại
  python notebooks/stage7_nl_extract.py
  python notebooks/stage7_nl_lmm.py
  python notebooks/stage7_classify.py
  ```

## 5. Giới hạn của nghiên cứu (Limitations)
1. **Phân tích thăm dò (Post hoc):** Phân tích công suất tuyệt đối và toàn bộ Giai đoạn 7 (phi tuyến, kết nối, phân loại) được bổ sung sau khi xem kết quả nhánh chính nên chỉ mang giá trị mô tả/thăm dò.
2. **Khai báo nội bộ:** Nhánh chính (`strict_avg`, `1–40 Hz`, `fixed`) và việc chia đôi dải theta được khai báo trong mã nguồn trước khi chạy kiểm định nhóm, nhưng chưa đăng ký trước trên nền tảng bên ngoài.
3. **Cỡ mẫu và lực kiểm định hạn chế:** Với 25 cặp (UNM) và 15 cặp (UCSD), thiết kế chỉ phát hiện được hiệu ứng `ON-OFF` từ khoảng $0,38$ (UNM) và $0,55$ (UCSD) độ lệch chuẩn toàn phần ($d_z \approx 0,55$ và $0,76$) trở lên ở công suất $80\%$; phát hiện `theta_fast_rel` ở UCSD chỉ dựa trên 15 bệnh nhân và 16 người chứng, chưa được tái lập độc lập ở UNM.
4. **Thiếu dữ liệu lâm sàng và siêu dữ liệu phiên:** Hai tệp `participants.tsv` công khai không có điểm lâm sàng MDS-UPDRS hay liều levodopa; thứ tự phiên đo (`sess1_Med`) chưa đưa vào mô hình LMM; 4 tệp UNM thiếu đoạn phân tách EC/EO (`sub-003 ses-01`, `sub-004 ses-01/02`, `sub-005 ses-01`).
5. **Dữ liệu khuyết ở tham số không tuần hoàn:** `exponent` và `offset` không đạt ngưỡng khớp `specparam` ($R^2 \ge 0,90$, `fit_error` $\le 0,10$) ở $7/75$ tệp UNM và $9/46$ tệp UCSD (còn 21 và 12 cặp `ON-OFF`), và tỷ lệ khuyết khác nhau giữa các nhóm ở UCSD ($5/16$ chứng so với $2/15$ mỗi nhóm PD).
