# Quy trình kiểm tra tái lập

Mục đích: chứng minh rằng chạy lại mã trên cùng dữ liệu cho cùng kết luận, và ghi lại mức độ khác biệt nếu có. Bộ công cụ gồm 4 tệp, đặt chung một thư mục (ví dụ `Code\repro\`):

| Tệp | Việc làm |
|---|---|
| `repro_run.ps1` | chạy lại các giai đoạn vào thư mục mới, ghi môi trường, so sánh với bản gốc |
| `repro_make_copy.py` | tạo bản sao mã (`Code_repro`) có đường dẫn đầu ra mới; mã gốc và dữ liệu thô không bị sửa |
| `repro_compare.py` | so sánh từng tệp CSV/NPZ giữa bản gốc và bản chạy lại |
| `HUONG_DAN_TAI_LAP.md` | tài liệu này |

Bản gốc không bao giờ bị ghi đè. Riêng `multiverse_prepro.py` vốn đổi tên thư mục `Cleaned_UNM_*` thành `_OLD150s`; vì mã chạy lại trỏ vào thư mục mới nên việc này không động tới bản gốc.

## Ba mức kiểm tra

| Mức | Chạy gì | Thời gian ước tính* | Khi nào dùng |
|---|---|---|---|
| A | Thống kê Giai đoạn 6 (LMM, cụm hoán vị, LRT/hoán vị, độ nhạy, simtest) từ đặc trưng có sẵn | vài phút đến vài chục phút | **Nên làm trước**, đủ để chứng minh seed hoạt động |
| B | A + trích đặc trưng + QC + thống kê theo nhánh, từ epoch đã làm sạch | vài chục phút đến vài giờ | nếu muốn kiểm tra specparam và PSD |
| C | Toàn bộ từ tiền xử lý (ICA, AutoReject) | nhiều giờ (ICA và AutoReject chậm nhất) | chỉ khi cần khẳng định "tái lập trọn quy trình" |

*Ước lượng thô, tôi chưa chạy bộ dữ liệu của bạn; hãy đo bằng lần chạy mức A.

## Các bước

1. **Cài đặt cố định.** Dùng đúng môi trường đã báo cáo (Python 3.12, các phiên bản ở mục 4.3). Nếu đã cập nhật thư viện, ghi lại; sai khác nhỏ có thể xuất hiện.
2. **Sửa tham số đầu `repro_run.ps1`** (các dòng có chữ `SUA`): thư mục mã, thư mục kết quả gốc, thư mục đầu ra mới, hai tệp `participants`.
3. **Chạy mức A có kiểm tra seed:**
   ```powershell
   cd C:\...\Code\repro
   .\repro_run.ps1 -Tier A -Twice
   ```
   `-Twice` chạy các bước ngẫu nhiên hai lần và so lần 1 với lần 2 (`report_run1_vs_run2.md`). Nếu hai lần giống hệt, seed hoạt động.
4. **Đọc báo cáo** trong thư mục đầu ra: `report_Stage6_Outputs.md` (so với bản gốc), `repro_log.txt` (thời gian từng bước), `env_pip_freeze.txt`, `env_R.txt`, `code_hashes.csv` (mã băm của mã nguồn).
5. **Nếu muốn, chạy mức B rồi mức C** (`-Tier B`, `-Tier C`). Chạy mức C qua đêm.
6. **Thêm các tệp mã chưa có trong danh sách** (ví dụ `stage6_psd_compare.py`, các tệp Giai đoạn 7, `stage6_lme4_check.R`) vào phần "THEM vao day" của `repro_run.ps1`, theo đúng thứ tự bạn đã chạy.

## Cách đọc kết quả

`repro_compare.py` gán mỗi tệp một trạng thái: `IDENTICAL` (giống hệt), `WITHIN_TOL` (khác nhưng trong dung sai tương đối 10⁻⁶ và tuyệt đối 10⁻⁹), `DIFF` (vượt dung sai), `MISSING` (không có ở bản chạy lại). Mã thoát: 0 là đạt, 1 là có `DIFF` hoặc `MISSING`, 2 là có đổi quyết định q < 0,05.

Tiêu chí đề xuất, phân biệt rõ để không nói quá:

- **Tái lập chính xác:** mọi tệp `IDENTICAL` hoặc `WITHIN_TOL`. Dự kiến đạt ở mức A trên cùng máy.
- **Tái lập về kết luận:** có tệp `DIFF` nhưng không có dòng nào đổi quyết định q < 0,05 và dấu các hệ số giữ nguyên. Thường gặp ở mức C vì ICA, AutoReject và thư viện đa luồng có thể cho sai khác nhỏ giữa các máy hoặc phiên bản.
- **Không tái lập:** có đổi quyết định hoặc đổi dấu; cần điều tra trước khi nộp.

## Nếu có khác biệt

1. Xem cột `note` và `max_abs_diff` trong `report_*.csv` để biết cột nào lệch.
2. Chạy lại bước đó lần hai trên máy của bạn. Nếu lần 1 và lần 2 khác nhau, bước đó thiếu seed hoặc có đa luồng không tất định; nếu giống nhau mà khác bản gốc, nguyên nhân là phiên bản thư viện, máy hoặc mã đã đổi (so `code_hashes.csv` và `env_pip_freeze.txt` với lúc chạy gốc).
3. Với bước ICA/AutoReject, thử giới hạn số luồng (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`). `multiverse_prepro.py` đã đặt biến luồng ở đầu tệp; giữ nguyên giá trị đó.
4. Ghi trung thực kết quả vào đồ án, kể cả khi có khác biệt nhỏ.

## Những điều cần ghi trong đồ án sau khi chạy

Một đoạn ngắn ở mục 4.4 (mục "Tái lập") nêu: mức đã chạy (A, B hay C), máy và phiên bản, kết quả (số tệp IDENTICAL/WITHIN_TOL/DIFF, số đổi quyết định), và các seed (42 cho ICA, AutoReject, cụm hoán vị; 2026 cho `stage6_perm_lrt.py`). Gửi tôi nội dung `report_*.md` và tôi sẽ viết đoạn này.

## Giới hạn của bộ công cụ

- Tôi đã kiểm thử `repro_compare.py` và `repro_make_copy.py` trên dữ liệu thật của bạn (so với chính nó, và với bản cố ý bị sửa); `repro_run.ps1` **chưa được chạy**, nên có thể cần sửa đường dẫn hoặc thứ tự lệnh ở lần đầu.
- Hai tệp `stage6_common.py` và `stage6_perm_lrt.py` chưa nằm trong bộ tệp tôi có, nên cách chúng đọc biến môi trường (`S6_OUT`, `FEAT_DIR`, `PERM_SEED`) là theo mô tả trong đầu các tệp khác; hãy kiểm tra nếu thấy đầu ra không xuất hiện ở thư mục mới.
- Không gian đĩa: mức B và C tạo lại toàn bộ epoch và đặc trưng, cần dung lượng tương đương thư mục gốc.
