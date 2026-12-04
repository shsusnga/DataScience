# Phân tích dữ liệu điểm thi THPT Quốc gia (2018–2025)

Dự án thu thập, làm sạch, kiểm tra tính nhất quán, trực quan hóa và phân tích thống kê dữ liệu điểm thi THPT Quốc gia / Tốt nghiệp THPT Việt Nam giai đoạn **2018–2025** (tổng cộng **7.872.577** bản ghi thí sinh qua 8 năm, 9 môn học).

---

## 1. Cấu trúc thư mục

```text
DataScience/
├── data/
│   ├── raw.csv/                  # Dữ liệu điểm thi gốc từng năm (2018–2025, quản lý bằng Git LFS)
│   └── cleaned/                  # Dữ liệu đã chuẩn hóa: cleaned_<nam>.csv (2018–2025)
├── outputs/
│   ├── charts/
│   │   ├── 2018/ ... 2025/       # Phổ điểm (bar_*.png), Top 10 điểm 10, heatmap tương quan từng năm
│   │   ├── so_sanh_cac_nam/      # KDE so sánh phổ điểm, thống kê qua các năm và theo từng tỉnh
│   │   ├── province_anomaly/     # Biểu đồ Robust Z-score môn Toán theo tỉnh
│   │   ├── province_anomaly_all_subjects/  # Biểu đồ bất thường theo môn, năm và heatmap
│   │   └── province_gap/         # Biểu đồ khoảng cách phân hóa P90 - P10 giữa các tỉnh
│   └── reports/                  # Các báo cáo .txt và bảng kết quả .csv
├── src/
│   ├── clean_data.py                     # Làm sạch và đồng bộ schema dữ liệu gốc
│   ├── check_consistency.py              # Kiểm tra tính nhất quán của dữ liệu sau làm sạch
│   ├── figure.py                         # Vẽ biểu đồ phổ điểm, top 10 điểm 10, tương quan và so sánh
│   ├── hypothesis_testing.py             # Kiểm định Kruskal-Wallis điểm Toán giữa các năm
│   ├── dunn_posthoc.py                   # Kiểm định hậu nghiệm Dunn (hiệu chỉnh Holm) môn Toán
│   ├── province_anomaly_analysis.py      # Phát hiện biến động bất thường môn Toán theo tỉnh
│   ├── province_distribution_check.py    # Kiểm tra chi tiết phân phối của các tỉnh bất thường
│   ├── province_anomaly_all_subjects.py  # Phát hiện biến động bất thường theo tỉnh cho cả 9 môn
│   └── province_gap_analysis.py          # Phân tích chênh lệch điểm P90 - P10 giữa các tỉnh
├── .gitattributes                # Cấu hình Git LFS cho các tệp dữ liệu lớn (.csv, .xlsx, .parquet)
├── README.md
└── requirements.txt
```

---

## 2. Yêu cầu hệ thống & Cài đặt

- **Python**: 3.9 trở lên (khuyến nghị 3.10+ / đã kiểm tra trên Python 3.13)
- **Git LFS**: Cần cài đặt Git LFS để tải đầy đủ các tệp CSV dữ liệu trong `data/`

### Các bước cài đặt

```bash
# 1. Clone repository (kèm dữ liệu Git LFS)
git clone https://github.com/shsusnga/DataScience.git
cd DataScience
git lfs pull

# 2. (Khuyến nghị) Tạo và kích hoạt môi trường ảo
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Cài đặt thư viện phụ thuộc
pip install -r requirements.txt
```

---

## 3. Chi tiết các script xử lý & phân tích

Chạy các script từ thư mục gốc `DataScience/` theo thứ tự pipeline dưới đây:

### Bước 1: Làm sạch & kiểm tra dữ liệu
1. **`src/clean_data.py`** *(chỉ dùng thư viện chuẩn Python)*
   - Đọc dữ liệu gốc từ `data/raw.csv/` (hỗ trợ cả Format A và Format B).
   - Chuẩn hóa về schema thống nhất 13 cột: `sbd`, `nam`, `tinh`, `toan`, `ngu_van`, `ngoai_ngu`, `vat_li`, `hoa_hoc`, `sinh_hoc`, `lich_su`, `dia_li`, `gdcd`, `ma_ngoai_ngu`.
   - Loại bỏ bản ghi trùng `sbd`, chuẩn hóa kiểu số và loại bỏ điểm ngoài thang `[0, 10]`.
   - Đầu ra: `data/cleaned/cleaned_<nam>.csv` và `outputs/reports/cleaning_report.txt`.

   ```bash
   python src/clean_data.py
   ```

2. **`src/check_consistency.py`**
   - Kiểm tra số lượng thí sinh, SBD trùng lặp, giá trị thiếu mã tỉnh, số lượng tỉnh/thành, điểm ngoài `[0, 10]` và điểm trung bình từng môn qua các năm 2018–2025.
   - Đầu ra: `outputs/reports/consistency_report.txt`.

   ```bash
   python src/check_consistency.py
   ```

### Bước 2: Trực quan hóa dữ liệu
3. **`src/figure.py`**
   - Tự động nhận diện bước điểm (`0.2` hoặc `0.25`) cho từng môn/năm.
   - Tạo biểu đồ phổ điểm (`bar_<mon>.png`), Top 10 tỉnh có nhiều điểm 10 (`top10_diem10_<mon>.png`, `top10_diem10_tat_ca.png`), ma trận tương quan (`corr_heatmap.png`), đường cong KDE so sánh qua các năm (`so_sanh_<mon>.png`), so sánh phổ điểm theo từng tỉnh (`theo_tinh/<mon>/`) và bảng tổng hợp `outputs/charts/so_sanh_cac_nam/thong_ke_cac_nam.csv`.
   - Có thể truyền đường dẫn thư mục dữ liệu tùy chọn: `python src/figure.py [thu_muc_cleaned]`.

   ```bash
   python src/figure.py
   ```

### Bước 3: Kiểm định giả thuyết thống kê (môn Toán)
4. **`src/hypothesis_testing.py`**
   - Thực hiện kiểm định phi tham số **Kruskal-Wallis** so sánh phân phối điểm môn Toán giữa 8 năm (2018–2025) và tính hệ số ảnh hưởng **Epsilon squared** ($\varepsilon^2$).
   - Đầu ra: `outputs/reports/kruskal_toan_summary.csv`, `outputs/reports/kruskal_toan_result.txt`.

   ```bash
   python src/hypothesis_testing.py
   ```

5. **`src/dunn_posthoc.py`**
   - Thực hiện kiểm định hậu nghiệm **Dunn Post-hoc** (có điều chỉnh tie correction và hiệu chỉnh đa kiểm định **Holm**, $\alpha = 0.05$) cho tất cả các cặp năm môn Toán.
   - Đầu ra: `outputs/reports/dunn_toan_results.csv`, `outputs/reports/dunn_toan_heatmap.png`, `outputs/reports/dunn_toan_report.txt`.

   ```bash
   python src/dunn_posthoc.py
   ```

### Bước 4: Phân tích biến động và phân hóa theo tỉnh
6. **`src/province_anomaly_analysis.py`**
   - Tính biến động điểm trung bình môn Toán qua từng năm liên tiếp theo tỉnh và phát hiện các trường hợp bất thường bằng **Robust Z-score** (ngưỡng $|Z| > 3.5$).
   - Đầu ra: `province_mean_scores.csv`, `province_yearly_changes.csv`, `province_anomaly_results.csv`, `province_anomaly_summary.csv`, `province_anomaly_report.txt` trong `outputs/reports/` và biểu đồ tại `outputs/charts/province_anomaly/province_anomaly_robust_zscore.png`.

   ```bash
   python src/province_anomaly_analysis.py
   ```

7. **`src/province_distribution_check.py`** *(chạy sau `province_anomaly_analysis.py`)*
   - Đọc danh sách các trường hợp bất thường từ `outputs/reports/province_anomaly_results.csv` và kiểm tra sự thay đổi toàn diện các chỉ số phân phối (`Mean`, `Std`, `P10`, `P25`, `P50`, `P75`, `P90`, `IQR`).
   - Đầu ra: `outputs/reports/province_anomaly_distribution_check.csv`, `outputs/reports/province_anomaly_distribution_report.txt`.

   ```bash
   python src/province_distribution_check.py
   ```

8. **`src/province_anomaly_all_subjects.py`**
   - Mở rộng phương pháp Robust Z-score ($|Z| > 3.5$) cho tất cả 9 môn học (giai đoạn 2018–2025; riêng môn `gdcd` tính đến 2024).
   - Đầu ra: `all_subjects_anomaly_results.csv`, `all_subjects_anomaly_summary.csv`, `all_subjects_anomaly_report.txt` và biểu đồ tại `outputs/charts/province_anomaly_all_subjects/`.

   ```bash
   python src/province_anomaly_all_subjects.py
   ```

9. **`src/province_gap_analysis.py`**
   - Đánh giá mức độ phân hóa điểm thi nội bộ từng tỉnh thông qua khoảng cách `P90 - P10` theo từng môn học và xu hướng chung (tính trên 8 môn có dữ liệu đủ 2018–2025).
   - Đầu ra: `outputs/reports/province_gap_results.csv`, `outputs/reports/province_gap_report.txt` và biểu đồ tại `outputs/charts/province_gap/`.

   ```bash
   python src/province_gap_analysis.py
   ```

---

## 4. Lưu ý về dữ liệu

- **Môn GDCD năm 2025**: Dữ liệu môn `gdcd` chỉ có từ 2018–2024 (năm 2025 thay thế bằng môn Giáo dục kinh tế và pháp luật nên không đưa vào so sánh liên tục với các năm trước ở các phân tích tổng hợp).
- **Số lượng tỉnh năm 2020**: Trong tập dữ liệu năm 2020 có **62 tỉnh** (so với 63 tỉnh ở các năm khác); cần lưu ý khi đối chiếu giữa các năm.
- **Ý nghĩa của Robust Z-score**: Các tín hiệu vượt ngưỡng $|Z| > 3.5$ chỉ phản ánh biến động tương đối mang tính thống kê so với mặt bằng chung các tỉnh, không tự nó là bằng chứng gian lận và cần được diễn giải cùng độ khó đề thi, cơ cấu thí sinh và tính đầy đủ của dữ liệu.
