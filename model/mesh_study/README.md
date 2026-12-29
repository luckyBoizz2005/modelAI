# Khảo sát ảnh hưởng kích thước lưới FEM (Mesh Study) — `STEP5_32`

Thư mục độc lập dùng để kiểm thử độ nhạy của tín hiệu điện áp 928 kênh (`STEP5_32`, `ΔV = vi - vh`) theo độ mịn lưới FEM đều (`0.05`, `0.04`, `0.03`) và lưới thích nghi (dày ở vật thể `0.02`, thưa ở nền `0.05`/`0.06`).

## Cấu trúc thư mục

- `run_mesh_study.m`: Chạy EIDORS/Netgen trên 1 mẫu thật (mặc định `dataset/dataset_eit_STEP5_5000/train/sample_000001/metadata.json`) với 5 cấu hình lưới.
- `analyze_mesh_study.py`: Tính các chỉ số sai lệch tín hiệu (`rel L2`, Pearson `r`, SNR, sai số thể tích hình học, so sánh với nhiễu phần cứng) và vẽ biểu đồ `results/mesh_comparison.png`.
- `results/`: Lưu tín hiệu `*_dV.csv`, `*_vh.csv`, `*_vi.csv`, `raw_results.json`, `analysis_summary.json`, `analysis_summary.csv`, `mesh_comparison.png`.

## Cách chạy lại với mẫu khác

Từ thư mục `model/`:

```matlab
addpath('mesh_study', 'dataset');
run_mesh_study(); % mặc định sample_000001
% Hoặc truyền mẫu hình trụ khác:
% run_mesh_study('', 'dataset/dataset_eit_STEP5_5000/train/sample_000005/metadata.json');
```

Sau đó chạy phân tích:

```powershell
D:\Pyeit\.venv\Scripts\python.exe -B mesh_study/analyze_mesh_study.py
```

## Kết quả thực nghiệm trên `sample_000001` (vật trụ, `r = 0.17`, `h = 0.48`, `σ = 0.2648`)

| Cấu hình lưới | Nút | Phần tử FEM | Phần tử trong vật | Sai số thể tích vật | Tạo lưới (s) | Giải thuận (s) | Lệch L2 `ΔV` vs `u003` | Tương quan `r` | SNR lưới (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform_005` (hiện tại) | 18,296 | 88,460 | 2,196 | +1.22% | 23.7s | 4.44s | **1.87%** | **0.999982** | 34.56 |
| `uniform_004` | 21,633 | 104,303 | 2,462 | -0.04% | 26.2s | 2.58s | **0.71%** | **0.999975** | 42.95 |
| `uniform_003` (mốc mịn) | 60,731 | 324,240 | 8,973 | -0.28% | 85.2s | 25.69s | **0.00%** | **1.000000** | — |
| `adaptive_bg005_obj002` | 24,003 | 122,231 | 19,724 | -0.18% | 71.1s | 5.89s | **0.93%** | **0.999998** | 40.60 |
| `adaptive_bg006_obj002` | 19,008 | 95,798 | 19,764 | -0.18% | 47.9s | 4.87s | **0.98%** | **0.999997** | 40.20 |

*Mốc so sánh nhiễu phần cứng*: nhiễu đo **0.1% của `|vh|`** tương đương **1.41% của `||ΔV||`**, còn nhiễu **0.5% của `|vh|`** tương đương **7.07% của `||ΔV||`**.

## Kết luận chính

1. **Chia nhỏ lưới từ `0.05` → `0.04` → `0.03` ảnh hưởng rất ít lên tín hiệu 928 kênh**: tương quan đạt `> 0.99997`, sai lệch L2 của `ΔV` chỉ `1.87%` (ở `0.05`) và `0.71%` (ở `0.04`), nhỏ hơn nhiều so với nhiễu đo thực tế `0.5%` (`7.07%`).
2. **Tập trung lưới dày ở phần vật thể (`0.02`) và thưa ở nền (`0.05`/`0.06`) KHÔNG tạo thêm thông tin mới cho mô hình học**: tín hiệu `ΔV` gần như trùng khít (`r = 0.999998`), chỉ giảm sai số hình học bậc thang (từ `1.87%` xuống `0.93%`). Trong khi đó, lưới thích nghi bắt buộc Netgen dựng lưới lại cho từng mẫu (~48–71s/mẫu → 67–99 giờ cho 5.000 mẫu), rất tốn kém và dễ gây lệch nền nếu không giải lại `vh` riêng cho từng mẫu.
3. **Khuyến nghị**: Giữ lưới cố định dùng chung cho cả 5.000 mẫu (với `electrode_mesh_size = 0.015` đã mịn sẵn quanh điện cực). Mức `0.05` hiện tại là đủ tốt; nếu muốn độ chính xác FEM cao hơn nữa mà vẫn nhanh, chọn `uniform_004` (`0.71%` sai lệch, chỉ tăng ~18% số phần tử).
