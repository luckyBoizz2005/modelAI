# Tổng Hợp Kết Quả Huấn Luyện — `eit_STEP5_5000_2stage`

- **Pipeline:** 2 giai đoạn (`jac_64.npy` từ Stage 1 → `ResidualUNet3D`, `base_channels=16`)
- **Dữ liệu:** `dataset_eit_STEP5_5000` (giao thức `STEP5_32`, 928 phép đo; 4.000 train / 500 val / 500 test)
- **Trạng thái:** Hoàn tất **20 / 20 epoch** (CPU, `batch_size=2`, `lr=0.0003`)

## 1. Kết quả tốt nhất (Epoch 18) & Epoch cuối (Epoch 20)

| Chỉ số (Validation, 500 mẫu) | Epoch 18 (Best) | Epoch 20 (Last) |
| :--- | :---: | :---: |
| **Val Loss** | **0.06026** | 0.06089 |
| **Val Dice (Macro)** | **0.89188** | 0.89101 |
| **Val IoU (Macro)** | **0.80884** | 0.80752 |
| **Val Precision** | 0.88717 | 0.87350 |
| **Val Recall** | 0.90045 | 0.91288 |
| **Train Dice (cùng epoch)** | 0.90431 | 0.90694 |
| **Gap Train − Val Dice** | +1.24% | +1.59% |
| **Nhận diện mẫu rỗng** | *(không lưu riêng)* | **42 / 42 (100%)** |
| **Sai số tâm 3D (`centroid_distance`)** | *(không lưu riêng)* | **0.582 mm** |
| **Sai số chiều cao Z (`height_z_mae`)** | *(không lưu riêng)* | **2.52 mm** |

## 2. Thành phần trong thư mục tổng hợp này
- `bao_cao_truc_quan.html`: Biểu đồ quá trình train (Loss, Dice, IoU) và bảng chỉ số đầy đủ.
- `chi_so/`: Toàn bộ file gốc (`history.csv`, `training_status.json`, `validation_last.json`, `validation_last.csv`, `config.json`, `grid.json`).
- `xuat_ket_qua_2d_3d.ps1`: Script chạy trên Windows (`py -3.14`) để suy luận tập Test 500 mẫu và xuất toàn bộ ảnh đối chiếu 2D, mô hình 3D (`.png`, `.obj`, `.vti`, `.gif`) vào `test_predictions/` và `report_3d/`.
