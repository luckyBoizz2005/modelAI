# EIT 3D

Dự án mô phỏng điện áp bằng FEM, tái tạo ảnh JAC/GREIT và phân đoạn vật thể bằng Residual 3D U-Net.

| Thư mục | Nội dung |
|---|---|
| [dataset](dataset/README_VI.md) | Bộ 5.000 mẫu, mô hình FEM tham chiếu và mã tạo dữ liệu |
| [stage1](stage1/README.md) | Tái tạo JAC/GREIT trên lưới XYZ |
| [stage2](stage2/README.md) | Huấn luyện CUDA, dự đoán, đánh giá và xuất 3D |
| `stage2/runs/eit_5000_cuda/` | Đợt chạy hiện tại. Thư mục con gồm `initialization/`, `logs/`, `training/` và `results/` |
| `stage2/runs/archive/` | Checkpoint, lịch sử và báo cáo các đợt cũ đã lưu |
| `logs/legacy/` | Log MATLAB và kiểm tra dữ liệu của lần chạy ban đầu |

Bộ dữ liệu hiện tại nằm tại `dataset/dataset_eit_2ring16_5000/`. Manifest cố định 4.000 train, 500 validation và 500 test. `dataset/reference_fem/` chứa bốn tệp MAT dùng để tái tạo bộ này.

Từ thư mục `model/`, chạy pipeline bằng lệnh sau. Khi có `last.pt`, pipeline nạp lại checkpoint để tiếp tục.

```powershell
python -B -u -m stage2.run_5000_experiment --eidors-startup 'D:/App/MATLAB/eidors/eidors-v3.12-ng/eidors/startup.m'
```

Xem trạng thái tại `stage2/runs/eit_5000_cuda/status.json` và tiến độ batch tại `training/progress.json` trong cùng run. `test.py` ở gốc là mã motion estimation độc lập với EIT.
