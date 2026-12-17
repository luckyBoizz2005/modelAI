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

`dataset/generate_5000.m` chứa cả phần thiết lập lần chạy và hàm sinh dữ liệu thô. Sửa `dataset/eit_config.m` để đổi mặc định. Để thử cấu hình riêng, chạy từ `model/` trong MATLAB và chọn một thư mục đầu ra mới.

```matlab
addpath('dataset');
c = eit_config();
c.output_root = fullfile(pwd, 'dataset', 'dataset_eit_thu');
c.split_counts = [8, 1, 1];
generate_5000([], c);
```

Nếu đổi hình học, điện cực hoặc lưới, đặt `c.reference_model = []` để sinh FEM và dữ liệu thô mới, rồi gọi `build_stage1(c.output_root)` để tính lại toán tử và tái tạo ảnh.

Kiểm tra dữ liệu và xuất ảnh xem trước từ thư mục `model/`.

```powershell
python -B dataset/inspect_eit_dataset.py dataset/dataset_eit_thu --require-stage1 --preview --preview-3d --fraction 0.4
```

`--preview` xuất `preview.png`. `--preview-3d` xuất `preview_3d.png` và `preview_3d_settings.json`. `--fraction` chỉnh ngưỡng hiển thị JAC/GREIT trong ảnh 3D. Với bộ chỉ có dữ liệu thô, bỏ `--require-stage1` để xem nhãn và hình học.

Từ thư mục `model/`, chạy pipeline bằng lệnh sau. Khi có `last.pt`, pipeline nạp lại checkpoint để tiếp tục.

```powershell
python -B -u -m stage2.run_5000_experiment --eidors-startup 'D:/App/MATLAB/eidors/eidors-v3.12-ng/eidors/startup.m'
```

Xem trạng thái tại `stage2/runs/eit_5000_cuda/status.json` và tiến độ batch tại `training/progress.json` trong cùng run. `test.py` ở gốc là mã motion estimation độc lập với EIT.
