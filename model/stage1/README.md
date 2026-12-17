# Stage 1: JAC / GREIT

`build_stage1.m` chuẩn bị toán tử JAC/GREIT rồi chạy một vòng lặp chung để tái tạo dữ liệu. Từ thư mục `model/` trong MATLAB:

```matlab
addpath(fullfile(pwd,'stage1'));
data_root = fullfile(pwd, 'dataset', 'dataset_eit_2ring16_5000');
reference_root = fullfile(pwd, 'dataset', 'reference_fem');

% Dùng lại toán tử đã lưu nếu FEM, giao thức đo và lưới tương thích.
build_stage1(data_root, reference_root);

% Để tính lại toán tử từ mô hình thuận của dataset, gọi dòng sau.
% build_stage1(data_root);
```

Mỗi sample trong `dataset/dataset_eit_2ring16_5000/<split>/<sample_id>/` nhận:

- `jac_64.npy`: float32 `[64,64,64]`, XYZ, tương phản có dấu.
- `greit_64.npy`: float32 cùng lưới.
- `input_2ch.npy`: float32 `[2,64,64,64]`, JAC rồi GREIT.

Stage 2 đọc một kênh `jac_64.npy`. `generate_5000.m` tự gọi `build_stage1` với thư mục tham chiếu. Nhánh này bỏ qua các mẫu đã đủ đầu ra. Khi gọi `build_stage1(data_root)` để tính lại, hàm lấy tham số JAC/GREIT từ `eit_config.m` và xử lý lại từng mẫu. Có thể gọi `build_stage1()` để dùng đường dẫn dataset mặc định trong cấu hình.
