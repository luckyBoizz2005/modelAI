# Stage 1: JAC / GREIT

`build_stage1.m` đọc cấu hình, hàm ghi NPY và dữ liệu từ `../dataset/`.
Thuật toán JAC Gaussian-prior, GREIT3D, protocol và tham số vật lý được giữ nguyên.

Từ thư mục gốc project trong MATLAB:

```matlab
addpath(fullfile(pwd,'stage1'));
build_stage1;
```

Mỗi sample trong `dataset/dataset_eit_2ring16_5000/<split>/<sample_id>/` nhận:

- `jac_64.npy`: float32 `[64,64,64]`, XYZ, tương phản có dấu.
- `greit_64.npy`: float32 cùng lưới.
- `input_2ch.npy`: float32 `[2,64,64,64]`, JAC rồi GREIT.

Stage 2 đọc một kênh `jac_64.npy`. `generate_5000.m` dùng `apply_stage1_cached.m`
để áp dụng các toán tử trong `dataset/reference_fem/model/` sau khi kiểm tra mesh,
giao thức đo và lưới XYZ. Dùng `build_stage1` khi cần tính lại toán tử từ mô hình thuận.
