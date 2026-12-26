# Stage 1: JAC / GREIT có nhiễu điện áp

**H_MULTI (1.344 số đo/mẫu):** xem [hướng dẫn môi trường và chạy pipeline](../README.md).

`build_stage1.m` lấy FEM, giao thức đo, lưới và tham số tái tạo từ `model/forward_model.mat` của dataset. Số phép đo suy ra từ điện áp nền; H_MULTI có 1.344 số đo, các biến thể có 448/896 và BASELINE có 864.

Từ thư mục `model/` trong MATLAB:

```matlab
addpath('dataset','stage1');
c = eit_config();
c.eidors_startup = 'D:/duong-dan-eidors/startup.m';
generate_5000([], c);
% Hoặc tiếp tục Stage 1 của dataset đã có:
build_stage1(c.output_root);
```

Tên hàm `generate_5000` giữ tương thích; số mẫu lấy từ `c.split_counts` (mặc định [4000,500,500]). Cả ba tập chọn kích thước từ `c.size_scales=[0.70,0.84,1.0]`, giữ xác suất 10% mẫu rỗng. Đặt `c.build_stage1=false` để chỉ sinh raw. Ví dụ thử nghiệm nhỏ: `c.split_counts=[12,3,3]; c.output_root=fullfile(pwd,'dataset','dataset_smoke');`. Mẫu nhỏ không đảm bảo đủ mọi hình dạng/kích thước.

Hàm cục bộ `stage1_noisy_voltage` trong `build_stage1.m` thêm nhiễu Gaussian vào vector `dV` đã đọc từ `measurements.mat`. JAC và GREIT dùng chung vector này. `relative` lấy đều trong `stage1_noise_relative_range`. Độ lệch chuẩn mỗi phép đo là `relative*abs(vh) + stage1_noise_floor_fraction*max(abs(vh))`. Seed bằng seed mẫu cộng `stage1_noise_seed_offset`. Stage 1 sinh nhiễu một lần cho mỗi mẫu ở cả train, validation và test. `stage1_noise.json` lưu mức nhiễu và seed.

Mỗi mẫu nhận `jac_64.npy`, `greit_64.npy` (float32 XYZ 64³), và `input_2ch.npy` (JAC rồi GREIT). Stage 2 mặc định dùng JAC.

Toán tử chỉ được dùng lại khi FEM, điện cực, thứ tự đo, điện áp nền, lưới và tham số JAC/GREIT khớp. `build_stage1(data_root,reference_root)` dùng toán tử ngoài; mặc định tự tiếp tục toán tử trong dataset. Chỉ bỏ qua mẫu đủ đầu ra và có marker nhiễu phù hợp. Đổi thiết kế/tham số nên dùng dataset mới.

Khi chạy tiếp raw, generator giữ nguyên FEM đã lưu và kiểm tra cả `size_scales`. Mỗi vật thể được sinh độc lập và phải đạt ngưỡng phần tử FEM/voxel. Bộ sinh và bộ kiểm tra vẫn hỗ trợ dữ liệu cũ dùng chính sách `large_train_multiscale_test` khi truyền đầy đủ cấu hình cũ.

Kiểm tra hình học trên lưới giả lập (không cần EIDORS), từ `model/`: `results=runtests('dataset/tests'); assertSuccess(results);`.
