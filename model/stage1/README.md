# Stage 1: JAC / GREIT có nhiễu điện áp

`build_stage1.m` lấy FEM, giao thức đo, lưới và tham số tái tạo từ `model/forward_model.mat` của dataset. Số phép đo suy ra từ điện áp nền; hỗ trợ 416 phép đo nội vòng và 864 phép đo của cấu hình liên vòng mới.

Từ thư mục `model/` trong MATLAB:

```matlab
addpath('dataset','stage1');
c = eit_config();
c.eidors_startup = 'D:/duong-dan-eidors/startup.m';
generate_5000([], c);
% Hoặc tiếp tục Stage 1 của dataset đã có:
build_stage1(c.output_root);
```

Tên hàm `generate_5000` giữ tương thích; số mẫu lấy từ `c.split_counts` (mặc định [12000,1500,1500]). Đặt `c.build_stage1=false` để chỉ sinh raw. Một thử nghiệm nhỏ vẫn cần đủ nhóm test, ví dụ `c.split_counts=[12,3,15]; c.test_groups_per_shape=1; c.output_root=fullfile(pwd,'dataset','dataset_smoke');`.

Hàm cục bộ `stage1_noisy_voltage` trong `build_stage1.m` thêm nhiễu Gaussian vào vector `dV` đã đọc từ `measurements.mat`. JAC và GREIT dùng chung vector này. `relative` lấy đều trong `stage1_noise_relative_range`. Độ lệch chuẩn mỗi phép đo là `relative*abs(vh) + stage1_noise_floor_fraction*max(abs(vh))`. Seed bằng seed mẫu cộng `stage1_noise_seed_offset`. Stage 1 sinh nhiễu một lần cho mỗi mẫu ở cả train, validation và test. `stage1_noise.json` lưu mức nhiễu và seed.

Mỗi mẫu nhận `jac_64.npy`, `greit_64.npy` (float32 XYZ 64³), và `input_2ch.npy` (JAC rồi GREIT). Stage 2 mặc định dùng JAC.

Toán tử chỉ được dùng lại khi FEM, điện cực, thứ tự đo, điện áp nền, lưới và tham số JAC/GREIT khớp. `build_stage1(data_root,reference_root)` dùng toán tử ngoài; mặc định tự tiếp tục toán tử trong dataset. Chỉ bỏ qua mẫu đủ đầu ra và có marker nhiễu phù hợp. Đổi thiết kế/tham số nên dùng dataset mới.

Khi chạy tiếp raw, generator giữ nguyên FEM đã lưu. Các mẫu test cùng `group_id` giữ cùng hình dạng, tâm, góc và độ dẫn; chỉ đổi scale. Kích thước nhỏ nhất phải đạt ngưỡng phần tử FEM/voxel trước khi chấp nhận cả nhóm.
