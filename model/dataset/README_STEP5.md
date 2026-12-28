# Dataset EIT 32 kênh — bước 5

Bộ dữ liệu mới được sinh riêng tại `dataset_eit_STEP5_5000/`: 4.000 train, 500 validation, 500 test; mỗi mẫu có 928 điện áp và nhãn FEM 64³. Không sửa hoặc ghi đè dataset H_MULTI.

## Hình học và ánh xạ

- Quy ước cho bộ mới: **1 đơn vị chiều dài mô hình = 10 cm**, nên chiều cao bể 2,0 là 20 cm và hai đai tại z = 0,7 và 1,3 là 7 cm và 13 cm. Bán kính bể kế thừa 0,5 đơn vị, tương ứng giả định **5 cm**, vì đề bài chưa nêu bán kính thực.
- Theo xác nhận của người dùng, hai danh sách kênh dưới đây là thứ tự liên tiếp quanh chu vi, cùng gốc góc và cùng chiều cho hai đai; mỗi vị trí ở đai trên thẳng hàng với vị trí cùng thứ tự ở đai dưới.
- Đai dưới: `1,4,5,8,9,12,13,16,17,20,21,24,25,28,29,32`.
- Đai trên: `2,3,6,7,10,11,14,15,18,19,22,23,26,27,30,31`.
- FEM đánh số đai dưới 1–16, đai trên 17–32. File `model/electrode_map.csv` ánh xạ chỉ số FEM sang số kênh trong cột `experiment_electrode`.
- Hình dạng, scale, seed, phân chia và các tham số còn lại kế thừa cấu hình hiện tại. Do độ cao điện cực và lưới FEM thay đổi, không mặc định hai dataset có cùng mesh hoặc nhãn voxel giống hệt.

## Bơm và đo

Với `n` từ 1 đến 32, bơm +1 mA vào kênh n và −1 mA tại kênh n+5. Số kênh quay vòng modulo 32, ví dụ 30+5 → 3. Với mỗi n, lần lượt xét m từ 1 đến 32 và đo `V(m) − V(m+5)`, bỏ m = n−5, n, n+5 theo modulo 32. Còn 29 phép đo cho mỗi lần bơm: 32 × 29 = 928 hàng.

928 hàng gồm 464 cặp hoán đổi vai trò bơm–đo theo đối ứng; điều này không tự chứng minh 464 giá trị độc lập thống kê. Độ chênh điện áp được tính `vi − vh` và không cộng nhiễu khi sinh FEM theo cấu hình hiện tại.

`model/measurement_protocol.csv` ghi đồng thời số kênh thực và chỉ số FEM cho cả cặp bơm và cặp đo. `voltages_928.csv` là đầu vào điện áp; `binary_model.npy` là nhãn. Code mạng một bước hiện có dùng đầu vào 1.344 chiều nên **không thể train trực tiếp** bộ 928 chiều cho đến khi sửa và kiểm thử kiến trúc/cấu hình riêng.

Sinh thử 5 mẫu hoặc toàn bộ dữ liệu từ `model/` bằng MATLAB:

```matlab
addpath('dataset');
generate_step5_5000('D:/eidors-v3.12-ng/eidors-v3.12-ng/eidors/startup.m', true); % smoke
generate_step5_5000('D:/eidors-v3.12-ng/eidors-v3.12-ng/eidors/startup.m', false); % 5000
```

Kiểm tra bộ dữ liệu: `python dataset/inspect_eit_dataset.py dataset/dataset_eit_STEP5_5000`. Không dùng `--require-stage1`: quy trình này chỉ sinh dữ liệu FEM raw.
