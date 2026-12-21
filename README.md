# EIT 3D

Mô phỏng điện áp FEM, tái tạo JAC/GREIT và phân đoạn vật thể bằng Residual 3D U-Net.

Cấu hình mới: 864 phép đo nội vòng/liên vòng, 15.000 mẫu, nhiễu ở Stage 1, train/validation ưu tiên vật thể lớn và test theo 5 kích thước cho từng nhóm vật thể.

Xem [hướng dẫn chạy và thiết kế thí nghiệm](model/README.md), [Stage 1](model/stage1/README.md), [Stage 2](model/stage2/README.md).

Chạy lệnh từ thư mục `model/`. Dữ liệu mới và kết quả nằm trong `model/dataset/dataset_eit_2ring16_interring_15000/` và `model/stage2/runs/eit_interring_15000_cuda/` sau khi chạy pipeline.
