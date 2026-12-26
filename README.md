# EIT 3D

**H_MULTI (1.344 số đo/mẫu):** xem [hướng dẫn môi trường và chạy pipeline](model/README.md).

Mô phỏng điện áp FEM, tái tạo JAC/GREIT và phân đoạn vật thể bằng Residual 3D U-Net.

Cấu hình H_MULTI: 32 lần bơm nội vòng, đo liên vòng ở 0°, 90°, 180°; 5.000 mẫu (4.000 train / 500 validation / 500 test), nhiễu ở Stage 1. Cả ba tập dùng ba kích thước vật thể 70%, 84%, 100%, với xác suất 10% mẫu rỗng.

Xem [hướng dẫn chạy và thiết kế thí nghiệm](model/README.md), [Stage 1](model/stage1/README.md), [Stage 2](model/stage2/README.md).

Chạy lệnh từ thư mục `model/`. Dữ liệu mới và kết quả nằm trong `model/dataset/dataset_eit_H_MULTI_5000/` và `model/stage2/runs/eit_H_MULTI_5000_cuda/` sau khi chạy pipeline.
