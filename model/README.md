# EIT 3D — Nhánh 1 bước (`STEP5_32`, 928 điện áp → 64³)

Nhánh `another-model` chứa sẵn gói dữ liệu 1 bước `dataset/dataset_eit_STEP5_5000_1stage.tar.gz` (5.000 mẫu: 4.000 train / 500 val / 500 test, mỗi mẫu gồm `voltages_928.csv`, `binary_model.npy`, `metadata.json` cùng `manifest.csv` và `model/`) và mã nguồn Stage 2 hỗ trợ đầu vào 928 chiều để dễ dàng thử nghiệm kiến trúc 1 bước khác trên máy khác.

## 1. Giải nén dữ liệu trên máy mới

Chạy từ thư mục `model/`:

```bash
tar -xzf dataset/dataset_eit_STEP5_5000_1stage.tar.gz -C dataset
```

Sau khi giải nén sẽ có thư mục `dataset/dataset_eit_STEP5_5000/` đầy đủ để train ngay.

## 2. Chạy huấn luyện

```bash
python -B -m stage2.train --config stage2/config_5000_cuda_50epochs.json
```

- Đổi kiến trúc mạng 1 bước tại `stage2/model.py` (`VoltageToVolume` hoặc thêm loại mới vào `build_model`).
- Cấu hình GPU/auto: `stage2/config_5000_cuda_50epochs.json` (`batch_size=8`, `device=auto`).
- Cấu hình CPU: `stage2/config_step5_5000_direct.json` (`batch_size=2`).

## 3. Giao thức thống nhất

Toàn bộ giao thức (`STEP5_32`, `H_*`, `BASELINE`, `CUSTOM`) nằm trong một hàm duy nhất tại `dataset/eit_protocol.m` (được gọi từ `dataset/eit_config.m`).
