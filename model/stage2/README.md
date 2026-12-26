# Stage 2 · Residual 3D U-Net

**H_MULTI (1.344 số đo/mẫu):** xem [hướng dẫn môi trường và chạy pipeline](../README.md).

Nhận `jac_64.npy`, dự đoán nền/vật thể, dùng cross-entropy + soft Dice. Cấu hình [config_5000_cuda_50epochs.json](config_5000_cuda_50epochs.json) dùng dataset liên vòng **5.000 mẫu**, CUDA/AMP, batch 8, tối đa 50 epoch. Điều phối pipeline và kiểm tra môi trường đã gộp vào `train.py`.

Từ `model/`:

```powershell
python -B -u -m stage2.train --pipeline --eidors-startup 'D:/duong-dan-eidors/startup.m'
```

Runner tạo dữ liệu nếu cần rồi train từ đầu, fit normalization chỉ trên train. Có `training/last.pt` thì tiếp tục optimizer, RNG và LR theo epoch đã hoàn thành. Không tự nhập checkpoint cũ.

Dùng `--prepare-only` thay `--pipeline` để chỉ chuẩn bị dữ liệu; `--train-only` để train và xuất kết quả từ dataset đã có Stage 1. `--check-environment` kiểm tra môi trường. Chạy thử nhỏ bằng `--pipeline --smoke --no-animations`.

H_MULTI mặc định dùng learning rate cố định `0.0003`, tối đa 50 epoch và early stopping patience=10, theo cấu hình train hiện có khi tạo H_MULTI. Batch mặc định là 8; giảm theo VRAM của máy đích.

Có thể thêm `learning_rate_schedule` bắt đầu tại epoch 1, không phụ thuộc số lần restart; `learning_rate` phải khớp mức đầu tiên. Đặt `patience=0` để chạy đủ epoch. `best.pt` chọn theo Dice validation. Muốn đổi lịch/patience, tạo run mới.

```powershell
python -B -m stage2.train --config stage2/config_5000_cuda_50epochs.json
python -B -m stage2.train --resume stage2/runs/eit_H_MULTI_5000_cuda/training/last.pt
python -B -m stage2.watch_progress --once
```

Train/validation/test có 4.000/500/500 mẫu, cùng dùng ba scale 70%, 84%, 100%. Mỗi mẫu có vật thể chọn ngẫu nhiên một scale với xác suất bằng nhau; vị trí/góc/độ dẫn sinh độc lập. Xác suất mẫu rỗng là 10% trong từng tập. Test tách khỏi train/validation; báo cáo mẫu rỗng riêng.

```powershell
$d = 'dataset/dataset_eit_H_MULTI_5000'
$r = 'stage2/runs/eit_H_MULTI_5000_cuda'
python -B -m stage2.evaluate infer --checkpoint "$r/training/best.pt" --data-root $d --split test --device cuda:0 --output-dir "$r/results/test_predictions" --resume
python -B -m stage2.export_3d --data-root $d --prediction-root "$r/results/test_predictions" --run-dir "$r/training" --output-dir "$r/results/report_3d"
```

Mở `results/report_3d/index.html`:

- `comparison_3d.png`: JAC / ground truth / prediction / TP-FP-FN cho mỗi hình dạng × kích thước. Chọn mẫu đầu tiên theo manifest, không chọn theo điểm test; các mẫu ở ba scale có vị trí độc lập.
- GIF quay 3D, OBJ của mẫu đại diện; mọi mẫu test có VTI để mở trong ParaView. ZIP chứa báo cáo và VTI đại diện.
- `metrics_by_shape_size.csv`: số mẫu, Dice/IoU, sai số vị trí/chiều cao theo hình dạng × scale.
- `test_metrics_with_sizes.csv`: kích thước, group_id, metric từng mẫu.
- `training_curves.png`: loss, Dice, LR.

Exporter yêu cầu đủ toàn bộ test split. Cả ba scale thuộc phân phối train; không dùng test chọn checkpoint/threshold. Mask là argmax, không hậu xử lý.

Nếu mask còn nhiều nhiễu khiến GIF quay tốn thời gian, thêm `--no-animations` cho exporter để vẫn xuất ảnh 3D tĩnh, OBJ, VTI và báo cáo đầy đủ.

```powershell
python -B -m unittest discover -s stage2/tests -v
```
