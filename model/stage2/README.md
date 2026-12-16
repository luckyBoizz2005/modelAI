# Stage 2 · Residual 3D U-Net

Stage 2 đọc `jac_64.npy` và `binary_model.npy` từ bộ 5.000 mẫu. Mô hình nhận một kênh JAC và dự đoán hai lớp, nền và vật thể. Hàm loss kết hợp cross-entropy và soft Dice của vật thể.

## Huấn luyện và tiếp tục

Từ thư mục `model/`:

```powershell
python -B -u -m stage2.run_5000_experiment --eidors-startup 'D:/App/MATLAB/eidors/eidors-v3.12-ng/eidors/startup.m'
```

Cấu hình `config_5000_cuda_50epochs.json` dùng CUDA, AMP, batch size 2, tối đa 50 epoch và patience 10 theo Dice validation. Lượt đầu lấy trọng số và thống kê chuẩn hóa từ checkpoint nguồn epoch 46 đã lưu trong `runs/eit_5000_cuda/initialization/`. Optimizer của đợt 5.000 mẫu được khởi tạo riêng và lưu trong `training/last.pt` sau mỗi epoch.

- `status.json` ghi trạng thái của toàn pipeline.
- `logs/training.log` ghi tiến độ, điểm số và lỗi nếu có.
- `training/progress.json` ghi epoch, batch và số mẫu đã xử lý.
- `training/best.pt` lưu checkpoint có Dice validation tốt nhất.
- `results/test_predictions/` và `results/report_3d/` chứa đầu ra sau khi huấn luyện kết thúc.

Để xuất trang theo dõi từ trạng thái đã lưu:

```powershell
python -B -m stage2.watch_progress --once
```

## Dự đoán và đánh giá

```powershell
$d = 'dataset/dataset_eit_2ring16_5000'
$r = 'stage2/runs/eit_5000_cuda'
python -B -m stage2.evaluate infer --checkpoint "$r/training/best.pt" --data-root $d --split test --device cuda:0 --output-dir "$r/results/test_predictions" --resume
python -B -m stage2.export_3d --data-root $d --prediction-root "$r/results/test_predictions" --run-dir "$r/training" --output-dir "$r/results/report_3d"
```

`evaluate.py infer` tính Dice, IoU, precision, recall, sai số tâm và sai số chiều cao Z theo từng mẫu. Kết quả tổng hợp là trung bình theo mẫu. Dice và IoU của hai mặt nạ rỗng đều bằng 1. Khoảng cách tâm chỉ có giá trị khi cả hai mặt nạ chứa vật thể.

`evaluate.py analyze` tính thêm sai số thể tích, khoảng cách bề mặt và HD95. Công cụ dùng dự đoán lưu trong hai thư mục `val_predictions/` và `test_predictions/` thuộc thư mục đánh giá. Ngưỡng xác suất được chọn trên validation trước khi áp dụng lên test. Xem các tham số bằng `python -B -m stage2.evaluate analyze --help`.

```powershell
python -B -m unittest discover -s stage2/tests
```
