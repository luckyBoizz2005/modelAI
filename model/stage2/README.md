# Stage 2 · Residual 3D U-Net

Nhận `jac_64.npy`, dự đoán nền/vật thể, dùng cross-entropy + soft Dice. Cấu hình [config_5000_cuda_50epochs.json](config_5000_cuda_50epochs.json) hiện dùng dataset liên vòng **15.000 mẫu**, CUDA/AMP, batch 2, 50 epoch. Tên cấu hình/runner giữ tương thích.

Từ `model/`:

```powershell
python -B -u -m stage2.run_5000_experiment --eidors-startup 'D:/duong-dan-eidors/startup.m'
```

Runner tạo dữ liệu nếu cần rồi train từ đầu, fit normalization chỉ trên train. Có `training/last.pt` thì tiếp tục optimizer, RNG và LR theo epoch đã hoàn thành. Không tự nhập checkpoint cũ.

| Epoch | Learning rate |
|---|---:|
| 1–15 | 0.0003 |
| 16–30 | 0.0001 |
| 31–40 | 0.00003 |
| 41–50 | 0.00001 |

`learning_rate_schedule` bắt đầu tại epoch 1, không phụ thuộc số lần restart. `learning_rate` phải khớp mức đầu tiên. Checkpoint cũ thiếu lịch vẫn dùng LR cố định. Early stopping mặc định tắt (`patience=0`) để chạy đủ lịch; `best.pt` vẫn chọn theo Dice validation. Muốn đổi lịch/patience, tạo run mới.

```powershell
python -B -m stage2.train --config stage2/config_5000_cuda_50epochs.json
python -B -m stage2.train --resume stage2/runs/eit_interring_15000_cuda/training/last.pt
python -B -m stage2.watch_progress --once
```

Train/validation tập trung kích thước 75–100%. Test có 90 nhóm mỗi hình dạng, mỗi nhóm 5 scale (40/55/70/85/100%) giữ cùng tâm/góc/độ dẫn; cộng 150 mẫu rỗng. Test tách khỏi train/validation; báo cáo mẫu rỗng riêng.

```powershell
$d = 'dataset/dataset_eit_2ring16_interring_15000'
$r = 'stage2/runs/eit_interring_15000_cuda'
python -B -m stage2.evaluate infer --checkpoint "$r/training/best.pt" --data-root $d --split test --device cuda:0 --output-dir "$r/results/test_predictions" --resume
python -B -m stage2.export_3d --data-root $d --prediction-root "$r/results/test_predictions" --run-dir "$r/training" --output-dir "$r/results/report_3d"
```

Mở `results/report_3d/index.html`:

- `comparison_3d.png`: JAC / ground truth / prediction / TP-FP-FN cho mỗi hình dạng × kích thước. Chọn mẫu đầu tiên theo manifest, không chọn theo điểm test; với dataset mới là cùng nhóm vị trí đầu tiên ở cả 5 scale.
- GIF quay 3D, OBJ của mẫu đại diện; mọi mẫu test có VTI để mở trong ParaView. ZIP chứa báo cáo và VTI đại diện.
- `metrics_by_shape_size.csv`: số mẫu, Dice/IoU, sai số vị trí/chiều cao theo hình dạng × scale.
- `test_metrics_with_sizes.csv`: kích thước, group_id, metric từng mẫu.
- `training_curves.png`: loss, Dice, LR.

Exporter yêu cầu đủ toàn bộ test split. Scale <75% đo khả năng tổng quát hóa ngoài khoảng train; không dùng test chọn checkpoint/threshold. Mask là argmax, không hậu xử lý.

Nếu mask còn nhiều nhiễu khiến GIF quay tốn thời gian, thêm `--no-animations` cho exporter để vẫn xuất ảnh 3D tĩnh, OBJ, VTI và báo cáo đầy đủ.

```powershell
python -B -m unittest discover -s stage2/tests -v
```
