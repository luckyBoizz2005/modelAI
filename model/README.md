# EIT 3D — phép đo liên vòng và test nhiều kích thước

Pipeline: FEM tạo điện áp → Stage 1 JAC/GREIT → Stage 2 Residual 3D U-Net → đánh giá và xuất 3D.

Cấu hình hiện tại là [stage2/config_5000_cuda_50epochs.json](stage2/config_5000_cuda_50epochs.json). Giữ tên tệp để tương thích, nhưng nội dung đã chuyển sang **15.000 mẫu**, lưu kết quả mới trong `stage2/runs/eit_interring_15000_cuda/`.

- **864 phép đo:** 416 nội vòng + 448 điện áp giữa các điện cực thẳng hàng của hai vòng. Giữ 32 lần bơm dòng liền kề nội vòng; mỗi lần có 13 phép đo nội vòng và 14 liên vòng. Loại điện cực đang bơm dòng khỏi phép đo điện áp.
- **Train/validation:** 12.000/1.500 mẫu; kích thước tuyến tính bằng 75–100% mức lớn nhất. Giữ xác suất 10% mẫu rỗng làm đối chứng.
- **Test:** 3 hình dạng × 90 nhóm vị trí × 5 kích thước = 1.350 mẫu vật thể, cộng 150 mẫu rỗng. Mỗi nhóm giữ nguyên tâm, góc xoay và độ dẫn; scale là 40%, 55%, 70%, 85%, 100%. Thể tích lý tưởng thay đổi theo lập phương của scale.
- **Nhiễu Stage 1:** Gaussian, `sigma = relative*abs(vh) + 0.0001*max(abs(vh))`, với `relative` lấy đều trong [0.001, 0.005] cho từng mẫu ở cả ba split. Tỷ lệ tính theo điện áp nền, không theo dV. Raw mặc định vẫn sạch; JAC/GREIT nhận cùng dV nhiễu, seed cố định.
- **Learning rate:** epoch 1–15: `3e-4`; 16–30: `1e-4`; 31–40: `3e-5`; 41–50: `1e-5`. Tắt early stopping mặc định để chạy đủ lịch; vẫn chọn `best.pt` bằng Dice validation.

Kích thước cực đại theo đơn vị mô hình: chiều cao 0.48, bán kính trụ 0.17, cạnh vuông 0.30, cạnh tam giác đều 0.38. Train/validation lấy cùng scale cho chiều cao và tiết diện. Đổi các giá trị trong JSON khi chạy runner, hoặc `dataset/eit_config.m` khi gọi MATLAB trực tiếp. Runner ưu tiên giá trị JSON.

Từ thư mục `model/`, dùng Python có NumPy, SciPy, Matplotlib, Pillow và PyTorch CUDA; MATLAB cần EIDORS/Netgen đã cài:

```powershell
python -B -u -m stage2.run_5000_experiment --eidors-startup 'D:/duong-dan-eidors/startup.m'
```

Thay bằng đường dẫn EIDORS thực tế. Runner tạo FEM/toán tử mới, kiểm tra dữ liệu, train từ đầu, dự đoán test rồi xuất 3D. Không tự lấy checkpoint cũ. Có thể dùng `--config` cho cấu hình khác hoặc `--init-checkpoint` để chủ động chuyển trọng số (nhánh này giữ normalization nguồn).

Dataset mới ở `dataset/dataset_eit_2ring16_interring_15000/`. Riêng các mảng NPY 64³ của 15.000 mẫu chiếm khoảng 71 GB (66 GiB), chưa tính FEM, điện áp, checkpoint và dự đoán. Chưa có benchmark thời gian hay độ chính xác cho cấu hình mới.

Sau huấn luyện, mở `stage2/runs/eit_interring_15000_cuda/results/report_3d/index.html`: JAC, ground truth, prediction, TP/FP/FN, GIF quay theo hình dạng/kích thước, OBJ và VTI. CSV/JSON có Dice/IoU theo từng hình dạng × kích thước. Các scale dưới 75% kiểm tra tổng quát hóa ngoài khoảng train; chưa thể kết luận chúng sẽ tái tạo tốt hơn.

```powershell
python -B -m stage2.watch_progress --once
python -B -m unittest discover -s stage2/tests -v
```

`dataset/draw_eit_object.m` sinh hình học và nhãn vật thể cho bộ giải FEM. `dataset/inspect_eit_dataset.py` kiểm tra dữ liệu trước khi runner bắt đầu huấn luyện: số mẫu, giao thức đo, định dạng mảng và đầu ra Stage 1.

Xem thêm [Stage 1](stage1/README.md) và [Stage 2](stage2/README.md).
