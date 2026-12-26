# EIT 3D — H_MULTI, 5.000 mẫu

Pipeline: FEM → JAC/GREIT → Residual 3D U-Net → đánh giá test và xuất 3D.
Chỉnh cấu hình tại [stage2/config_5000_cuda_50epochs.json](stage2/config_5000_cuda_50epochs.json).
Mọi lệnh dưới đây chạy từ thư mục `model/`.

## Các file chính

| File | Nội dung |
|---|---|
| `dataset/eit_config.m` | Cấu hình MATLAB, quy tắc giao thức, ma trận bơm/đo và kiểm tra thứ tự điện cực |
| `dataset/generate_5000.m` | Sinh dữ liệu hoặc trích nhóm góc, sau đó gọi Stage 1 |
| `dataset/inspect_eit_dataset.py` | Kiểm tra dataset và đối chiếu độc lập giao thức MATLAB |
| `stage1/build_stage1.m` | Tạo JAC/GREIT và xác minh cache |
| `stage2/config_5000_cuda_50epochs.json` | Cấu hình chính cho dataset và huấn luyện |
| `stage2/train.py` | Kiểm tra môi trường, điều phối pipeline, train và resume |
| `stage2/requirements.txt` | Các phiên bản thư viện đã dùng khi kiểm thử |

## Dữ liệu và phép đo

- **4.000 train / 500 validation / 500 test**, cùng ba scale **70%, 84%, 100%**.
  Mẫu có vật thể chọn ngẫu nhiên một scale với xác suất bằng nhau; xác suất mẫu rỗng 10%.
- Giữ hình trụ tròn, vuông, tam giác; vị trí/góc/độ dẫn độc lập theo mẫu, seed 20300000.
  Scale áp dụng cho cả chiều cao và bán kính/cạnh, không phải tỷ lệ chia dataset.
- **32 lần bơm dòng liền kề nội vòng**, điện cực đầu +1 mA, điện cực sau −1 mA.
- Mỗi lần đo **14 cặp liên vòng ở mỗi góc 0°, 90°, 180°**: 42 × 32 = **1.344 số đo**.
  Loại mọi cặp đo chứa điện cực bơm. Không đo nội vòng trong H_MULTI.
- Điện áp từng kênh là `V_upper - V_lower`; đầu vào tái tạo là `DeltaV = vi - vh`.
  Bơm vòng trên trước, vòng dưới sau; các nhóm đo theo thứ tự 0°, 90°, 180°.

Chỉ số FEM giữ nguyên: **1–16 vòng dưới z=0.8, 17–32 vòng trên z=1.4**.
Nhãn thí nghiệm E1–E16 thuộc vòng trên; `model/electrode_map.csv` ghi ánh xạ.
`measurement_protocol.csv` dùng chỉ số FEM. Hàng đầu: bơm 17(+),18(−), đo 19−3.
Tọa độ thực được kiểm tra trước khi tạo stimulation; cả ba nhóm đo dùng chung mỗi lần giải FEM.

Nhiễu Stage 1: `sigma = relative*abs(vh) + 0.0001*max(abs(vh))`,
`relative` lấy đều trong [0.001, 0.005]. JAC/GREIT nhận cùng dV nhiễu.
Mạng vẫn nhận một kênh `jac_64.npy`, lưới 64³; kiến trúc và loss giữ nguyên.
Mặc định batch 8, LR cố định 3e-4, tối đa 50 epoch, early stopping patience=10.
Đặt `early_stopping_patience=0` nếu muốn đủ 50 epoch; chọn `best.pt` bằng validation.

## Cài môi trường

Cài Python 3.11 trở lên rồi tạo môi trường trên máy đích:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r stage2/requirements.txt
.\.venv\Scripts\python.exe -B -m stage2.train --check-environment
```

Chọn wheel `cu126`, `cu128`, `cu130` hoặc `cpu` theo máy, theo
[hướng dẫn PyTorch](https://pytorch.org/get-started/previous-versions/).
Máy chỉ có CPU dùng wheel `cpu` và thêm `--device cpu` khi kiểm tra/chạy.
Trên Linux thay `.venv/Scripts/python.exe` bằng `.venv/bin/python`.
Không sao chép `.venv` giữa máy; cài lại từ `requirements.txt`.

Sinh dữ liệu cần MATLAB và [EIDORS kèm Netgen](https://eidors3d.sourceforge.net/download.shtml).
Đưa MATLAB `bin` vào PATH và thay đường dẫn ví dụ bằng file thật:

```powershell
$env:EIDORS_STARTUP = 'D:/Apps/eidors/eidors/startup.m'
.\.venv\Scripts\python.exe -B -m stage2.train --check-environment --require-matlab
matlab -wait -batch "addpath('dataset'); check_environment;"
```

Trên Linux bỏ `-wait`. Có thể truyền `--eidors-startup` trực tiếp khi chạy pipeline.

## Chạy pipeline

Chạy thử **5 mẫu [3,1,1], 1 epoch**, mạng nhỏ base_channels=2 trước:

```powershell
.\.venv\Scripts\python.exe -B -m stage2.train --pipeline --smoke --no-animations
```

Smoke dùng dataset/run có hậu tố `_smoke`. Bước FEM/toán tử vẫn dùng hình học thật.
Sau khi smoke thành công, chạy bộ 5.000 mẫu:

```powershell
.\.venv\Scripts\python.exe -B -m stage2.train --pipeline
```

Hoặc chuẩn bị dữ liệu trên máy MATLAB, rồi sao chép project và toàn bộ dataset sang máy GPU:

```powershell
.\.venv\Scripts\python.exe -B -m stage2.train --prepare-only
.\.venv\Scripts\python.exe -B -m stage2.train --train-only
```

`--prepare-only` không yêu cầu CUDA. `--train-only` kiểm tra dữ liệu đã có đầy đủ
Stage 1, train/resume, dự đoán test và xuất báo cáo; **máy train không cần MATLAB**.
Nếu chỉ sao chép code thì cần sinh dataset trước.

GPU ít VRAM có thể thêm `--batch-size 2`. Override được ghi vào `effective_config.json`
trong thư mục kết quả; chạy lại dùng cùng lệnh. Khi thay giao thức/scale/hyperparameter,
dùng `data_root`/`output_dir` mới phù hợp, không dùng chung cache hoặc checkpoint.
Normalization chỉ fit trên train; chạy lại pipeline tiếp tục từ `last.pt` khi hợp lệ.

Muốn chỉ chạy vòng huấn luyện trên dữ liệu có sẵn, dùng `python -B -m stage2.train`
không có cờ pipeline; resume trực tiếp bằng `--resume đường/dẫn/last.pt`.
Trong chế độ trực tiếp, `--smoke` chỉ chạy một batch train/val và cần `--output-dir` riêng.

## Đầu ra và dung lượng

```text
dataset/dataset_eit_H_MULTI_5000/
  model/config.json, forward_model.mat, measurement_protocol.csv, electrode_map.csv
  model/jac_stage1.mat, greit_stage1.mat, stage1_config.json
  manifest.csv
  train|val|test/sample_XXXXXX/
    voltages_1344.csv, voltages_clean_1344.csv, measurements.mat
    binary_model.npy, ideal_model.npy, metadata.json
    jac_64.npy, greit_64.npy, input_2ch.npy
stage2/runs/eit_H_MULTI_5000_cuda/
  environment.json, status.json, logs/
  training/best.pt, last.pt, history.csv, normalization.json
  results/test_predictions/, report_3d/
```

Riêng NPY khoảng **23,59 GB (21,97 GiB)**; dự trù **30–40 GB** ban đầu cho dữ liệu
và kết quả, chưa phải giới hạn cứng. FEM/toán tử, báo cáo và môi trường cần thêm dung lượng.
Scale nhỏ không giảm kích thước file vì lưới vẫn là 64³. Thời gian train cần đo trên GPU đích.

Theo dõi bằng `python -B -m stage2.watch_progress --once`.
Báo cáo: `stage2/runs/eit_H_MULTI_5000_cuda/results/report_3d/index.html`.

## Đổi giao thức hoặc trích nhóm góc

Không cần các file experiment riêng: sửa `dataset.protocol_id` trong JSON chính
và chọn đường dẫn dataset/run tương ứng. `H_V0`, `H_D90`, `H_D180` có 448 số đo;
`H_V0_D90`, `H_V0_D180`, `H_D90_D180` có 896; `H_MULTI` có 1.344;
`BASELINE` có 864. Với `CUSTOM`, thêm `dataset.meas_offsets`, ví dụ `[0,2]`.
Góc và số đo được suy ra từ giao thức, không cần khai báo lặp lại trong JSON.

Trích điện áp từ H_MULTI mà không sinh lại hình học, trong MATLAB:

```matlab
addpath('dataset','stage1');
c = eit_config();
c.protocol_id = 'H_V0_D180';
c.subset_source = fullfile(pwd,'dataset','dataset_eit_H_MULTI_5000');
c.output_root = fullfile(pwd,'dataset','dataset_eit_H_V0_D180_5000');
generate_5000([],c);
```

Đích phải là thư mục mới. Hàm giữ mesh, sample ID, seed, nhãn và hình học từ nguồn,
chọn đúng hàng điện áp rồi **tính lại JAC/GREIT**. Sau đó cập nhật JSON theo dataset đích.
BASELINE chứa phép đo nội vòng nên cần sinh lại điện áp, không trích được từ H_MULTI.
Để dùng cùng mesh khi sinh lại, đặt `c.reference_model` tới `model/forward_model.mat` nguồn.
Giữ cùng split giữa các phương thức đo; không chia phiên bản của cùng vật thể sang tập khác.

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s stage2/tests -v
matlab -wait -batch "results=runtests('dataset/tests'); assertSuccess(results);"
```

Kiểm thử bao gồm dấu/số lượng kênh, loại điện cực bơm, thứ tự vòng, trích nhóm góc,
CLI và train/checkpoint/inference trên mảng giả lập. Chúng không thay thế smoke
FEM/JAC/GREIT thật hoặc benchmark CUDA trên máy đích.

Xem thêm [Stage 1](stage1/README.md) và [Stage 2](stage2/README.md).
