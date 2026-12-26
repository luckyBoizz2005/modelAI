"""Refresh progress.html independently without interrupting the running EIT job."""
"Bảng thông báo progress"
import argparse
import csv
import html
import json
import math
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .file_io import atomic_output


def read_json_if_present(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def read_history(run_dir):
    try:
        with (Path(run_dir) / "history.csv").open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    except OSError:
        return []


def number(value, decimals=0):
    try:
        value = float(value)
        if not math.isfinite(value):
            return "—"
        return f"{value:,.{decimals}f}"
    except (TypeError, ValueError):
        return "—"


def learning_curve(history):
    series = []
    maximum = max([int(row["epoch"]) for row in history] + [1])
    for split, color in (("train", "#147bb5"), ("val", "#d16c16")):
        points = []
        for row in history:
            try:
                score = float(row[f"{split}_dice"])
                if math.isfinite(score):
                    points.append(f"{48 + int(row['epoch']) / maximum * 700:.1f},{214 - score * 180:.1f}")
            except (ValueError, KeyError):
                continue
        if points:
            series.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2.5"/>')
    if not series:
        return '<p class="muted">Biểu đồ xuất hiện sau epoch đầu tiên của run mới.</p>'
    return ('<svg viewBox="0 0 800 255" role="img" aria-label="Dice train và validation theo epoch">'
            '<path d="M48 24 V214 H760" fill="none" stroke="#aebcca"/>'
            '<text x="12" y="36">1.0</text><text x="12" y="217">0.0</text>'
            '<text x="360" y="246">Epoch của run mới</text>' + "".join(series) + '</svg>'
            '<p class="muted">Xanh: train Dice (đo trong lúc cập nhật weights). Cam: validation Dice.</p>')


def render_dashboard(state, run_dir, history=None):
    run_dir = Path(run_dir)
    history = read_history(run_dir) if history is None else history
    training = read_json_if_present(run_dir / "training_status.json") or state.get("training_status", {})
    progress = read_json_if_present(run_dir / "progress.json") or state.get("training_progress", {})
    stopping = training.get("early_stopping", {}) or progress.get("early_stopping", {})
    phase = state.get("phase", "preflight")
    if phase == "generation":
        phase = "generation_and_stage1"
    phases = ["preflight", "generation_and_stage1", "dataset_validation", "training", "test_inference", "export_3d", "complete"]
    rank = phases.index(phase) if phase in phases else 0
    labels = {"preflight": "Kiểm tra điều kiện chạy", "generation_and_stage1": "Tạo dữ liệu và dựng JAC/GREIT",
              "dataset_validation": "Kiểm tra toàn bộ dataset", "training": "Huấn luyện mô hình",
              "test_inference": "Đánh giá test", "export_3d": "Xuất báo cáo 3D", "complete": "Hoàn tất"}
    target = int(state.get("requested_new_samples", 5000))
    maximum = int(training.get("maximum_epochs", progress.get("epochs", state.get("maximum_new_epochs", 50))))
    patience = int(stopping.get("patience", state.get("early_stopping_patience", 10)))
    completed = int(training.get("completed_epochs", history[-1]["epoch"] if history else 0))
    raw = min(int(state.get("raw_samples", 0)), target)
    stage1 = min(int(state.get("stage1_samples", 0)), target)
    if rank > phases.index("generation_and_stage1"):
        raw = stage1 = target
    test_target = int(state.get("splits", {}).get("test", 500))
    predictions = run_dir.parent / "results/test_predictions"
    test_summary = read_json_if_present(predictions / "summary.json")
    test_done = int(test_summary.get("inferred_samples", 0))
    if not test_done and predictions.is_dir():
        test_done = sum(1 for _ in predictions.glob("*/prediction_info.json"))

    def row(title, done, total, status):
        percent = min(100, 100 * done / total) if total else 0
        return (f'<tr><td>{html.escape(title)}</td><td>{number(done)} / {number(total)}</td>'
                f'<td><progress value="{done}" max="{total}"></progress> {percent:.1f}%</td>'
                f'<td>{html.escape(status)}</td></tr>')

    train_state = "Dừng sớm" if training.get("state") == "early_stopped" else (
        "Hoàn tất" if training.get("state") == "complete" else "Gián đoạn" if state.get("state") == "failed"
        else "Đang train" if phase == "training" else "Chờ dữ liệu")
    rows = [row("Mô phỏng FEM", raw, target, "Hoàn tất" if raw == target else "Đang tạo"),
            row("Dựng JAC/GREIT", stage1, target, "Hoàn tất" if stage1 == target else "Đang xử lý" if raw == target else "Chờ FEM"),
            row("Kiểm tra dataset", int(rank > 2), 1, "Hoàn tất" if rank > 2 else "Đang kiểm tra" if rank == 2 else "Đang chờ"),
            row("Epoch đã hoàn tất", completed, maximum, train_state),
            row("Inference test", test_done, test_target, "Hoàn tất" if test_done == test_target else "Đang chạy" if phase == "test_inference" else "Đang chờ"),
            row("Báo cáo 3D", int(state.get("state") == "complete"), 1, "Hoàn tất" if state.get("state") == "complete" else "Đang xuất" if phase == "export_3d" else "Đang chờ")]
    batch = f"{number(progress.get('batch'))} / {number(progress.get('batches'))}" if phase == "training" else "—"
    best = training.get("best_validation_dice", stopping.get("best_score"))
    best = best if best is not None and best >= 0 else None
    last = history[-1] if history else {}
    config = read_json_if_present(run_dir / "config.json")
    metrics = ("loss", "dice", "iou", "precision", "recall")
    epoch_rows = "".join(
        f"<tr><td>{label}</td>"
        + "".join(f"<td>{number(last.get(f'{split}_{metric}'), 4)}</td>" for metric in metrics)
        + "</tr>"
        for split, label in (("train", "Train"), ("val", "Validation"))
    )
    learning_rate = last.get("learning_rate")
    if learning_rate is None and phase == "training":
        learning_rate = config.get("learning_rate", state.get("learning_rate"))
    progress_phase = {"train": "Train", "val": "Validation", "initial_validation": "Validation ban đầu"}
    current_phase = progress_phase.get(progress.get("phase"), "—") if phase == "training" else "—"
    running_loss = progress.get("loss_running") if phase == "training" else None
    checkpoint = run_dir / "last.pt"
    tz = timezone(timedelta(hours=7))
    checkpoint_time = (datetime.fromtimestamp(checkpoint.stat().st_mtime, tz).strftime("%d/%m/%Y %H:%M:%S")
                       if checkpoint.is_file() else "Chưa có checkpoint của run mới")
    updated = str(state.get("updated_utc", ""))
    try:
        human_time = datetime.fromisoformat(updated).astimezone(tz).strftime("%d/%m/%Y %H:%M:%S")
    except ValueError:
        human_time = "Chưa có cập nhật"
    errors = f'<p class="warning">Job báo lỗi: {html.escape(str(state["error"]))}</p>' if state.get("error") else ""
    raw_json = html.escape(json.dumps(state, ensure_ascii=False, indent=2))
    title = labels.get(phase, phase)
    job_state_json = json.dumps(str(state.get("state", "unknown"))).replace("<", "\\u003c")
    return f'''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="20"><title>Tiến độ train EIT</title>
<style>body{{font:16px/1.6 system-ui;max-width:1200px;margin:26px auto;padding:0 22px;color:#17283a;background:#f7f9fc}}
h1{{margin-bottom:4px}}.muted{{color:#586b7e;font-size:14px}}section,.notice{{background:white;padding:20px;margin:20px 0;border:1px solid #dce4ed;border-radius:10px}}
.notice{{border-left:5px solid #c27a19;background:#fff9eb}}table{{border-collapse:collapse;width:100%}}td,th{{padding:11px;text-align:left;border-bottom:1px solid #e1e7ed}}
progress{{width:130px;height:12px;accent-color:#147bb5}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}}
.card{{background:#edf3fa;padding:14px;border-radius:8px}}.value{{font-size:24px;font-weight:650}}svg{{width:100%;max-height:300px}}svg text{{font-size:13px;fill:#586b7e}}
a{{color:#12669e}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}.warning{{color:#a62724;white-space:pre-wrap}}.scroll{{overflow-x:auto}}</style>
<h1>Theo dõi huấn luyện EIT</h1><p class="muted">{number(target)} mẫu</p>
<div class="notice"><b>Job đang chạy trên máy cá nhân này.</b> Đóng IDE/chat vẫn có thể tiếp tục khi máy hoạt động.
<b>Tắt nguồn hoặc sleep sẽ dừng tính toán.</b> Muốn train liên tục khi máy cá nhân tắt cần chuyển job sang máy chủ/cloud luôn bật;
hiện chưa có máy chủ cloud được cấu hình. Resume từ checkpoint sau khi bật lại không phải train trong lúc máy tắt.</div>
<section><h2>{html.escape(title)}</h2><p>Trạng thái: <b>{html.escape(str(state.get('state', 'unknown')))}</b> ·
Cập nhật: {human_time} (UTC+7) · <span id="heartbeat" data-updated="{html.escape(updated)}">Đang kiểm tra độ mới…</span></p>{errors}
<div class="scroll"><table><thead><tr><th>Công đoạn</th><th>Đã hoàn tất / tối đa</th><th>Tiến độ</th><th>Tình trạng</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div></section>
<section><h2>Huấn luyện và early stopping</h2><div class="cards">
<div class="card">Epoch hiện tại<div class="value">{number(progress.get('epoch')) if phase == 'training' else '—'}</div></div>
<div class="card">Batch của giai đoạn<div class="value">{batch}</div></div>
<div class="card">Loss tạm tính · {current_phase}<div class="value">{number(running_loss, 4)}</div></div>
<div class="card">Validation Dice tốt nhất<div class="value">{number(best, 4)}</div></div>
<div class="card">Epoch không cải thiện<div class="value">{f"{number(stopping.get('bad_epochs', 0))} / {patience}" if patience else "Tắt dừng sớm"}</div></div></div>
<p>Epoch có số liệu gần nhất <b>{number(last.get('epoch'))}</b> · Learning rate đã ghi <b>{html.escape(str(learning_rate)) if learning_rate is not None else '—'}</b></p>
<div class="scroll"><table><tr><th>Tập</th><th>Loss</th><th>Dice</th><th>IoU</th><th>Precision</th><th>Recall</th></tr>
{epoch_rows}</table></div>
<p>Checkpoint run mới: {checkpoint_time} (UTC+7). Nếu mất điện giữa epoch, phần epoch chưa lưu sẽ cần chạy lại.</p>
{learning_curve(history)}</section><section><h2>Log và kết quả</h2><p><a href="logs/generation.log">FEM / JAC / GREIT</a> ·
<a href="logs/training.log">Log train</a> · <a href="status.json">Trạng thái gốc</a> ·
<a href="training/history.csv">Lịch sử CSV</a> ·
<a href="results/report_3d/index.html">Báo cáo 3D khi hoàn tất</a></p>
<details><summary>Chi tiết kỹ thuật</summary><pre>{raw_json}</pre></details></section>
<p class="muted">Trang tự tải lại mỗi 20 giây. Bảng theo dõi không thay thế máy chạy training và không chứng minh job đang chạy trên cloud.</p>
<script>const e=document.getElementById('heartbeat');const jobState={job_state_json};function tick(){{
if(jobState==='complete'){{e.textContent='Job đã hoàn tất';return;}}if(jobState==='failed'){{e.textContent='Job đã dừng do lỗi';return;}}
const t=Date.parse(e.dataset.updated);const age=(Date.now()-t)/1000;
if(!Number.isFinite(age)){{e.textContent='Chưa có heartbeat';return;}}
if(age>90){{e.textContent='Tiến độ đã cũ: '+Math.round(age)+' giây chưa cập nhật; kiểm tra tiến trình/máy';e.style.color='#a62724';}}
else{{e.textContent='Cập nhật gần nhất '+Math.max(0,Math.round(age))+' giây trước';e.style.color='#276c44';}}}}tick();setInterval(tick,1000);</script></html>'''


def write_dashboard(job_dir, run_dir):
    job_dir = Path(job_dir)
    state = read_json_if_present(job_dir / "status.json")
    if not state:
        return False
    generation = read_json_if_present(job_dir / "generation_config.json")
    if "split_counts" in generation:
        splits = dict(zip(("train", "val", "test"), generation["split_counts"]))
        state.setdefault("splits", splits)
        state.setdefault("requested_new_samples", sum(splits.values()))
    log_path = job_dir / "logs/generation.log"
    if state.get("phase") == "generation" and log_path.is_file():
        # Đọc phần cuối log, tránh quét lại hàng nghìn thư mục mẫu mỗi lần cập nhật.
        with log_path.open("rb") as log:
            log.seek(max(0, log.seek(0, os.SEEK_END) - 32768))
            tail = log.read().decode("utf-8", errors="replace")
        raw_ids = re.findall(r"(?m)^(?:Resume raw: )?(?:train|val|test)/sample_(\d+)", tail)
        stage1_counts = re.findall(r"(?m)^Stage 1: (\d+)/\d+ ", tail)
        if raw_ids:
            state["raw_samples"] = int(raw_ids[-1])
        if stage1_counts:
            state["stage1_samples"] = int(stage1_counts[-1])
        if "Raw dataset complete:" in tail or stage1_counts:
            state["raw_samples"] = state.get("requested_new_samples", 5000)
    if "updated_utc" not in state:
        active_files = (job_dir / "status.json", log_path if state.get("phase") == "generation"
                        else Path(run_dir) / "progress.json")
        last_update = max(path.stat().st_mtime for path in active_files if path.is_file())
        state["updated_utc"] = datetime.fromtimestamp(last_update, timezone.utc).isoformat()
    with atomic_output(job_dir / "progress.html") as temporary:
        temporary.write_text(render_dashboard(state, run_dir), encoding="utf-8")
    return True


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    job_dir = root / "stage2/runs/eit_interring_15000_cuda"
    parser.add_argument("--job-dir", type=Path, default=job_dir)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--interval", type=float, default=15)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    run_dir = args.run_dir or args.job_dir / "training"
    if args.interval <= 0:
        parser.error("--interval must be positive")
    args.job_dir.mkdir(parents=True, exist_ok=True)
    with (args.job_dir / "dashboard.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            if not lock.read(1):
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                print("Dashboard updater is already running", flush=True)
                return
        else:
            import fcntl
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                print("Dashboard updater is already running", flush=True)
                return
        print(f"Dashboard updater PID={os.getpid()}: {args.job_dir / 'progress.html'}", flush=True)
        while True:
            try:
                write_dashboard(args.job_dir, run_dir)
            except OSError as error:
                print(f"Dashboard update failed: {error}", flush=True)
            if args.once:
                return
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
