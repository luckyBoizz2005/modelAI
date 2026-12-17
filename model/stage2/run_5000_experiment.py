"""Generate or continue the 5,000-sample CUDA experiment."""
"Điều phối toàn bộ đợt 5.000 mẫu. Gọi MATLAB để sinh dữ liệu và chạy Stage 1 khi cần, kiểm tra dataset, huấn luyện hoặc tiếp tục, rồi dự đoán trên test và xuất báo cáo 3D."
import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .file_io import write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "stage2/config_5000_cuda_50epochs.json"
RUN = ROOT / "stage2/runs/eit_5000_cuda"
LOGS = RUN / "logs"
SOURCE = RUN / "initialization/best_1000_epoch46.pt"


def checkpoint_progress(path):
    from .engine import load_checkpoint
    checkpoint = load_checkpoint(path)
    return checkpoint["epoch"], checkpoint["early_stopping_state"]


def read_progress(path):
    # Release PyTorch and the checkpoint before launching the training process.
    with ProcessPoolExecutor(max_workers=1) as worker:
        return worker.submit(checkpoint_progress, path).result()


def run_experiment(eidors_startup):
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    data = (CONFIG.parent / config["data_root"]).resolve()
    train = (CONFIG.parent / config["output_dir"]).resolve()
    results = RUN / "results"
    predictions = results / "test_predictions"
    status_path = RUN / "status.json"
    state = {"state": "running", "runner_pid": os.getpid(), "device": config["device"]}

    def status(**values):
        state.update(values)
        write_json_atomic(status_path, state)

    def step(phase, *command):
        logfile = LOGS / f"{phase}.log"
        status(phase=phase, log=str(logfile))
        with logfile.open("ab" if phase in {"generation", "training"} else "wb") as log:
            subprocess.run(list(map(str, command)), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0, check=True)

    def python_step(phase, *arguments):
        step(phase, sys.executable, "-B", "-u", *arguments)

    try:
        status(phase="preflight")
        if not (data / "model/stage1_config.json").is_file():
            matlab = shutil.which("matlab")
            if not matlab or not eidors_startup or not eidors_startup.is_file():
                raise FileNotFoundError("Provide --eidors-startup with an installed MATLAB and EIDORS")
            startup = eidors_startup.resolve().as_posix().replace("'", "''")
            batch = f"addpath('dataset'); generate_5000('{startup}');"
            step("generation", matlab, "-wait", "-batch", batch)
        validation = RUN / "dataset_validation.json"
        if not validation.is_file():
            python_step("dataset_validation", "dataset/inspect_eit_dataset.py", data, "--require-stage1")
            summary = json.loads((LOGS / "dataset_validation.log").read_text(encoding="utf-8"))
            if summary["samples"] != 5000 or summary["splits"] != {"train": 4000, "val": 500, "test": 500}:
                raise ValueError("Unexpected dataset size or split counts")
            write_json_atomic(validation, summary)
        last_path = train / "last.pt"
        if not last_path.is_file():
            python_step("training", "-m", "stage2.train", "--config", CONFIG, "--init-checkpoint", SOURCE)
        else:
            epoch, stopping = read_progress(last_path)
            if epoch < config["epochs"] and not stopping["stopped"]:
                python_step("training", "-m", "stage2.train", "--resume", last_path)
        epoch, stopping = read_progress(last_path)
        if epoch < config["epochs"] and not stopping["stopped"]:
            raise RuntimeError("Training exited before reaching the epoch limit or early stopping")
        status(completed_epochs=epoch, early_stopping=stopping)
        python_step("test_inference", "-m", "stage2.evaluate", "infer", "--checkpoint", train / "best.pt",
                    "--data-root", data, "--split", "test", "--device", config["device"], "--output-dir",
                    predictions, "--no-plots", "--resume")
        python_step("export_3d", "-m", "stage2.export_3d", "--data-root", data, "--prediction-root",
                    predictions, "--run-dir", train, "--output-dir", results / "report_3d")
        summary = json.loads((predictions / "summary.json").read_text(encoding="utf-8"))
        status(state="complete", phase="complete", test_summary=summary)
    except Exception as error:
        status(state="failed", error=str(error))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eidors-startup", type=Path, help="EIDORS startup.m for generation and Stage 1")
    args = parser.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    with (RUN / "running.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_experiment(args.eidors_startup)


if __name__ == "__main__":
    main()
