"""Generate, resume, train and export the configured EIT experiment."""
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


def checkpoint_progress(path):
    from .engine import load_checkpoint
    checkpoint = load_checkpoint(path)
    return checkpoint["epoch"], checkpoint["early_stopping_state"]


def read_progress(path):
    # Release PyTorch and the checkpoint before launching the training process.
    with ProcessPoolExecutor(max_workers=1) as worker:
        return worker.submit(checkpoint_progress, path).result()


def run_experiment(eidors_startup, config_path=CONFIG, init_checkpoint=None):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data = (config_path.parent / config["data_root"]).resolve()
    train = (config_path.parent / config["output_dir"]).resolve()
    run = train.parent
    logs = run / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    results = run / "results"
    predictions = results / "test_predictions"
    status_path = run / "status.json"
    state = {"state": "running", "runner_pid": os.getpid(), "device": config["device"]}

    def status(**values):
        state.update(values)
        write_json_atomic(status_path, state)

    def step(phase, *command):
        logfile = logs / f"{phase}.log"
        status(phase=phase, log=str(logfile))
        with logfile.open("ab" if phase in {"generation", "training"} else "wb") as log:
            subprocess.run(list(map(str, command)), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0, check=True)

    def python_step(phase, *arguments):
        step(phase, sys.executable, "-B", "-u", *arguments)

    try:
        status(phase="preflight")
        saved_config = data / "model/config.json"
        if saved_config.is_file():
            saved = json.loads(saved_config.read_text(encoding="utf-8"))
            for key, value in {"seed": config["seed"], **config.get("dataset", {})}.items():
                if saved.get(key) != value:
                    raise ValueError(f"Existing dataset differs in {key}; use a new data_root/output_dir")
        if not (data / "model/stage1_config.json").is_file():
            matlab = shutil.which("matlab")
            if not matlab or not eidors_startup or not eidors_startup.is_file():
                raise FileNotFoundError("Provide --eidors-startup with an installed MATLAB and EIDORS")
            startup = eidors_startup.resolve().as_posix().replace("'", "''")
            overrides = dict(config.get("dataset", {}))
            overrides.update(output_root=data.as_posix(), seed=config["seed"], build_stage1=True)
            override_path = run / "generation_config.json"
            write_json_atomic(override_path, overrides)
            filename = override_path.as_posix().replace("'", "''")
            batch = (f"addpath('dataset'); c=eit_config(); o=jsondecode(fileread('{filename}')); "
                     "names=fieldnames(o); for k=1:numel(names), c.(names{k})=o.(names{k}); end; "
                     f"c.reference_model=[]; generate_5000('{startup}',c);")
            step("generation", matlab, "-wait", "-batch", batch)
        validation = run / "dataset_validation.json"
        python_step("dataset_validation", "dataset/inspect_eit_dataset.py", data, "--require-stage1")
        summary = json.loads((logs / "dataset_validation.log").read_text(encoding="utf-8"))
        expected = dict(zip(("train", "val", "test"), config.get("dataset", {}).get(
            "split_counts", [4000, 500, 500])))
        if summary["samples"] != sum(expected.values()) or summary["splits"] != expected:
            raise ValueError("Unexpected dataset size or split counts")
        write_json_atomic(validation, summary)
        last_path = train / "last.pt"
        if not last_path.is_file():
            initialization = ["--init-checkpoint", init_checkpoint] if init_checkpoint else []
            python_step("training", "-m", "stage2.train", "--config", config_path, *initialization)
        else:
            epoch, stopping = read_progress(last_path)
            if epoch < config["epochs"] and not stopping["stopped"]:
                python_step("training", "-m", "stage2.train", "--resume", last_path, "--epochs", config["epochs"])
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
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--init-checkpoint", type=Path, help="Optional explicit weight transfer; default trains from scratch")
    parser.add_argument("--eidors-startup", type=Path, help="EIDORS startup.m for generation and Stage 1")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    run = (args.config.resolve().parent / config["output_dir"]).resolve().parent
    run.mkdir(parents=True, exist_ok=True)
    with (run / "running.lock").open("a+b") as lock:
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
        run_experiment(args.eidors_startup, args.config, args.init_checkpoint)


if __name__ == "__main__":
    main()
