"""Train Stage 2 or run the EIT pipeline from model/: python -m stage2.train."""

import argparse
import json
import math
import importlib
import os
import platform
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import (EITDataset, dataset_records, file_hash, fit_normalization,
                   is_voltage_input, read_json, write_json)
from .engine import (EarlyStopping, load_checkpoint, random_state, resolve_device, restore_random_state,
                     run_epoch, save_checkpoint, seed_everything)
from .file_io import write_csv, write_json_atomic
from .model import build_model
from dataset.inspect_eit_dataset import canonical_protocol_value, expected_protocol

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path(__file__).with_name("config_5000_cuda_50epochs.json")


def learning_rate_for_epoch(config, epoch):
    """Epoch-indexed schedule: deterministic on resume, including old checkpoints."""
    schedule = config.get("learning_rate_schedule")
    if not schedule:
        return config["learning_rate"]
    previous = 0
    rate = None
    for entry in schedule:
        start, value = entry["start_epoch"], entry["learning_rate"]
        if (isinstance(start, bool) or not isinstance(start, int) or start <= previous
                or not math.isfinite(value) or value <= 0):
            raise ValueError("LR schedule requires increasing integer epochs and positive finite rates")
        if previous == 0 and start != 1:
            raise ValueError("LR schedule must start at epoch 1")
        if start <= epoch:
            rate = value
        previous = start
    if schedule[0]["learning_rate"] != config["learning_rate"]:
        raise ValueError("learning_rate must equal the first scheduled rate")
    return rate


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--output-dir", type=Path)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path, help="last.pt; restores config, optimizer and RNG state")
    source.add_argument("--init-checkpoint", type=Path,
                        help="weights and normalization for a NEW dataset/run; reset optimizer, epochs and selection")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--base-channels", type=int)
    p.add_argument("--learning-rate", type=float)
    p.add_argument("--device")
    p.add_argument("--num-workers", type=int)
    p.add_argument("--cpu-threads", type=int)
    p.add_argument("--early-stopping-patience", type=int, help="epochs without improved val Dice; 0 disables")
    p.add_argument("--early-stopping-min-delta", type=float)
    p.add_argument("--smoke", action="store_true", help="pipeline: 5 samples/1 epoch; direct train: 1 batch per split")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--pipeline', action='store_true', help='Generate/validate, train, evaluate and export')
    mode.add_argument('--prepare-only', action='store_true', help='Prepare/validate data without needing CUDA')
    mode.add_argument('--train-only', action='store_true', help='Train/evaluate prepared data without MATLAB')
    mode.add_argument('--check-environment', action='store_true', help='Check dependencies and the selected device')
    p.add_argument('--eidors-startup', type=Path)
    p.add_argument('--require-matlab', action='store_true', help='Also check MATLAB/EIDORS with --check-environment')
    p.add_argument('--no-animations', action='store_true', help='Skip animated 3D reports in pipeline modes')
    args = p.parse_args()
    pipeline = args.pipeline or args.prepare_only or args.train_only
    if pipeline and args.resume:
        p.error('Pipeline modes resume last.pt automatically; use the original config/output directory')
    if args.require_matlab and not args.check_environment:
        p.error('--require-matlab requires --check-environment')
    if not pipeline and not args.check_environment and (args.eidors_startup or args.no_animations):
        p.error('--eidors-startup and --no-animations require a pipeline mode')
    return args


def train_model(args):
    checkpoint = load_checkpoint(args.resume) if args.resume else None
    initialization = load_checkpoint(args.init_checkpoint) if args.init_checkpoint else None
    if checkpoint:
        config = dict(checkpoint["train_config"])
        config["model"] = dict(config["model"])
        config["output_dir"] = str(args.resume.resolve().parent)
    else:
        config = read_json(args.config)
        for name in ("data_root", "output_dir"):
            config[name] = str((args.config.resolve().parent / config[name]).resolve())
    config.setdefault("early_stopping_patience", 0)
    config.setdefault("early_stopping_min_delta", 0.0)
    for key in ("epochs", "batch_size", "learning_rate", "device", "num_workers", "cpu_threads",
                "early_stopping_patience", "early_stopping_min_delta"):
        value = getattr(args, key)
        if value is not None:
            if checkpoint and key in ("batch_size", "learning_rate", "early_stopping_patience",
                                       "early_stopping_min_delta") and value != config[key] and key in checkpoint["train_config"]:
                raise ValueError(f"Resume preserves {key}; start a new run to change training settings")
            config[key] = value
    for key in ("data_root", "output_dir"):
        if getattr(args, key) is not None:
            config[key] = str(getattr(args, key).resolve())
    if checkpoint and Path(config["output_dir"]).resolve() != args.resume.resolve().parent:
        raise ValueError("Resume must use the original run directory to preserve best.pt and history")
    if args.base_channels is not None:
        config["model"]["base_channels"] = args.base_channels
    if checkpoint and config["model"] != checkpoint["model_config"]:
        raise ValueError("Cannot change model architecture when resuming")
    if initialization and config["model"] != initialization["model_config"]:
        raise ValueError("Initialization requires the same model architecture")
    if args.smoke:
        if checkpoint or args.output_dir is None:
            raise ValueError("--smoke requires a separate --output-dir and cannot resume")
        config.update(epochs=1, run_kind="smoke_pipeline_only", max_train_batches=1, max_val_batches=1)
    elif not checkpoint:
        config.update(run_kind="finetune" if initialization else "baseline",
                      max_train_batches=None, max_val_batches=None)
    stopper = EarlyStopping(config["early_stopping_patience"], config["early_stopping_min_delta"])
    learning_rate_for_epoch(config, 1)  # Validate before opening an output directory.
    if config["epochs"] < 1 or config["batch_size"] < 1 or config["num_workers"] < 0 or config["cpu_threads"] < 1:
        raise ValueError("epochs, batch_size, cpu_threads must be positive; num_workers >= 0")
    if config["learning_rate"] <= 0 or config["weight_decay"] < 0 or config["grad_clip"] <= 0:
        raise ValueError("Invalid optimizer or gradient clipping settings")
    output = Path(config["output_dir"])
    if output.exists() and any(output.iterdir()) and not checkpoint:
        raise FileExistsError(f"Run directory is not empty: {output}; choose a new directory or --resume")
    if checkpoint and config["epochs"] <= checkpoint["epoch"]:
        raise ValueError("--epochs must exceed the completed epoch in the checkpoint")
    device = resolve_device(config["device"])
    torch.set_num_threads(config["cpu_threads"])
    seed_everything(config["seed"])
    records, grid, tank, has_tank = dataset_records(
        config["data_root"], config["input_filename"], config["label_filename"])
    if checkpoint:
        if records != checkpoint["split_manifest"] or grid != checkpoint["grid"]:
            raise ValueError("Dataset contents/splits/grid changed since checkpoint")
        if not np.array_equal(tank, checkpoint["tank_mask"].numpy()):
            raise ValueError("Tank mask changed since checkpoint")
        stats = checkpoint["normalization"]
    elif initialization:
        if (grid != initialization["grid"] or
                not np.array_equal(tank, initialization["tank_mask"].numpy())):
            raise ValueError("Initialization requires an identical physical grid and tank")
        contract = initialization["data_contract"]
        if any(config[key] != contract[key] for key in ("input_filename", "label_filename")):
            raise ValueError("Initialization input/label contract differs")
        # Geometry IDs for empty simulations are local sample IDs. Nonempty groups
        # and label hashes must be disjoint from the entire source dataset.
        source_records = [r for r in initialization["split_manifest"]
                          if not r["group_id"].startswith("sample:")]
        source_groups = {r["group_id"] for r in source_records}
        source_labels = {r["label_sha256"] for r in source_records}
        for record in records:
            if (record["group_id"] in source_groups or record["label_sha256"] in source_labels):
                raise ValueError(f"New dataset overlaps initialization dataset: {record['sample_id']}")
        stats = initialization["normalization"]
        config["initialization"] = {"checkpoint": str(args.init_checkpoint.resolve()),
                                    "checkpoint_sha256": file_hash(args.init_checkpoint),
                                    "source_epoch": initialization["epoch"],
                                    "source_data_root": initialization["train_config"]["data_root"],
                                    "normalization": "preserved source train statistics",
                                    "optimizer": "reset", "epoch_numbering": "new dataset starts at 1"}
    else:
        stats = fit_normalization(config["data_root"], records, grid["shape"], tank)
    voltage_mode = is_voltage_input(config["input_filename"])
    config["normalization_domain"] = ("voltage_measurements" if voltage_mode
                                      else "tank" if has_tank else "full_volume")
    amp = bool(config["amp"] and device.type == "cuda")
    config["amp_enabled"] = amp
    config["device_used"] = str(device)
    generator = torch.Generator().manual_seed(config["seed"])
    loaders = {}
    for split in ("train", "val"):
        subset = [r for r in records if r["split"] == split]
        dataset = EITDataset(config["data_root"], subset, grid, stats, tank,
                             cache_samples=config.get("cache_samples", False), compact_targets=True)
        loaders[split] = DataLoader(dataset, batch_size=config["batch_size"], shuffle=split == "train",
                                    num_workers=config["num_workers"], pin_memory=device.type == "cuda",
                                    generator=generator if split == "train" else None)
    model = build_model(config["model"]).to(device)
    model.use_channels_last_3d = (not voltage_mode) and (config.get("memory_format", "contiguous") == "channels_last_3d")
    if model.use_channels_last_3d:
        model.to(memory_format=torch.channels_last_3d)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, best, history = 1, -1.0, []
    initial_validation_pending = bool(initialization) or bool(
        checkpoint and checkpoint.get("initial_validation_pending", False))
    if initialization:
        model.load_state_dict(initialization["model_state_dict"])
    if checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        # A checkpoint produced on CPU has an empty scaler state.
        if checkpoint["scaler_state_dict"] and amp:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start, best = checkpoint["epoch"]+1, checkpoint["best_validation_dice"]
        history = checkpoint["history"]
        generator.set_state(checkpoint["train_generator_state"].cpu())
        restore_random_state(checkpoint["rng_state"])
        if checkpoint.get("early_stopping_state") is not None:
            stopper.load_state_dict(checkpoint["early_stopping_state"])
        else:
            for row in history:
                stopper.step(row["val_dice"], row["epoch"])
    resumed = checkpoint is not None
    del checkpoint, initialization
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", config)
    write_json(output / "split_manifest.json", records)
    write_json(output / "normalization.json", stats)
    write_json(output / "grid.json", grid)
    counts = {s: sum(r["split"] == s for r in records) for s in ("train", "val", "test")}
    print(json.dumps({"device": str(device), "amp": amp, "splits": counts,
                      "parameters": sum(p.numel() for p in model.parameters()),
                      "run_kind": config["run_kind"], "output": str(output)}, ensure_ascii=False), flush=True)
    def checkpoint_payload(epoch, best, val):
        return {"format_version": 1, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": None,
                "scaler_state_dict": scaler.state_dict(), "epoch": epoch,
                "best_validation_dice": best, "model_config": config["model"],
                "normalization": stats, "grid": grid, "tank_mask": torch.from_numpy(tank.copy()),
                "train_config": config, "split_manifest": records, "history": history,
                "rng_state": random_state(), "train_generator_state": generator.get_state(),
                "validation_summary": val, "torch_version": str(torch.__version__),
                "early_stopping_state": stopper.state_dict(),
                "initial_validation_pending": initial_validation_pending,
                "data_contract": {"axes": "x,y,z", "input_filename": config["input_filename"],
                                  "label_filename": config["label_filename"],
                                  **({"input_measurements": int(config["model"]["input_dim"])} if voltage_mode
                                     else {"input_channels": 1}),
                                  "classes": ["background", "object"]}}

    def report_progress(phase, values):
        values = {"epoch": epoch, "epochs": config["epochs"], "phase": phase,
                  "early_stopping": stopper.state_dict(), **values}
        write_json_atomic(output / "progress.json", values, best_effort=True)
        print(json.dumps({"progress": values}), flush=True)

    def training_status(state, completed):
        write_json_atomic(output / "training_status.json", {
            "state": state, "completed_epochs": completed, "maximum_epochs": config["epochs"],
            "best_validation_dice": best, "early_stopping": stopper.state_dict(),
            "best_checkpoint": str((output / "best.pt").resolve())})

    epoch = start - 1
    if not resumed:
        # Save BEFORE initial validation so a long baseline pass is resumable.
        save_checkpoint(output / "last.pt", checkpoint_payload(0, best, {}))
    if initial_validation_pending:
        # Old/new validation scores are incomparable. Evaluate imported weights
        # on the NEW validation split before counting patience.
        baseline, baseline_rows = run_epoch(
            model, loaders["val"], device, grid, amp=amp,
            max_batches=config["max_val_batches"],
            progress_callback=lambda v: report_progress("initial_validation", v))
        best = baseline["dice"]
        stopper.step(best, 0)
        initial_validation_pending = False
        write_json(output / "initial_validation.json", baseline)
        write_csv(output / "initial_validation.csv", baseline_rows)
        save_checkpoint(output / "best.pt", checkpoint_payload(0, best, baseline))
        save_checkpoint(output / "last.pt", checkpoint_payload(0, best, baseline))
    if stopper.stopped:
        training_status("early_stopped", start - 1)
        print("Early stopping was already reached in the resumed checkpoint", flush=True)
        return
    training_status("running", start - 1)
    for epoch in range(start, config["epochs"]+1):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate_for_epoch(config, epoch)
        train, _ = run_epoch(model, loaders["train"], device, grid, optimizer, scaler,
                             amp, config["grad_clip"], config["max_train_batches"],
                             progress_callback=lambda v: report_progress("train", v))
        val, rows = run_epoch(model, loaders["val"], device, grid, amp=amp,
                              max_batches=config["max_val_batches"],
                              progress_callback=lambda v: report_progress("val", v))
        row = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"]}
        for split, summary in (("train", train), ("val", val)):
            for key in ("loss", "dice", "iou", "precision", "recall", "samples"):
                row[f"{split}_{key}"] = summary[key]
        history.append(row)
        improved = val["dice"] > best
        best = max(best, val["dice"])
        stopper.step(val["dice"], epoch)
        payload = checkpoint_payload(epoch, best, val)
        save_checkpoint(output / "last.pt", payload)
        if improved:
            save_checkpoint(output / "best.pt", payload)
        write_csv(output / "history.csv", history)
        write_csv(output / "validation_last.csv", rows)
        write_json(output / "validation_last.json", val)
        print(json.dumps(row), flush=True)
        training_status("early_stopped" if stopper.stopped else "running", epoch)
        if stopper.stopped:
            print(f"Early stopping at epoch {epoch}: no improvement for {stopper.bad_epochs} epochs", flush=True)
            break
    training_status("early_stopped" if stopper.stopped else "complete", epoch)
    report_progress("early_stopped" if stopper.stopped else "complete", {"completed_epochs": epoch})
    print(f"Completed: best validation Dice={best:.6f}; checkpoint={output / 'best.pt'}", flush=True)


def check_environment(config, eidors_startup=None, *, require_matlab=False, training=True):
    report = {'python': platform.python_version(), 'packages': {}}
    for name in ('numpy', 'scipy', 'matplotlib', 'PIL', 'torch'):
        try:
            module = importlib.import_module(name)
        except ImportError as error:
            raise RuntimeError(f'Missing dependency {name}; install stage2/requirements.txt') from error
        report['packages'][name] = module.__version__
    import torch
    if training:
        from .engine import resolve_device
        device = resolve_device(config['device'])
        # Exercise allocation and a kernel rather than only testing driver visibility.
        torch.ones(2, device=device).sum().item()
        report['device'] = str(device)
        if device.type == 'cuda':
            report['gpu'] = torch.cuda.get_device_name(device)
            report['vram_bytes'] = torch.cuda.get_device_properties(device).total_memory
    report['torch_cuda_build'] = torch.version.cuda
    dataset = config.get('dataset', {})
    if dataset.get('protocol_id'):
        rows = expected_protocol({'n_per_ring': 16, **dataset})
        report.update(protocol=dataset['protocol_id'], measurements=len(rows),
                      stimulations=len({r['stimulation'] for r in rows}))
    if require_matlab:
        startup = eidors_startup or os.environ.get('EIDORS_STARTUP')
        if not startup or not Path(startup).is_file() or not shutil.which('matlab'):
            raise RuntimeError('Generation needs MATLAB on PATH and --eidors-startup (or EIDORS_STARTUP). '
                               'Training an already prepared dataset does not need MATLAB.')
        report.update(matlab=shutil.which('matlab'), eidors_startup=str(Path(startup).resolve()))
    return report


def checkpoint_progress(path):
    from .engine import load_checkpoint
    checkpoint = load_checkpoint(path)
    return checkpoint["epoch"], checkpoint["early_stopping_state"]


def read_progress(path):
    # Release PyTorch and the checkpoint before launching the training process.
    with ProcessPoolExecutor(max_workers=1) as worker:
        return worker.submit(checkpoint_progress, path).result()


def run_pipeline(eidors_startup, config_path=CONFIG, init_checkpoint=None, *,
                   prepare_only=False, train_only=False, no_animations=False):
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
        needs_generation = not (data / "model/stage1_config.json").is_file()
        if train_only and needs_generation:
            raise FileNotFoundError('--train-only requires a fully prepared dataset with stage1_config.json')
        environment = check_environment(config,eidors_startup,require_matlab=needs_generation,
                                        training=not prepare_only)
        write_json_atomic(run / "environment.json", environment)
        if eidors_startup is None and os.environ.get('EIDORS_STARTUP'):
            eidors_startup = Path(os.environ['EIDORS_STARTUP'])
        saved_config = data / "model/config.json"
        if saved_config.is_file():
            saved = json.loads(saved_config.read_text(encoding="utf-8"))
            for key, value in {"seed": config["seed"], **config.get("dataset", {})}.items():
                if canonical_protocol_value(key,saved.get(key)) != canonical_protocol_value(key,value):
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
                     "if isfield(o,'protocol_id'), c=eit_config(c); "
                     "else, error('Set dataset.protocol_id in config_5000_cuda_50epochs.json.'); end; "
                     f"c.reference_model=[]; generate_5000('{startup}',c);")
            step("generation", matlab, *(["-wait"] if os.name == 'nt' else []), "-batch", batch)
        validation = run / "dataset_validation.json"
        python_step("dataset_validation", "dataset/inspect_eit_dataset.py", data, "--require-stage1")
        summary = json.loads((logs / "dataset_validation.log").read_text(encoding="utf-8"))
        expected = dict(zip(("train", "val", "test"), config.get("dataset", {}).get(
            "split_counts", [4000, 500, 500])))
        if summary["samples"] != sum(expected.values()) or summary["splits"] != expected:
            raise ValueError("Unexpected dataset size or split counts")
        write_json_atomic(validation, summary)
        if prepare_only:
            status(state="complete", phase="data_ready", samples=summary['samples'])
            print(f'Dataset ready: {data}',flush=True)
            return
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
                    predictions, "--run-dir", train, "--output-dir", results / "report_3d",
                    *(["--no-animations"] if no_animations else []))
        summary = json.loads((predictions / "summary.json").read_text(encoding="utf-8"))
        status(state="complete", phase="complete", test_summary=summary)
    except Exception as error:
        status(state="failed", error=str(error))
        raise


def pipeline_main(args):
    config = read_json(args.config)
    overrides = {}
    for key in ('epochs', 'batch_size', 'learning_rate', 'device', 'num_workers',
                'cpu_threads', 'early_stopping_patience', 'early_stopping_min_delta'):
        value = getattr(args, key)
        if value is not None:
            overrides[key] = value
    if args.batch_size is not None and args.batch_size < 1:
        raise ValueError('--batch-size must be positive')
    if args.smoke or overrides or args.base_channels is not None or args.data_root or args.output_dir:
        for key in ('data_root', 'output_dir'):
            value = getattr(args, key)
            config[key] = str(value.resolve() if value is not None else
                              (args.config.resolve().parent/config[key]).resolve())
        if args.smoke:
            config['data_root'] += '_smoke'
            parent = Path(config['output_dir']).parent
            config['output_dir'] = str(parent.with_name(parent.name+'_smoke')/'training')
            config['dataset']['split_counts'] = [3, 1, 1]
            config.update(epochs=1, batch_size=1, early_stopping_patience=0)
            config['model']['base_channels'] = 2
        config.update(overrides)
        if args.base_channels is not None:
            config['model']['base_channels'] = args.base_channels
        destination = Path(config['output_dir']).parent/'effective_config.json'
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and read_json(destination) != config:
            raise ValueError('Effective config changed; choose a new output_dir')
        write_json_atomic(destination, config)
        args.config = destination
    run = (args.config.resolve().parent/config['output_dir']).resolve().parent
    run.mkdir(parents=True, exist_ok=True)
    with (run/'running.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            if lock.tell() == 0:
                lock.write(b'0')
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_pipeline(args.eidors_startup, args.config, args.init_checkpoint,
                     prepare_only=args.prepare_only, train_only=args.train_only,
                     no_animations=args.no_animations)


def main():
    args = parse_args()
    if args.check_environment:
        config = read_json(args.config)
        if args.device:
            config['device'] = args.device
        print(json.dumps(check_environment(config, args.eidors_startup,
                                          require_matlab=args.require_matlab), indent=2))
    elif args.pipeline or args.prepare_only or args.train_only:
        pipeline_main(args)
    else:
        train_model(args)


if __name__ == '__main__':
    main()
