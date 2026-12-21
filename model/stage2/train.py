"""Train/resume Stage 2. Run from the project root: python -m stage2.train."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import EITDataset, dataset_records, file_hash, fit_normalization, read_json, write_json
from .engine import (EarlyStopping, load_checkpoint, random_state, resolve_device, restore_random_state,
                     run_epoch, save_checkpoint, seed_everything)
from .file_io import write_csv, write_json_atomic
from .model import ResidualUNet3D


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
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("config_5000_cuda_50epochs.json"))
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
    p.add_argument("--smoke", action="store_true", help="one real train batch and one validation batch; not a quality benchmark")
    return p.parse_args()


def main():
    args = parse_args()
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
    config["normalization_domain"] = "tank" if has_tank else "full_volume"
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
    model = ResidualUNet3D(**config["model"]).to(device)
    model.use_channels_last_3d = config.get("memory_format", "contiguous") == "channels_last_3d"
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
                                  "label_filename": config["label_filename"], "input_channels": 1,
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


if __name__ == "__main__":
    main()
