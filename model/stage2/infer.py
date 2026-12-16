"""Inference/evaluation for a sample, sample directory tree, or an existing split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import (checked_volume, dataset_records, file_hash, normalize, read_json,
                   validate_metadata, write_json)
from .engine import load_checkpoint, resolve_device
from .export_3d import save_comparison
from .file_io import write_csv
from .metrics import segmentation_metrics, summarize
from .model import ResidualUNet3D


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", "--sample", type=Path, help="one NPY, one sample folder, or a tree of sample folders")
    source.add_argument("--data-root", type=Path, help="dataset with manifest.csv")
    parser.add_argument("--split", choices=("train", "val", "test", "all"), default="test")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--resume", action="store_true", help="reuse complete predictions from the same checkpoint/input")
    args = parser.parse_args()
    if args.cpu_threads < 1:
        raise ValueError("cpu_threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    checkpoint = load_checkpoint(args.checkpoint)
    checkpoint_hash = file_hash(args.checkpoint)
    grid, stats = checkpoint["grid"], checkpoint["normalization"]
    tank = checkpoint["tank_mask"].numpy().astype(bool)
    if tank.shape != tuple(grid["shape"]):
        raise ValueError("Checkpoint tank mask/grid mismatch")
    contract = checkpoint["data_contract"]
    input_name, label_name = contract["input_filename"], contract["label_filename"]
    device = resolve_device(args.device)
    model = ResidualUNet3D(**checkpoint["model_config"]).to(device)
    channels_last = checkpoint["train_config"].get("memory_format") == "channels_last_3d"
    if channels_last:
        model.to(memory_format=torch.channels_last_3d)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    if args.data_root:
        records, incoming_grid, incoming_tank, _ = dataset_records(args.data_root, input_name, label_name)
        if grid != incoming_grid or not np.array_equal(tank, incoming_tank):
            raise ValueError("Incoming grid/tank differs from checkpoint; resampling must be explicit")
        paths = [(args.data_root / r["input"], r["sample_id"])
                 for r in records if args.split == "all" or r["split"] == args.split]
    elif args.input.is_file():
        paths = [(args.input, args.input.parent.name)]
    elif args.input.is_dir():
        paths = [(p, p.parent.name) for p in sorted(args.input.rglob(input_name))]
    else:
        raise FileNotFoundError(args.input)
    if not paths:
        raise ValueError("No input samples found")
    ids = [sid for _, sid in paths]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sample IDs in inference input")
    # Refuse to overwrite source data or existing predictions.
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError(f"Inference output directory is not empty: {output}")
    for path, sid in paths:
        destination = output / sid
        if destination.exists() and not args.resume:
            raise FileExistsError(f"Prediction directory already exists: {destination}")
        if output == path.parent.resolve() or output.is_relative_to(path.parent.resolve()):
            raise ValueError("Choose an output directory outside source sample folders")
    output.mkdir(parents=True, exist_ok=True)
    rows, samples = [], []
    with torch.inference_mode():
        for path, sid in paths:
            destination = output / sid
            input_hash = file_hash(path)
            label_path = path.parent / label_name
            label_hash = file_hash(label_path) if label_path.is_file() else None
            if args.resume and (destination / "prediction_info.json").is_file():
                saved = read_json(destination / "prediction_info.json")
                complete = (saved.get("checkpoint_sha256") == checkpoint_hash and
                            saved.get("input_sha256") == input_hash and
                            saved.get("label_sha256") == label_hash and
                            (destination / "foreground_probability.npy").is_file() and
                            (destination / "prediction_mask.npy").is_file() and
                            (args.no_plots or (destination / "comparison.png").is_file()))
                if label_hash:
                    complete = complete and (destination / "metrics.json").is_file() and (destination / "ground_truth.npy").is_file()
                if complete:
                    checked_volume(destination / "foreground_probability.npy", grid["shape"])
                    checked_volume(destination / "prediction_mask.npy", grid["shape"], label=True)
                    if label_hash:
                        rows.append(read_json(destination / "metrics.json"))
                    samples.append({"sample_id": sid, "has_ground_truth": label_hash is not None})
                    print(f"Resume {sid}", flush=True)
                    continue
            metadata_path = path.parent / "metadata.json"
            if metadata_path.is_file():
                validate_metadata(read_json(metadata_path), sid)
            raw = checked_volume(path, grid["shape"])
            x = torch.from_numpy(normalize(raw, stats, tank))[None].to(device)
            if channels_last:
                x = x.contiguous(memory_format=torch.channels_last_3d)
            logits = model(x)
            probability = logits.float().softmax(dim=1)[0, 1].cpu().numpy().astype(np.float32)
            prediction = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
            target = checked_volume(label_path, grid["shape"], label=True).astype(np.uint8) if label_path.is_file() else None
            destination.mkdir(exist_ok=args.resume)
            np.save(destination / "foreground_probability.npy", probability, allow_pickle=False)
            np.save(destination / "prediction_mask.npy", prediction, allow_pickle=False)
            if target is not None:
                np.save(destination / "ground_truth.npy", target, allow_pickle=False)
                metrics = {"sample_id": sid, **segmentation_metrics(prediction, target, grid)}
                rows.append(metrics)
                write_json(destination / "metrics.json", metrics)
            if not args.no_plots:
                save_comparison(destination / "comparison.png", raw, probability, prediction, target, grid)
            write_json(destination / "prediction_info.json", {
                "sample_id": sid, "input": str(path.resolve()), "grid": grid,
                "normalization": stats, "checkpoint": str(args.checkpoint.resolve()),
                "checkpoint_sha256": checkpoint_hash, "input_sha256": input_hash,
                "label_sha256": label_hash,
                "checkpoint_epoch": checkpoint["epoch"], "run_kind": checkpoint["train_config"]["run_kind"],
                "axes_source": "sample_metadata" if metadata_path.is_file() else "assumed_from_checkpoint_contract",
                "decision": "argmax(logits, channel)", "postprocessing": None})
            samples.append({"sample_id": sid, "has_ground_truth": target is not None})
            print(f"Saved {sid}", flush=True)
    summary = {**summarize(rows), "inferred_samples": len(paths),
               "without_ground_truth": len(paths)-len(rows),
               "checkpoint_run_kind": checkpoint["train_config"]["run_kind"]}
    write_csv(output / "metrics.csv", rows)
    write_json(output / "summary.json", summary)
    write_json(output / "samples.json", samples)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
