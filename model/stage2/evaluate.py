"""Run Stage 2 inference and analyze 3D segmentation results."""

import argparse
import csv
import html
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


def segmentation_metrics(prediction, target, grid=None):
    p, t = np.asarray(prediction), np.asarray(target)
    def binary(a):
        if a.dtype.kind in "biu" and a.size:
            return a.min() >= 0 and a.max() <= 1
        return np.all((a == 0) | (a == 1))

    if p.ndim != 3 or p.shape != t.shape or not binary(p) or not binary(t):
        raise ValueError("Metrics expect matching binary XYZ masks")
    p, t = p.astype(bool), t.astype(bool)
    npred, ntrue = int(p.sum()), int(t.sum())
    tp = int(np.count_nonzero(p & t))
    both_empty = npred == ntrue == 0
    result = {"dice": 1.0 if both_empty else 2*tp/(npred+ntrue),
              "iou": 1.0 if both_empty else tp/(npred+ntrue-tp),
              "precision": tp/npred if npred else (1.0 if both_empty else 0.0),
              "recall": tp/ntrue if ntrue else (1.0 if both_empty else 0.0),
              "predicted_voxels": npred, "target_voxels": ntrue,
              "prediction_empty": npred == 0, "target_empty": ntrue == 0}
    spacing = np.asarray(grid["spacing"] if grid else (1, 1, 1), dtype=float)
    unit = grid["coordinate_unit"] if grid else "voxel"
    result["position_unit"] = unit
    result["centroid_defined"] = bool(npred and ntrue)
    pi, ti = np.argwhere(p), np.argwhere(t)
    for axis, name in enumerate(("x", "y", "z")):
        delta = float((pi[:, axis].mean()-ti[:, axis].mean())*spacing[axis]) if npred and ntrue else None
        result[f"centroid_{name}_offset"] = delta
        result[f"centroid_{name}_error"] = abs(delta) if delta is not None else None
    result["centroid_distance"] = (float(np.linalg.norm((pi.mean(0)-ti.mean(0))*spacing))
                                   if npred and ntrue else None)
    # Empty masks have height 0; centroid remains undefined.
    ph = float((np.ptp(pi[:, 2])+1)*spacing[2]) if npred else 0.0
    th = float((np.ptp(ti[:, 2])+1)*spacing[2]) if ntrue else 0.0
    result.update(predicted_height_z=ph, target_height_z=th,
                  height_z_offset=ph-th, height_z_error=abs(ph-th))
    return result


def summarize(rows):
    if not rows:
        return {"samples": 0}
    fields = ("dice", "iou", "precision", "recall", "centroid_x_error", "centroid_y_error",
              "centroid_z_error", "centroid_distance", "height_z_error")
    result = {"samples": len(rows), "aggregation": "arithmetic_mean_per_sample"}
    for field in fields:
        values = [r[field] for r in rows if r.get(field) is not None]
        result[field] = float(np.mean(values)) if values else None
        result[field + "_defined_samples"] = len(values)
    result.update(centroid_undefined_samples=sum(not r["centroid_defined"] for r in rows),
                  both_empty_samples=sum(r["prediction_empty"] and r["target_empty"] for r in rows),
                  prediction_empty_samples=sum(r["prediction_empty"] for r in rows),
                  target_empty_samples=sum(r["target_empty"] for r in rows),
                  position_unit=rows[0]["position_unit"])
    return result


def run_inference(args):
    import torch

    from .data import (checked_volume, dataset_records, file_hash, normalize, read_json,
                       validate_metadata, write_json)
    from .engine import load_checkpoint, resolve_device
    from .export_3d import save_comparison
    from .file_io import write_csv
    from .model import ResidualUNet3D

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


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def overlap(prediction, target):
    p, t = int(prediction.sum()), int(target.sum())
    intersection = int(np.count_nonzero(prediction & target))
    return 1.0 if p + t == 0 else 2 * intersection / (p + t)


def load_sample(root, row, data_root, checkpoint_hash):
    from .data import file_hash, read_json

    folder = root / row["sample_id"]
    source = data_root / row["split"] / row["sample_id"]
    info = read_json(folder / "prediction_info.json")
    if (info["checkpoint_sha256"] != checkpoint_hash or
            info["input_sha256"] != file_hash(source / "jac_64.npy") or
            info["label_sha256"] != file_hash(source / "binary_model.npy")):
        raise ValueError(f"Prediction provenance mismatch: {folder}")
    probability = np.load(folder / "foreground_probability.npy", allow_pickle=False)
    prediction = np.load(folder / "prediction_mask.npy", allow_pickle=False)
    target = np.load(source / "binary_model.npy", allow_pickle=False)
    if probability.shape != (64, 64, 64) or prediction.shape != probability.shape or target.shape != probability.shape:
        raise ValueError(f"Unexpected volume shape: {folder}")
    if not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1:
        raise ValueError(f"Invalid probabilities: {folder}")
    if not np.isin(prediction, (0, 1)).all() or not np.isin(target, (0, 1)).all():
        raise ValueError(f"Nonbinary mask: {folder}")
    return probability, prediction.astype(bool), target.astype(bool)


def calibrate(rows, prediction_root, data_root, checkpoint_hash):
    thresholds = np.round(np.linspace(.2, .8, 25), 3)
    scores = [[] for _ in thresholds]
    positive_scores = [[] for _ in thresholds]
    false_alarms = np.zeros(len(thresholds), dtype=int)
    baseline_dice, tie_disagreements = [], 0
    for row in rows:
        probability, baseline, target = load_sample(prediction_root, row, data_root, checkpoint_hash)
        baseline_dice.append(overlap(baseline, target))
        tie_disagreements += int(np.count_nonzero(baseline != (probability >= .5)))
        for i, threshold in enumerate(thresholds):
            prediction = probability >= threshold
            dice = overlap(prediction, target)
            scores[i].append(dice)
            if target.any():
                positive_scores[i].append(dice)
            else:
                false_alarms[i] += int(prediction.any())
    sweep = [{"threshold": float(t), "val_dice": float(np.mean(s)),
              "val_positive_dice": float(np.mean(p)) if p else None,
              "empty_false_alarms": int(f)}
             for t, s, p, f in zip(thresholds, scores, positive_scores, false_alarms)]
    # Explicit tie-break toward the existing decision boundary; no test selection.
    chosen = max(sweep, key=lambda s: (s["val_dice"], -abs(s["threshold"] - .5)))
    return {"selection_split": "val", "selection_metric": "macro Dice including empty cases",
            "checkpoint_sha256": checkpoint_hash, "validation_samples": len(rows),
            "baseline_saved_argmax_dice": float(np.mean(baseline_dice)),
            "argmax_vs_probability_0_5_different_voxels": tie_disagreements,
            "selected_threshold": chosen["threshold"], "sweep": sweep}


def surface_metrics(prediction, target, spacing):
    from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
    if not prediction.any() or not target.any():
        return {"surface_distance_mean": None, "hausdorff95": None}
    structure = generate_binary_structure(3, 1)
    ps = prediction & ~binary_erosion(prediction, structure=structure, border_value=0)
    ts = target & ~binary_erosion(target, structure=structure, border_value=0)
    distances = np.concatenate((distance_transform_edt(~ts, sampling=spacing)[ps],
                                distance_transform_edt(~ps, sampling=spacing)[ts]))
    return {"surface_distance_mean": float(distances.mean()),
            "hausdorff95": float(np.percentile(distances, 95))}


def assess(rows, prediction_root, data_root, grid, checkpoint_hash, threshold):
    from scipy.ndimage import generate_binary_structure, label

    from .data import read_json

    result, calibrated = [], []
    for row in rows:
        probability, prediction, target = load_sample(prediction_root, row, data_root, checkpoint_hash)
        geometry = read_json(data_root / row["split"] / row["sample_id"] / "metadata.json")["geometry"]
        base = {"sample_id": row["sample_id"], "shape": row["shape"],
                "sigma": float(geometry.get("sigma", 0)),
                "centre_z": float(geometry.get("centre", [0, 0, 0])[2])}
        metrics = segmentation_metrics(prediction, target, grid)
        volume_error = ((metrics["predicted_voxels"] / metrics["target_voxels"] - 1)
                        if metrics["target_voxels"] else None)
        components = label(prediction, structure=generate_binary_structure(3, 1))[1]
        result.append({**base, **metrics, "relative_volume_offset": volume_error,
                       "relative_volume_error": abs(volume_error) if volume_error is not None else None,
                       "prediction_components_6_connected": int(components),
                       **surface_metrics(prediction, target, grid["spacing"])})
        calibrated.append({**base, **segmentation_metrics(probability >= threshold, target, grid)})
    return result, calibrated


def statistics(rows):
    result = summarize(rows)
    if not rows:
        return result
    values = np.array([r["dice"] for r in rows])
    for q in (0, 10, 25, 50, 75, 90, 100):
        result[f"dice_p{q}"] = float(np.percentile(values, q))
    result["dice_below_0_7"] = int(np.count_nonzero(values < .7))
    for name in ("relative_volume_offset", "relative_volume_error", "surface_distance_mean", "hausdorff95"):
        values = [r[name] for r in rows if r.get(name) is not None]
        result[name] = float(np.mean(values)) if values else None
    return result


def plots(output, rows, history, calibration):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    positive = [r for r in rows if not r["target_empty"]]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for split in ("train", "val"):
        axes[0, 0].plot([int(r["epoch"]) for r in history],
                        [float(r[f"{split}_dice"]) for r in history], label=split)
    axes[0, 0].set(title="Learning curve (train measured during updates)", xlabel="Epoch", ylabel="Macro Dice")
    axes[0, 0].legend()
    shapes = [s for s in ("cylinder", "square", "triangle", "empty") if any(r["shape"] == s for r in rows)]
    axes[0, 1].boxplot([[r["dice"] for r in rows if r["shape"] == s] for s in shapes])
    axes[0, 1].set_xticks(range(1, len(shapes) + 1), shapes)
    axes[0, 1].set(title="Held-out test by shape", ylabel="Dice", ylim=(0, 1.05))
    sweep = calibration["sweep"]
    axes[0, 2].plot([s["threshold"] for s in sweep], [s["val_dice"] for s in sweep], label="validation all")
    axes[0, 2].plot([s["threshold"] for s in sweep], [s["val_positive_dice"] for s in sweep], label="validation objects")
    axes[0, 2].axvline(calibration["selected_threshold"], color="black", linestyle="--", label="selected on val")
    axes[0, 2].set(title="Threshold calibration (validation only)", xlabel="Foreground probability threshold", ylabel="Dice")
    axes[0, 2].legend()
    for shape in ("cylinder", "square", "triangle"):
        subset = [r for r in positive if r["shape"] == shape]
        axes[1, 0].scatter([r["target_voxels"] for r in subset], [r["dice"] for r in subset], label=shape, alpha=.7, s=20)
        axes[1, 1].scatter([r["target_voxels"] for r in subset], [100*r["relative_volume_offset"] for r in subset], alpha=.7, s=20)
        axes[1, 2].scatter([r["sigma"] for r in subset], [r["dice"] for r in subset], alpha=.7, s=20)
    axes[1, 0].set(title="Object size and overlap", xlabel="Target voxels", ylabel="Dice")
    axes[1, 0].legend()
    axes[1, 1].axhline(0, color="black", linewidth=.7)
    axes[1, 1].set(title="Signed volume error", xlabel="Target voxels", ylabel="100 * (predicted / target - 1), %")
    axes[1, 2].set(title="Object conductivity and overlap", xlabel="Object conductivity (background = 1)", ylabel="Dice")
    fig.tight_layout()
    fig.savefig(output / "diagnostics.png", dpi=160)
    plt.close(fig)


def evaluate_saved(args):
    from .data import file_hash, grid_from_dataset, read_json, write_json
    from .engine import load_checkpoint
    from .export_3d import save_comparison
    from .file_io import write_csv

    output = args.evaluation_dir
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.run_dir / "best.pt"
    checkpoint_hash = file_hash(checkpoint_path)
    checkpoint_epoch = load_checkpoint(checkpoint_path)["epoch"]
    grid = grid_from_dataset(args.data_root)
    manifest = read_rows(args.data_root / "manifest.csv")
    validation = [r for r in manifest if r["split"] == "val"]
    test = [r for r in manifest if r["split"] == "test"]
    calibration = calibrate(validation, output / "val_predictions", args.data_root, checkpoint_hash)
    # Persist the chosen threshold before reading any test probabilities or labels.
    write_json(output / "threshold_selection.json", calibration)
    rows, calibrated = assess(test, output / "test_predictions", args.data_root, grid,
                              checkpoint_hash, calibration["selected_threshold"])
    positive = [r for r in rows if not r["target_empty"]]
    groups = {s: statistics([r for r in rows if r["shape"] == s]) for s in sorted({r["shape"] for r in rows})}
    # Size group boundaries are derived from validation labels, not test performance.
    val_sizes = [int(r["voxels"]) for r in validation if int(r["voxels"]) > 0]
    cutoffs = np.quantile(val_sizes, [1/3, 2/3])
    size_groups = {}
    for i, name in enumerate(("small", "medium", "large")):
        subset = [r for r in positive if int(np.searchsorted(cutoffs, r["target_voxels"], side="right")) == i]
        size_groups[name] = statistics(subset)
    parity = {"compared_samples": 0, "identical_masks": 0, "different_voxels": 0,
              "maximum_probability_difference": 0.0}
    for r in rows:
        old = args.run_dir / "test_predictions" / r["sample_id"]
        fresh = output / "test_predictions" / r["sample_id"]
        if (old / "prediction_mask.npy").is_file() and (old / "foreground_probability.npy").is_file():
            old_info = read_json(old / "prediction_info.json")
            if any(old_info.get(k) != read_json(fresh / "prediction_info.json").get(k)
                   for k in ("checkpoint_sha256", "input_sha256", "label_sha256")):
                raise ValueError(f"Old/fresh provenance differs: {r['sample_id']}")
            parity["compared_samples"] += 1
            different = int(np.count_nonzero(np.load(old / "prediction_mask.npy", allow_pickle=False) !=
                                             np.load(fresh / "prediction_mask.npy", allow_pickle=False)))
            parity["identical_masks"] += int(different == 0)
            parity["different_voxels"] += different
            difference = float(np.max(np.abs(np.load(old / "foreground_probability.npy", allow_pickle=False) -
                                            np.load(fresh / "foreground_probability.npy", allow_pickle=False))))
            parity["maximum_probability_difference"] = max(parity["maximum_probability_difference"], difference)
    summary = {"created_utc": datetime.now(timezone.utc).isoformat(),
               "checkpoint_sha256": checkpoint_hash, "checkpoint_epoch": checkpoint_epoch, "grid": grid,
               "default_decision": "saved argmax mask; no postprocessing",
               "all_test": statistics(rows), "positive_test": statistics(positive), "by_shape": groups,
               "size_cutoffs_from_validation_voxels": cutoffs.tolist(), "by_size": size_groups,
               "size_cutoff_rule": "positive validation terciles; equality belongs to the higher group",
               "threshold_selected_on_validation": calibration["selected_threshold"],
               "calibrated_test": summarize(calibrated),
               "calibrated_positive_test": summarize([r for r in calibrated if not r["target_empty"]]),
               "reproducibility": parity,
               "worst_positive_samples": [{k: r[k] for k in ("sample_id", "shape", "dice", "target_voxels", "sigma")}
                                          for r in sorted(positive, key=lambda r: r["dice"])[:5]],
               "metric_definitions": {"surface": "voxel-centre 6-connected boundary; symmetric concatenated distances; physical spacing",
                                      "hausdorff95": "95th percentile of concatenated bidirectional surface distances",
                                      "empty_surface": "undefined (null); excluded from surface means",
                                      "aggregation": "arithmetic mean per sample; no voxel accuracy claim"}}
    write_json(output / "audit.json", summary)
    write_csv(output / "per_sample.csv", rows)
    write_csv(output / "calibrated_per_sample.csv", calibrated)
    write_csv(output / "validation_threshold_sweep.csv", calibration["sweep"])
    history = read_rows(args.run_dir / "history.csv")
    plots(output, rows, history, calibration)
    examples = sorted(positive, key=lambda r: r["dice"])[:3]
    for row in examples:
        folder = output / "test_predictions" / row["sample_id"]
        raw = np.load(args.data_root / "test" / row["sample_id"] / "jac_64.npy", allow_pickle=False)
        save_comparison(output / f"{row['sample_id']}_comparison.png", raw,
                        np.load(folder / "foreground_probability.npy", allow_pickle=False),
                        np.load(folder / "prediction_mask.npy", allow_pickle=False),
                        np.load(folder / "ground_truth.npy", allow_pickle=False), grid)
    shape_rows = "".join(f"<tr><td>{html.escape(s)}</td><td>{v['samples']}</td><td>{v['dice']:.4f}</td>"
                         f"<td>{v['precision']:.4f}</td><td>{v['recall']:.4f}</td></tr>" for s, v in groups.items())
    example_html = "".join(f"<h3>{r['sample_id']} — {r['shape']} — Dice {r['dice']:.4f}</h3>"
                           f"<img src='{r['sample_id']}_comparison.png' alt='Shared XYZ slices'>" for r in examples)
    p, a, c = summary["positive_test"], summary["all_test"], summary["calibrated_test"]
    size_rows = []
    for size, label in (("small", "Nhỏ"), ("medium", "Vừa"), ("large", "Lớn")):
        stats = size_groups[size]
        if stats["samples"]:
            size_rows.append(f"<tr><td>{label}</td><td>{stats['samples']}</td>"
                             f"<td>{stats['dice']:.4f}</td><td>{100*stats['relative_volume_offset']:+.1f}%</td></tr>")
    surface_distance = f"{p['surface_distance_mean']:.5f}" if p.get("surface_distance_mean") is not None else "—"
    hausdorff95 = f"{p['hausdorff95']:.5f}" if p.get("hausdorff95") is not None else "—"
    display_date = datetime.now(timezone(timedelta(hours=7))).strftime("%d/%m/%Y")
    document = f"""<!doctype html><html lang="vi"><meta charset="utf-8">
<title>Đánh giá tái tạo EIT — {display_date}</title>
<style>body{{font:16px/1.6 system-ui;max-width:1200px;margin:32px auto;padding:0 24px;color:#182435}}
img{{max-width:100%}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccd3dc;padding:8px 18px}}
code{{background:#eef1f6;padding:2px 5px}}a{{color:#1264a3}}</style>
<h1>Đánh giá tái tạo mô phỏng EIT</h1>
<p>Đã chạy lại phân đoạn vật thể từ JAC bằng <code>best.pt</code> ở epoch {checkpoint_epoch}
trên {len(validation)} mẫu validation và {len(test)} mẫu test. Checkpoint và ngưỡng xác suất
được chọn trên validation. Ngưỡng được cố định trước khi đánh giá test.</p>
<p>Dice trung bình trên toàn bộ test đạt <b>{a['dice']:.4f}</b> và IoU đạt <b>{a['iou']:.4f}</b>.
Dice trên {p['samples']} mẫu có vật thể đạt <b>{p['dice']:.4f}</b>.
Mô hình dự đoán đúng {a['both_empty_samples']} mẫu rỗng.</p>
<p>So với inference đã lưu: {parity['identical_masks']}/{parity['compared_samples']} mask giống hệt,
tổng {parity['different_voxels']} voxel khác; sai lệch xác suất tối đa {parity['maximum_probability_difference']:.3g}.
Số liệu bên dưới lấy từ lượt inference mới.</p>
<table><tr><th>Hình dạng</th><th>Số mẫu</th><th>Dice</th><th>Precision</th><th>Recall</th></tr>{shape_rows}</table>
<p>Trên mẫu có vật thể, precision đạt {p['precision']:.4f} và recall đạt {p['recall']:.4f}.
Có {p['dice_below_0_7']}/{p['samples']} mẫu vật thể có Dice dưới 0,7.</p>
<table><tr><th>Kích thước theo phân vị validation</th><th>Số mẫu</th><th>Dice</th>
<th>Chênh lệch thể tích trung bình</th></tr>{''.join(size_rows)}</table>
<p>Sai số tâm trung bình là {p['centroid_distance']:.5f} và sai số chiều cao Z là {p['height_z_error']:.5f}.
Khoảng cách bề mặt trung bình đạt {surface_distance} và HD95 đạt {hausdorff95}.
Các khoảng cách dùng đơn vị lưới <code>{grid['coordinate_unit']}</code>.
Hai chỉ số bề mặt chỉ tính trên các mẫu có cả hai mặt nạ khác rỗng.</p>
<p>Ngưỡng xác suất <b>{calibration['selected_threshold']:.3f}</b> được chọn trên validation.
Khi áp dụng lên test, Dice đạt <b>{c['dice']:.4f}</b> ({(c['dice']-a['dice'])*100:+.2f} điểm phần trăm so với argmax)
và sai số chiều cao Z trung bình đạt {c['height_z_error']:.5f}. Argmax là kết quả chính của lần chạy.</p>
<h2>Các hàm đánh giá</h2>
<ul><li>Dice = 2TP/(2TP + FP + FN) và IoU = TP/(TP + FP + FN) đo độ chồng lấp của hai mặt nạ.</li>
<li>Precision = TP/(TP + FP) và Recall = TP/(TP + FN) đo độ đúng và độ bao phủ của vùng vật thể.</li>
<li>Sai số tâm là khoảng cách Euclid giữa hai tâm. Chênh lệch thể tích là V dự đoán / V FEM − 1.</li>
<li>Khoảng cách bề mặt trung bình và HD95 lần lượt lấy trung bình và phân vị 95 của các khoảng cách gần nhất
giữa hai bề mặt theo cả hai hướng. Các điểm bề mặt là tâm voxel có mặt tiếp xúc với nền.</li></ul>
<h2>Biểu đồ và các ca lỗi cao</h2><img src="diagnostics.png" alt="Learning curves and held-out test diagnostics">
<p>Ba mẫu có vật thể có Dice thấp nhất trên tập test được hiển thị để xem vị trí và dạng sai lệch.</p>
{example_html}<p><a href="audit.json">Số liệu JSON</a> · <a href="per_sample.csv">CSV từng mẫu</a> ·
<a href="threshold_selection.json">Ngưỡng và provenance</a> · <a href="../report_3d/index.html">Báo cáo 3D gốc</a></p></html>"""
    (output / "index.html").write_text(document, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    inference = commands.add_parser("infer", help="predict masks and score samples with ground truth")
    inference.add_argument("--checkpoint", type=Path, required=True)
    source = inference.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", "--sample", type=Path, help="one NPY, one sample folder, or a tree of sample folders")
    source.add_argument("--data-root", type=Path, help="dataset with manifest.csv")
    inference.add_argument("--split", choices=("train", "val", "test", "all"), default="test")
    inference.add_argument("--output-dir", type=Path, required=True)
    inference.add_argument("--device", default="auto")
    inference.add_argument("--cpu-threads", type=int, default=4)
    inference.add_argument("--no-plots", action="store_true")
    inference.add_argument("--resume", action="store_true", help="reuse complete predictions from the same checkpoint/input")
    inference.set_defaults(run=run_inference)

    analysis = commands.add_parser("analyze", help="calibrate and assess saved validation/test predictions")
    analysis.add_argument("--data-root", type=Path, required=True)
    analysis.add_argument("--run-dir", type=Path, required=True)
    analysis.add_argument("--evaluation-dir", type=Path, required=True,
                        help="contains val_predictions and test_predictions from fresh inference")
    analysis.set_defaults(run=evaluate_saved)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
