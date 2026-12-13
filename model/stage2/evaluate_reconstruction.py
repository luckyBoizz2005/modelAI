"""Audit saved inference, calibrating thresholds on validation before reading test.

Run after stage2.infer has produced separate validation and test directories.
Writes JSON/CSV, scientific plots and a local HTML report; does not train a model.
"""

import argparse
import csv
import html
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .data import file_hash, grid_from_dataset, read_json, write_json
from .engine import load_checkpoint
from .metrics import segmentation_metrics, summarize


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def overlap(prediction, target):
    p, t = int(prediction.sum()), int(target.sum())
    intersection = int(np.count_nonzero(prediction & target))
    return 1.0 if p + t == 0 else 2 * intersection / (p + t)


def load_sample(root, row, data_root, checkpoint_hash):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--evaluation-dir", type=Path, required=True,
                        help="contains val_predictions and test_predictions from fresh inference")
    args = parser.parse_args()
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
    write_rows(output / "per_sample.csv", rows)
    write_rows(output / "calibrated_per_sample.csv", calibrated)
    write_rows(output / "validation_threshold_sweep.csv", calibration["sweep"])
    history = read_rows(args.run_dir / "history.csv")
    plots(output, rows, history, calibration)
    from .visualization import save_comparison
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


if __name__ == "__main__":
    main()
