"""Render XYZ comparison slices and export 3D surfaces, rotating GIFs and VTK volumes."""

import argparse
import base64
import csv
import html
import json
import os
import struct
import zipfile
from pathlib import Path

import numpy as np

from .data import grid_from_dataset, read_json, write_json
from .evaluate import summarize
from .file_io import write_csv


def save_comparison(path, raw, probability, prediction, target=None, grid=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    anchor = target if target is not None and target.any() else prediction
    if anchor.any():
        centre = np.rint(np.argwhere(anchor).mean(axis=0)).astype(int)
    else:
        centre = np.asarray(np.unravel_index(np.abs(raw).argmax(), raw.shape)) if np.any(raw) else np.asarray(raw.shape)//2
    arrays = [raw, probability, prediction]
    titles = ["JAC (raw)", "Foreground probability", "Prediction (argmax)"]
    if target is not None:
        arrays.append(target)
        titles.append("Ground truth (FEM)")
    fig, axes = plt.subplots(3, len(arrays), figsize=(3.7*len(arrays), 10), squeeze=False)
    # Each tuple is (fixed axis, horizontal axis, vertical axis).
    views = [(2, 0, 1), (1, 0, 2), (0, 1, 2)]
    names = "xyz"
    limit = max(float(np.max(np.abs(raw))), 1e-12)
    for row, (fixed, horizontal, vertical) in enumerate(views):
        for col, a in enumerate(arrays):
            # Identical transpose for input, probability, prediction and truth.
            image = np.take(a, int(centre[fixed]), axis=fixed).T
            options = {"cmap": "RdBu_r", "vmin": -limit, "vmax": limit} if col == 0 else {
                "cmap": "viridis", "vmin": 0, "vmax": 1}
            if grid:
                options["extent"] = [*grid["bounds"][horizontal], *grid["bounds"][vertical]]
            im = axes[row, col].imshow(image, origin="lower", aspect="equal", **options)
            axes[row, col].set(xlabel=names[horizontal], ylabel=names[vertical],
                               title=f"{titles[col]}\n{names[fixed]} index={centre[fixed]}")
            fig.colorbar(im, ax=axes[row, col], fraction=0.045)
    fig.suptitle("XYZ arrays; shared slice positions and orientation; no postprocessing", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def boundary_faces(mask, grid):
    """Return exterior voxel quads in physical XYZ; never clean or filter masks."""
    mask = np.asarray(mask, dtype=bool)
    edges = [np.linspace(lo, hi, n+1) for (lo, hi), n in zip(grid["bounds"], mask.shape)]
    result = []
    corners = np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]])
    for axis in range(3):
        other = [k for k in range(3) if k != axis]
        for direction in (-1, 1):
            neighbour = np.roll(mask, -direction, axis=axis)
            boundary = [slice(None)]*3
            boundary[axis] = -1 if direction == 1 else 0
            neighbour[tuple(boundary)] = False
            indices = np.argwhere(mask & ~neighbour)
            vertices = np.repeat(indices[:, None, :], 4, axis=1)
            vertices[:, :, axis] += int(direction == 1)
            vertices[:, :, other[0]] += corners[:, 0]
            vertices[:, :, other[1]] += corners[:, 1]
            quads = np.stack([edges[k][vertices[:, :, k]] for k in range(3)], axis=-1)
            natural_normal = 1 if axis % 2 == 0 else -1
            if natural_normal != direction:
                quads = quads[:, ::-1, :]  # outward-facing OBJ normals on every side
            result.append(quads)
    return np.concatenate(result) if result else np.empty((0, 4, 3))


def add_surface(ax, mask, grid, color, alpha=1.0):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    faces = boundary_faces(mask, grid)
    if len(faces):
        ax.add_collection3d(Poly3DCollection(faces, facecolor=color, edgecolor="none", alpha=alpha))


def setup_axes(ax, grid):
    bounds = grid["bounds"]
    ax.set(xlim=bounds[0], ylim=bounds[1], zlim=bounds[2], xlabel="X", ylabel="Y", zlabel="Z")
    ax.set_box_aspect([hi-lo for lo, hi in bounds])
    ax.view_init(elev=22, azim=-58)
    ax.tick_params(labelsize=7)
    radius = (bounds[0][1]-bounds[0][0])/2
    theta = np.linspace(0, 2*np.pi, 80)
    for z in (bounds[2][0], 0.8, 1.4, bounds[2][1]):
        ax.plot(radius*np.cos(theta), radius*np.sin(theta), np.full_like(theta, z),
                color="gray", alpha=.25, linewidth=.6)
    for angle in (0, np.pi/2, np.pi, 3*np.pi/2):
        ax.plot([radius*np.cos(angle)]*2, [radius*np.sin(angle)]*2, bounds[2],
                color="gray", alpha=.15, linewidth=.5)


def export_obj(path, mask, grid):
    faces = boundary_faces(mask, grid)
    with Path(path).open("w", encoding="ascii") as f:
        f.write("# XYZ physical voxel boundary; no smoothing or component removal\n")
        for vertex in faces.reshape(-1, 3):
            f.write("v %.8g %.8g %.8g\n" % tuple(vertex))
        for i in range(len(faces)):
            start = 4*i+1
            f.write(f"f {start} {start+1} {start+2} {start+3}\n")


def export_vti(path, prediction, target, probability, grid):
    """VTK cell data: 65 grid points delimit each axis of 64 voxel cells."""
    shape = grid["shape"]
    extent = " ".join(f"0 {n}" for n in shape)
    origin = " ".join(str(b[0]) for b in grid["bounds"])
    spacing = " ".join(str(v) for v in grid["spacing"])
    arrays = []
    for name, array, vtk_type, dtype in (("prediction", prediction, "UInt8", "u1"),
                                         ("ground_truth", target, "UInt8", "u1"),
                                         ("foreground_probability", probability, "Float32", "<f4")):
        payload = np.asarray(array, dtype=dtype).tobytes(order="F")  # VTK X varies fastest
        encoded = base64.b64encode(struct.pack("<I", len(payload))+payload).decode("ascii")
        arrays.append(f'<DataArray type="{vtk_type}" Name="{name}" format="binary">{encoded}</DataArray>')
    xml = ('<?xml version="1.0"?>\n<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt32">'
           f'<ImageData WholeExtent="{extent}" Origin="{origin}" Spacing="{spacing}">'
           f'<Piece Extent="{extent}"><PointData/><CellData Scalars="prediction">'
           + "".join(arrays) + '</CellData></Piece></ImageData></VTKFile>')
    Path(path).write_text(xml, encoding="ascii")


def representative_samples(root, predictions):
    with (Path(root)/"manifest.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    chosen = {}
    for row in rows:
        if row["split"] == "test" and (predictions/row["sample_id"]/"metrics.json").is_file():
            # First occurrence by manifest order, never best Dice / visual selection.
            chosen.setdefault((row["shape"], row.get("size_bin", "legacy")), row["sample_id"])
    return [(shape, sid) for shape in ("cylinder", "square", "triangle", "empty")
            for (kind, size), sid in sorted(chosen.items()) if kind == shape]


def summarize_by_size(rows):
    """Keep empty controls separate; never let large objects hide small-object errors."""
    groups = {}
    for row in rows:
        groups.setdefault((row["shape"], row["size_bin"]), []).append(row)
    return [{"shape": shape, "size_bin": size, "size_scale": group[0].get("size_scale"),
             **summarize(group)} for (shape, size), group in sorted(groups.items())]


def save_rotation(path, target, prediction, grid, title):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    fig = plt.figure(figsize=(8, 6))
    axes = [fig.add_subplot(1, 2, i+1, projection="3d") for i in range(2)]
    for ax, mask, color, name in zip(axes, (target, prediction), ("#e6b52f", "#1f91ca"),
                                     ("Ground truth", "Stage 2 prediction")):
        add_surface(ax, mask, grid, color)
        setup_axes(ax, grid)
        ax.set_title(name)
    fig.suptitle(title)
    fig.tight_layout()
    def update(frame):
        for ax in axes:
            ax.view_init(elev=22, azim=-58+frame*10)
        return []
    FuncAnimation(fig, update, frames=36, interval=125).save(path, writer=PillowWriter(fps=8), dpi=80)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-animations", action="store_true", help="Skip costly rotating GIFs; retain static 3D, OBJ and VTI")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grid = grid_from_dataset(args.data_root)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    with (args.data_root/"manifest.csv").open(newline="", encoding="utf-8-sig") as handle:
        expected_test = {r["sample_id"] for r in csv.DictReader(handle) if r["split"] == "test"}
    actual_test = {p.name for p in args.prediction_root.glob("sample_*") if (p/"metrics.json").is_file()}
    if actual_test != expected_test:
        raise ValueError("3D report requires predictions for exactly the complete test split")
    all_rows = []
    for folder in sorted(args.prediction_root.glob("sample_*")):
        metrics = read_json(folder/"metrics.json")
        meta = read_json(args.data_root/"test"/folder.name/"metadata.json")
        metrics.update(shape=meta["geometry"]["kind"], size_bin=meta.get("size_bin", "legacy"),
                       size_scale=meta.get("size_scale"), group_id=meta.get("group_id", folder.name),
                       object_height=meta["geometry"]["height"],
                       object_radius=meta["geometry"].get("radius", 0),
                       object_side=meta["geometry"].get("side", 0))
        all_rows.append(metrics)
        export_vti(folder/"volume_3d.vti", np.load(folder/"prediction_mask.npy"),
                   np.load(folder/"ground_truth.npy"), np.load(folder/"foreground_probability.npy"), grid)
        print(f"Exported VTK {folder.name}", flush=True)
    if not all_rows:
        raise ValueError("No evaluated test predictions")
    by_size = summarize_by_size(all_rows)
    write_csv(output/"metrics_by_shape_size.csv", by_size)
    write_csv(output/"test_metrics_with_sizes.csv", all_rows)
    chosen = representative_samples(args.data_root, args.prediction_root)
    fig = plt.figure(figsize=(15, 5*len(chosen)))
    examples = []
    rotations = []
    for row, (shape, sid) in enumerate(chosen):
        folder = args.prediction_root/sid
        prediction, target = np.load(folder/"prediction_mask.npy"), np.load(folder/"ground_truth.npy")
        raw = np.load(args.data_root/"test"/sid/"jac_64.npy")
        metrics = read_json(folder/"metrics.json")
        meta = read_json(args.data_root/"test"/sid/"metadata.json")
        size_bin = meta.get("size_bin", "legacy")
        peak = float(np.abs(raw).max())
        threshold = .4*peak
        for col in range(4):
            ax = fig.add_subplot(len(chosen), 4, row*4+col+1, projection="3d")
            if col == 0:
                if threshold > 0:
                    add_surface(ax, raw <= -threshold, grid, "#2676bd")
                    add_surface(ax, raw >= threshold, grid, "#cb3939")
                name = f"JAC: 40% of sample peak ({peak:.2g})"
            elif col == 1:
                add_surface(ax, target, grid, "#e6b52f")
                name = "Ground truth (FEM)"
            elif col == 2:
                add_surface(ax, prediction, grid, "#1f91ca")
                name = f"Prediction | Dice={metrics['dice']:.3f}"
            else:
                add_surface(ax, (prediction == 1) & (target == 1), grid, "#39a65a")
                add_surface(ax, (prediction == 1) & (target == 0), grid, "#de4e4e")
                add_surface(ax, (prediction == 0) & (target == 1), grid, "#e6b52f")
                name = "TP green / FP red / FN gold"
            setup_axes(ax, grid)
            ax.set_title(f"{sid} ({shape}, {size_bin})\n{name}", fontsize=9)
        destination = output/sid
        destination.mkdir(exist_ok=True)
        export_obj(destination/"prediction.obj", prediction, grid)
        export_obj(destination/"ground_truth.obj", target, grid)
        if shape != "empty" and not args.no_animations:
            rotations.append((destination/"rotation_3d.gif", target, prediction,
                              f"{sid} / {shape} / {size_bin} / Dice={metrics['dice']:.3f}"))
        examples.append({"sample_id": sid, "shape": shape, "dice": metrics["dice"],
                         "size_bin": size_bin, "size_scale": meta.get("size_scale"),
                         "group_id": meta.get("group_id", sid),
                         "selection": "first test sample of each shape and size in manifest order"})
    fig.suptitle("Held-out test: physical XYZ aspect ratio; argmax masks without postprocessing", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, .97])
    fig.savefig(output/"comparison_3d.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output/'comparison_3d.png'}", flush=True)
    for path, target, prediction, title in rotations:
        print(f"Rendering rotation: {path.parent.name}", flush=True)
        save_rotation(path, target, prediction, grid, title)
    with (args.run_dir/"history.csv").open(newline="", encoding="utf-8") as f:
        history = list(csv.DictReader(f))
    epochs = [int(r["epoch"]) for r in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for split in ("train", "val"):
        axes[0].plot(epochs, [float(r[split+"_loss"]) for r in history], label=split)
        axes[1].plot(epochs, [float(r[split+"_dice"]) for r in history], label=split)
    axes[2].step(epochs, [float(r["learning_rate"]) for r in history], where="post", label="learning rate")
    axes[2].set_yscale("log")
    for ax, name in zip(axes, ("Loss", "Foreground Dice", "Learning rate")):
        ax.set(xlabel="Epoch", ylabel=name); ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(output/"training_curves.png", dpi=130); plt.close(fig)
    nonempty = [r for r in all_rows if not r["target_empty"]]
    empty = [r for r in all_rows if r["target_empty"]]
    sample_count = len(read_json(args.run_dir/"split_manifest.json"))
    prediction_info = read_json(next(args.prediction_root.glob("sample_*/prediction_info.json")))
    prediction_link = Path(os.path.relpath(args.prediction_root, output)).as_posix()
    report = {"dataset_samples": sample_count, "training_epochs": max(epochs),
              "checkpoint_epoch": prediction_info["checkpoint_epoch"], "run_kind": prediction_info["run_kind"],
              "checkpoint": str(args.run_dir/"best.pt"),
              "checkpoint_selection": "validation macro foreground Dice", "grid": grid,
              "test_all": summarize(all_rows), "test_nonempty": summarize(nonempty),
              "test_empty": summarize(empty), "representative_examples": examples,
              "test_by_shape_size": by_size,
              "animations": not args.no_animations,
              "selection": "first occurrence of each shape and size; no test metric selection",
              "postprocessing": None, "all_test_volumes": prediction_link+"/<sample_id>/volume_3d.vti",
              "archive": "../results_3d.zip"}
    write_json(output/"report.json", report)
    lines = ["<!doctype html><meta charset='utf-8'><title>EIT 3D experiment</title>",
             "<style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:16px}img{max-width:100%}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ccc}</style>",
             f"<h1>EIT 3D: {sample_count} samples / {max(epochs)} epochs</h1>",
             f"<p>Test Dice (all): {report['test_all']['dice']:.4f}; nonempty: {report['test_nonempty']['dice']:.4f}. "
             "Checkpoint selected using validation only. Masks are raw argmax predictions.</p>",
             f"<p>Z-height MAE (all): {report['test_all']['height_z_mae']:.5f}. "
             f"Z-height RMSE (all): {report['test_all']['height_z_rmse']:.5f}. "
             f"For samples with objects, MAE is {report['test_nonempty']['height_z_mae']:.5f} "
             f"and RMSE is {report['test_nonempty']['height_z_rmse']:.5f} ({grid['coordinate_unit']}).</p>",
             "<p>XYZ physical aspect ratio. Position units: model_length_unit. JAC is shown at 40% of each sample's "
             "own absolute peak. An empty sample can show floating-point residuals at this relative threshold.</p>",
             "<img src='training_curves.png'><img src='comparison_3d.png'>",
             f"<p><a href='report.json'>Full metrics</a> / <a href='{prediction_link}/metrics.csv'>Per-sample CSV</a></p>"]
    lines.append("<p><a href='../results_3d.zip'>Download 3D results bundle</a></p>")
    lines.append("<h2>Test by shape and size</h2><p>Sizes below the training range evaluate size generalization. "
                 "Empty controls are reported separately. Coordinates use model length units.</p>"
                 "<p><a href='metrics_by_shape_size.csv'>Grouped CSV</a> / "
                 "<a href='test_metrics_with_sizes.csv'>All test sizes and metrics</a></p>"
                 "<table><tr><th>Shape</th><th>Size</th><th>Samples</th><th>Dice</th><th>IoU</th></tr>")
    for group in by_size:
        lines.append(f"<tr><td>{html.escape(group['shape'])}</td><td>{html.escape(group['size_bin'])}</td>"
                     f"<td>{group['samples']}</td><td>{group['dice']:.4f}</td><td>{group['iou']:.4f}</td></tr>")
    lines.append("</table>")
    for example in examples:
        sid = example["sample_id"]
        lines.append(f"<h2>{html.escape(sid)} / {html.escape(example['shape'])} / "
                     f"{html.escape(example['size_bin'])} / Dice {example['dice']:.4f}</h2>")
        if example["shape"] != "empty" and not args.no_animations:
            lines.append(f"<img src='{sid}/rotation_3d.gif'>")
        lines.append(f"<p><a href='{sid}/prediction.obj'>Prediction OBJ</a> / "
                     f"<a href='{sid}/ground_truth.obj'>Ground truth OBJ</a> / "
                     f"<a href='{prediction_link}/{sid}/volume_3d.vti'>VTK volume</a></p>")
    (output/"index.html").write_text("\n".join(lines), encoding="utf-8")
    with zipfile.ZipFile(output.parent/"results_3d.zip", "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                bundle.write(path, "report_3d/"+path.relative_to(output).as_posix())
        for name in ("history.csv", "config.json", "normalization.json", "split_manifest.json"):
            bundle.write(args.run_dir/name, name)
        for name in ("metrics.csv", "summary.json"):
            bundle.write(args.prediction_root/name, "test_predictions/"+name)
        for example in examples:
            sid = example["sample_id"]
            bundle.write(args.prediction_root/sid/"volume_3d.vti", f"test_predictions/{sid}/volume_3d.vti")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
