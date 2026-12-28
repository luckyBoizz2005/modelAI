"""Strict pairing, existing splits, train-only normalization and physical grid."""
# Doc data va chuan hoa du lieu
import csv
import hashlib
import json
from pathlib import Path


import numpy as np
import torch
from torch.utils.data import Dataset


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(64 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_voltage_input(filename):
    return str(filename).lower().endswith(".csv")


def checked_voltages(path, expected_length=None):
    text = Path(path).read_text(encoding="utf-8-sig").replace(",", "\n")
    values = np.fromstring(text, sep="\n", dtype=np.float32)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{path}: expected 1D voltage vector, got {values.shape}")
    if expected_length is not None and values.size != expected_length:
        raise ValueError(f"{path}: expected {expected_length} voltage measurements, got {values.size}")
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: non-finite voltage values")
    return values


def checked_volume(path, shape, label=False, *, compact_label=False):
    a = np.load(path, allow_pickle=False)
    if a.shape != tuple(shape) or not np.issubdtype(a.dtype, np.number):
        raise ValueError(f"{path}: expected numeric XYZ {tuple(shape)}, got {a.shape}/{a.dtype}")
    if np.iscomplexobj(a) or (a.dtype.kind == "f" and not np.isfinite(a).all()):
        raise ValueError(f"{path}: non-real or NaN/Inf values")
    if label:
        binary = (a.min() >= 0 and a.max() <= 1 if a.dtype.kind in "iu"
                  else np.all((a == 0) | (a == 1)))
        if not binary:
            raise ValueError(f"{path}: ground truth must be a binary mask containing only 0 and 1")
        return a.astype(np.uint8 if compact_label else np.int64, copy=False)
    return a.astype(np.float32, copy=False)


def grid_from_dataset(root):
    config = read_json(Path(root) / "model/config.json")
    shape = config["grid_size"]
    if shape != [64, 64, 64]:
        raise ValueError(f"This data contract requires [64,64,64], got {shape}")
    radius, height = float(config["radius"]), float(config["height"])
    if radius <= 0 or height <= 0:
        raise ValueError("Invalid physical bounding box")
    bounds = [[-radius, radius], [-radius, radius], [0.0, height]]
    # Keep the grid source identifier used by existing Stage 2 checkpoints.
    return {"axes": "x,y,z", "shape": shape, "bounds": bounds,
            "spacing": [(hi-lo)/n for (lo, hi), n in zip(bounds, shape)],
            "coordinate_unit": config.get("length_unit", "model_length_unit"),
            "voxel_locations": "cell_centres", "source": "dataset/eit_config.m and generate_eit_dataset.m"}


def read_tank(root, shape):
    path = Path(root) / "model/tank_mask.npy"
    if not path.is_file():
        return np.ones(shape, dtype=bool), False
    mask = checked_volume(path, shape, label=True).astype(bool)
    if not mask.any():
        raise ValueError("Tank mask is empty")
    return mask, True


def validate_metadata(meta, sample_id, split=None):
    if meta.get("axes") != "x,y,z":
        raise ValueError(f"{sample_id}: metadata must explicitly declare axes='x,y,z'")
    if meta.get("sample_id") != sample_id:
        raise ValueError(f"{sample_id}: metadata sample_id mismatch")
    if split is not None and meta.get("split") != split:
        raise ValueError(f"{sample_id}: metadata split mismatch")


def dataset_records(root, input_filename="jac_64.npy", label_filename="binary_model.npy"):
    root = Path(root).resolve()
    grid = grid_from_dataset(root)
    tank, has_tank = read_tank(root, grid["shape"])
    voltage_mode = is_voltage_input(input_filename)
    expected_measurements = None
    if voltage_mode:
        cfg = read_json(root / "model/config.json")
        expected_measurements = cfg.get("n_measurements") or cfg.get("measurement_count")
    with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    records, seen, groups, label_splits = [], set(), {}, {}
    for row in manifest:
        sid, split = row["sample_id"], row["split"]
        if sid in seen or split not in ("train", "val", "test") or Path(sid).name != sid:
            raise ValueError(f"Duplicate/invalid sample or split: {sid}/{split}")
        seen.add(sid)
        folder = root / split / sid
        if not folder.resolve().is_relative_to(root):
            raise ValueError("Sample path escapes dataset root")
        meta = read_json(folder / "metadata.json")
        validate_metadata(meta, sid, split)
        if voltage_mode:
            checked_voltages(folder / input_filename, expected_measurements)
        else:
            checked_volume(folder / input_filename, grid["shape"])
        label = checked_volume(folder / label_filename, grid["shape"], label=True, compact_label=True)
        if (label[~tank] != 0).any():
            raise ValueError(f"{sid}: label extends outside the tank")
        # Honor explicit source IDs. Also detect repeated nonempty geometries/labels.
        group = next((str(meta[k]) for k in ("group_id", "geometry_id", "base_geometry_id",
                                           "original_sample_id") if k in meta), None)
        if group is None:
            geometry = meta.get("geometry")
            group = ("geometry:" + json.dumps(geometry, sort_keys=True)
                     if geometry and geometry.get("kind") != "empty" else "sample:" + sid)
        if group in groups and groups[group] != split:
            raise ValueError(f"Geometry group leaks across splits: {sid}")
        groups[group] = split
        if label.any():
            fingerprint = hashlib.sha256(np.ascontiguousarray(label)).hexdigest()
            if fingerprint in label_splits and label_splits[fingerprint] != split:
                raise ValueError(f"Identical nonempty label found across splits: {sid}")
            label_splits[fingerprint] = split
        records.append({"sample_id": sid, "split": split, "group_id": group,
                        "input": f"{split}/{sid}/{input_filename}",
                        "label": f"{split}/{sid}/{label_filename}",
                        "input_sha256": file_hash(folder / input_filename),
                        "label_sha256": file_hash(folder / label_filename)})
    for split in ("train", "val", "test"):
        if not any(r["split"] == split for r in records):
            raise ValueError(f"Missing or empty existing split: {split}")
    return records, grid, tank, has_tank


def fit_normalization(root, records, shape, tank):
    count, mean, m2 = 0, 0.0, 0.0
    train = [r for r in records if r["split"] == "train"]
    voltage_mode = bool(train) and is_voltage_input(train[0]["input"])
    for record in train:
        if voltage_mode:
            values = checked_voltages(Path(root) / record["input"]).astype(np.float64)
        else:
            values = checked_volume(Path(root) / record["input"], shape)[tank].astype(np.float64)
        n, batch_mean = values.size, float(values.mean())
        delta = batch_mean - mean
        m2 += float(np.square(values - batch_mean).sum()) + delta**2 * count*n/(count+n)
        mean += delta*n/(count+n)
        count += n
    if count == 0:
        raise ValueError("No training voxels for normalization")
    std = float(np.sqrt(m2/count))
    if not np.isfinite(std) or std < 1e-12:
        raise ValueError("Training input has zero/invalid standard deviation")
    method = ("global_population_mean_std_train_inputs" if voltage_mode
              else "global_per_channel_population_mean_std_inside_valid_domain")
    return {"mean": [mean], "std": [std], "voxel_count": count,
            "fit_split": "train", "sample_ids": [r["sample_id"] for r in train],
            "method": method}


def normalize(x, stats, tank):
    if len(stats["mean"]) != 1 or len(stats["std"]) != 1 or stats["std"][0] <= 0:
        raise ValueError("Invalid one-channel normalization")
    x = np.array(x, dtype=np.float32, order="C", copy=True)
    x -= stats["mean"][0]
    x /= stats["std"][0]
    if x.ndim == 1:
        if not np.isfinite(x).all():
            raise ValueError("Non-finite normalized input")
        return x
    x[~tank] = 0.0
    if not np.isfinite(x).all():
        raise ValueError("Non-finite normalized input")
    return x[None]


class EITDataset(Dataset):
    def __init__(self, root, records, grid, stats, tank, *, cache_samples=False, compact_targets=False):
        self.root, self.records = Path(root), records
        self.grid, self.stats, self.tank = grid, stats, tank
        self.cache = {} if cache_samples else None
        self.compact_targets = compact_targets

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        cached = self.cache.get(index) if self.cache is not None else None
        if cached is not None:
            inputs, target = cached
            if not self.compact_targets:
                target = target.long()
        else:
            if is_voltage_input(r["input"]):
                x = checked_voltages(self.root / r["input"])
            else:
                x = checked_volume(self.root / r["input"], self.grid["shape"])
            inputs = torch.from_numpy(normalize(x, self.stats, self.tank))
            del x
            y = checked_volume(self.root / r["label"], self.grid["shape"], label=True,
                               compact_label=self.compact_targets)
            target = torch.from_numpy(y)
            if self.cache is not None:
                self.cache[index] = inputs, target.to(dtype=torch.uint8)
        return {"input": inputs, "target": target, "sample_id": r["sample_id"]}
