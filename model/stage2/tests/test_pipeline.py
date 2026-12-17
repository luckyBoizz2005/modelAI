"""Run: python -m unittest discover -s stage2/tests -v."""

import csv
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from stage2.data import (EITDataset, checked_volume, dataset_records,
                         fit_normalization, normalize)
from stage2.engine import (load_checkpoint, random_state, restore_random_state,
                           save_checkpoint, seed_everything, segmentation_loss)
from stage2.evaluate import segmentation_metrics, summarize
from stage2.model import ResidualUNet3D


ROOT = Path(__file__).resolve().parents[2] / "dataset/dataset_eit_2ring16_5000"


class MetricsTests(unittest.TestCase):
    def test_empty_conventions_and_undefined_centroids(self):
        zero = np.zeros((8, 8, 8), dtype=np.uint8)
        one = zero.copy()
        one[1, 2, 3] = 1
        empty = segmentation_metrics(zero, zero)
        self.assertEqual((empty["dice"], empty["iou"]), (1.0, 1.0))
        self.assertIsNone(empty["centroid_distance"])
        for p, t in ((one, zero), (zero, one)):
            r = segmentation_metrics(p, t)
            self.assertEqual((r["dice"], r["iou"]), (0.0, 0.0))
            self.assertIsNone(r["centroid_distance"])
        summary = summarize([empty, segmentation_metrics(one, one)])
        self.assertEqual(summary["centroid_undefined_samples"], 1)
        self.assertEqual(summary["dice"], 1.0)

    def test_physical_axis_errors_and_height(self):
        p = np.zeros((8, 8, 8), dtype=np.uint8)
        t = p.copy()
        t[1, 1, 1] = 1
        p[2, 3, 4:6] = 1
        grid = {"spacing": [.1, .2, .3], "coordinate_unit": "model_length_unit"}
        r = segmentation_metrics(p, t, grid)
        np.testing.assert_allclose([r[f"centroid_{a}_offset"] for a in "xyz"], [.1, .4, 1.05])
        self.assertAlmostEqual(r["height_z_error"], .3)

    def test_average_is_per_sample(self):
        t = np.ones((4, 4, 4), dtype=np.uint8)
        good, bad = segmentation_metrics(t, t), segmentation_metrics(np.zeros_like(t), t)
        summary = summarize([good, bad])
        self.assertEqual(summary["dice"], .5)
        self.assertEqual(summary["height_z_mae"], 2.0)
        self.assertEqual(summary["height_z_mae"], summary["height_z_error"])
        self.assertAlmostEqual(summary["height_z_rmse"], np.sqrt(8))


class DataTests(unittest.TestCase):
    def test_reject_shape_nonfinite_and_nonbinary_label(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "volume.npy"
            np.save(path, np.zeros((2, 2, 3)))
            with self.assertRaises(ValueError):
                checked_volume(path, (2, 2, 2))
            np.save(path, np.full((2, 2, 2), np.nan))
            with self.assertRaises(ValueError):
                checked_volume(path, (2, 2, 2))
            np.save(path, np.full((2, 2, 2), .5))
            with self.assertRaises(ValueError):
                checked_volume(path, (2, 2, 2), label=True)

    def test_normalization_uses_only_train_inside_tank(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            values = np.arange(8, dtype=np.float32).reshape(2, 2, 2)-4
            np.save(root / "train.npy", values)
            tank = np.zeros((2, 2, 2), dtype=bool)
            tank[0] = True
            # The validation file does not exist: fitting must never access it.
            records = [{"split": "train", "input": "train.npy", "sample_id": "train"},
                       {"split": "val", "input": "must_not_be_read.npy", "sample_id": "val"}]
            stats = fit_normalization(root, records, values.shape, tank)
            self.assertAlmostEqual(stats["mean"][0], float(values[tank].mean()))
            self.assertEqual(stats["sample_ids"], ["train"])
            result = normalize(values, stats, tank)
            self.assertEqual(result.shape, (1, 2, 2, 2))
            np.testing.assert_array_equal(result[0][~tank], 0)
            np.testing.assert_allclose(result[0][tank].mean(), 0, atol=1e-7)

    @unittest.skipUnless((ROOT / "manifest.csv").is_file(), "Real dataset not available")
    def test_real_dataset_pairing_xyz_and_dtypes(self):
        with (ROOT / "manifest.csv").open(encoding="utf-8-sig", newline="") as manifest:
            rows = list(csv.DictReader(manifest))
        splits = ("train", "val", "test")
        self.assertEqual([sum(row["split"] == split for row in rows) for split in splits],
                         [4000, 500, 500])
        selected = [next(row for row in rows if row["split"] == split) for split in splits]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model").mkdir()
            for filename in ("config.json", "tank_mask.npy"):
                shutil.copyfile(ROOT / "model" / filename, root / "model" / filename)
            for row in selected:
                folder = Path(row["split"]) / row["sample_id"]
                (root / folder).mkdir(parents=True)
                for filename in ("metadata.json", "jac_64.npy", "binary_model.npy"):
                    shutil.copyfile(ROOT / folder / filename, root / folder / filename)
            with (root / "manifest.csv").open("w", encoding="utf-8", newline="") as manifest:
                writer = csv.DictWriter(manifest, fieldnames=list(selected[0]))
                writer.writeheader()
                writer.writerows(selected)

            records, grid, tank, _ = dataset_records(root)
            stats = fit_normalization(root, records, grid["shape"], tank)
            sample = EITDataset(root, records[:1], grid, stats, tank)[0]
            self.assertEqual(sample["input"].shape, (1, 64, 64, 64))
            self.assertEqual(sample["input"].dtype, torch.float32)
            self.assertEqual(sample["target"].dtype, torch.long)
            expected = np.load(ROOT / records[0]["label"])
            np.testing.assert_array_equal(sample["target"].numpy(), expected)
            self.assertEqual(grid["axes"], "x,y,z")


class ModelTests(unittest.TestCase):
    def test_shape_finite_backward_and_projection(self):
        torch.set_num_threads(2)
        model = ResidualUNet3D(base_channels=3)
        x = torch.zeros((1, 1, 16, 16, 16))
        target = torch.zeros((1, 16, 16, 16), dtype=torch.long)
        target[:, 6:10, 5:9, 7:12] = 1
        logits = model(x)
        self.assertEqual(logits.shape, (1, 2, 16, 16, 16))
        loss = segmentation_loss(logits, target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_checkpoint_weights_only_roundtrip_and_rng(self):
        seed_everything(123)
        model = ResidualUNet3D(base_channels=2)
        state = random_state()
        reference = torch.rand(4)
        restore_random_state(state)
        torch.testing.assert_close(torch.rand(4), reference)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(path, {"format_version": 1, "model_state_dict": model.state_dict(), "rng_state": state})
            restored = load_checkpoint(path)
            other = ResidualUNet3D(base_channels=2)
            other.load_state_dict(restored["model_state_dict"])
            for p, q in zip(model.parameters(), other.parameters()):
                torch.testing.assert_close(p, q, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
