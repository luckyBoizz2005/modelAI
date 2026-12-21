"""Regression tests for early stopping and transferring a checkpoint to new data."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from stage2 import train
from stage2.engine import EarlyStopping, load_checkpoint, save_checkpoint
from stage2.model import ResidualUNet3D


class EarlyStoppingTests(unittest.TestCase):
    def test_exactly_five_nonimproving_epochs_and_reset(self):
        stopper = EarlyStopping(5)
        self.assertFalse(stopper.step(.8, 0))
        for epoch in range(1, 5):
            self.assertFalse(stopper.step(.8, epoch))
        self.assertTrue(stopper.step(.79, 5))
        self.assertEqual(stopper.best_epoch, 0)
        self.assertFalse(stopper.step(.81, 6))
        self.assertEqual(stopper.bad_epochs, 0)

    def test_resume_preserves_patience_and_minimum_delta(self):
        stopper = EarlyStopping(5, .001)
        stopper.step(.8, 0)
        stopper.step(.8005, 1)
        stopper.step(.79, 2)
        other = EarlyStopping(5, .001)
        other.load_state_dict(stopper.state_dict())
        self.assertEqual(other.bad_epochs, 2)
        for epoch in (3, 4):
            self.assertFalse(other.step(.8, epoch))
        self.assertTrue(other.step(.8, 5))
        with self.assertRaises(ValueError):
            EarlyStopping(10, .001).load_state_dict(other.state_dict())

    def test_disabled_and_invalid_settings(self):
        stopper = EarlyStopping(0)
        for epoch in range(20):
            self.assertFalse(stopper.step(.5, epoch))
        for patience, delta in ((-1, 0), (5, -1), (5, float("nan"))):
            with self.assertRaises(ValueError):
                EarlyStopping(patience, delta)


class TransferTrainingTests(unittest.TestCase):
    def test_new_validation_baseline_best_weights_and_resume_after_stop(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, source = root / "new_run", root / "source.pt"
            model_config = {"in_channels": 1, "out_channels": 2, "base_channels": 2}
            model = ResidualUNet3D(**model_config)
            with torch.no_grad():
                model.head.bias.fill_(.125)
            grid = {"shape": [8, 8, 8], "axes": "x,y,z"}
            tank = np.ones((8, 8, 8), dtype=bool)
            stats = {"mean": [0.0], "std": [1.0]}
            save_checkpoint(source, {
                "format_version": 1, "model_state_dict": model.state_dict(),
                "model_config": model_config, "grid": grid, "tank_mask": torch.from_numpy(tank),
                "normalization": stats, "split_manifest": [], "epoch": 20,
                "best_validation_dice": .99, "train_config": {"data_root": "source_data"},
                "data_contract": {"input_filename": "jac_64.npy", "label_filename": "binary_model.npy"}})
            config = {"data_root": "new_data", "output_dir": str(output),
                      "model": model_config, "input_filename": "jac_64.npy",
                      "label_filename": "binary_model.npy", "batch_size": 2, "epochs": 50,
                      "learning_rate": .0001, "weight_decay": .00001, "grad_clip": 1.0,
                      "learning_rate_schedule": [{"start_epoch": 1, "learning_rate": .0001},
                                                 {"start_epoch": 3, "learning_rate": .00005},
                                                 {"start_epoch": 5, "learning_rate": .00001}],
                      "seed": 42, "amp": False, "device": "cpu", "cpu_threads": 2,
                      "num_workers": 0, "early_stopping_patience": 5}
            config_file = root / "config.json"
            config_file.write_text(json.dumps(config), encoding="utf-8")
            records = [{"sample_id": split, "split": split, "group_id": "geometry:" + split,
                        "input": "unused.npy", "label": "unused.npy", "label_sha256": split}
                       for split in ("train", "val", "test")]
            scores = iter([.7] + [.69] * 5)

            def fake_epoch(model, loader, device, grid, optimizer=None, *args, **kwargs):
                if optimizer is not None:
                    with torch.no_grad():
                        model.head.bias.add_(.1)
                    score = .69
                else:
                    score = next(scores)
                return ({"loss": .2, "dice": score, "iou": .5, "precision": .8,
                         "recall": .8, "samples": 1}, [{"sample_id": "val", "dice": score}])

            arguments = ["stage2.train", "--config", str(config_file), "--init-checkpoint", str(source)]
            with patch("sys.argv", arguments), patch.object(train, "dataset_records", return_value=(records, grid, tank, True)), \
                    patch.object(train, "run_epoch", side_effect=RuntimeError("interrupted baseline")):
                with self.assertRaisesRegex(RuntimeError, "interrupted baseline"):
                    train.main()
            pending = load_checkpoint(output / "last.pt")
            self.assertEqual(pending["epoch"], 0)
            self.assertTrue(pending["initial_validation_pending"])
            torch.testing.assert_close(pending["model_state_dict"]["head.bias"], model.head.bias)
            with patch("sys.argv", ["stage2.train", "--resume", str(output / "last.pt")]), \
                    patch.object(train, "dataset_records", return_value=(records, grid, tank, True)), \
                    patch.object(train, "run_epoch", side_effect=fake_epoch):
                train.main()
            last, best = load_checkpoint(output / "last.pt"), load_checkpoint(output / "best.pt")
            self.assertEqual(last["epoch"], 5)
            self.assertEqual(last["early_stopping_state"]["bad_epochs"], 5)
            self.assertEqual(best["epoch"], 0)
            self.assertEqual(best["best_validation_dice"], .7)  # Source's .99 must not be reused.
            torch.testing.assert_close(best["model_state_dict"]["head.bias"], model.head.bias)
            self.assertEqual(last["normalization"], stats)
            self.assertEqual(last["train_config"]["initialization"]["source_epoch"], 20)
            self.assertEqual(len(last["history"]), 5)
            self.assertEqual([row["learning_rate"] for row in last["history"]],
                             [.0001, .0001, .00005, .00005, .00001])
            self.assertEqual(last["optimizer_state_dict"]["param_groups"][0]["lr"], .00001)
            self.assertEqual(json.loads((output / "training_status.json").read_text())["state"], "early_stopped")
            with patch("sys.argv", ["stage2.train", "--resume", str(output / "last.pt")]), \
                    patch.object(train, "dataset_records", return_value=(records, grid, tank, True)), \
                    patch.object(train, "run_epoch") as execute:
                train.main()
                execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
