"""Contract tests for direct H_MULTI voltage segmentation."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from stage2.data import checked_input, fit_normalization, normalize
from stage2.model import VoltageToVolume


class DirectVoltageTests(unittest.TestCase):
    def test_input_and_train_only_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.savetxt(root / "train.csv", np.linspace(-1, 1, 1344), delimiter=",")
            np.savetxt(root / "test.csv", np.full(1344, 1000), delimiter=",")
            records = [{"input": "train.csv", "split": "train", "sample_id": "train"},
                       {"input": "test.csv", "split": "test", "sample_id": "test"}]
            values = checked_input(root / "train.csv", (64, 64, 64))
            stats = fit_normalization(root, records, (64, 64, 64), np.ones((64, 64, 64), bool))
            self.assertAlmostEqual(stats["mean"][0], 0, places=6)
            self.assertEqual(normalize(values, stats, None).shape, (1344,))
            np.savetxt(root / "bad.csv", np.ones(10), delimiter=",")
            with self.assertRaises(ValueError):
                checked_input(root / "bad.csv", (64, 64, 64))

    def test_network_output_and_gradients(self):
        model = VoltageToVolume(base_channels=1)
        output = model(torch.randn(1, 1344))
        self.assertEqual(tuple(output.shape), (1, 2, 64, 64, 64))
        output.mean().backward()
        self.assertIsNotNone(model.project.weight.grad)
        with self.assertRaises(ValueError):
            model(torch.randn(1, 100))


if __name__ == "__main__":
    unittest.main()
