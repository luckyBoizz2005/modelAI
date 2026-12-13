"""Check the dashboard does not mistake pending training for completed work."""

import json
import tempfile
import unittest
from pathlib import Path

from stage2.progress_dashboard import render_dashboard, write_dashboard


class DashboardTests(unittest.TestCase):
    def test_generation_counts_and_power_off_limit_are_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            page = render_dashboard({"state": "running", "phase": "generation_and_stage1",
                                     "raw_samples": 5000, "stage1_samples": 2750}, directory, [])
            self.assertIn("5,000 / 5,000", page)
            self.assertIn("2,750 / 5,000", page)
            self.assertIn("55.0%", page)
            self.assertIn("Chờ dữ liệu", page)
            self.assertIn("Tắt nguồn hoặc sleep sẽ dừng tính toán", page)
            self.assertIn("chưa có máy chủ cloud được cấu hình", page)

    def test_early_stopping_keeps_actual_epoch_count(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "training_status.json").write_text(json.dumps({
                "state": "early_stopped", "completed_epochs": 7, "best_validation_dice": .82,
                "early_stopping": {"bad_epochs": 5}}), encoding="utf-8")
            page = render_dashboard({"state": "running", "phase": "test_inference"}, run, [])
            self.assertIn("7 / 50", page)
            self.assertIn("Dừng sớm", page)
            self.assertIn("0.8200", page)
            self.assertIn("5 / 10", page)

    def test_source_state_is_preserved_and_errors_are_escaped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = json.dumps({"state": "failed", "phase": "training", "error": "<script>bad()</script>"})
            (root / "status.json").write_text(original, encoding="utf-8")
            self.assertTrue(write_dashboard(root, root))
            self.assertEqual((root / "status.json").read_text(encoding="utf-8"), original)
            page = (root / "progress.html").read_text(encoding="utf-8")
            self.assertIn("&lt;script&gt;bad()&lt;/script&gt;", page)
            self.assertNotIn("<script>bad()</script>", page)


if __name__ == "__main__":
    unittest.main()
