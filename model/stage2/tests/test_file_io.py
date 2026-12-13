"""Regression checks for file locks interrupting an otherwise healthy training job."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from stage2.file_io import atomic_output, write_json_atomic


class AtomicOutputTests(unittest.TestCase):
    def test_temporary_lock_retries_and_preserves_previous_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.json"
            path.write_text('{"epoch": 11}', encoding="utf-8")
            replace = os.replace
            calls = []

            def locked_then_available(source, destination):
                calls.append(destination)
                if len(calls) < 3:
                    self.assertEqual(json.loads(path.read_text())["epoch"], 11)
                    raise PermissionError("reader temporarily locked the file")
                replace(source, destination)

            with patch("stage2.file_io.os.replace", side_effect=locked_then_available), \
                    patch("stage2.file_io.time.sleep"):
                self.assertTrue(write_json_atomic(path, {"epoch": 12}))
            self.assertEqual(len(calls), 3)
            self.assertEqual(json.loads(path.read_text())["epoch"], 12)
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_locked_telemetry_does_not_abort_training(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.json"
            path.write_text("previous", encoding="utf-8")
            with patch("stage2.file_io.os.replace", side_effect=PermissionError("locked")) as replace, \
                    patch("stage2.file_io.time.sleep"), patch("sys.stderr"):
                self.assertFalse(write_json_atomic(path, {"epoch": 12}, best_effort=True))
            self.assertEqual(replace.call_count, 7)
            self.assertEqual(path.read_text(), "previous")
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_required_output_failure_is_not_silenced(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            path.write_bytes(b"previous checkpoint")
            with patch("stage2.file_io.os.replace", side_effect=PermissionError("locked")), \
                    patch("stage2.file_io.time.sleep"):
                with self.assertRaises(PermissionError):
                    with atomic_output(path) as temporary:
                        temporary.write_bytes(b"replacement checkpoint")
            self.assertEqual(path.read_bytes(), b"previous checkpoint")
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_serialization_error_is_not_silenced_for_telemetry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.json"
            with self.assertRaises(TypeError):
                write_json_atomic(path, {"bad": object()}, best_effort=True)
            self.assertFalse(path.exists())
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
