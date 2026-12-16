"""Atomic output with bounded retries for temporary Windows file locks."""
"Ghi ket qu vao file csv va json"
import csv
import json
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


def replace_with_retry(source, destination, attempts=7):
    for attempt in range(attempts):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05 * 2**attempt)


@contextmanager
def atomic_output(path):
    """Keep the previous output intact until its replacement is complete."""
    path = Path(path)
    descriptor, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        yield temporary
        replace_with_retry(temporary, path)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass  # Cleanup must not hide the original write/replace failure.


def write_csv(path, rows):
    if not rows:
        return
    with atomic_output(path) as temporary:
        with temporary.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def write_json_atomic(path, payload, *, best_effort=False):
    try:
        with atomic_output(path) as temporary:
            temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError as error:
        if not best_effort:
            raise
        # Progress/status are telemetry; checkpoint failures still raise normally.
        print(f"Could not update {path}: {error}; continuing job", file=sys.stderr, flush=True)
        return False
    return True
