import json
import time
from pathlib import Path


class JsonlWriter:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "a", buffering=1)

    def write(self, **row):
        row.setdefault("t", time.time())
        self._f.write(json.dumps(row) + "\n")

    def close(self):
        self._f.close()
