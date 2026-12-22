"""Content-addressed incremental compilation cache (#7)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


def cache_key(ir, extra: str = "") -> str:
    h = hashlib.sha256()
    h.update(ir.stable_hash().encode())
    if extra:
        h.update(extra.encode())
    return h.hexdigest()


class CompileCache:
    def __init__(self, cache_dir: str = ".xaglab_cache"):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "index.json"
        self.index = {}
        if self.index_path.exists():
            try:
                self.index = json.loads(self.index_path.read_text())
            except Exception:
                self.index = {}

    def _save_index(self):
        self.index_path.write_text(json.dumps(self.index, indent=2, sort_keys=True))

    def lookup(self, key: str):
        rec = self.index.get(key)
        if not rec:
            return None
        p = self.dir / rec["file"]
        if not p.exists():
            return None
        return p

    def store(self, ir, source_path: str, extra: str = "") -> str:
        key = cache_key(ir, extra)
        ext = Path(source_path).suffix or ".bin"
        dst = self.dir / f"{key}{ext}"
        if Path(source_path).resolve() != dst.resolve():
            shutil.copy2(source_path, dst)
        self.index[key] = {
            "file": dst.name,
            "hash": ir.stable_hash(),
            "kind": "emit",
            "ccx": sum(1 for o in ir.ops if o.get("kind") == "CCX"),
        }
        self._save_index()
        return key

    def store_json(self, key: str, obj) -> Path:
        dst = self.dir / f"{key}.json"
        dst.write_text(json.dumps(obj, sort_keys=True, indent=2))
        return dst
