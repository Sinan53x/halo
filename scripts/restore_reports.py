"""Restore saved evaluation JSON for diagnostics. Verifies original bytes and rejects conflicting files."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import re


def restore(source: Path, root: Path) -> int:
    manifest = json.loads((source / "reports.json").read_text(encoding="utf-8"))
    for name, meta in manifest.items():
        if not re.fullmatch(r"eval_results(?:_r[2-6])?/(?:[\w.-]+/)?[\w.-]+\.json", name) or ".." in name:
            raise ValueError(f"Unexpected report path {name}")
        dst = root / name
        if not dst.resolve().is_relative_to(root.resolve()) or dst.is_symlink():
            raise ValueError(f"Unsafe destination {name}")
        with gzip.open(source / (name + ".gz"), "rb") as f:
            payload = f.read(10_000_001)
        if len(payload) > 10_000_000 or sha256(payload).hexdigest() != meta["sha256"]:
            raise ValueError(f"Integrity check failed for {name}")
        if dst.exists():
            if dst.read_bytes() != payload:
                raise ValueError(f"Will not overwrite modified report {name}")
            continue
        dst.parent.mkdir(exist_ok=True, parents=True)
        with dst.open("xb") as f:
            f.write(payload)
    return len(manifest)


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[1]
    print(f"Verified {restore(repo / 'evidence', repo)} saved reports")
