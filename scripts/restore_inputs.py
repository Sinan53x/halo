"""Download the pinned scene splits and optional offline DPO replay files. Does not run training."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
REPO = "Sinanxv/comicloc-r4-replay"
REVISION = "629111979f7c0b1aa49425fca9c2363626349427"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Also restore model rollouts and DPO comparison files")
    args = parser.parse_args()
    roots = {"data": ROOT / "data"}
    if args.replay:
        roots["rest_em"] = Path(os.environ.get("COMICLOC_EVIDENCE_DIR", "~/.cache/comicloc/rest_em")).expanduser()
    files = json.loads((ROOT / "data/built-r4/replay_hashes.json").read_text())
    restored = 0
    for name, digest in files.items():
        folder, rel = name.split("/", 1)
        if folder not in roots:
            continue
        path = roots[folder] / rel
        if not path.resolve().is_relative_to(roots[folder].resolve()) or path.is_symlink():
            raise ValueError(f"Unsafe path {name}")
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Conflicting file {name}")
        else:
            src = hf_hub_download(REPO, name + ".gz", repo_type="dataset", revision=REVISION)
            with gzip.open(src, "rb") as f:
                raw = f.read(60_000_001)
            if len(raw) > 60_000_000 or hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Checksum failed for {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(raw)
        restored += 1
    print(f"Verified {restored} replay inputs at {REVISION}")


if __name__ == "__main__":
    main()
