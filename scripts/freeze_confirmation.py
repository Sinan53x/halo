"""Freeze an additional evaluation set after checkpoint selection using the original scene generator."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from comicloc.eval.fresh_eval_gen import (
    GENERATOR_VERSION, TrainIndex, contamination_report, generate_scenes, normalize,
)
from comicloc.eval.run_eval import rows_digest


def extract(row):
    if "bubbles" in row:
        return row
    if "scene" in row:
        return json.loads(row["scene"]) if isinstance(row["scene"], str) else row["scene"]
    chat = row.get("messages") or row["prompt"]
    text = next(message["content"] for message in chat if message["role"] == "user")
    return json.JSONDecoder().raw_decode(text.split("<scene>", 1)[1].lstrip())[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exclude", type=Path, nargs="+", required=True,
                        help="Prior scene files or training splits containing scene payloads")
    parser.add_argument("--output", type=Path, default=Path("data/confirmation"))
    args = parser.parse_args()
    history = []
    inputs = []
    for path in sorted(set(args.exclude)):
        content = path.read_bytes()
        raw = [json.loads(line) for line in content.splitlines() if line.strip()]
        rows = [extract(r) for r in raw if r.get("row_type") != "replay"]
        if not rows or any(not r.get("scene_id") or "bubbles" not in r for r in rows):
            raise ValueError(f"Invalid exclusions in {path}")
        history.extend(rows)
        inputs.append({"file": "/".join(path.parts[-3:]), "rows": len(rows), "sha256": sha256(content).hexdigest()})
    index = TrainIndex.from_rows(history)
    scenes = generate_scenes(seed=1214, count=100, index=index)
    report = contamination_report(scenes, index)
    if report["contaminated"]:
        raise ValueError(report)
    rows = [s.to_dict() for s in scenes]
    lines = Counter(normalize(b.text_src) for s in scenes for b in s.bubbles)
    report.update(generator=GENERATOR_VERSION, seed=1214, inputs=inputs, canonical_sha256=rows_digest(rows),
                  languages=dict(Counter(s.source_lang for s in scenes)),
                  repeated_source_lines_within_set=sum(n - 1 for n in lines.values()),
                  previous_unique_scene_ids=len({r["scene_id"] for r in history}),
                  injection_scenes=sum(s.is_injection_test for s in scenes))
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, text in [("confirmation.jsonl", "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)),
                           ("checks.json", json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n")]:
        dst = args.output / filename
        if dst.exists() and dst.read_text(encoding="utf-8") != text:
            raise ValueError(f"Refusing to overwrite frozen output {dst}")
        dst.write_text(text, encoding="utf-8")
    print({k: v for k, v in report.items() if k != "inputs"})


if __name__ == "__main__":
    main()
