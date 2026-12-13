"""One bounded H200 evaluation on the Halo vLLM image. Requires the existing comicloc-runs volume."""
import json
from pathlib import Path
import subprocess
import sys
import time
import tempfile

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
if modal.is_local():
    from modal_app import vllm_image
    image = vllm_image.add_local_file(ROOT / "scripts/run_full_eval.sh", "/comicloc/scripts/run_full_eval.sh")
else:
    image = None
volume = modal.Volume.from_name("comicloc-runs", version=2)

app = modal.App("comicloc-release-eval")
MODEL = "/outputs/comicloc-r4-soup-dpo-i1-i2"
REPO = "Sinanxv/comicloc-qwen3-4b-r4-champion"


@app.function(image=image, gpu="H200", volumes={"/outputs": volume}, timeout=1550, retries=0, max_containers=1)
def score(public: bool, confirmation: str) -> dict:
    volume.reload()
    if public:
        import os
        os.environ["HF_HOME"] = "/tmp/empty_hf"
    source = "hf://datasets/Sinanxv/comicloc-scenes/eval.jsonl" if public else "/outputs/eval_data/eval.jsonl"
    trained = REPO if public else MODEL
    results = {}
    with tempfile.TemporaryDirectory() as temp:
        files = {"heldout": source}
        if confirmation:
            test = Path(temp) / "confirmation.jsonl"
            test.write_text(confirmation)
            files["confirmation"] = str(test)
        for split, path in files.items():
            start = time.monotonic()
            output = Path(temp) / split
            subprocess.run(["bash", "scripts/run_full_eval.sh", "--eval-file", path, "--trained", trained,
                            "--output-dir", str(output)], cwd="/comicloc", check=True)
            results[split] = {name: json.loads((output / f"{name}.json").read_text()) for name in ("base", "trained")}
            results[split]["elapsed_seconds"] = round(time.monotonic() - start, 2)
    return results


@app.local_entrypoint()
def run(execute: bool = False, public: bool = False, confirmation_file: str = "", output: str = ""):
    if not execute or not output:
        raise SystemExit("Pass --execute and a new --output path to launch a single H200 (1550 s timeout).")
    dest = Path(output)
    if dest.exists():
        raise FileExistsError(dest)
    confirmation = Path(confirmation_file).read_text() if confirmation_file else ""
    if confirmation:
        rows = [json.loads(line) for line in confirmation.splitlines() if line.strip()]
        sys.path.insert(0, str(ROOT))
        from comicloc.eval.run_eval import rows_digest
        if rows_digest(rows) != "9453279078700913e77dc48158312627c1ed272029c0c01b5a3726b9c03cbbcf":
            raise ValueError("Unexpected confirmation set")
    result = score.remote(public, confirmation)
    dest.mkdir(parents=True)
    for split, reports in result.items():
        for arm in ("base", "trained"):
            report = reports[arm]
            if not report["keyless"] or report["seeds"] != [42, 43, 44]:
                raise ValueError("Wrong evaluation conditions")
            (dest / f"{split}_{arm}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(split, reports["elapsed_seconds"], "seconds")
    (dest / "timings.json").write_text(json.dumps({k: v["elapsed_seconds"] for k, v in result.items()}))
