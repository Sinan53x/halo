"""Optional local 4-bit smoke test. Uses the official harness with greedy MLX decoding."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

from comicloc.eval.harness import run_conversations
from comicloc.schema import ComicScene, LocalizationOutput


class Local:
    name = "mlx"
    def __init__(self, path):
        self.model, self.tokenizer = load(str(path))
        self.tokens = 0

    def generate(self, convs, seed):
        (conv,) = convs
        prompt = self.tokenizer.apply_chat_template(conv.messages, tools=conv.tools, tokenize=False,
                                                     add_generation_prompt=True)
        reply = []
        for part in stream_generate(self.model, self.tokenizer, prompt, max_tokens=2048,
                                    sampler=make_sampler(temp=0)):
            reply.append(part.text)
        self.tokens += part.generation_tokens
        return ["".join(reply)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--scenes", type=Path, default=Path("data/built/comicloc-scenes/eval.jsonl"))
    parser.add_argument("--episode37", action="store_true", help="Run all eight Korean pages in page order")
    parser.add_argument("--out", type=Path, default=Path("data/mlx_smoke.json"))
    args = parser.parse_args()
    scenes = {s.scene_id: s for s in (ComicScene.from_dict(json.loads(line)) for line in args.scenes.read_text().splitlines())}
    start = perf_counter()
    backend = Local(args.model)
    report = {"load_seconds": round(perf_counter() - start, 3),
              "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
              "os": platform.mac_ver()[0], "mlx_lm": version("mlx-lm"), "mlx": version("mlx"),
              "model_bytes": sum(p.stat().st_size for p in args.model.glob("*.safetensors")),
              "quantization": json.loads((args.model / "config.json").read_text())["quantization"], "pages": []}
    selected = [f"pc_ep37_p{i:02}_kr" for i in range(1, 9)] if args.episode37 else [
        "pc_ep24_p06_kr", "pc_ep16_p05_kr", "pc_ep26_p02_kr"]
    for sid in selected:
        backend.tokens = 0
        start = perf_counter()
        conv, = run_conversations(backend, [scenes[sid]], seed=42)
        duration = perf_counter() - start
        output, errors = LocalizationOutput.parse(conv.final_text or "")
        row = {"scene_id": sid, "seconds": round(duration, 3), "tokens": backend.tokens,
               "end_to_end_tokens_per_second": round(backend.tokens / duration, 2), "turns": conv.turns,
               "calls": conv.tool_calls, "tool_errors": conv.tool_errors,
               "parsed": output is not None and not errors, "final": conv.final_text}
        print({k: v for k, v in row.items() if k != "final"}, flush=True)
        report["pages"].append(row)
    report["mlx_peak_bytes"] = mx.get_peak_memory()
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
