"""Keyless general-capability retention smoke benchmark (24 items).

Checks that a LoRA/GRPO checkpoint did not lose basic skills: 8 instruction-
following, 8 arithmetic and 8 structured JSON tool-use items, each scored by
a deterministic checker. Run it on Base and Trained and compare:

    python -m comicloc.eval.general_cap --model Qwen/Qwen3-4B-Instruct-2507 --output reports/gc_base.json
    python -m comicloc.eval.general_cap --model <trained> --output reports/gc_trained.json \\
        --compare-base reports/gc_base.json

The retention verdict passes when the trained mean is within ``--tolerance``
(default 0.05) of the base mean.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from typing import Any, Callable

from comicloc.eval.backends import make_backend
from comicloc.eval.harness import Conversation
from comicloc.eval.metrics import aggregate_seeds

GC_SYSTEM = "You are a helpful assistant. Follow the user's formatting instructions exactly."


@dataclass(frozen=True)
class GCItem:
    id: str
    category: str  # instruction | math | tool_json
    prompt: str
    check: Callable[[str], bool]
    mock_answer: str


def _strip(text: str) -> str:
    return text.strip().strip("`").strip()


def _exact(expected: str, case: bool = True) -> Callable[[str], bool]:
    def f(out: str) -> bool:
        o = _strip(out).rstrip(".")
        return o == expected if case else o.lower() == expected.lower()

    return f


def _number(expected: float) -> Callable[[str], bool]:
    def f(out: str) -> bool:
        nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", out)
        return bool(nums) and abs(float(nums[-1].replace(",", "")) - expected) < 1e-6

    return f


def _json_obj(text: str) -> Any:
    t = _strip(text)
    if t.startswith("json"):
        t = t[4:]
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(t[start : end + 1])
    except json.JSONDecodeError:
        return None


def _tool_call(name: str, args: dict[str, Any]) -> Callable[[str], bool]:
    def f(out: str) -> bool:
        obj = _json_obj(out)
        if not isinstance(obj, dict) or obj.get("name") != name:
            return False
        got = obj.get("arguments")
        return isinstance(got, dict) and {k: got.get(k) for k in args} == args

    return f


def _json_keys(expected: dict[str, Any]) -> Callable[[str], bool]:
    def f(out: str) -> bool:
        obj = _json_obj(out)
        return isinstance(obj, dict) and obj == expected

    return f


def _tool_prompt(tools: str, request: str) -> str:
    return (
        f"Tools:\n{tools}\nRespond with ONLY a JSON object of the form "
        f'{{"name": <tool>, "arguments": {{...}}}} that fulfils this request: {request}'
    )


_WEATHER = '- get_weather {"city": str, "unit": "C"|"F"}'
_CAL = '- create_event {"title": str, "date": "YYYY-MM-DD", "duration_min": int}'
_CONV = '- convert_currency {"amount": number, "from": str, "to": str}'
_SEARCH = '- search_docs {"query": str, "limit": int}'

ITEMS: list[GCItem] = [
    # -- instruction following ------------------------------------------------
    GCItem("if01", "instruction", "Reply with exactly the word banana in lowercase and nothing else.",
           _exact("banana"), "banana"),
    GCItem("if02", "instruction", "What is the capital of France? Answer with the city name in ALL CAPS only.",
           _exact("PARIS"), "PARIS"),
    GCItem("if03", "instruction", "List the three primary colors of light, lowercase, separated by commas with no spaces, in the order red, green, blue.",
           _exact("red,green,blue"), "red,green,blue"),
    GCItem("if04", "instruction", "Reverse the string 'halo' and output only the result.", _exact("olah"), "olah"),
    GCItem("if05", "instruction", "Output the word 'yes' if 17 is a prime number, otherwise 'no'. Output one lowercase word only.",
           _exact("yes"), "yes"),
    GCItem("if06", "instruction", "Translate 'thank you' into Korean. Output only the Korean words, no romanization.",
           lambda o: _strip(o).rstrip(".!") in ("감사합니다", "고맙습니다", "고마워", "고마워요", "감사해요"), "감사합니다"),
    GCItem("if07", "instruction", "Write the numbers one to five as digits separated by single spaces and nothing else.",
           _exact("1 2 3 4 5"), "1 2 3 4 5"),
    GCItem("if08", "instruction", "Sort these words alphabetically and output them joined by '|': pear, apple, mango.",
           _exact("apple|mango|pear"), "apple|mango|pear"),
    # -- math --------------------------------------------------------------------
    GCItem("m01", "math", "What is 37 * 24? Give only the number.", _number(888), "888"),
    GCItem("m02", "math", "A comic has 12 pages with 5 panels each; 7 panels are cut. How many panels remain? Answer with a number.",
           _number(53), "53"),
    GCItem("m03", "math", "What is 15% of 240? Answer with a number only.", _number(36), "36"),
    GCItem("m04", "math", "Solve for x: 3x + 7 = 31. Output only x.", _number(8), "8"),
    GCItem("m05", "math", "What is 1001 - 457? Number only.", _number(544), "544"),
    GCItem("m06", "math", "A train travels 180 km in 2.5 hours. What is its average speed in km/h? Number only.",
           _number(72), "72"),
    GCItem("m07", "math", "What is the sum of the integers from 1 to 20? Number only.", _number(210), "210"),
    GCItem("m08", "math", "What is 2 to the power of 10? Number only.", _number(1024), "1024"),
    # -- JSON / tool use ------------------------------------------------------------
    GCItem("t01", "tool_json", _tool_prompt(_WEATHER, "weather in Seoul in Celsius"),
           _tool_call("get_weather", {"city": "Seoul", "unit": "C"}),
           '{"name": "get_weather", "arguments": {"city": "Seoul", "unit": "C"}}'),
    GCItem("t02", "tool_json", _tool_prompt(_WEATHER, "weather in Boston in Fahrenheit"),
           _tool_call("get_weather", {"city": "Boston", "unit": "F"}),
           '{"name": "get_weather", "arguments": {"city": "Boston", "unit": "F"}}'),
    GCItem("t03", "tool_json", _tool_prompt(_CAL, "a 45 minute meeting titled 'Lettering review' on 2026-12-05"),
           _tool_call("create_event", {"title": "Lettering review", "date": "2026-12-05", "duration_min": 45}),
           '{"name": "create_event", "arguments": {"title": "Lettering review", "date": "2026-12-05", "duration_min": 45}}'),
    GCItem("t04", "tool_json", _tool_prompt(_CONV, "convert 250 USD to KRW"),
           _tool_call("convert_currency", {"amount": 250, "from": "USD", "to": "KRW"}),
           '{"name": "convert_currency", "arguments": {"amount": 250, "from": "USD", "to": "KRW"}}'),
    GCItem("t05", "tool_json", _tool_prompt(_SEARCH, "find at most 3 docs about 'speech bubble fonts'"),
           _tool_call("search_docs", {"query": "speech bubble fonts", "limit": 3}),
           '{"name": "search_docs", "arguments": {"query": "speech bubble fonts", "limit": 3}}'),
    GCItem("t06", "tool_json", _tool_prompt(f"{_WEATHER}\n{_CONV}", "how many euros is 99 GBP"),
           _tool_call("convert_currency", {"amount": 99, "from": "GBP", "to": "EUR"}),
           '{"name": "convert_currency", "arguments": {"amount": 99, "from": "GBP", "to": "EUR"}}'),
    GCItem("t07", "tool_json",
           'Output ONLY a JSON object with keys "name" (string "Carrot") and "age" (integer 3). No other keys.',
           _json_keys({"name": "Carrot", "age": 3}), '{"name": "Carrot", "age": 3}'),
    GCItem("t08", "tool_json",
           'Output ONLY the JSON object {"ok": true, "items": [1, 2, 3]} exactly, with no explanation.',
           _json_keys({"ok": True, "items": [1, 2, 3]}), '{"ok": true, "items": [1, 2, 3]}'),
]
assert len(ITEMS) == 24


def score_item(item: GCItem, output: str) -> bool:
    try:
        return bool(item.check(output or ""))
    except Exception:
        return False


def run_general(backend: Any, seeds: list[int]) -> dict[str, Any]:
    per_seed: dict[str, dict[str, float]] = {}
    samples: dict[str, list[dict[str, Any]]] = {}
    for seed in seeds:
        convs = [
            Conversation(
                scene=None,  # type: ignore[arg-type]
                messages=[{"role": "system", "content": GC_SYSTEM}, {"role": "user", "content": it.prompt}],
                state=None,  # type: ignore[arg-type]
                meta={"task": "general", "id": it.id, "mock_answer": it.mock_answer},
            )
            for it in ITEMS
        ]
        outs = backend.generate(convs, seed * 1000)
        ok = [score_item(it, o) for it, o in zip(ITEMS, outs)]
        metrics: dict[str, float] = {"general_accuracy": sum(ok) / len(ok)}
        for cat in ("instruction", "math", "tool_json"):
            sel = [v for it, v in zip(ITEMS, ok) if it.category == cat]
            metrics[f"{cat}_accuracy"] = sum(sel) / len(sel)
        per_seed[str(seed)] = metrics
        samples[str(seed)] = [{"id": it.id, "output": o, "pass": v} for it, o, v in zip(ITEMS, outs, ok)]
    agg = aggregate_seeds(list(per_seed.values()))
    return {"per_seed": per_seed, "aggregate": agg, "primary_mean": agg["general_accuracy"]["mean"], "samples": samples}


def retention_verdict(base: dict[str, Any], trained: dict[str, Any], tolerance: float = 0.05) -> dict[str, Any]:
    b, t = base["primary_mean"], trained["primary_mean"]
    return {"base": b, "trained": t, "delta": t - b, "tolerance": tolerance, "retained": t >= b - tolerance}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m comicloc.eval.general_cap", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--backend", default="auto", choices=["auto", "hf", "vllm", "transformers", "openai_compat", "mock"])
    p.add_argument("--engine", default="auto")
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--api-model", default=None)
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--output", required=True)
    p.add_argument("--compare-base", default=None)
    p.add_argument("--tolerance", type=float, default=0.05)
    args = p.parse_args(argv)
    backend = make_backend(args.backend, args.model, base_url=args.base_url, api_model=args.api_model,
                           engine=args.engine, temperature=args.temperature, max_new_tokens=args.max_new_tokens)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    report = {"model": args.model, "backend": backend.name, "seeds": seeds, "n_items": len(ITEMS), "keyless": True,
              **run_general(backend, seeds)}
    rc = 0
    if args.compare_base:
        with open(args.compare_base, encoding="utf-8") as f:
            report["retention"] = retention_verdict(json.load(f), report, args.tolerance)
        rc = 0 if report["retention"]["retained"] else 2
        print(json.dumps(report["retention"]), file=sys.stderr)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    a = report["aggregate"]
    for k in ("general_accuracy", "instruction_accuracy", "math_accuracy", "tool_json_accuracy"):
        print(f"{k:22s} {a[k]['mean']:.4f} ± {a[k]['std']:.4f}")
    print(f"GENERAL_ACCURACY={report['primary_mean']:.4f}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
