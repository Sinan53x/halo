"""Post-hackathon local multi-page manhwa/comic localization runner.

Talks to an OpenAI-compatible chat-completions endpoint serving a quantized Qwen3-4B GGUF, such as:

- Ollama: ``--backend ollama`` (default ``http://localhost:11434/v1``)
- llama.cpp ``llama-server``: ``--backend llama-server`` (default ``http://localhost:8080/v1``)
- MLX ``mlx_lm.server``: ``--backend mlx`` (default ``http://localhost:8080/v1``)

The runner executes ComicLoc's four localization tools locally and carries one persistent glossary per episode from
page 1 through page N. It uses only the Python standard library, so it runs unchanged on an M4 Mac Mini or a Linux/ROCm
machine with an RX 7700 XT; the model server owns all hardware-specific inference.

Examples::

    python -m comicloc.pipeline.local_manhwa --demo-dry-run
    python -m comicloc.pipeline.local_manhwa --chapter chapter.jsonl --backend ollama --model qwen3:4b --out out.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from comicloc.env.prompts import SYSTEM_PROMPT, build_user_prompt
from comicloc.env.tools import TOOL_SCHEMAS, EpisodeState, dispatch_tool, tool_result_text
from comicloc.schema import ComicScene, LocalizationOutput

BACKEND_URLS = {
    "ollama": "http://localhost:11434/v1",
    "llama-server": "http://localhost:8080/v1",
    "mlx": "http://localhost:8080/v1",
    "openai-compatible": "http://localhost:8000/v1",
}
DEFAULT_MODELS = {
    "ollama": "qwen3:4b",
    "llama-server": "qwen3-4b-instruct",
    "mlx": "qwen3-4b-instruct",
    "openai-compatible": "qwen3-4b-instruct",
}

Transport = Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_chapter(path: str | Path) -> list[ComicScene]:
    """Load scenes from JSONL, a JSON list, or a JSON object with ``scenes``/``pages``."""
    path = Path(path)
    if path.suffix == ".jsonl":
        rows = read_jsonl(path)
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            rows = data
        elif isinstance(data, dict):
            rows = data.get("scenes", data.get("pages", []))
        else:
            rows = []
    scenes: list[ComicScene] = []
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("scene"), dict):
            row = row["scene"]
        scenes.append(ComicScene.from_dict(row))
    return sort_scenes(scenes)


def sort_scenes(scenes: Iterable[ComicScene]) -> list[ComicScene]:
    return sorted(scenes, key=lambda s: (s.episode_id, s.page_num, s.scene_id))


@dataclass
class OpenAICompatibleClient:
    """Tiny stdlib OpenAI-compatible chat-completions client."""

    base_url: str
    model: str
    api_key: str | None = None
    timeout_s: float = 120.0
    temperature: float = 0.2
    max_tokens: int = 2048
    transport: Transport | None = None

    def chat(self, messages: list[dict[str, Any]], *, tools: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            payload["tools"] = TOOL_SCHEMAS
            payload["tool_choice"] = "auto"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = self.base_url.rstrip("/") + "/chat/completions"
        if self.transport is not None:
            return self.transport(url, payload, headers, self.timeout_s)
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"model server HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"cannot reach model server at {self.base_url}: {exc.reason}") from exc


def response_message(response: Mapping[str, Any]) -> dict[str, Any]:
    try:
        message = response["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"model server returned no choices[0].message: {response!r}") from exc
    if not isinstance(message, dict):
        raise TypeError("model server returned a non-object chat message")
    return message


def parse_tool_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if raw is None:
        return {}
    try:
        value = json.loads(str(raw))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def merge_persistent_glossary(state: EpisodeState, glossary: Mapping[str, str]) -> None:
    """Merge prior page terms without overriding the new page's locked seed or character names."""
    from comicloc.env.tools import GlossaryEntry

    for src, en in glossary.items():
        if src not in state.glossary:
            state.glossary[src] = GlossaryEntry(str(en), locked=False, origin="agent")


def apply_final_glossary_updates(state: EpisodeState, output: LocalizationOutput | None) -> None:
    if output and output.glossary_updates:
        dispatch_tool(state, "update_glossary", {"entries": output.glossary_updates})


def run_model_scene(
    scene: ComicScene,
    client: OpenAICompatibleClient,
    persistent_glossary: Mapping[str, str],
    *,
    max_tool_rounds: int = 8,
) -> dict[str, Any]:
    """Localize one page through the OpenAI tool-calling loop, then return output and updated glossary."""
    state = EpisodeState.from_scene(scene)
    merge_persistent_glossary(state, persistent_glossary)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(scene)},
    ]
    tool_rounds = 0
    final_content = ""
    while True:
        message = response_message(client.chat(messages, tools=True))
        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            tool_rounds += 1
            if tool_rounds > max_tool_rounds:
                raise RuntimeError(f"tool round budget exhausted for {scene.scene_id}")
            assistant_message = {
                "role": "assistant",
                "content": message.get("content") or "",
                "tool_calls": tool_calls,
            }
            messages.append(assistant_message)
            for call in tool_calls:
                fn = (call.get("function") or {})
                name = str(fn.get("name", ""))
                args = parse_tool_arguments(fn.get("arguments"))
                try:
                    result = dispatch_tool(state, name, args)
                    content = tool_result_text(result)
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    content = json.dumps({"error": str(exc)}, ensure_ascii=False)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(call.get("id", f"call_{len(messages)}")),
                        "name": name,
                        "content": content,
                    }
                )
            continue
        final_content = str(message.get("content") or "")
        output, errors = LocalizationOutput.parse(final_content)
        if output is not None:
            apply_final_glossary_updates(state, output)
        return {
            "scene_id": scene.scene_id,
            "episode_id": scene.episode_id,
            "page_num": scene.page_num,
            "content": final_content,
            "output": output.to_dict() if output else None,
            "parse_errors": errors,
            "glossary": state.glossary_map(),
            "tool_calls": len(state.calls),
            "tool_names": [name for name, _args in state.calls],
            "tool_rounds": tool_rounds,
        }


def pseudo_translation(text: str) -> str:
    """Readable fallback for demo pages that intentionally carry no gold reference."""
    replacements = {
        "안녕": "Hello",
        "고마워": "Thanks",
        "쾅": "BANG",
        "쿵": "THUD",
    }
    for src, en in replacements.items():
        if src in text:
            return en + "!"
    return "Untranslated demo line"


def run_dry_scene(scene: ComicScene, persistent_glossary: Mapping[str, str]) -> dict[str, Any]:
    """Deterministic no-network flow that exercises the same four tools and glossary persistence."""
    state = EpisodeState.from_scene(scene)
    merge_persistent_glossary(state, persistent_glossary)
    dispatch_tool(state, "lookup_glossary", {"terms": []})

    additions = {
        str(k): str(v)
        for k, v in (scene.extra.get("glossary_additions") or {}).items()
        if str(k) not in state.glossary
    }
    if additions:
        dispatch_tool(state, "update_glossary", {"entries": additions})

    items = sorted(scene.bubbles, key=lambda b: b.order) + sorted(scene.sfx, key=lambda s: s.order)
    translations: dict[str, str] = {}
    for item in items:
        text = (item.reference_en or pseudo_translation(item.text_src)).strip()
        translations[item.id] = text[: max(1, item.char_budget)]
        dispatch_tool(
            state,
            "check_bubble_fit",
            {"bubble_id": item.id, "candidate_text": translations[item.id]},
        )
    draft = [{"id": item.id, "text_en": translations[item.id]} for item in items]
    dispatch_tool(state, "check_continuity", {"draft_translations": draft})

    final = {
        "scene_id": scene.scene_id,
        "translations": [
            {"id": b.id, "text_en": translations[b.id]} for b in sorted(scene.bubbles, key=lambda x: x.order)
        ],
        "sfx_translations": [
            {"id": s.id, "text_en": translations[s.id]} for s in sorted(scene.sfx, key=lambda x: x.order)
        ],
        "glossary_updates": additions,
    }
    return {
        "scene_id": scene.scene_id,
        "episode_id": scene.episode_id,
        "page_num": scene.page_num,
        "content": json.dumps(final, ensure_ascii=False, separators=(",", ":")),
        "output": final,
        "parse_errors": [],
        "glossary": state.glossary_map(),
        "tool_calls": len(state.calls),
        "tool_names": [name for name, _args in state.calls],
        "tool_rounds": 1,
    }


def run_chapter(
    scenes: Sequence[ComicScene],
    *,
    client: OpenAICompatibleClient | None = None,
    dry_run: bool = False,
    max_tool_rounds: int = 8,
) -> dict[str, Any]:
    """Run pages in order while carrying one glossary per episode across page boundaries."""
    if not scenes:
        raise ValueError("chapter has no scenes")
    ordered = sort_scenes(scenes)
    glossaries: dict[str, dict[str, str]] = {}
    pages: list[dict[str, Any]] = []
    started = time.time()
    for scene in ordered:
        prior = glossaries.get(scene.episode_id, {})
        if dry_run:
            page = run_dry_scene(scene, prior)
        else:
            if client is None:
                raise ValueError("client is required unless dry_run=True")
            page = run_model_scene(scene, client, prior, max_tool_rounds=max_tool_rounds)
        glossaries[scene.episode_id] = dict(page["glossary"])
        pages.append(page)
    episodes: dict[str, dict[str, Any]] = {}
    for page in pages:
        ep = episodes.setdefault(page["episode_id"], {"pages": [], "page_count": 0, "glossary": {}})
        ep["pages"].append(page["scene_id"])
        ep["page_count"] += 1
        ep["glossary"] = glossaries[page["episode_id"]]
    return {
        "runner": "comicloc-local-manhwa",
        "dry_run": dry_run,
        "page_count": len(pages),
        "episode_count": len(episodes),
        "elapsed_s": round(time.time() - started, 3),
        "pages": pages,
        "episodes": episodes,
        "glossaries": glossaries,
    }


def demo_scenes() -> list[ComicScene]:
    """A tiny original two-page demo chapter with a term introduced on page 1 and reused on page 2."""
    rows = [
        {
            "scene_id": "demo_ep01_p01_ko",
            "episode_id": "demo_ep01",
            "page_num": 1,
            "source_lang": "ko",
            "target_lang": "en",
            "source": "demo",
            "license": "Apache-2.0",
            "attribution": "ComicLoc-Agent demo text, Apache-2.0",
            "split": "eval",
            "genre": "fantasy",
            "panel_summary": "Mira finds a grimoire in the archive.",
            "glossary_seed": {"미라": "Mira"},
            "characters": [
                {"id": "mira", "name_src": "미라", "name_en": "Mira", "speech_style": "curious, casual"},
                {"id": "reno", "name_src": "레노", "name_en": "Reno", "speech_style": "calm, formal"},
            ],
            "bubbles": [
                {"id": "b01", "order": 1, "kind": "dialogue", "speaker": "mira", "addressee": "reno",
                 "honorific_level": "banmal", "text_src": "레노, 이 마법서 좀 봐!", "bbox": [40, 40, 250, 110],
                 "char_budget": 32, "reference_en": "Reno, look at this grimoire!"},
                {"id": "b02", "order": 2, "kind": "dialogue", "speaker": "reno", "addressee": "mira",
                 "honorific_level": "haeyo", "text_src": "조심하세요. 그건 금지된 마법서입니다.", "bbox": [300, 80, 270, 120],
                 "char_budget": 45, "reference_en": "Careful. That is a forbidden grimoire."},
            ],
            "sfx": [{"id": "s01", "order": 1, "text_src": "쿵", "bbox": [500, 500, 130, 90], "char_budget": 8,
                     "reference_en": "THUD"}],
            "extra": {"glossary_additions": {"마법서": "grimoire"}},
        },
        {
            "scene_id": "demo_ep01_p02_ko",
            "episode_id": "demo_ep01",
            "page_num": 2,
            "source_lang": "ko",
            "target_lang": "en",
            "source": "demo",
            "license": "Apache-2.0",
            "attribution": "ComicLoc-Agent demo text, Apache-2.0",
            "split": "eval",
            "genre": "fantasy",
            "panel_summary": "The grimoire reacts as Mira and Reno leave the archive.",
            "glossary_seed": {"미라": "Mira"},
            "characters": [
                {"id": "mira", "name_src": "미라", "name_en": "Mira", "speech_style": "curious, casual"},
                {"id": "reno", "name_src": "레노", "name_en": "Reno", "speech_style": "calm, formal"},
            ],
            "bubbles": [
                {"id": "b01", "order": 1, "kind": "dialogue", "speaker": "mira", "addressee": "reno",
                 "honorific_level": "banmal", "text_src": "마법서가 빛나고 있어!", "bbox": [60, 50, 240, 110],
                 "char_budget": 30, "reference_en": "The grimoire is glowing!"},
                {"id": "b02", "order": 2, "kind": "dialogue", "speaker": "reno", "addressee": "mira",
                 "honorific_level": "haeyo", "text_src": "미라 씨, 지금 닫으세요!", "bbox": [330, 90, 240, 110],
                 "char_budget": 30, "reference_en": "Mira, close it now!"},
            ],
            "sfx": [{"id": "s01", "order": 1, "text_src": "쾅", "bbox": [480, 520, 130, 90], "char_budget": 8,
                     "reference_en": "BANG"}],
        },
    ]
    return [ComicScene.from_dict(r) for r in rows]


def write_result(path: str | Path, result: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chapter", type=Path, default=None, help="chapter JSON/JSONL containing ComicScene rows")
    parser.add_argument("--episode-id", default=None, help="optional single episode filter")
    parser.add_argument("--backend", choices=sorted(BACKEND_URLS), default="ollama")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="env var for endpoints that require a key")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--max-tool-rounds", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="deterministic no-network run on the input chapter")
    parser.add_argument("--demo-dry-run", action="store_true", help="run the built-in two-page demo without a server")
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        if args.demo_dry_run:
            scenes = demo_scenes()
            dry = True
        else:
            if args.chapter is None:
                raise ValueError("--chapter is required unless --demo-dry-run is used")
            scenes = load_chapter(args.chapter)
            dry = bool(args.dry_run)
        if args.episode_id:
            scenes = [s for s in scenes if s.episode_id == args.episode_id]
        base_url = args.base_url or BACKEND_URLS[args.backend]
        model = args.model or DEFAULT_MODELS[args.backend]
        client = OpenAICompatibleClient(
            base_url=base_url,
            model=model,
            api_key=os.environ.get(args.api_key_env) or None,
            timeout_s=args.timeout_s,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        result = run_chapter(scenes, client=client, dry_run=dry, max_tool_rounds=args.max_tool_rounds)
        result["backend"] = args.backend
        result["base_url"] = base_url if not dry else None
        result["model"] = model if not dry else "demo-dry-run"
        if args.out:
            write_result(args.out, result)
        summary = {
            "pages": result["page_count"],
            "episodes": result["episode_count"],
            "dry_run": result["dry_run"],
            "glossaries": {k: len(v) for k, v in result["glossaries"].items()},
            "out": str(args.out) if args.out else None,
        }
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
        return 0
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"local_manhwa failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
