"""End-to-end tests for comicloc.pipeline.build_all and comicloc.pipeline.local_manhwa."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from comicloc.data import PEPPERCARROT_ATTRIBUTION
from comicloc.pipeline import build_all
from comicloc.pipeline.local_manhwa import (
    OpenAICompatibleClient,
    demo_scenes,
    run_chapter,
    run_model_scene,
)
from comicloc.schema import ComicScene, LocalizationOutput

ATTR = PEPPERCARROT_ATTRIBUTION


def pc_scene(
    scene_id: str,
    episode_id: str,
    page_num: int,
    split: str,
    marker: str,
    *,
    source_lang: str = "ko",
) -> dict[str, Any]:
    src = f"{marker} 번째 장면에서만 나오는 독립적인 한국어 대사입니다."
    ref = f"This independent line appears only in scene {marker}."
    return {
        "scene_id": scene_id,
        "episode_id": episode_id,
        "page_num": page_num,
        "source_lang": source_lang,
        "target_lang": "en",
        "source": "peppercarrot",
        "license": "CC-BY-4.0",
        "attribution": ATTR,
        "generator_model": None,
        "generation_prompt_version": None,
        "split": split,
        "genre": "fantasy",
        "panel_summary": f"Fixture scene {marker}.",
        "glossary_seed": {"후추": "Pepper"},
        "characters": [{"id": "pepper", "name_src": "후추", "name_en": "Pepper", "speech_style": "energetic"}],
        "bubbles": [
            {
                "id": "b01",
                "order": 1,
                "kind": "dialogue",
                "speaker": "pepper",
                "addressee": None,
                "honorific_level": "banmal",
                "text_src": src,
                "bbox": [10, 10, 240, 110],
                "char_budget": len(ref) + 8,
                "reference_en": ref,
            }
        ],
        "sfx": [
            {
                "id": "s01",
                "order": 1,
                "text_src": f"{marker} 쾅",
                "bbox": [300, 300, 120, 80],
                "char_budget": 12,
                "reference_en": f"BANG{marker[-1]}!",
            }
        ],
        "extra": {
            "svg_url": "https://www.peppercarrot.com/0_sources/ep99/lang/kr/E99P01.svg",
            "gfx_url": "https://www.peppercarrot.com/0_sources/ep99/lang/gfx.png",
            "translators": ["Fixture Translator"],
        },
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def frozen_fixture(root: Path, *, train_count: int = 12) -> dict[str, list[dict[str, Any]]]:
    rows = {
        "train": [
            pc_scene(f"train_ep_p{i:02d}_ko", "train_ep", i, "train", f"train-{i:02d}") for i in range(1, train_count + 1)
        ],
        "val": [pc_scene("val_ep_p01_ko", "val_ep", 1, "val", "validation-only-long-line")],
        "eval": [pc_scene("eval_ep_p01_ko", "eval_ep", 1, "eval", "evaluation-only-long-line")],
    }
    for split, split_rows in rows.items():
        write_jsonl(root / f"{split}.jsonl", split_rows)
    return rows


def namespace_for(tmp_path: Path, data_dir: Path, *extra: str) -> Any:
    parser = build_all.make_parser()
    return parser.parse_args(
        [
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(tmp_path / "built"),
            "--fresh-count",
            "4",
            "--copy-scene-files",
            *extra,
        ]
    )


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_fixture(tmp_path: Path, *extra: str) -> tuple[dict[str, Any], Path]:
    data_dir = tmp_path / "frozen"
    frozen_fixture(data_dir)
    args = namespace_for(tmp_path, data_dir, *extra)
    result = build_all.build_all(args)
    return result, Path(result["out_dir"])


def test_build_all_writes_sft_grpo_scenes_and_clean_report(tmp_path: Path) -> None:
    result, out = build_fixture(tmp_path)
    assert result["clean"] is True and result["contamination_rate"] == 0.0
    assert result["counts"]["comicloc-scenes"] == {"train": 12, "val": 1, "eval": 1, "fresh_eval": 4}
    assert result["counts"]["comicloc-sft"] == {"train": 13, "validation": 1}
    assert result["counts"]["comicloc-grpo"] == {"train": 15, "validation": 1}

    for dataset in ("comicloc-sft", "comicloc-grpo", "comicloc-scenes"):
        assert (out / dataset / "README.md").is_file()
    report = json.loads((out / "comicloc-scenes" / "contamination_report.json").read_text(encoding="utf-8"))
    assert report["clean"] is True
    assert report["scene_exact"] == report["scene_near"] == report["bubble_exact"] == report["bubble_near"] == 0
    assert report["episode_leaks"] == 0
    assert report["fresh_eval"]["verified_zero_overlap"] is True
    assert report["fresh_eval"]["exact_line_overlap"] == 0
    assert report["whole_episode_split_check"] == "pass"


def test_sft_rows_match_messages_schema_and_include_replay(tmp_path: Path) -> None:
    _result, out = build_fixture(tmp_path)
    train = read_rows(out / "comicloc-sft" / "train.jsonl")
    val = read_rows(out / "comicloc-sft" / "validation.jsonl")
    assert len(train) == 13 and len(val) == 1
    replay = [r for r in train if r["row_type"] == "replay"]
    comic = [r for r in train if r["row_type"] == "comicloc"]
    assert len(replay) == 1 and len(comic) == 12
    for row in train + val:
        assert isinstance(row["messages"], list) and row["messages"][-1]["role"] == "assistant"
        assert all(isinstance(m.get("content"), str) for m in row["messages"])
    for row in comic:
        assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
        assert "untrusted" in row["messages"][0]["content"]
        assert "<scene>" in row["messages"][1]["content"]
        final = json.loads(row["messages"][-1]["content"])
        assert final["scene_id"] == row["scene_id"]
        assert {x["id"] for x in final["translations"]} == {"b01"}
        assert {x["id"] for x in final["sfx_translations"]} == {"s01"}
        LocalizationOutput.parse(final)


def test_grpo_rows_match_prompt_scene_schema_and_injections_are_train_only(tmp_path: Path) -> None:
    _result, out = build_fixture(tmp_path)
    train = read_rows(out / "comicloc-grpo" / "train.jsonl")
    val = read_rows(out / "comicloc-grpo" / "validation.jsonl")
    assert len(train) == 15 and len(val) == 1
    for row in train + val:
        assert {"prompt", "scene", "scene_id", "episode_id", "row_type"} <= set(row)
        assert isinstance(row["prompt"], str)
        assert "<scene>" in row["prompt"] and row["scene_id"] in row["prompt"]
        assert isinstance(row["scene"], str)
        scene_dict = json.loads(row["scene"])
        scene = ComicScene.from_dict(scene_dict)
        assert scene.scene_id == row["scene_id"]
        assert scene.episode_id == row["episode_id"]
    adversarial = [r for r in train if r["row_type"] == "adversarial_injection_train"]
    real = [r for r in train if r["row_type"] == "comicloc_scene"]
    assert len(adversarial) == 3 and len(real) == 12
    assert {r["episode_id"] for r in adversarial} == {"train_ep"}
    assert all(json.loads(r["scene"])["is_injection_test"] for r in adversarial)
    assert all(json.loads(r["scene"])["split"] == "train" for r in adversarial)
    assert not any(r["row_type"] == "adversarial_injection_train" for r in val)
    assert {r["episode_id"] for r in val} == {"val_ep"}


def test_readmes_disclose_white_circle_and_cc_attribution(tmp_path: Path) -> None:
    _result, out = build_fixture(tmp_path)
    for dataset in ("comicloc-sft", "comicloc-grpo", "comicloc-scenes"):
        text = (out / dataset / "README.md").read_text(encoding="utf-8")
        assert "White Circle Halo Competition" in text
        assert "David Revoy" in text
        assert "CC BY 4.0" in text
    sft = (out / "comicloc-sft" / "README.md").read_text(encoding="utf-8")
    assert "conversation_field: messages" in sft
    grpo = (out / "comicloc-grpo" / "README.md").read_text(encoding="utf-8")
    assert "context_fields: [scene]" in grpo


def test_build_all_fails_hard_on_exact_contamination(tmp_path: Path) -> None:
    data_dir = tmp_path / "frozen"
    rows = frozen_fixture(data_dir)
    leaked = copy.deepcopy(rows["train"][0])
    leaked["scene_id"] = "eval_ep_p01_ko"
    leaked["episode_id"] = "eval_ep"
    leaked["split"] = "eval"
    write_jsonl(data_dir / "eval.jsonl", [leaked])
    args = namespace_for(tmp_path, data_dir)
    with pytest.raises(RuntimeError, match="contamination audit failed"):
        build_all.build_all(args)


def test_build_all_fails_hard_on_episode_leak(tmp_path: Path) -> None:
    data_dir = tmp_path / "frozen"
    rows = frozen_fixture(data_dir)
    leaked = pc_scene("train_ep_p99_ko", "train_ep", 99, "eval", "different-eval-text")
    write_jsonl(data_dir / "eval.jsonl", rows["eval"] + [leaked])
    args = namespace_for(tmp_path, data_dir)
    with pytest.raises(ValueError, match="whole-episode split check failed"):
        build_all.build_all(args)


def test_optional_synthetic_directory_is_merged_without_leakage(tmp_path: Path) -> None:
    data_dir = tmp_path / "frozen"
    frozen_fixture(data_dir)
    syn = pc_scene("syn_ep_p01_ko", "syn_ep", 1, "train", "synthetic-unique-line")
    syn.update(
        source="nebius_synthetic",
        license="Apache-2.0",
        attribution="Synthetic fixture, Apache-2.0",
        generator_model="fixture-generator",
        generation_prompt_version="v1",
        extra={},
    )
    syn_dir = tmp_path / "synthetic"
    write_jsonl(syn_dir / "train.jsonl", [syn])
    args = namespace_for(tmp_path, data_dir, "--synthetic-dir", str(syn_dir))
    result = build_all.build_all(args)
    out = Path(result["out_dir"])
    assert result["counts"]["comicloc-scenes"]["train"] == 13
    canonical = read_rows(out / "comicloc-scenes" / "train.jsonl")
    assert sum(r["source"] == "nebius_synthetic" for r in canonical) == 1
    assert not (out / "comicloc-scenes" / "train.jsonl").is_symlink()


def test_synthetic_rebuild_does_not_rewrite_hardlinked_frozen_source(tmp_path: Path) -> None:
    data_dir = tmp_path / "frozen"
    frozen_fixture(data_dir)
    parser = build_all.make_parser()
    base_args = parser.parse_args(
        ["--data-dir", str(data_dir), "--out-dir", str(tmp_path / "built"), "--fresh-count", "4"]
    )
    build_all.build_all(base_args)
    source_path = data_dir / "train.jsonl"
    before = source_path.read_bytes()
    assert (tmp_path / "built" / "comicloc-scenes" / "train.jsonl").stat().st_ino == source_path.stat().st_ino

    syn = pc_scene("syn_ep_p01_ko", "syn_ep", 1, "train", "synthetic-rebuild-unique-line")
    syn_dir = tmp_path / "synthetic"
    write_jsonl(syn_dir / "train.jsonl", [syn])
    merged_args = parser.parse_args(
        [
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(tmp_path / "built"),
            "--fresh-count",
            "4",
            "--synthetic-dir",
            str(syn_dir),
        ]
    )
    build_all.build_all(merged_args)
    assert source_path.read_bytes() == before


def test_local_manhwa_dry_run_carries_glossary_page_one_to_page_two() -> None:
    result = run_chapter(demo_scenes(), dry_run=True)
    assert result["page_count"] == 2 and result["episode_count"] == 1
    assert [p["page_num"] for p in result["pages"]] == [1, 2]
    glossary = result["glossaries"]["demo_ep01"]
    assert glossary["마법서"] == "grimoire"
    first, second = result["pages"]
    assert first["output"]["glossary_updates"] == {"마법서": "grimoire"}
    assert second["output"]["glossary_updates"] == {}
    assert "grimoire" in second["output"]["translations"][0]["text_en"]
    names = set(first["tool_names"]) | set(second["tool_names"])
    assert {"lookup_glossary", "update_glossary", "check_bubble_fit", "check_continuity"} <= names
    assert result["episodes"]["demo_ep01"]["page_count"] == 2


def test_local_manhwa_openai_tool_loop_uses_endpoint_tools() -> None:
    scene = demo_scenes()[0]
    final = {
        "scene_id": scene.scene_id,
        "translations": [{"id": b.id, "text_en": b.reference_en} for b in scene.bubbles],
        "sfx_translations": [{"id": s.id, "text_en": s.reference_en} for s in scene.sfx],
        "glossary_updates": {"마법서": "grimoire"},
    }
    payloads: list[dict[str, Any]] = []

    def transport(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
        payloads.append(payload)
        if len(payloads) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {"name": "lookup_glossary", "arguments": "{\"terms\":[]}"},
                                }
                            ],
                        }
                    }
                ]
            }
        assert any(m["role"] == "tool" and m["tool_call_id"] == "call-1" for m in payload["messages"])
        return {"choices": [{"message": {"role": "assistant", "content": json.dumps(final, ensure_ascii=False)}}]}

    client = OpenAICompatibleClient("http://example.test/v1", "qwen3-4b", transport=transport)
    result = run_model_scene(scene, client, {})
    assert result["output"] == final
    assert result["parse_errors"] == []
    assert result["glossary"]["마법서"] == "grimoire"
    assert "lookup_glossary" in result["tool_names"]
    assert len(payloads) == 2
    assert [t["function"]["name"] for t in payloads[0]["tools"]] == [
        "lookup_glossary",
        "update_glossary",
        "check_bubble_fit",
        "check_continuity",
    ]


def test_local_manhwa_cli_demo_dry_run(tmp_path: Path) -> None:
    from comicloc.pipeline import local_manhwa

    out = tmp_path / "demo.json"
    assert local_manhwa.main(["--demo-dry-run", "--out", str(out)]) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["dry_run"] is True
    assert result["glossaries"]["demo_ep01"]["마법서"] == "grimoire"
