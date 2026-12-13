"""Build the 8-page held-out episode reader: Pepper&Carrot Episode 37 (Korean -> English), eval seed 42.

Every line of text in the output comes from the frozen GPU eval reports, never typed in:

* scenes:  data/built/comicloc-scenes/eval.jsonl, rows pc_ep37_p01_kr .. pc_ep37_p08_kr (held-out split)
* Base:    eval_results/base.json                       (Qwen3-4B-Instruct-2507),    samples["42"][*].final_text
* Trained: eval_results_r4/r4_soup_dpo_i1_i2/eval.json  (ComicLoc R4 Soup-DPO i1+i2), samples["42"][*].final_text

Each page is re-lettered with the frozen renderer (comicloc.eval.render_comic) on the official gfx-only artwork and
saved as one Base-vs-Trained side-by-side JPEG. Fit / validity / glossary numbers come from the same score_scene
call the eval harness uses; the continuity ledger applies the harness's glossary rule (frozen seed term in the
Korean source -> its English form must appear in the translation) bubble by bubble across all 8 pages.

    uv run --offline python demo_artifacts/build_episode_reader.py   # re-execs once with Pillow if it is missing

Writes demo_artifacts/episode_ep37/{episode.json, pNN_side_by_side.jpg} and copies the folder into
demo-app/public/data/episode_ep37/. Downloaded artwork is cached outside the repo (--cache-dir) so the folder
stays small; reruns are offline once the cache is warm.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.request
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from comicloc.eval.metrics import glossary_terms  # noqa: E402
from comicloc.eval.render_comic import VARIANT_LABELS, render_scene  # noqa: E402
from comicloc.schema import ComicScene  # noqa: E402

EPISODE_ID = "pc_ep37"
N_PAGES = 8
LANG = "kr"
SEED = "42"
EVAL_FILE = "data/built/comicloc-scenes/eval.jsonl"
BASE_REPORT = "eval_results/base.json"
TRAINED_REPORT = "eval_results_r4/r4_soup_dpo_i1_i2/eval.json"
# VARIANT_LABELS in render_comic.py still names the R2 checkpoint, so this script stamps its own label on the
# shared dict before rendering; the guard in main() ties the label to the report's model path.
TRAINED_LABEL = "TRAINED (ComicLoc R4 Soup-DPO i1+i2)"
TRAINED_MODEL_HINT = "r4-soup-dpo-i1-i2"
OUT_DIR = os.path.join(ROOT, "demo_artifacts", "episode_ep37")
APP_DIR = os.path.join(ROOT, "demo-app", "public", "data", "episode_ep37")
ASSET_PREFIX = "episode_ep37/"  # paths in episode.json are relative to the app's public/data/

SVG_WIDTH = 2481  # Pepper&Carrot page SVG coordinate space; scene bboxes live in it
PAGE_WIDTH = 1000  # render width of one panel; bboxes are scaled by PAGE_WIDTH / SVG_WIDTH
SBS_MAX_WIDTH = 1360  # 4 copies ship (artifacts, public, demo-app/dist, hf_space/dist); keeps the repo < 98 MB
JPEG_QUALITY = 80
MAX_FILE_BYTES = 450 * 1024
MAX_FOLDER_BYTES = int(2.1 * 1024 * 1024)
# Seed terms that are interjections rather than names ("아" -> "Ah" also matches inside unrelated Korean words);
# the ledger keeps them visible but out of the named-term continuity score.
INTERJECTIONS = frozenset({"아"})


def ensure_pillow() -> None:
    """Pillow is not a project dependency; re-exec once under `uv run --offline --with pillow`."""
    try:
        import PIL  # noqa: F401
    except ImportError:
        uv = shutil.which("uv")
        if uv is None or os.environ.get("COMICLOC_EPISODE_PILLOW_REEXEC"):
            raise SystemExit("Pillow is required: uv run --offline --with pillow python demo_artifacts/build_episode_reader.py")
        os.environ["COMICLOC_EPISODE_PILLOW_REEXEC"] = "1"
        os.execv(uv, [uv, "run", "--offline", "--with", "pillow", "python", os.path.abspath(__file__), *sys.argv[1:]])


def gfx_low_res_url(gfx_url: str) -> str:
    """gfx_url is the full-res lang/ PNG; the low-res gfx-only JPG lives next to it."""
    ep_dir, name = gfx_url.rsplit("/lang/", 1)
    return f"{ep_dir}/low-res/gfx-only/{name.rsplit('.', 1)[0]}.jpg"


def fetch(url: str, dest: str) -> str:
    if not os.path.isfile(dest):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "comicloc-demo-builder"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        with open(dest + ".part", "wb") as f:
            f.write(data)
        os.replace(dest + ".part", dest)
    return dest


def resize_to_width(src: str, dest: str, width: int, quality: int) -> tuple[int, int]:
    from PIL import Image

    with Image.open(src) as im:
        im = im.convert("RGB")
        if im.width > width:
            im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        im.save(dest, "JPEG", quality=quality, optimize=True, progressive=True)
        return im.size


def scaled_scene(row: dict[str, Any], scale: float) -> ComicScene:
    row = copy.deepcopy(row)
    for u in row.get("bubbles", []) + row.get("sfx", []):
        if u.get("bbox"):
            u["bbox"] = [round(v * scale, 1) for v in u["bbox"]]
    return ComicScene.from_dict(row)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(rel: str) -> dict[str, Any]:
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return json.load(f)


def variant_stats(summary: dict[str, Any], raw: str | None) -> dict[str, Any]:
    return {
        "answered": bool(raw and raw.strip()),
        "json_valid": summary["json_valid"],
        "parse_errors": summary["parse_errors"],
        "fit": summary["fit"], "overflow": summary["overflow"], "residual": summary["residual"], "missing": summary["missing"],
        "bubble_coverage": summary["bubble_coverage"], "sfx_coverage": summary["sfx_coverage"],
        "bubble_fit": summary["bubble_fit"], "glossary_consistency": summary["glossary_consistency"],
        "zero_residual": summary["zero_residual"], "sentence_chrf_pp": summary["sentence_chrf_pp"],
    }


def build_page(row: dict[str, Any], raws: dict[str, str | None], art: str, work: str) -> tuple[dict[str, Any], str]:
    """Render one page; returns its JSON record and the path of the side-by-side PNG in `work`."""
    scale = PAGE_WIDTH / SVG_WIDTH
    scene = scaled_scene(row, scale)
    page = render_scene(scene, raws, work, image_path=art, png=True)
    sbs_png = os.path.join(work, page["side_by_side"]["png"])
    terms = glossary_terms(ComicScene.from_dict(row))

    placed = {v: {b["id"]: b for b in page["variants"][v]["bubbles"]} for v in raws}
    units = []
    src_units = [("bubble", u) for u in row.get("bubbles", [])] + [("sfx", u) for u in row.get("sfx", [])]
    for kind, u in src_units:
        rec: dict[str, Any] = {
            "id": u["id"], "kind": kind, "role": u.get("kind"), "speaker": u.get("speaker"),
            "text_src": u["text_src"], "reference_en": u.get("reference_en"), "char_budget": u["char_budget"],
            # glossary checks only run on speech bubbles, exactly as score_scene does
            "terms": [src for src in terms if kind == "bubble" and src in u["text_src"]],
        }
        for v in raws:
            b = placed[v][u["id"]]
            rec[v] = {"text_en": b["text_en"], "status": b["status"], "length": b["length"], "overflow": b["overflow"]}
        units.append(rec)

    record = {
        "page_num": row["page_num"], "scene_id": row["scene_id"],
        "n_bubbles": len(row.get("bubbles", [])), "n_sfx": len(row.get("sfx", [])),
        "translators": row["extra"].get("translators", []),
        "source_urls": {"gfx_only": gfx_low_res_url(row["extra"]["gfx_url"]), "korean_svg": row["extra"].get("svg_url"),
                        "korean_render": row["extra"].get("render_url")},
        "characters": [{"name_src": c["name_src"], "name_en": c["name_en"]} for c in row.get("characters", [])],
        "glossary_seed": row.get("glossary_seed", {}),
        "variants": {v: variant_stats(page["variants"][v]["summary"], raws[v]) for v in raws},
        "units": units,
    }
    return record, sbs_png


def continuity_ledger(pages: list[dict[str, Any]], variants: tuple[str, ...]) -> list[dict[str, Any]]:
    """Per glossary term: every page and bubble whose Korean source contains it, and whether each output kept it."""
    canon: dict[str, dict[str, Any]] = {}
    for p in pages:
        names = {c["name_src"] for c in p["characters"]}
        for src, en in {**p["glossary_seed"], **{c["name_src"]: c["name_en"] for c in p["characters"]}}.items():
            t = canon.setdefault(src, {"src": src, "en": en, "kind": "term", "pages": []})
            if src in names:
                t["kind"] = "character"
            if src in INTERJECTIONS:
                t["kind"] = "interjection"
    for t in canon.values():
        for p in pages:
            hits = [u for u in p["units"] if t["src"] in u["terms"]]
            if not hits:
                continue
            entry: dict[str, Any] = {"page_num": p["page_num"], "occurrences": len(hits), "bubble_ids": [u["id"] for u in hits]}
            for v in variants:
                entry[f"{v}_hits"] = sum(t["en"].lower() in (u[v]["text_en"] or "").lower() for u in hits)
                entry[f"{v}_renderings"] = [u[v]["text_en"] for u in hits]
            t["pages"].append(entry)
        t["occurrences"] = sum(e["occurrences"] for e in t["pages"])
        for v in variants:
            t[f"{v}_hits"] = sum(e[f"{v}_hits"] for e in t["pages"])
        t["pages_present"] = [e["page_num"] for e in t["pages"]]
    order = {"character": 0, "term": 1, "interjection": 2}
    return sorted(canon.values(), key=lambda t: (order[t["kind"]], -t["occurrences"], t["en"]))


def episode_stats(pages: list[dict[str, Any]], ledger: list[dict[str, Any]], variants: tuple[str, ...]) -> dict[str, Any]:
    named = [t for t in ledger if t["kind"] != "interjection"]
    out: dict[str, Any] = {
        "pages": len(pages),
        "bubbles": sum(p["n_bubbles"] for p in pages),
        "sfx": sum(p["n_sfx"] for p in pages),
        "glossary_terms_tracked": len(named),
        "glossary_occurrences": sum(t["occurrences"] for t in named),
    }
    out["units"] = out["bubbles"] + out["sfx"]
    for v in variants:
        vs = [p["variants"][v] for p in pages]
        out[v] = {
            "fit": sum(s["fit"] for s in vs), "overflow": sum(s["overflow"] for s in vs),
            "residual": sum(s["residual"] for s in vs), "missing": sum(s["missing"] for s in vs),
            "valid_pages": sum(s["json_valid"] for s in vs), "answered_pages": sum(s["answered"] for s in vs),
            "glossary_hits": sum(t[f"{v}_hits"] for t in named),
            "terms_fully_consistent": sum(t[f"{v}_hits"] == t["occurrences"] for t in named if t["occurrences"]),
        }
    return out


def main() -> int:
    ensure_pillow()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", default=os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"),
                                                        "comicloc-demo", "peppercarrot"),
                    help="download cache for the gfx-only artwork (kept outside the repo)")
    args = ap.parse_args()

    base, trained = load_json(BASE_REPORT), load_json(TRAINED_REPORT)
    if base["eval_sha256"] != trained["eval_sha256"]:
        raise SystemExit("base and trained reports were scored on different eval files")
    if TRAINED_MODEL_HINT not in trained["model"]:
        raise SystemExit(f"{TRAINED_REPORT} is not the R4 Soup-DPO report (model={trained['model']!r}); fix TRAINED_LABEL")
    VARIANT_LABELS["trained"] = TRAINED_LABEL
    samples = {v: {s["scene_id"]: s for s in rep["samples"][SEED]} for v, rep in (("base", base), ("trained", trained))}
    variants = tuple(samples)

    wanted = [f"{EPISODE_ID}_p{n:02d}_{LANG}" for n in range(1, N_PAGES + 1)]
    rows: dict[str, dict[str, Any]] = {}
    with open(os.path.join(ROOT, EVAL_FILE), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["scene_id"] in wanted:
                rows[r["scene_id"]] = r
    missing = [s for s in wanted if s not in rows or any(s not in samples[v] for v in variants)]
    if missing:
        raise SystemExit(f"missing scenes or seed-{SEED} samples: {missing}")
    if any(rows[s]["split"] != "eval" for s in wanted):
        raise SystemExit("an episode page is not in the held-out eval split")

    shutil.rmtree(OUT_DIR, ignore_errors=True)
    os.makedirs(OUT_DIR)
    pages = []
    with tempfile.TemporaryDirectory() as work:
        for sid in wanted:
            row = rows[sid]
            gfx_url = gfx_low_res_url(row["extra"]["gfx_url"])
            cached = fetch(gfx_url, os.path.join(args.cache_dir, os.path.basename(gfx_url)))
            art = os.path.join(work, f"{sid}_gfx.jpg")
            resize_to_width(cached, art, PAGE_WIDTH, 92)
            raws = {v: samples[v][sid]["final_text"] for v in variants}
            record, sbs_png = build_page(row, raws, art, work)
            name = f"p{row['page_num']:02d}_side_by_side.jpg"
            w, h = resize_to_width(sbs_png, os.path.join(OUT_DIR, name), SBS_MAX_WIDTH, JPEG_QUALITY)
            record["side_by_side"] = {"jpg": ASSET_PREFIX + name, "size": [w, h],
                                      "bytes": os.path.getsize(os.path.join(OUT_DIR, name))}
            pages.append(record)
            print(f"  {sid}: {record['n_bubbles']} bubbles + {record['n_sfx']} sfx · "
                  + " · ".join(f"{v} fit {record['variants'][v]['fit']}/{record['n_bubbles'] + record['n_sfx']}"
                               f"{'' if record['variants'][v]['json_valid'] else ' (invalid)'}" for v in variants)
                  + f" · {record['side_by_side']['bytes'] / 1024:.0f} KB")

    ledger = continuity_ledger(pages, variants)
    first = rows[wanted[0]]
    episode = {
        "version": "comicloc-episode-v1",
        "renderer": "comicloc.eval.render_comic (frozen gfx-only)",
        "episode_id": EPISODE_ID,
        "episode_title": first["extra"]["episode_title"],
        "source_lang": first["source_lang"], "target_lang": first["target_lang"],
        "seed": SEED,
        "split": "eval",
        "held_out_note": ("All 8 pages are rows of the held-out eval split; no Episode 37 page appears in the SFT, GRPO "
                          "or DPO training data. Outputs are the exact final_text each checkpoint emitted on eval seed 42."),
        "eval_file": EVAL_FILE, "eval_file_sha256": sha256(os.path.join(ROOT, EVAL_FILE)),
        "report_eval_sha256": base["eval_sha256"],
        "attribution": first["attribution"], "license": first["license"],
        "translators": sorted({t for s in wanted for t in rows[s]["extra"].get("translators", [])}),
        "models": {
            "base": {"label": VARIANT_LABELS["base"], "model": base["model"], "report": BASE_REPORT},
            "trained": {"label": VARIANT_LABELS["trained"], "model": trained["model"], "report": TRAINED_REPORT},
        },
        "stats": episode_stats(pages, ledger, variants),
        "ledger": ledger,
        "pages": pages,
    }
    with open(os.path.join(OUT_DIR, "episode.json"), "w", encoding="utf-8") as f:
        json.dump(episode, f, ensure_ascii=False, separators=(",", ":"))

    sizes = {n: os.path.getsize(os.path.join(OUT_DIR, n)) for n in sorted(os.listdir(OUT_DIR))}
    over = [n for n, s in sizes.items() if s > MAX_FILE_BYTES]
    total = sum(sizes.values())
    if over or total > MAX_FOLDER_BYTES:
        raise SystemExit(f"size budget exceeded: files over {MAX_FILE_BYTES} B {over}; folder {total} B (max {MAX_FOLDER_BYTES})")

    shutil.rmtree(APP_DIR, ignore_errors=True)
    shutil.copytree(OUT_DIR, APP_DIR)

    st = episode["stats"]
    print(f"episode {EPISODE_ID}: {st['pages']} pages, {st['bubbles']} bubbles, {st['sfx']} sfx")
    for v in variants:
        s = st[v]
        print(f"  {v:8s} fit {s['fit']}/{st['units']} · valid pages {s['valid_pages']}/{st['pages']} · answered "
              f"{s['answered_pages']}/{st['pages']} · glossary {s['glossary_hits']}/{st['glossary_occurrences']}")
    print(f"wrote {len(sizes)} files, {total / 1024:.0f} KB -> {os.path.relpath(OUT_DIR, ROOT)} and {os.path.relpath(APP_DIR, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
