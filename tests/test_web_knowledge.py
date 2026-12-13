"""Offline tests for comicloc.data.web_knowledge (parsers, selection policy, scrape pacing, KB integrity).

Run: ``uv run --extra dev --offline pytest tests/test_web_knowledge.py``
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from comicloc.data import web_knowledge as wk

ROOT = Path(__file__).resolve().parents[1]
KB_DIR = ROOT / "data" / "knowledge"

KO_PAGE = """# Korean onomatopoeia

## 의성어 (sound words)

| Korean (Romanization) | English Meaning |
| --- | --- |
| 쾅 (kwang) | Loud crash or explosion (boom) |
| 멍멍 (meong-meong) | Dog barking (woof woof) |
| 똑똑 (ttok-ttok) | Knocking on a door (knock knock) |

- **쿵쿵**: heavy footsteps (thud thud)
- 살랑살랑하다: 바람이 부는 모양
- **두근두근** (dugeun-dugeun) — Heart pounding with nerves
"""

JA_PAGE = """### Gitaigo (擬態語): Expressing Conditions
- **ドキドキ (doki-doki)**: Heartbeat/nervousness
- _Shiiin_ (シーン): Absolute silence
| **Don** | ドン | Giongo | Heavy impact | **THUD! / BOOM!** |
"""

ZH_ANIMAL_TABLE = """| Animal | Chinese Sound | English Sound |
| --- | --- | --- |
| **Bees** (蜜蜂 mìfēng) | 嗡嗡 (wēngwēng) | Buzz |
| **Dogs** (狗 gǒu) | 汪汪 (wāngwāng) | Woof woof |
| **Cats** (猫 māo) | 喵 (miāo) | Meow |
"""

GLOSSARY_TABLE = """| Pinyin | Chinese | Literal | Common translations |
| --- | --- | --- | --- |
| Shixiong / Shige | 师兄 / 师哥 | Senior Brother | Senior Martial Brother, Elder Brother |
| Shifu | 师父 | Master | Teacher |
| Fabao / Faqi | 法宝 / 法器 | Dharma treasure | Magic treasure, Artifact |
"""

WIDE_TABLE = """| Language | Cat meowing | Dog barking |
| --- | --- | --- |
| [English](https://en.wikipedia.org/wiki/English_language) | _meow_ (Uncle Remus) | _woof_, _arf_ |
| [Chinese, Cantonese](https://x) | 喵 (_miu1_) | 汪汪 (_wong1 wong1_) |
| [Chinese, Mandarin](https://x) | 喵 (_miāo_)[\\[zho 14\\]](https://x#cite) | 汪汪 (_wāng wāng_) |
| [Japanese](https://x) | ニャー (_nyā_) | ワンワン (_wan wan_) |
| [Korean](https://x) | 야옹 (_yaong_) | 멍멍 (_meong meong_) |
"""


# ------------------------------------------------------------------ utilities / policy


def test_load_env_file_parses_without_exporting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = tmp_path / ".env"
    env.write_text("# comment\nTAVILY_API_KEY='tv-secret'\nexport FIRECRAWL_API_KEY=\"fc-secret\"\nEMPTY=\n")
    parsed = wk.load_env_file(env)
    assert parsed == {"TAVILY_API_KEY": "tv-secret", "FIRECRAWL_API_KEY": "fc-secret", "EMPTY": ""}
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    assert wk.get_key("TAVILY_API_KEY", env) == "tv-secret"
    monkeypatch.setenv("TAVILY_API_KEY", "from-env")
    assert wk.get_key("TAVILY_API_KEY", env) == "from-env"
    assert wk.load_env_file(tmp_path / "missing") == {}


@pytest.mark.parametrize("url,ok,reason", [
    ("https://www.webtoons.com/en/action/x/episode-1/viewer?title_no=1", False, "blocked_domain"),
    ("https://m.comic.naver.com/webtoon/detail?titleId=1", False, "blocked_domain"),
    ("https://mangadex.org/title/abc", False, "blocked_domain"),
    ("https://someblog.net/series/chapter-12", False, "blocked_chapter_path"),
    ("https://example.org/read/123", False, "blocked_chapter_path"),
    ("ftp://example.org/x", False, "bad_url"),
    ("https://en.wikipedia.org/wiki/Korean_honorifics", True, "ok"),
    ("https://koreanling.com/korean-onomatopoeia-words-with-webtoons", True, "ok"),
])
def test_url_policy_blocks_commercial_readers(url: str, ok: bool, reason: str) -> None:
    assert wk.url_allowed(url) == (ok, reason)


def test_detect_license_by_domain_and_marker() -> None:
    assert wk.detect_license("https://en.wikipedia.org/wiki/X", "") == "CC-BY-SA-4.0"
    assert wk.detect_license("https://www.peppercarrot.com/en/x", "") == "CC-BY-4.0"
    assert wk.detect_license("https://blog.example/x", "licensed under CC BY 4.0") == "CC-BY-4.0"
    assert wk.detect_license("https://blog.example/x", "All rights reserved") is None


def test_dedupe_key_folds_mirrors_and_tracking_params() -> None:
    assert wk.dedupe_key("https://www.peppercarrot.com/no/documentation/010_Translate_the_comic.html") == \
        wk.dedupe_key("https://www.peppercarrot.com/en/documentation/010_Translate_the_comic.html")
    assert wk.canonical_url("https://en.wikipedia.org/wiki/K?oldformat=true") == wk.canonical_url("http://en.wikipedia.org/wiki/K/")
    assert wk.canonical_url("https://www.howtostudykorean.com?p=26568").endswith("?p=26568")


def test_select_urls_seeds_first_caps_and_blocks() -> None:
    def cand(url: str, q: str, score: float, topic: str = "sfx") -> wk.Candidate:
        c = wk.Candidate(url, "t", topic, "ko", q, score, score)
        c.allowed, c.reason = wk.url_allowed(url)
        return c

    cands = [
        cand("https://a.com/1", "q1", 1.9), cand("https://a.com/2", "q1", 1.8), cand("https://a.com/3", "q1", 1.7),
        cand("https://webtoons.com/x", "q1", 5.0), cand("https://b.com/x", "q2", 1.0),
        cand("https://www.peppercarrot.com/fr/documentation/010_Translate_the_comic.html", "pc", 3.0, "peppercarrot"),
    ]
    seeds = (("https://www.peppercarrot.com/en/documentation/010_Translate_the_comic.html", "peppercarrot", "multi"),)
    chosen = wk.select_urls(cands, limit=10, seeds=seeds)
    urls = [c.url for c in chosen]
    assert urls[0] == seeds[0][0]
    assert "https://webtoons.com/x" not in urls
    assert sum(u.startswith("https://a.com") for u in urls) == 2  # per-domain cap
    assert not any("/fr/" in u for u in urls)  # language mirror of a seed
    assert "https://b.com/x" in urls


# ------------------------------------------------------------------ HTTP stages (fake transport)


def test_discover_records_ledger_and_candidates() -> None:
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
        calls.append(body)
        if body["query"] == "boom":
            raise RuntimeError("HTTP 500: down")
        return {"results": [{"url": "https://en.wikipedia.org/wiki/X", "title": "Onomatopoeia glossary", "score": 0.9,
                             "content": "의성어 list"}, {"url": "https://tapas.io/x", "title": "t", "score": 0.5}],
                "response_time": 1.2}

    qs = (wk.Query("a", "sfx", "ko", "ok"), wk.Query("b", "sfx", "ko", "boom"))
    ledger, cands = wk.discover(qs, "KEY", post=fake_post, pause_s=0)
    assert [r["status"] for r in ledger] == ["ok", "error"]
    assert ledger[0]["n_results"] == 2 and "error" in ledger[1]
    assert calls[0]["search_depth"] == "advanced"
    by_url = {c.url: c for c in cands}
    assert by_url["https://tapas.io/x"].allowed is False
    assert by_url["https://en.wikipedia.org/wiki/X"].rank_score > 0.9
    assert "KEY" not in json.dumps(ledger)


def test_scrape_retries_429_caches_and_records_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wk.time, "sleep", lambda s: None)
    attempts: dict[str, int] = {}

    def fake_post(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
        target = body["url"]
        attempts[target] = attempts.get(target, 0) + 1
        assert body["formats"] == ["markdown"]
        if "ratelimited" in target and attempts[target] == 1:
            raise RuntimeError("HTTP 429: Rate limit exceeded")
        if "broken" in target:
            raise RuntimeError("HTTP 500: failed to load")
        return {"success": True, "data": {"markdown": f"# page {target}\n CC BY 4.0", "metadata": {"title": "T"}}}

    chosen = [wk.Candidate(u, "t", "sfx", "ko", "q", 1.0) for u in
              ("https://x.org/ratelimited", "https://x.org/broken", "https://en.wikipedia.org/wiki/Y")]
    recs = wk.scrape(chosen, "KEY", tmp_path, post=fake_post, min_interval_s=0, backoff_s=0)
    assert [r.status for r in recs] == ["ok", "error", "ok"]
    assert attempts["https://x.org/ratelimited"] == 2 and attempts["https://x.org/broken"] == 1
    assert recs[0].license == "CC-BY-4.0" and recs[2].license == "CC-BY-SA-4.0"
    assert recs[0].chars > 0 and recs[0].sha256
    # Second pass is served from cache: no new HTTP calls.
    before = dict(attempts)
    recs2 = wk.scrape(chosen[:1] + chosen[2:], "KEY", tmp_path, post=fake_post, min_interval_s=0)
    assert attempts == before and all(r.status == "ok" for r in recs2)
    assert wk.load_cached_markdown(tmp_path, "https://x.org/ratelimited").startswith("# page")


def test_archive_only_open_license_and_prunes_stale(tmp_path: Path) -> None:
    cache, archive = tmp_path / "cache", tmp_path / "archive"
    cache.mkdir()
    archive.mkdir()
    (archive / "stale.md").write_text("old")
    recs = []
    for url, lic in (("https://en.wikipedia.org/wiki/A", "CC-BY-SA-4.0"), ("https://blog.example/b", None)):
        (cache / f"{wk.slug(url)}.json").write_text(json.dumps({"url": url, "markdown": "body"}))
        recs.append(wk.ScrapeRecord(url, "sfx", "ko", "q", wk.domain_of(url), "ok", 4, license=lic))
    wk.archive_open_pages(recs, cache, archive)
    names = sorted(p.name for p in archive.iterdir())
    assert len(names) == 1 and names[0].startswith("en_wikipedia_org_")
    assert "license: CC-BY-SA-4.0" in (archive / names[0]).read_text()
    assert recs[1].archived_path is None


# ------------------------------------------------------------------ parsers


def test_clean_md_strips_links_citations_and_emphasis() -> None:
    raw = "[**轰**](https://x/a.mp3) _(hōng) —_ boom[\\[zho 1\\]](https://x#c) ![img](https://i.png)"
    assert wk.clean_md(raw) == "轰 (hōng) — boom"


def test_split_variants_prefers_sfx_forms_and_drops_noise() -> None:
    assert wk.split_variants("Dog barking (woof woof)")[:2] == ["woof woof", "Dog barking"]
    assert wk.split_variants("**THUD! / BOOM! / DRAMATIC BEAT**")[:2] == ["THUD", "BOOM"]
    v = wk.split_variants("The intense, blinding glare, Often translated as 'Transcendent Realm', zoon)")
    assert "The intense" not in v and "zoon)" not in v and "Transcendent Realm" in v
    assert "wēngwēng" not in wk.split_variants("wēngwēng, buzz")


def test_table_entries_header_driven() -> None:
    entries = wk.extract_table_entries(KO_PAGE, "https://k.example", "ko")
    by = {e.src: e for e in entries}
    assert set(by) == {"쾅", "멍멍", "똑똑"}
    assert by["멍멍"].romanization == "meong-meong"
    assert by["멍멍"].en_variants[0] == "woof woof"


def test_table_entries_subject_column_and_glossary_alignment() -> None:
    zh = {e.src: e for e in wk.extract_table_entries(ZH_ANIMAL_TABLE, "https://z.example", "zh")}
    assert set(zh) == {"嗡嗡", "汪汪", "喵"}  # the sound column, not the animal-name column
    assert zh["嗡嗡"].meaning == "Bees: Buzz" and zh["嗡嗡"].en_variants == ["Buzz"]
    gl = {e.src: e for e in wk.extract_table_entries(GLOSSARY_TABLE, "https://g.example", "zh")}
    assert gl["师兄"].romanization == "Shixiong" and gl["师哥"].romanization == "Shige"
    assert gl["法器"].romanization == "Faqi"
    assert "Senior Martial Brother" in gl["师兄"].en_variants


def test_wide_cross_linguistic_table_skips_cantonese_and_uses_english_italics() -> None:
    entries = wk.extract_table_entries(WIDE_TABLE, "https://w.example", "multi")
    got = {(e.lang, e.src): e for e in entries}
    assert {("ko", "멍멍"), ("ja", "ワンワン"), ("zh", "汪汪"), ("zh", "喵"), ("ko", "야옹")} <= set(got)
    assert got[("zh", "喵")].romanization == "miāo"  # Mandarin, not Cantonese miu1
    assert got[("ko", "멍멍")].en_variants[:2] == ["woof", "arf"]
    assert "Uncle Remus" not in got[("ja", "ニャー")].en_variants


def test_line_entries_formats() -> None:
    entries = {e.src: e for e in wk.extract_line_entries(KO_PAGE + JA_PAGE, "https://l.example")}
    assert entries["쿵쿵"].en_variants[0] == "thud thud"
    assert entries["두근두근"].romanization == "dugeun-dugeun"
    assert entries["ドキドキ"].romanization == "doki-doki"
    assert entries["シーン"].romanization == "Shiiin" and entries["シーン"].meaning == "Absolute silence"
    fluentu = wk.extract_line_entries("[**轰隆**](https://x.mp3) _(hōng lóng)_ — rumbling sound", "u")
    assert fluentu[0].src == "轰隆" and fluentu[0].meaning == "rumbling sound"
    assert not wk.extract_line_entries("Play [범인](https://x.mp3) = criminal", "u")


def test_sfx_validity_filters() -> None:
    mk = lambda src, lang, meaning: wk.RawEntry(lang, src, meaning, wk.split_variants(meaning), None, "u", "", "line")
    assert wk._valid_sfx(mk("쾅", "ko", "boom"), "ko")
    assert not wk._valid_sfx(mk("흐드러지다", "ko", "sob, sigh"), "ko")  # dictionary-form verb
    assert not wk._valid_sfx(mk("살랑살랑", "ko", "바람이 부는 모양 breeze"), "ko")  # native-language gloss
    assert not wk._valid_sfx(mk("의성어", "ko", "onomatopoeia"), "ko")  # metalinguistic term
    assert not wk._valid_sfx(mk("ドン", "ja", "thud"), "ko")  # wrong language for a KO page
    assert not wk._valid_sfx(mk("擬音語", "zh", "sound words"), "multi")
    assert wk._valid_sfx(mk("ドーン", "ja", "boom"), "multi")


def test_merge_dedupes_and_counts_sources() -> None:
    raw = [
        wk.RawEntry("ko", "멍멍", "Dog barking", ["woof"], "meong-meong", "https://a", "의성어", "table"),
        wk.RawEntry("ko", "멍 멍", "bark", ["bow wow", "woof"], None, "https://b", "", "line"),
        wk.RawEntry("ja", "ドン", "Heavy impact", ["THUD"], "don", "https://c", "Giongo", "line"),
    ]
    out = wk.merge_entries(raw, "sfx")
    (dog,) = out["ko"]
    assert dog["n_sources"] == 2 and dog["confidence"] == "multi_source"
    assert dog["en_variants"] == ["woof", "bow wow"] and dog["category"] == "animal"
    assert dog["sound_type"] == "phonomime"
    assert out["ja"][0]["category"] == "impact"


def test_classify_word_boundaries() -> None:
    assert wk.classify("Uneasy crowd murmur", wk.SFX_CATEGORIES, "other") != "animal"
    assert wk.classify("Intense, unblinking, burning stare", wk.SFX_CATEGORIES, "other") == "emotion_state"


def test_register_evidence_is_word_bounded() -> None:
    cleaned = {"u1": "We need more of this.", "u2": "Ore-sama (俺様) is arrogant; ore is rough."}
    assert wk.find_evidence(["ore"], cleaned, ["u1", "u2"])[0]["url"] == "u2"
    assert wk.find_evidence(["俺"], {"u": "俺 appears alone"}, ["u"], confirm="ore") == []


def test_distill_end_to_end_on_fixtures() -> None:
    pages = {"https://k.example": KO_PAGE, "https://j.example": JA_PAGE, "https://w.example": WIDE_TABLE,
             "https://g.example": GLOSSARY_TABLE,
             "https://r.example": "Banmal (반말) vs haeyo. hyung (형) and oppa (오빠); 师兄 shixiong; -san (さん)"}
    recs = [wk.ScrapeRecord("https://k.example", "sfx", "ko", "q", "k.example", "ok"),
            wk.ScrapeRecord("https://j.example", "sfx", "ja", "q", "j.example", "ok"),
            wk.ScrapeRecord("https://w.example", "sfx", "multi", "q", "w.example", "ok"),
            wk.ScrapeRecord("https://g.example", "wuxia", "zh", "q", "g.example", "ok"),
            wk.ScrapeRecord("https://r.example", "register", "ko", "q", "r.example", "ok")]
    kb = wk.distill(pages, recs)
    assert wk.validate_knowledge(kb, min_sfx=5) == []
    assert kb["counts"]["sfx"]["ko"] >= 6 and kb["counts"]["sfx"]["ja"] >= 3
    assert all(e["verified"] and e["src"] in pages[e["source_url"]] for v in kb["sfx_lexicon"].values() for e in v)
    assert {e["src"] for e in kb["wuxia_fantasy_terms"]["zh"]} >= {"师兄", "师父"}
    hyung = next(i for g in kb["register_rules"]["ko"]["groups"] for i in g["items"] if i["id"] == "hyung")
    assert hyung["attested"] and hyung["evidence"][0]["url"] == "https://r.example"
    report = wk.build_report([{"id": "q", "status": "ok"}], recs,
                             {"firecrawl_remaining_initial": 100, "firecrawl_remaining_after": 95}, kb)
    assert report["firecrawl"]["credits_used"] == 5 and report["summary"]["sfx_total"] == kb["counts"]["sfx_total"]


def test_validate_flags_problems() -> None:
    bad = {"sfx_lexicon": {"ko": [{"src": "boom", "en_variants": [], "source_url": "x", "category": ""}]},
           "register_rules": {}, "wuxia_fantasy_terms": {}}
    problems = wk.validate_knowledge(bad, min_sfx=2)
    assert any("not pure" in p for p in problems) and any("no en_variants" in p for p in problems)
    assert any("register_rules[ja]" in p for p in problems) and any("only 1 sfx" in p for p in problems)


# ------------------------------------------------------------------ built artifact integrity


@pytest.mark.skipif(not (KB_DIR / "sfx_and_register_lexicon.json").exists(), reason="knowledge base not built")
def test_built_knowledge_base_integrity() -> None:
    kb = json.loads((KB_DIR / "sfx_and_register_lexicon.json").read_text(encoding="utf-8"))
    report = json.loads((KB_DIR / "crawl_report.json").read_text(encoding="utf-8"))
    assert wk.validate_knowledge(kb) == []
    counts = kb["counts"]["sfx"]
    assert sum(counts.values()) >= 150 and all(counts[lang] >= 50 for lang in ("ko", "ja", "zh"))
    assert sum(kb["counts"]["wuxia_terms"].values()) >= 50
    for v in kb["sfx_lexicon"].values():
        for e in v:
            assert e["source_url"] in e["source_urls"] and e["verified"] is True
            assert wk.url_allowed(e["source_url"])[0]
    assert 10 <= report["tavily"]["n_queries"] <= 15 and report["tavily"]["n_ok"] == report["tavily"]["n_queries"]
    assert report["firecrawl"]["n_ok"] >= 25
    for p in report["firecrawl"]["pages"]:
        assert wk.url_allowed(p["url"])[0], p["url"]
    archived = list((KB_DIR / "archive").glob("*.md"))
    for a in archived:
        assert "license: CC-BY" in a.read_text(encoding="utf-8")[:400]
    total = sum(f.stat().st_size for f in KB_DIR.rglob("*") if f.is_file())
    assert total < 5 * 1024 * 1024
    key_like = re.compile(r"\b(fc-[0-9a-f]{20,}|tvly-[A-Za-z0-9-]{16,})")
    for f in KB_DIR.rglob("*"):
        if f.is_file():
            assert not key_like.search(f.read_text(encoding="utf-8", errors="ignore")), f
