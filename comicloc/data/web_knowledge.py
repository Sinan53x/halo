"""Tavily + Firecrawl comic-localization knowledge pipeline -> ``data/knowledge/``.

Three stages, each cached on disk so later stages re-run offline without spending credits:

1. **discover** (Tavily ``/search``): targeted queries for public linguistic references on
   KO/JA/ZH comic onomatopoeia, speech levels / honorifics, wuxia-cultivation vocabulary, and
   Pepper&Carrot (CC BY 4.0) translation docs. Results are ranked and filtered by a domain
   policy that refuses commercial webtoon/manga/novel *reader* sites.
2. **scrape** (Firecrawl ``/v1/scrape``, markdown): the top-ranked reference URLs plus fixed
   seeds. Raw markdown goes to a cache *outside* the repo; only pages whose license is open
   (CC BY / CC BY-SA, verified by an in-page marker or a known-open domain) are archived under
   ``data/knowledge/archive/``. Everything else contributes only distilled facts.
3. **distill** (offline, deterministic): parse tables / glossary lines into a deduplicated,
   provenance-linked lexicon. An SFX entry is kept only when its source string occurs verbatim
   in a scraped page *and* it carries an English gloss. Register rules and wuxia terms are a
   curated schema whose evidence links are the scraped pages that attest each term.

API keys are read from the environment or ``.env`` and never logged or written.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

TAVILY_URL = "https://api.tavily.com/search"
TAVILY_USAGE_URL = "https://api.tavily.com/usage"
FIRECRAWL_URL = "https://api.firecrawl.dev/v1/scrape"
FIRECRAWL_CREDITS_URL = "https://api.firecrawl.dev/v1/team/credit-usage"
MAX_PAGE_CHARS = 400_000
ARCHIVE_PAGE_CHARS = 150_000
SCHEMA_VERSION = 1

# --------------------------------------------------------------------------------------------
# Stage 1 configuration
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Query:
    id: str
    topic: str  # sfx | register | lettering | wuxia | peppercarrot
    lang: str  # ko | ja | zh | multi
    text: str


QUERIES: tuple[Query, ...] = (
    Query("ko_sfx_en", "sfx", "ko", "Korean onomatopoeia list manhwa webtoon sound effects with English meaning"),
    Query("ko_sfx_native", "sfx", "ko", "한국어 의성어 의태어 목록 뜻 예문"),
    Query("ko_mimetic_en", "sfx", "ko", "Korean mimetic words 의태어 list English translation romanization"),
    Query("ko_speech_levels", "register", "ko", "Korean speech levels banmal haeyo hapsyo-che formality explained"),
    Query("ko_honorifics", "register", "ko", "translating Korean honorifics hyung oppa unnie sunbae -nim into English"),
    Query("ja_sfx_list", "sfx", "ja", "Japanese manga sound effects giongo gitaigo list English translation"),
    Query("ja_sfx_dictionary", "sfx", "ja", "manga SFX dictionary onomatopoeia meaning English equivalent"),
    Query("ja_honorifics", "register", "ja", "Japanese honorifics san kun chan sama senpai translation localization"),
    Query("en_lettering", "lettering", "multi", "comic book lettering sound effects conventions onomatopoeia English guide"),
    Query("zh_onomatopoeia", "sfx", "zh", "Chinese onomatopoeia list 拟声词 pinyin English equivalent"),
    Query("zh_cultivation", "wuxia", "zh", "xianxia cultivation terms glossary dantian qi meridians foundation establishment"),
    Query("zh_wuxia_address", "wuxia", "zh", "wuxia terms of address shixiong shijie shifu sect elder glossary"),
    Query("ko_murim", "wuxia", "ko", "murim manhwa terms glossary 무림 sect martial arts meaning"),
    Query("zh_chengyu", "wuxia", "zh", "common Chinese chengyu idioms meaning English translation list"),
    Query("pc_translation", "peppercarrot", "multi", "Pepper&Carrot translation documentation contribute translate episode"),
)

# Fixed seeds scraped regardless of Tavily ranking (open-license reference/documentation pages).
SEED_URLS: tuple[tuple[str, str, str], ...] = (
    ("https://www.peppercarrot.com/en/documentation/010_Translate_the_comic.html", "peppercarrot", "multi"),
    ("https://www.peppercarrot.com/en/license/index.html", "peppercarrot", "multi"),
    ("https://en.wikipedia.org/wiki/Korean_speech_levels", "register", "ko"),
    ("https://en.wikipedia.org/wiki/Korean_honorifics", "register", "ko"),
    ("https://en.wikipedia.org/wiki/Japanese_honorifics", "register", "ja"),
    ("https://en.wikipedia.org/wiki/Japanese_sound_symbolism", "sfx", "ja"),
    ("https://en.wikipedia.org/wiki/Chinese_honorifics", "register", "zh"),
    ("https://en.wikipedia.org/wiki/Cross-linguistic_onomatopoeias", "sfx", "multi"),
    ("https://en.wikipedia.org/wiki/Wuxia", "wuxia", "zh"),
)

# Commercial comic / novel *reader* or storefront hosts: never scraped (copyrighted chapters).
BLOCKED_DOMAINS: frozenset[str] = frozenset({
    "webtoons.com", "comic.naver.com", "page.kakao.com", "webtoon.kakao.com", "tapas.io", "lezhin.com",
    "tappytoon.com", "mangadex.org", "mangaplus.shueisha.co.jp", "mangakakalot.com", "manganato.com",
    "chapmanganato.to", "asuracomic.net", "asurascans.com", "reaperscans.com", "bato.to", "mangareader.to",
    "webnovel.com", "novelupdates.com", "comick.io", "mangapark.net", "kissmanga.org", "viz.com",
    "comixology.com", "amazon.com", "youtube.com", "tiktok.com", "instagram.com", "facebook.com",
    "pinterest.com", "x.com", "twitter.com", "scribd.com", "quizlet.com", "quora.com", "royalroad.com",
})
BLOCKED_PATH_HINTS = re.compile(r"/(chapter|chapters|episode-\d|read|viewer)/|chapter-\d", re.IGNORECASE)

# Hosts whose content is openly licensed site-wide.
OPEN_LICENSE_DOMAINS: dict[str, str] = {
    "wikipedia.org": "CC-BY-SA-4.0",
    "wiktionary.org": "CC-BY-SA-4.0",
    "wikibooks.org": "CC-BY-SA-4.0",
    "peppercarrot.com": "CC-BY-4.0",
    "framagit.org": "CC-BY-4.0",
    "fandom.com": "CC-BY-SA-3.0",
}
LICENSE_MARKERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("CC-BY-SA-4.0", re.compile(r"CC[- ]BY[- ]SA[- ]?(4\.0|3\.0)|Attribution[- ]Share[- ]?Alike", re.IGNORECASE)),
    ("CC-BY-4.0", re.compile(r"Creative Commons Attribution 4\.0|CC[- ]BY[- ]4\.0|licenses/by/4\.0", re.IGNORECASE)),
)


# --------------------------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------------------------


def load_env_file(path: str | Path) -> dict[str, str]:
    """Parse ``KEY=VALUE`` lines without exporting or printing anything."""
    out: dict[str, str] = {}
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip().removeprefix("export ").strip()] = v.strip().strip('"').strip("'")
    return out


def get_key(name: str, env_file: str | Path | None) -> str:
    return os.environ.get(name) or (load_env_file(env_file).get(name, "") if env_file else "")


def domain_of(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    return host.removeprefix("www.").removeprefix("m.")


def _domain_match(host: str, domains: Iterable[str]) -> str | None:
    for d in domains:
        if host == d or host.endswith("." + d):
            return d
    return None


def url_allowed(url: str) -> tuple[bool, str]:
    host = domain_of(url)
    if not host or urlparse(url).scheme not in ("http", "https"):
        return False, "bad_url"
    if _domain_match(host, BLOCKED_DOMAINS):
        return False, "blocked_domain"
    if BLOCKED_PATH_HINTS.search(urlparse(url).path):
        return False, "blocked_chapter_path"
    return True, "ok"


def detect_license(url: str, text: str) -> str | None:
    d = _domain_match(domain_of(url), OPEN_LICENSE_DOMAINS)
    if d:
        return OPEN_LICENSE_DOMAINS[d]
    for name, pat in LICENSE_MARKERS:
        if pat.search(text):
            return name
    return None


KEEP_QUERY_PARAMS = ("p", "id", "page")


def canonical_url(url: str) -> str:
    """Scheme-insensitive, ``www.``-less, trailing-slash-less URL keeping only content-bearing query params."""
    p = urlparse(url)
    keep = "&".join(kv for kv in p.query.split("&") if kv.split("=", 1)[0] in KEEP_QUERY_PARAMS)
    return f"{domain_of(url)}{p.path.rstrip('/') or '/'}" + (f"?{keep}" if keep else "")


def dedupe_key(url: str) -> str:
    """Like :func:`canonical_url` but folds per-language mirrors (``/en/docs`` == ``/fr/docs``)."""
    return re.sub(r"^([^/]+)/[a-z]{2}(?:[-_][a-z]{2,4})?/", r"\1/*/", canonical_url(url))


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def slug(url: str) -> str:
    p = urlparse(url)
    key = f"{p.scheme}://{p.netloc.lower()}{p.path.rstrip('/') or '/'}" + (f"?{p.query}" if p.query else "")
    return hashlib.sha256(key.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------------------------
# HTTP clients (injectable for tests)
# --------------------------------------------------------------------------------------------

PostFn = Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]


def _requests_post(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    import requests

    r = requests.post(url, json=body, headers=headers, timeout=timeout)
    try:
        data = r.json()
    except ValueError:
        data = {"error": r.text[:300]}
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {str(data.get('error') or data.get('detail') or data)[:300]}")
    return data


def _requests_get(url: str, headers: dict[str, str], timeout: float = 30.0) -> dict[str, Any]:
    import requests

    r = requests.get(url, headers=headers, timeout=timeout)
    r.raise_for_status()
    return r.json()


def tavily_search(query: str, api_key: str, *, max_results: int = 8, post: PostFn = _requests_post) -> dict[str, Any]:
    body = {"query": query, "search_depth": "advanced", "max_results": max_results, "include_answer": False}
    return post(TAVILY_URL, body, {"Authorization": f"Bearer {api_key}"}, 60.0)


def firecrawl_scrape(url: str, api_key: str, *, post: PostFn = _requests_post) -> dict[str, Any]:
    body = {"url": url, "formats": ["markdown"], "onlyMainContent": True, "timeout": 45000}
    data = post(FIRECRAWL_URL, body, {"Authorization": f"Bearer {api_key}"}, 90.0)
    if not data.get("success"):
        raise RuntimeError(f"firecrawl: {str(data.get('error'))[:300]}")
    return data.get("data") or {}


def firecrawl_remaining(api_key: str) -> int | None:
    try:
        data = _requests_get(FIRECRAWL_CREDITS_URL, {"Authorization": f"Bearer {api_key}"})
        return int((data.get("data") or {}).get("remaining_credits"))
    except Exception:  # noqa: BLE001 - usage probe is best-effort
        return None


def tavily_usage(api_key: str) -> dict[str, Any] | None:
    try:
        return _requests_get(TAVILY_USAGE_URL, {"Authorization": f"Bearer {api_key}"})
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------------------------
# Stage 1: discovery
# --------------------------------------------------------------------------------------------

SIGNAL_TERMS = re.compile(
    r"onomatopoe|mimetic|sound effect|\bsfx\b|giongo|gitaigo|의성어|의태어|拟声词|honorific|speech level|banmal|"
    r"glossary|dictionary|terms|cultivation|wuxia|xianxia|murim|chengyu|idiom|translation|lettering|list",
    re.IGNORECASE,
)


@dataclass
class Candidate:
    url: str
    title: str
    topic: str
    lang: str
    query_id: str
    tavily_score: float
    rank_score: float = 0.0
    allowed: bool = True
    reason: str = "ok"


def rank_candidate(c: Candidate, snippet: str) -> float:
    hits = len(SIGNAL_TERMS.findall(f"{c.title} {snippet}"))
    cjk = len(re.findall(r"[가-힣぀-ヿ一-鿿]", snippet))
    open_bonus = 0.3 if _domain_match(domain_of(c.url), OPEN_LICENSE_DOMAINS) else 0.0
    return round(c.tavily_score + 0.08 * min(hits, 6) + 0.01 * min(cjk, 30) + open_bonus, 4)


def discover(queries: Sequence[Query], api_key: str, *, max_results: int = 8, post: PostFn = _requests_post,
             pause_s: float = 0.5) -> tuple[list[dict[str, Any]], list[Candidate]]:
    ledger: list[dict[str, Any]] = []
    cands: list[Candidate] = []
    for q in queries:
        rec: dict[str, Any] = {"id": q.id, "topic": q.topic, "lang": q.lang, "query": q.text, "timestamp": now_iso()}
        try:
            data = tavily_search(q.text, api_key, max_results=max_results, post=post)
            results = data.get("results") or []
            rec.update(status="ok", n_results=len(results), response_time=data.get("response_time"),
                       results=[{"url": r.get("url"), "title": r.get("title"), "score": r.get("score")} for r in results])
            for r in results:
                url = str(r.get("url") or "")
                c = Candidate(url, str(r.get("title") or ""), q.topic, q.lang, q.id, float(r.get("score") or 0.0))
                c.allowed, c.reason = url_allowed(url)
                c.rank_score = rank_candidate(c, str(r.get("content") or ""))
                cands.append(c)
        except Exception as exc:  # noqa: BLE001 - recorded in ledger
            rec.update(status="error", error=str(exc)[:300])
        ledger.append(rec)
        time.sleep(pause_s)
    return ledger, cands


PER_QUERY_CAP: dict[str, int] = {"sfx": 5, "peppercarrot": 0}


def select_urls(cands: Sequence[Candidate], *, limit: int, per_domain: int = 2, per_query: int = 3,
                seeds: Sequence[tuple[str, str, str]] = SEED_URLS) -> list[Candidate]:
    """Dedupe by canonical URL, cap per domain/query, keep seeds first, then best rank_score."""
    chosen: list[Candidate] = []
    seen: set[str] = set()
    dom_count: dict[str, int] = {}
    q_count: dict[str, int] = {}
    for url, topic, lang in seeds:
        seen.add(dedupe_key(url))
        dom_count[domain_of(url)] = dom_count.get(domain_of(url), 0) + 1
        chosen.append(Candidate(url, "seed", topic, lang, "seed", 1.0, 2.0))
    for c in sorted(cands, key=lambda c: -c.rank_score):
        if len(chosen) >= limit:
            break
        c.allowed, c.reason = url_allowed(c.url)  # re-check: cached candidates may predate the current policy
        cu, d = dedupe_key(c.url), domain_of(c.url)
        if not c.allowed or cu in seen or c.url.lower().endswith((".pdf", ".zip")):
            continue
        if dom_count.get(d, 0) >= per_domain or q_count.get(c.query_id, 0) >= PER_QUERY_CAP.get(c.topic, per_query):
            continue
        seen.add(cu)
        dom_count[d] = dom_count.get(d, 0) + 1
        q_count[c.query_id] = q_count.get(c.query_id, 0) + 1
        chosen.append(c)
    return chosen


# --------------------------------------------------------------------------------------------
# Stage 2: scrape
# --------------------------------------------------------------------------------------------


@dataclass
class ScrapeRecord:
    url: str
    topic: str
    lang: str
    query_id: str
    domain: str
    status: str  # ok | error | empty
    chars: int = 0
    sha256: str | None = None
    title: str | None = None
    license: str | None = None
    archived_path: str | None = None
    timestamp: str = field(default_factory=now_iso)
    error: str | None = None


def scrape(chosen: Sequence[Candidate], api_key: str, cache_dir: Path, *, post: PostFn = _requests_post,
           min_interval_s: float = 6.5, reuse_cache: bool = True, retries: int = 3,
           backoff_s: float = 30.0) -> list[ScrapeRecord]:
    """Scrape each URL once (cache-first). Paced for Firecrawl's ~10 req/min limit; 429s back off and retry."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: list[ScrapeRecord] = []
    last = 0.0
    for c in chosen:
        rec = ScrapeRecord(c.url, c.topic, c.lang, c.query_id, domain_of(c.url), "error")
        cpath = cache_dir / f"{slug(c.url)}.json"
        if reuse_cache and cpath.exists():
            cached = json.loads(cpath.read_text(encoding="utf-8"))
            md, meta = cached["markdown"], cached.get("metadata", {})
            rec.timestamp = cached.get("timestamp", rec.timestamp)
            rec.status = "ok" if md.strip() else "empty"
        else:
            wait = min_interval_s - (time.monotonic() - last)
            if last and wait > 0:
                time.sleep(wait)
            last = time.monotonic()
            data, err = None, None
            for attempt in range(retries):
                try:
                    data = firecrawl_scrape(c.url, api_key, post=post)
                    break
                except Exception as exc:  # noqa: BLE001 - recorded
                    err = str(exc)[:300]
                    if "429" not in err or attempt == retries - 1:
                        break
                    time.sleep(backoff_s * (attempt + 1))
            last = time.monotonic()
            if data is None:
                rec.error = err
                out.append(rec)
                continue
            md = str(data.get("markdown") or "")[:MAX_PAGE_CHARS]
            meta = {k: v for k, v in (data.get("metadata") or {}).items() if k in ("title", "statusCode", "sourceURL", "language")}
            cpath.write_text(json.dumps({"url": c.url, "timestamp": rec.timestamp, "metadata": meta, "markdown": md},
                                        ensure_ascii=False), encoding="utf-8")
            rec.status = "ok" if md.strip() else "empty"
        rec.chars = len(md)
        rec.sha256 = hashlib.sha256(md.encode("utf-8")).hexdigest()
        rec.title = str(meta.get("title") or c.title)[:200]
        rec.license = detect_license(c.url, md)
        out.append(rec)
    return out


def load_cached_markdown(cache_dir: Path, url: str) -> str:
    p = cache_dir / f"{slug(url)}.json"
    return json.loads(p.read_text(encoding="utf-8"))["markdown"] if p.exists() else ""


def archive_open_pages(records: Sequence[ScrapeRecord], cache_dir: Path, archive_dir: Path) -> None:
    """Copy only openly-licensed pages into the repo, with an attribution header."""
    archive_dir.mkdir(parents=True, exist_ok=True)
    keep: set[str] = set()
    for r in records:
        if r.status != "ok" or not r.license:
            continue
        md = load_cached_markdown(cache_dir, r.url)[:ARCHIVE_PAGE_CHARS]
        name = f"{r.domain.replace('.', '_')}_{slug(r.url)}.md"
        header = (f"<!-- source: {r.url}\n     license: {r.license} (attribution: original authors at {r.domain})\n"
                  f"     retrieved: {r.timestamp} via Firecrawl /v1/scrape; truncated to {ARCHIVE_PAGE_CHARS} chars -->\n\n")
        (archive_dir / name).write_text(header + md, encoding="utf-8")
        r.archived_path = f"data/knowledge/archive/{name}"
        keep.add(name)
    for stale in archive_dir.glob("*.md"):
        if stale.name not in keep:
            stale.unlink()


# --------------------------------------------------------------------------------------------
# Stage 3: distillation (offline, deterministic)
# --------------------------------------------------------------------------------------------

HANGUL = "\uac00-\ud7a3\u3131-\u318e"
KANA = "\u3041-\u3096\u30a1-\u30fa\u30fc\u30fd\u30fe"
HAN = "\u3400-\u4dbf\u4e00-\u9fff"
SCRIPT_CLASS = {"ko": HANGUL, "ja": KANA, "zh": HAN}
ALL_SCRIPT = HANGUL + KANA + HAN
LANG_ROW_LABELS = {"korean": "ko", "japanese": "ja", "chinese": "zh", "mandarin": "zh", "english": "en"}

# Metalinguistic words that name a category rather than being an SFX / term themselves.
META_TERMS = frozenset({
    "의성어", "의태어", "의성의태어", "한국어", "반말", "존댓말", "擬声語", "擬音語", "擬態語", "擬情語", "オノマトペ", "象声词", "拟声词",
    "擬聲詞", "成语", "成語", "汉字", "仙侠", "武侠", "修仙", "漫画", "まんが", "マンガ", "만화", "웹툰",
})

SFX_CATEGORIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("animal", re.compile(r"\b(dog|cat|pig|cow|bird|rooster|chick|hen|frog|owl|sheep|goat|duck|goose|turkey|mouse|crow|horse|"
                          r"donkey|lion|tiger|monkey|elephant|bee|snake|bark|woof|meow|oink|moo|quack|ribbit|tweet|chirp|"
                          r"baa|neigh|hiss|buzz|cluck|croak|squeak|growl|roar|howl|cock-a)(?:s|es|ed|ing|ling|y)?\b", re.IGNORECASE)),
    ("impact", re.compile(r"\b(impact|hit|hitting|punch|slam|crash|bang|boom|thud|thump|explo|smash|kick|collid|strike|struck|"
                          r"whack|bam|pow|wham|blow|slap|smack|crack|shatter|break|collapse|stab|slash|slice|cut|dull)", re.IGNORECASE)),
    ("body_voice", re.compile(r"\b(laugh|giggl|chuckl|cry|crying|sob|scream|shriek|yell|sigh|cough|sneez|gulp|swallow|chew|eat|"
                              r"munch|drink|slurp|kiss|snor|breath|pant|yawn|belch|burp|fart|flatul|stomach|hungry|"
                              r"heart|heartbeat|pound|throb|hush|shh|stutter|bit(e|ing)|teeth|tongue|mumbl|whisper|wail)", re.IGNORECASE)),
    ("motion", re.compile(r"\b(run|walk|move|moving|fly|flying|swing|swish|whoosh|swoosh|dash|spin|roll|jump|leap|fall|"
                          r"slid|step|footstep|zoom|rush|flutter|wobbl|sway|shake|shaking|tremble|nod|wiggl|stagger|"
                          r"trot|gallop|creep|sneak|crawl|turn|glance|toss)", re.IGNORECASE)),
    ("emotion_state", re.compile(r"\b(nervous|excite|anger|angry|rage|furious|happy|smil|grin|smirk|shy|embarrass|silen|"
                                 r"quiet|stare|staring|glare|sparkl|glitter|shin|menac|ominous|tension|surprise|shock|"
                                 r"calm|fluffy|soft|sticky|slimy|smooth|rough|dizzy|sleepy|tired|bored|annoy|irritat|"
                                 r"anxious|worr|thrill|suspense|blush|dazzl|glow|twinkl|cozy|chubby|squishy|crisp|"
                                 r"limp|sluggish|dawdl|procrastinat|feeling|mood|state)", re.IGNORECASE)),
    ("nature", re.compile(r"\b(rain|wind|thunder|lightning|water|drip|splash|fire|burn|flame|wave|sea|storm|pour|flow|"
                          r"bubbl|boil|sizzl|rustl|leaves|snow|sun|breeze|gust|rumbl|tremor)", re.IGNORECASE)),
    ("mechanical", re.compile(r"\b(click|tick|tock|ring|knock|door|bell|phone|clock|beep|tap|clang|clink|clatter|rattle|"
                              r"creak|engine|car|metal|typing|keyboard|camera|zip|snap|pop|crackl|glass|horn|honk)(?:s|es|ed|ing|e|ling)?\b", re.IGNORECASE)),
)

WUXIA_CATEGORIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("address_kinship", re.compile(r"\b(brother|sister|uncle|aunt|master|teacher|disciple|senior|junior|elder|father|"
                                   r"mother|grand|young lady|young master|lord|madam|miss|sir|patriarch|matriarch|"
                                   r"benefactor|this one|humble|title|address)", re.IGNORECASE)),
    ("cultivation_realm", re.compile(r"\b(realm|stage|refin|foundation|core|nascent|soul|deity|transformation|"
                                     r"tribulation|ascen|immortal|breakthrough|level|condensation|spirit sever|"
                                     r"void|mahayana|dao|enlighten)", re.IGNORECASE)),
    ("body_energy", re.compile(r"\b(qi|ki|gi|dantian|danjeon|meridian|energy|force|internal|sense|aura|blood|"
                                r"essence|marrow|acupoint|pulse)", re.IGNORECASE)),
    ("sect_world", re.compile(r"\b(sect|clan|school|faction|alliance|martial world|murim|jianghu|gangho|wulin|"
                              r"rivers and lakes|orthodox|unorthodox|demonic|heavenly|palace|pavilion|hall)", re.IGNORECASE)),
    ("technique_item", re.compile(r"\b(technique|art|skill|sword|blade|pill|elixir|artifact|treasure|talisman|"
                                  r"array|formation|manual|scripture|palm|fist|footwork|weapon|cauldron)", re.IGNORECASE)),
    ("chengyu_idiom", re.compile(r"\b(idiom|proverb|saying|chengyu)\b", re.IGNORECASE)),
)

_IMG = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]*)\]\((?:[^()]|\([^)]*\))*\)")
_CITE = re.compile(r"\\?\[(?:\s*\\?\[)?[^\]]{0,40}?\\?\](?:\s*\\?\])?(?=[\s,|.;:)]|$)")
_ESC = re.compile(r"\\([\[\]().*_#\-|!>+`~])")


def clean_md(text: str) -> str:
    """Strip markdown decoration (images, links, citations, emphasis) but keep visible text."""
    t = _IMG.sub("", text)
    t = _LINK.sub(r"\1", t)
    t = t.replace("<br>", " ").replace("<br/>", " ").replace("\u200b", "")
    t = re.sub(r"\\\[[^\]]{0,40}\\\]", "", t)  # escaped wiki citations like \[jpn 1\]
    t = _ESC.sub(r"\1", t)
    t = re.sub(r"\*\*|__|(?<!\w)_|_(?!\w)", "", t)
    t = re.sub(r"\(?https?://\S+\)?|\[\]", "", t)
    return re.sub(r"[ \t]+", " ", t).strip()


def script_lang(term: str) -> str | None:
    if re.search(f"[{HANGUL}]", term):
        return "ko"
    if re.search(f"[{KANA}]", term):
        return "ja"
    if re.search(f"[{HAN}]", term):
        return "zh"
    return None


def is_pure(term: str, lang: str) -> bool:
    cls = SCRIPT_CLASS[lang]
    return bool(re.fullmatch(rf"[{cls}](?:[{cls} \-~〜・]*[{cls}])?", term))


def norm_term(term: str) -> str:
    return re.sub(r"[\s\-~〜・]", "", unicodedata.normalize("NFKC", term))


def classify(text: str, table: Sequence[tuple[str, re.Pattern[str]]], default: str) -> str:
    """Category with the most keyword hits (ties -> earlier in ``table``)."""
    best, best_n = default, 0
    for name, pat in table:
        n = len(pat.findall(text))
        if n > best_n:
            best, best_n = name, n
    return best


def _clean_gloss(g: str) -> str:
    g = re.sub(r"\s+", " ", g).strip(" -–—:|.,;")
    g = re.split(r"(?<=[a-z\)])\.\s+(?=[A-Z])", g)[0]  # first sentence
    return g[:200].strip()


PINYIN_TONE = re.compile("[āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ]")
_QUOTED = re.compile(r"[\"“”‘’']([A-Za-z][A-Za-z !?.\-’'/]{0,38}?)[\"“”‘’'](?=[\s,.;:)!?]|$)")


def split_variants(*texts: str) -> list[str]:
    """English renderings from glosses: quoted forms, ALL-CAPS SFX, parentheticals, then short split pieces."""
    out: list[str] = []

    def add(v: str) -> None:
        v = re.sub(r"(?i)^(often |commonly |usually |best |typically )?(translated|translate|rendered|kept) (as )?", "", v.strip())
        v = v.strip(" .,:;!?*-–—\"“”‘’'").strip()
        if v.count("(") != v.count(")") or PINYIN_TONE.search(v) or re.match(r"(?i)(the|a|an|like|for example|here|e\.g\.?|i\.e\.?)\b", v):
            return
        if 1 < len(v) <= 40 and re.search(r"[A-Za-z]{2}", v) and not re.search(f"[{ALL_SCRIPT}]", v) \
                and v.lower() not in {x.lower() for x in out} and len(v.split()) <= 5:
            out.append(v)

    for t in texts:
        if not t:
            continue
        for m in _QUOTED.finditer(t):
            add(m.group(1))
        for m in re.finditer(r"\b([A-Z][A-Z\-']{1,}(?:[ \-][A-Z][A-Z\-']+)*)(?:!|\.\.\.)?", t):
            if m.group(1) not in {"SFX", "EN", "KO", "JA", "ZH", "AI"}:
                add(m.group(1))
        for m in re.finditer(r"\(([^()]{2,40})\)", t):
            add(m.group(1))
        for piece in re.split(r"\s*(?:/|,|;|\bor\b)\s*", re.sub(r"\([^)]*\)", "", t)):
            add(piece)
    return out[:6]


@dataclass
class RawEntry:
    lang: str
    src: str
    meaning: str
    en_variants: list[str]
    romanization: str | None
    source_url: str
    context: str  # section heading / table header concept
    method: str  # table | wide_table | line | prose


def _terms_in_cell(cell: str, lang: str | None = None) -> list[tuple[str, str | None]]:
    """(term, romanization) pairs from a cell like ``냠냠 (nyam nyam), 얌얌 (yam yam)``."""
    out: list[tuple[str, str | None]] = []
    cls = SCRIPT_CLASS[lang] if lang else ALL_SCRIPT
    for part in re.split(r"[,、;，／]|\s/\s", cell):
        m = re.search(rf"[{cls}](?:[{cls} \-~〜]*[{cls}])?", part)
        if not m:
            continue
        rom = re.search(r"\(\s*([A-Za-zÀ-ž'’][^()]{0,40}?)\s*[,)]", part[m.end():])
        out.append((m.group(0).strip(), rom.group(1).strip() if rom else None))
    return out


def parse_tables(md: str) -> list[tuple[list[str], list[list[str]], str]]:
    """Markdown pipe tables -> (header_cells, rows, preceding_heading)."""
    lines = md.splitlines()
    tables: list[tuple[list[str], list[list[str]], str]] = []
    heading = ""
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("#"):
            heading = clean_md(ln.lstrip("#"))
        if ln.lstrip().startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|\s*:?-{3,}", lines[i + 1]):
            header = [clean_md(c) for c in ln.strip().strip("|").split("|")]
            rows: list[list[str]] = []
            j = i + 2
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1
            tables.append((header, rows, heading))
            i = j
            continue
        i += 1
    return tables


_GLOSS_HDR = re.compile(r"meaning|english|translation|equivalent|definition|description|literal|sound|usage|"
                        r"effect|feeling|express|gloss|sense|represent|scene", re.IGNORECASE)
_VAR_HDR = re.compile(r"common translation|variant|alternat|rendering|english sfx|english equivalent|lettering|"
                      r"translat|western", re.IGNORECASE)
_ROM_HDR = re.compile(r"romaj|romaniz|pinyin|reading|pronunc|transliter", re.IGNORECASE)


def extract_table_entries(md: str, url: str, page_lang: str) -> list[RawEntry]:
    out: list[RawEntry] = []
    for header, rows, heading in parse_tables(md):
        if not rows:
            continue
        ncol = max(len(header), max(len(r) for r in rows))
        if header and header[0].lower().startswith("language"):
            out.extend(_wide_table(header, rows, url, heading))
            continue
        clean_rows = [[clean_md(c) for c in r] + [""] * (ncol - len(r)) for r in rows]
        script_hits = [sum(1 for r in clean_rows if re.search(f"[{ALL_SCRIPT}]", r[k])) for k in range(ncol)]
        if not script_hits or max(script_hits) < max(2, len(rows) // 3):
            continue
        # Term column = the one whose cells *start* with native script (``| Bees (蜜蜂) | 嗡嗡 |`` -> column 1).
        start_hits = [sum(1 for r in clean_rows if re.match(f"[{ALL_SCRIPT}]", r[k])) for k in range(ncol)]
        tcol = max(range(ncol), key=lambda k: (start_hits[k], script_hits[k], -k))
        hdr = header + [""] * (ncol - len(header))
        rcol = next((k for k in range(ncol) if k != tcol and _ROM_HDR.search(hdr[k])), None)
        vcol = next((k for k in range(ncol) if k != tcol and _VAR_HDR.search(hdr[k]) and not _ROM_HDR.search(hdr[k])), None)
        gcol = next((k for k in range(ncol) if k not in (tcol, rcol, vcol) and _GLOSS_HDR.search(hdr[k])), None)
        if gcol is None:
            # Fall back to the first non-script column with multi-word English text.
            gcol = next((k for k in range(ncol) if k not in (tcol, rcol, vcol)
                         and sum(1 for r in clean_rows if len(r[k].split()) >= 1 and not re.search(f"[{ALL_SCRIPT}]", r[k])
                                 and re.search("[a-z]{3}", r[k])) >= len(rows) // 2), None)
        if gcol is None and vcol is None:
            continue
        scol = None
        if tcol > 0 and 0 not in (gcol, vcol):
            if all(re.fullmatch(r"[A-Za-zÀ-ž'’ /\-]{1,40}", r[0]) or not r[0] for r in clean_rows):
                rcol = rcol if rcol is not None else 0  # | Shushu | 叔叔 | Uncle | ... | glossary tables
            else:
                scol = 0  # | Bees (蜜蜂) | 嗡嗡 | Buzz | -> subject column
        for r in clean_rows:
            var_text = r[vcol] if vcol is not None else ""
            meaning = _clean_gloss(r[gcol]) if gcol is not None else ""
            variants_base = split_variants(var_text) + split_variants(meaning)
            if scol is not None:
                subject = re.sub(r"\s*\([^)]*\)|[" + ALL_SCRIPT + r"]", "", r[scol]).strip()
                meaning = f"{subject}: {meaning}" if subject and meaning else meaning
            cell_terms = _terms_in_cell(r[tcol])
            rom_parts = [x.strip() for x in r[rcol].split("/")] if rcol is not None else []
            for idx, (term, rom) in enumerate(cell_terms):
                lang = script_lang(term)
                if not lang:
                    continue
                if rcol is not None and not rom:
                    # Align "法宝 / 法器" with "fǎbǎo / fǎqì"; never guess when counts differ.
                    if len(rom_parts) == len(cell_terms):
                        rom = rom_parts[idx] or None
                    elif len(cell_terms) == 1:
                        rom = r[rcol].strip() or None
                out.append(RawEntry(lang, term, meaning or var_text[:200], _dedupe_ci(variants_base)[:6], rom, url,
                                    heading or " / ".join(hdr), "table"))
    return out


def _wide_table(header: list[str], rows: list[list[str]], url: str, heading: str) -> list[RawEntry]:
    """Cross-linguistic tables: header = concepts, one row per language (incl. an English row)."""
    out: list[RawEntry] = []
    by_lang: dict[str, list[str]] = {}
    english: list[str] = []
    for r in rows:
        label = clean_md(r[0]).lower()
        if "cantonese" in label or "min nan" in label or "hokkien" in label:
            continue  # only Mandarin rows count as zh
        lang = next((v for k, v in LANG_ROW_LABELS.items() if label.startswith(k) or k in label), None)
        if lang == "en" and not english:
            # English cells mix forms (_buzz_) with notes ("Uncle Remus"); keep only the italic forms.
            english = [", ".join(re.findall(r"(?<!\w)_\s*([^_]{1,30}?)\s*_(?!\w)", c)) for c in r]
        elif lang and lang != "en" and lang not in by_lang:
            by_lang[lang] = [clean_md(c) for c in r]
    for lang, cells in by_lang.items():
        for k in range(1, min(len(cells), len(header))):
            concept = header[k]
            en_cell = english[k] if k < len(english) else ""
            for term, rom in _terms_in_cell(cells[k], lang):
                variants = split_variants(en_cell) + split_variants(concept)
                out.append(RawEntry(lang, term, concept, _dedupe_ci(variants)[:6], rom, url, heading or concept, "wide_table"))
    return out


_S = ALL_SCRIPT
_LINE = re.compile(
    rf"^\s*(?:#{{1,6}}\s*)?(?:[-*+•]\s+|\d+[.)]\s*)?"
    rf"(?:(?P<prom>[A-Za-zÀ-ž][A-Za-zÀ-ž’'\- ]{{0,30}}?)\s*[(（]\s*(?P<t1>[{_S}](?:[{_S} \-~〜]{{0,24}}[{_S}])?)\s*[)）]"
    rf"|(?P<t2>[{_S}](?:[{_S} \-~〜]{{0,24}}[{_S}])?)"
    rf"(?:\s*[(（]\s*(?P<rom>[^()（）]{{1,50}})\s*[)）]|\s*/\s*(?P<rom2>[A-Za-zÀ-ž’'\- ]{{1,40}}?)(?=\s*[–—:]))?)"
    rf"\s*(?:[:：]|[–—]|\s-\s|\.(?=\s))\s*(?P<gloss>.{{2,}})$"
)


def extract_line_entries(md: str, url: str) -> list[RawEntry]:
    out: list[RawEntry] = []
    heading = ""
    for raw in md.splitlines():
        if raw.lstrip().startswith("|"):
            continue
        ln = clean_md(raw)
        if raw.startswith("#"):
            heading = ln.lstrip("#").strip()
        m = _LINE.match(ln)
        if not m:
            continue
        term = (m.group("t1") or m.group("t2") or "").strip()
        rom = (m.group("prom") or m.group("rom") or m.group("rom2") or "").strip() or None
        if rom and (re.search(f"[{ALL_SCRIPT}]", rom) or len(rom.split()) > 5):
            rom = None
        gloss = _clean_gloss(m.group("gloss"))
        lang = script_lang(term)
        if not lang or not re.search(r"[A-Za-z]{2}", gloss):
            continue
        out.append(RawEntry(lang, term, gloss, split_variants(gloss), rom, url, heading, "line"))
    return out


_PROSE = re.compile(rf"(?P<t>[{HAN}{HANGUL}]{{1,6}})\s*[(（](?P<g>[A-Za-z][A-Za-z \-/'’]{{1,40}})[)）]")


def extract_prose_terms(md: str, url: str) -> list[RawEntry]:
    """``经脉 (meridians)``-style inline glosses; used only on wuxia/murim glossary pages."""
    out: list[RawEntry] = []
    for ln in md.splitlines():
        ln = clean_md(ln)
        for m in _PROSE.finditer(ln):
            g = m.group("g").strip()
            lang = script_lang(m.group("t"))
            if lang and len(g) > 1:
                out.append(RawEntry(lang, m.group("t"), g, [g], None, url, "", "prose"))
    return out


def _dedupe_ci(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        k = x.lower()
        if k not in seen:
            seen.add(k)
            out.append(x)
    return out


KO_VERB_ENDING = re.compile(r"(하다|이다|지다|거리다|대다|되다|스럽다|롭다)$")


def _latin_share(text: str) -> float:
    latin = len(re.findall(r"[A-Za-z]", text))
    native = len(re.findall(f"[{ALL_SCRIPT}]", text))
    return latin / max(1, latin + native)


def _valid_sfx(e: RawEntry, page_lang: str) -> bool:
    if e.src in META_TERMS or norm_term(e.src) in META_TERMS or not is_pure(e.src, e.lang):
        return False
    if e.lang == "ko" and KO_VERB_ENDING.search(e.src):
        return False  # dictionary-form verbs/adjectives, not SFX
    if _latin_share(e.meaning) < 0.8:
        return False  # gloss must be English, not a native-language explanation
    if page_lang in ("ko", "ja", "zh") and e.lang != page_lang:
        return False
    limit = {"ko": 10, "ja": 12, "zh": 4}[e.lang]
    return len(norm_term(e.src)) <= limit and bool(e.en_variants or e.meaning)


_BIO = re.compile(r"\b(his|her|writer|author|novelist|born|died|works were|directed|film|television series)\b", re.IGNORECASE)


def _valid_term(e: RawEntry) -> bool:
    if e.src in META_TERMS or e.lang == "ja" or not is_pure(e.src, e.lang):
        return False
    if _latin_share(e.meaning) < 0.8 or _BIO.search(e.meaning):
        return False  # native-only glosses and biography rows (author tables) are not glossary terms
    return 1 <= len(norm_term(e.src)) <= 8 and bool(re.search(r"[A-Za-z]{2}", e.meaning)) and bool(e.en_variants)


def merge_entries(raw: Iterable[RawEntry], kind: str) -> dict[str, list[dict[str, Any]]]:
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for e in raw:
        key = (e.lang, norm_term(e.src))
        cur = merged.get(key)
        if cur is None:
            table = SFX_CATEGORIES if kind == "sfx" else WUXIA_CATEGORIES
            default = "other" if kind == "sfx" else "general"
            category = classify(f"{e.meaning} {' '.join(e.en_variants)}", table, "")
            category = category or classify(e.context, table, default)
            if kind != "sfx" and len(norm_term(e.src)) == 4 and e.lang == "zh" and category == "general":
                category = "chengyu_idiom"
            merged[key] = cur = {
                "src": e.src, "romanization": e.romanization, "meaning": e.meaning,
                "en_variants": list(e.en_variants), "category": category,
                "source_url": e.source_url, "source_urls": [e.source_url], "methods": [e.method],
            }
            if kind == "sfx":
                cur["sound_type"] = sound_type(e.context)
            continue
        if e.source_url not in cur["source_urls"]:
            cur["source_urls"].append(e.source_url)
        if e.method not in cur["methods"]:
            cur["methods"].append(e.method)
        cur["en_variants"] = _dedupe_ci(cur["en_variants"] + e.en_variants)[:8]
        if cur["romanization"]:
            cur["en_variants"] = [v for v in cur["en_variants"] if v.lower() != cur["romanization"].lower()]
        cur["romanization"] = cur["romanization"] or e.romanization
        if re.search(f"[{ALL_SCRIPT}]", cur["meaning"]) and e.meaning and not re.search(f"[{ALL_SCRIPT}]", e.meaning):
            cur["meaning"] = e.meaning
        if kind == "sfx" and cur.get("sound_type") == "unknown":
            cur["sound_type"] = sound_type(e.context)
    out: dict[str, list[dict[str, Any]]] = {"ko": [], "ja": [], "zh": []}
    for (lang, _), v in sorted(merged.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        v["n_sources"] = len(v["source_urls"])
        v["confidence"] = "multi_source" if v["n_sources"] > 1 else "single_source"
        if lang in out:
            out[lang].append(v)
    return out


def sound_type(context: str) -> str:
    c = context.lower()
    if re.search(r"의태어|mimetic|gitaigo|擬態語|state|feeling|movement|texture|emotion|condition", c):
        return "mimetic"
    if re.search(r"의성어|giongo|giseigo|擬音語|擬声語|onomatop|sound|animal|voice|strike|noise|象声词|拟声词", c):
        return "phonomime"
    return "unknown"


def verify_in_source(entry: dict[str, Any], pages: dict[str, str]) -> bool:
    md = pages.get(entry["source_url"], "")
    return entry["src"] in md or entry["src"] in clean_md(md)


def distill(pages: dict[str, str], records: Sequence[ScrapeRecord]) -> dict[str, Any]:
    by_url = {r.url: r for r in records}
    sfx_raw: list[RawEntry] = []
    term_raw: list[RawEntry] = []
    for url, md in pages.items():
        rec = by_url.get(url)
        if rec is None:
            continue
        entries = extract_table_entries(md, url, rec.lang) + extract_line_entries(md, url)
        if rec.topic == "sfx":
            sfx_raw.extend(e for e in entries if _valid_sfx(e, rec.lang))
        elif rec.topic == "wuxia":
            term_raw.extend(e for e in entries + extract_prose_terms(md, url) if _valid_term(e))
    sfx = merge_entries(sfx_raw, "sfx")
    terms = merge_entries(term_raw, "wuxia")
    for group in (sfx, terms):
        for lang in group:
            group[lang] = [e for e in group[lang] if verify_in_source(e, pages)]
            for e in group[lang]:
                e["verified"] = True
    sfx = {lang: [e for e in v if e["en_variants"]] for lang, v in sfx.items()}
    terms.pop("ja", None)
    register = build_register_rules(pages, by_url)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated": now_iso(),
        "description": ("Comic-localization knowledge base distilled from Tavily-discovered, Firecrawl-scraped public "
                        "reference pages. SFX/term entries are verbatim-attested in their source_url; register rules "
                        "are a curated schema whose evidence links point at scraped pages that attest each term."),
        "license_note": ("Facts (word lists, glosses) extracted from third-party pages are cited by URL; only "
                         "CC BY / CC BY-SA pages are archived verbatim under data/knowledge/archive/."),
        "sfx_lexicon": sfx,
        "register_rules": register,
        "lettering_conventions": with_evidence(LETTERING_CONVENTIONS, pages, by_url),
        "wuxia_fantasy_terms": terms,
        "counts": {
            "sfx": {k: len(v) for k, v in sfx.items()},
            "sfx_total": sum(len(v) for v in sfx.values()),
            "sfx_multi_source": sum(1 for v in sfx.values() for e in v if e["n_sources"] > 1),
            "wuxia_terms": {k: len(v) for k, v in terms.items()},
            "register_terms": {k: sum(len(g["items"]) for g in v["groups"]) for k, v in register.items()},
        },
    }


# --------------------------------------------------------------------------------------------
# Curated register schema (evidence-linked to scraped pages at distill time)
# --------------------------------------------------------------------------------------------
# Each item: (id, native, romanization, usage, en_strategy, extra match strings)

_R = tuple[str, str, str, str, str, tuple[str, ...]]

REGISTER_SCHEMA: dict[str, dict[str, Any]] = {
    "ko": {
        "summary": ("Korean encodes the speaker-listener relationship in verb endings (speech levels) and in address "
                    "terms. English has neither, so register must move into word choice, contractions, address and "
                    "explicit dialogue when a character switches level."),
        "groups": {
            "speech_levels": [
                ("hasipsio_che", "하십시오체", "hasipsio-che / hapsyo-che",
                 ("Formal polite (-(스)ㅂ니다, -(스)ㅂ니까, -(으)십시오): news, military, staff to customers, subordinate to a "
                 "superior in formal settings, speeches."),
                 "Formal diction, no contractions, full sentences; 'sir'/'ma'am' or title where natural.",
                 ("hapsyo", "hasipsio", "합쇼체", "formal polite")),
                ("haeyo_che", "해요체", "haeyo-che",
                 ("Informal polite (-아요/-어요): default politeness between adults who are not close, to strangers and "
                 "to slightly older people."),
                 "Neutral, polite standard English; light contractions are fine; no slang.", ("haeyo",)),
                ("hae_che", "해체", "hae-che (banmal 반말)",
                 ("Informal non-polite (-아/-어): friends, family, younger people, intimates. Used to a stranger or "
                 "superior it reads as rude."),
                 ("Casual English: contractions, dropped subjects, slang, nicknames. When it is an insult, make the "
                 "rudeness explicit in wording."), ("banmal", "반말", "hae-che")),
                ("haera_che", "해라체", "haera-che",
                 ("Plain style (-는다/-다, imperative -아라/-어라): narration, written prose, commands to subordinates, "
                 "elders to children."),
                 "Narration in neutral prose; commands as blunt imperatives ('Go.', 'Eat it.').", ("haera",)),
                ("hage_hao_che", "하게체 / 하오체", "hage-che / hao-che",
                 "Archaic mid-level styles (-게, -오/-소): older male speakers, historical dramas, murim/sageuk settings.",
                 ("Stately, slightly old-fashioned English ('Very well.', 'Is that so?'); avoid pseudo-Shakespearean "
                 "'thee/thou'."), ("hage", "hao-che", "하오체")),
            ],
            "honorifics_and_titles": [
                ("hyung", "형", "hyung", "Male speaker to an older male friend/brother.",
                 "Keep 'hyung' for webtoon audiences or use first name / 'bro'; never 'older brother' in dialogue.", ()),
                ("oppa", "오빠", "oppa", "Female speaker to an older male friend/brother/boyfriend; can be flirtatious.",
                 "Keep 'oppa' when romance hinges on it; otherwise first name or a pet name.", ()),
                ("noona", "누나", "noona", "Male speaker to an older woman friend/sister.",
                 "Keep 'noona' or first name; 'sis' only for actual siblings.", ("nuna",)),
                ("unnie", "언니", "unnie", "Female speaker to an older woman friend/sister.",
                 "Keep 'unnie' or first name; 'sis' for siblings.", ("onni", "eonni")),
                ("sunbae", "선배", "sunbae", "Senior at school/work/club; implies mentorship and deference.",
                 "'Senior' is stiff; prefer name + context ('Ms. Han from the team above us') or keep 'sunbae'.",
                 ("sonbae", "seonbae")),
                ("hubae", "후배", "hubae", "Junior at school/work; the counterpart of sunbae.",
                 "Usually implicit in English; 'my junior' / 'the new kid' by tone.", ()),
                ("nim", "-님", "-nim", "High honorific suffix on titles/names (사장님, 선생님, 사부님).",
                 ("Render through the title: 'Boss', 'Sir', 'Teacher', 'Master'; never transliterate '-nim' in "
                 "official-style English."), ("-nim",)),
                ("ssi", "-씨", "-ssi", "Polite but neutral suffix on a name between equals/strangers.",
                 "'Mr./Ms. + surname' or first name; drop the suffix.", ("-ssi",)),
                ("sabu", "사부", "sabu / sabunim", "Martial-arts master/teacher (murim).",
                 "'Master'; 'Teacher' for non-martial contexts.", ("sabunim", "사부님")),
                ("ajusshi", "아저씨", "ajusshi", "Middle-aged man (stranger); can be dismissive.",
                 "'Mister', 'sir', or a descriptive tag ('old man') depending on tone.", ("ahjussi", "ajussi")),
                ("dongsaeng", "동생", "dongsaeng", "Younger sibling or younger friend.",
                 "'little brother/sister', 'kid', or name.", ()),
            ],
            "adaptation_rules": [
                ("drop_formality_scene", "말 놓을게", "mal noheulge",
                 "A character proposes or demands switching to banmal; a plot beat in relationships.",
                 "Make it explicit: 'Let's drop the formalities.' / 'You can talk to me casually.'", ("말 놓", "말을 놓")),
                ("banmal_insult", "반말하지 마", "banmal-haji ma", "Objecting to being spoken down to.",
                 "'Don't talk down to me.' / 'Watch your tone.'", ("talk down",)),
            ],
        },
    },
    "ja": {
        "summary": ("Japanese politeness is split across keigo (respectful/humble/polite verb forms), name suffixes and "
                    "self-reference pronouns that signal character voice. Localize the relationship, not the morpheme."),
        "groups": {
            "speech_levels": [
                ("sonkeigo", "尊敬語", "sonkeigo", "Respectful language that elevates the listener's actions (いらっしゃる, おっしゃる).",
                 "Deferential phrasing: 'Would you care to...', 'sir/madam', honorific titles.", ("respectful",)),
                ("kenjougo", "謙譲語", "kenjōgo", "Humble language lowering the speaker's own actions (参る, 申す, いたす).",
                 "Self-effacing service politeness: 'Allow me to...', 'I'll be right with you.'", ("kenjogo", "humble")),
                ("teineigo", "丁寧語", "teineigo", "Polite desu/masu forms: default with strangers and at work.",
                 "Neutral polite English.", ("desu", "masu")),
                ("tameguchi", "タメ口", "tameguchi / futsūgo", "Plain forms among friends/family/juniors; rude upward.",
                 "Casual English; make rudeness explicit if it is used upward.", ("plain form", "casual")),
            ],
            "honorifics_and_titles": [
                ("san", "さん", "-san", "Default polite suffix for names.", ("Usually dropped or 'Mr./Ms.'; keep in "
                 "Japan-set fan-oriented releases."), ("-san",)),
                ("kun", "君", "-kun", "Familiar suffix, mostly for boys/juniors.", "Drop; convey familiarity by tone.",
                 ("-kun",)),
                ("chan", "ちゃん", "-chan", "Affectionate/diminutive suffix (children, close friends, cute).",
                 "Drop or use a pet name / nickname.", ("-chan",)),
                ("sama", "様", "-sama", "High respect (customers, nobles, deities); arrogant when self-applied.",
                 "'Lord/Lady', 'Master', or 'Your Majesty' by context.", ("-sama",)),
                ("senpai", "先輩", "senpai", "Senior in school/work/club.", ("Keep 'senpai' when the dynamic matters; "
                 "else name."), ("sempai",)),
                ("kouhai", "後輩", "kōhai", "Junior counterpart of senpai.", "Implicit; 'junior' or name.", ("kohai",)),
                ("sensei", "先生", "sensei", "Teacher, doctor, author, master.", ("'Teacher', 'Doctor', 'Master', or "
                 "keep for martial arts."), ()),
                ("dono", "殿", "-dono", "Archaic respectful suffix (samurai/fantasy).", "'Lord' / 'Sir' + name.",
                 ("-dono",)),
                ("yobisute", "呼び捨て", "yobisute", "Calling someone without a suffix: intimacy or disrespect.",
                 "Plain first name; surname-only for coldness.", ("without honorific", "no honorific")),
            ],
            "character_voice": [
                ("ore", "俺", "ore", "Rough/confident masculine 'I'.", "Brash diction, contractions.", ()),
                ("boku", "僕", "boku", "Soft/boyish masculine 'I'.", "Gentle, polite diction.", ()),
                ("watashi", "私", "watashi", "Neutral/formal 'I' (feminine in casual speech).", "Neutral English.", ()),
                ("washi", "わし", "washi", "Elderly 'I'.", "Old-timer diction ('Back in my day...').", ()),
                ("sessha", "拙者", "sessha", "Archaic humble samurai 'I'.", ("Formal archaic tone without "
                 "pseudo-Shakespeare."), ()),
            ],
        },
    },
    "zh": {
        "summary": ("Chinese genre fiction (wuxia/xianxia/manhua) carries register in kinship-style sect titles, "
                    "humble/arrogant self-reference and classical (wenyan) flavor, plus dense four-character idioms."),
        "groups": {
            "address_terms": [
                ("shixiong", "师兄", "shixiong", "Senior martial brother (same master/sect).",
                 "'Senior Brother' (capitalized as a title) or keep 'shixiong'; be consistent per series.", ()),
                ("shijie", "师姐", "shijie", "Senior martial sister.", "'Senior Sister' / 'shijie'.", ()),
                ("shidi", "师弟", "shidi", "Junior martial brother.", "'Junior Brother' / 'shidi'.", ()),
                ("shimei", "师妹", "shimei", "Junior martial sister.", "'Junior Sister' / 'shimei'.", ()),
                ("shifu", "师父", "shifu", "One's master, a teacher-as-father.", "'Master'.", ("sifu",)),
                ("shizun", "师尊", "shizun", "Venerable master (xianxia, more reverent than shifu).",
                 "'Master' / 'Venerable Master'.", ()),
                ("qianbei", "前辈", "qianbei", "Respectful address to an elder or stronger cultivator.",
                 "'Senior' (as a title) / 'Elder'.", ()),
                ("gongzi", "公子", "gongzi", "Young master / young gentleman.", "'Young Master' / 'young sir'.", ()),
                ("guniang", "姑娘", "guniang", "Polite address to a young unmarried woman.", "'Miss' / 'young lady'.",
                 ()),
                ("daren", "大人", "daren", "Official/lord.", "'My lord' / 'Your Excellency'.", ()),
                ("zhanglao", "长老", "zhanglao", "Sect elder.", "'Elder' + name.", ()),
                ("zongzhu", "宗主", "zongzhu", "Sect master/leader.", "'Sect Master'.", ()),
            ],
            "self_reference": [
                ("zaixia", "在下", "zaixia", "Humble 'I' ('the one below').", ("'I' with humble diction; 'this one' "
                 "sparingly."), ()),
                ("wanbei", "晚辈", "wanbei", "'This junior' when addressing a senior.", "'I' + deferential tone.", ()),
                ("benzuo", "本座", "benzuo", "Arrogant self-reference of a sect leader/demon lord ('this seat').",
                 "'This lord' / 'I' with imperious diction.", ()),
                ("laofu", "老夫", "laofu", "'This old man' (elderly masters).", "'This old man' or old-timer diction.",
                 ()),
            ],
            "idiomatic_adaptation": [
                ("chengyu_by_meaning", "成语", "chengyu",
                 "Four-character idioms compress a story or image; literal translation is often opaque.",
                 "Translate the meaning; keep the image only when it is vivid and short.", ("chengyu", "idiom")),
                ("mount_tai", "有眼不识泰山", "you yan bu shi Tai Shan",
                 "Wuxia staple: failing to recognize a great person.",
                 "'I had eyes but failed to see Mount Tai' (genre-expected) or 'I didn't recognize a master'.",
                 ("Mount Tai", "泰山")),
                ("courting_death", "找死", "zhao si", "'Seeking death' threat.", ("'You're asking to die!' / "
                 "'Courting death!' (genre-expected)."), ("courting death", "seeking death")),
            ],
        },
    },
}

LETTERING_CONVENTIONS: list[dict[str, Any]] = [
    {"id": "caps_bold_sfx", "rule": "English SFX are hand-lettered uppercase, usually bold, often with ! or stretched "
     "letters (BOOM!, WHOOOSH).", "match": ["uppercase", "capital", "bold"]},
    {"id": "phonomime_map", "rule": "Map phonomimes to established English SFX by sound class (impact -> BOOM/THUD/"
     "WHAM, motion -> WHOOSH/SWISH, water -> SPLASH/DRIP).", "match": ["onomatopoeia", "sound effect"]},
    {"id": "mimetic_descriptive", "rule": "English has few mimetics: render states/feelings as descriptive verb-SFX "
     "(STARE, SPARKLE, THROB) or leave unlettered when the art carries it.", "match": ["mimetic", "gitaigo", "의태어"]},
    {"id": "silence", "rule": "Silence markers (シーン shiin, 정적) become '...' or a small SILENCE tag; never a "
     "noise word.", "match": ["silence", "シーン"]},
    {"id": "overlay_vs_redraw", "rule": "Official releases either redraw SFX in English or keep the original art "
     "with a small English subtitle; pick by art budget and char budget.", "match": ["redraw", "subtitle", "overlay",
                                                                                    "translation note"]},
    {"id": "elongation", "rule": "ー/~ and repeated syllables mark duration; stretch the English vowel/consonant "
     "instead (ドーン -> DOOOM, 쿵~ -> THOOOM).", "match": ["long vowel", "ー", "stretch"]},
]


def _snippet(text: str, needle: str, width: int = 70, *, confirm: str | None = None) -> str | None:
    """Context around ``needle``. Latin needles match whole words only (``ore`` must not hit ``more``);
    a one-character native needle must co-occur with ``confirm`` (its romanization) in the window."""
    if re.search(f"[{ALL_SCRIPT}]", needle):
        pat = re.compile(re.escape(needle))
    else:
        pat = re.compile(rf"(?<![A-Za-z]){re.escape(needle)}(?![A-Za-z])", re.IGNORECASE)
    for m in pat.finditer(text):
        s = re.sub(r"\s+", " ", text[max(0, m.start() - width): m.end() + width]).strip()
        if len(needle) == 1 and confirm and not re.search(rf"(?<![A-Za-z]){re.escape(confirm)}(?![A-Za-z])", s, re.IGNORECASE):
            continue
        return s
    return None


def find_evidence(needles: Sequence[str], cleaned: dict[str, str], order: Sequence[str], limit: int = 3,
                  confirm: str | None = None) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for url in order:
        text = cleaned[url]
        for n in needles:
            if not n or (len(n) < 2 and not re.search(f"[{ALL_SCRIPT}]", n)):
                continue
            snip = _snippet(text, n, confirm=confirm)
            if snip:
                out.append({"url": url, "matched": n, "snippet": snip})
                break
        if len(out) >= limit:
            break
    return out


def with_evidence(items: Sequence[dict[str, Any]], pages: dict[str, str],
                  by_url: dict[str, ScrapeRecord] | None = None) -> list[dict[str, Any]]:
    """Attach evidence from SFX/lettering pages only (a word like 'bold' on a register page is not evidence)."""
    cleaned = {u: clean_md(m) for u, m in pages.items()
               if by_url is None or (u in by_url and by_url[u].topic in ("sfx", "lettering"))}
    out = []
    for it in items:
        ev = find_evidence(it["match"], cleaned, list(cleaned))
        out.append({k: v for k, v in it.items() if k != "match"} | {"evidence": ev, "attested": bool(ev)})
    return out


def build_register_rules(pages: dict[str, str], by_url: dict[str, ScrapeRecord]) -> dict[str, Any]:
    cleaned = {u: clean_md(m) for u, m in pages.items()}
    out: dict[str, Any] = {}
    for lang, spec in REGISTER_SCHEMA.items():
        order = sorted(cleaned, key=lambda u: (by_url[u].lang != lang, by_url[u].topic not in ("register", "wuxia")))
        groups = []
        for gname, items in spec["groups"].items():
            rendered = []
            for rid, native, rom, usage, strategy, extra in items:
                rom0 = rom.split(" / ")[0].split(" (")[0]
                needles = [native.split(" / ")[0], *extra, rom0]
                ev = find_evidence(needles, cleaned, order, confirm=rom0.strip("-"))
                rendered.append({"id": rid, "native": native, "romanization": rom, "usage": usage,
                                 "en_strategy": strategy, "evidence": ev, "attested": bool(ev)})
            groups.append({"name": gname, "items": rendered})
        out[lang] = {"summary": spec["summary"], "groups": groups}
    return out


# --------------------------------------------------------------------------------------------
# Report + validation
# --------------------------------------------------------------------------------------------


def build_report(ledger: Sequence[dict[str, Any]], records: Sequence[ScrapeRecord], usage: dict[str, Any],
                 kb: dict[str, Any]) -> dict[str, Any]:
    before = usage.get("firecrawl_remaining_initial", usage.get("firecrawl_remaining_before"))
    after = usage.get("firecrawl_remaining_after")
    fc_used = (before - after) if isinstance(before, int) and isinstance(after, int) else None
    n_ok = sum(1 for r in records if r.status == "ok")
    recs = [asdict(r) for r in records]
    sfx_urls = {e["source_url"] for v in kb["sfx_lexicon"].values() for e in v}
    for r in recs:
        r["contributed_sfx"] = sum(1 for v in kb["sfx_lexicon"].values() for e in v if r["url"] in e["source_urls"])
        r["contributed_terms"] = sum(1 for v in kb["wuxia_fantasy_terms"].values() for e in v
                                     if r["url"] in e["source_urls"])
    return {
        "generated": now_iso(),
        "pipeline": "comicloc.data.web_knowledge (Tavily discovery -> Firecrawl scrape -> offline distillation)",
        "tavily": {
            "endpoint": TAVILY_URL, "search_depth": "advanced", "n_queries": len(ledger),
            "n_ok": sum(1 for q in ledger if q.get("status") == "ok"),
            "credits_estimate": 2 * len(ledger),
            "usage_probe": {"before": usage.get("tavily_before"), "after": usage.get("tavily_after")},
            "queries": list(ledger),
        },
        "firecrawl": {
            "endpoint": FIRECRAWL_URL, "formats": ["markdown"], "n_pages": len(records), "n_ok": n_ok,
            "n_error": sum(1 for r in records if r.status == "error"),
            "remaining_credits_before": before, "remaining_credits_after": after, "credits_used": fc_used,
            "credits_note": "Cumulative across runs (1 credit per scrape). Superseded scrapes were re-selected away "
                            "by later dedupe rules but still cost credits.",
            "superseded_scrapes": usage.get("superseded_scrapes", []),
            "pages": recs,
        },
        "copyright_policy": {
            "blocked_domains": sorted(BLOCKED_DOMAINS),
            "blocked_path_pattern": BLOCKED_PATH_HINTS.pattern,
            "archive_rule": "Raw markdown is archived in-repo only for CC BY / CC BY-SA pages; other pages "
                            "contribute short factual entries with source URLs (cache kept outside the repo).",
            "archived": [r.archived_path for r in records if r.archived_path],
        },
        "summary": {
            "tavily_queries": len(ledger), "firecrawl_pages_ok": n_ok, "firecrawl_credits_used": fc_used,
            "pages_contributing_sfx": len(sfx_urls), **kb["counts"],
        },
    }


def validate_knowledge(kb: dict[str, Any], *, min_sfx: int = 150) -> list[str]:
    problems: list[str] = []
    for key in ("sfx_lexicon", "register_rules", "wuxia_fantasy_terms"):
        if key not in kb:
            problems.append(f"missing {key}")
    if problems:
        return problems
    total = 0
    for lang, entries in kb["sfx_lexicon"].items():
        seen: set[str] = set()
        for e in entries:
            total += 1
            tag = f"sfx[{lang}] {e.get('src')!r}"
            if not is_pure(e["src"], lang):
                problems.append(f"{tag}: not pure {lang} script")
            if not e.get("en_variants"):
                problems.append(f"{tag}: no en_variants")
            if not str(e.get("source_url", "")).startswith("http"):
                problems.append(f"{tag}: bad source_url")
            if not e.get("category"):
                problems.append(f"{tag}: no category")
            k = norm_term(e["src"])
            if k in seen:
                problems.append(f"{tag}: duplicate")
            seen.add(k)
    if total < min_sfx:
        problems.append(f"only {total} sfx entries (< {min_sfx})")
    for lang in ("ko", "ja", "zh"):
        rules = kb["register_rules"].get(lang)
        if not rules or not rules.get("groups"):
            problems.append(f"register_rules[{lang}] missing")
            continue
        for g in rules["groups"]:
            for it in g["items"]:
                if not it.get("en_strategy"):
                    problems.append(f"register[{lang}].{it.get('id')}: no en_strategy")
    return problems
