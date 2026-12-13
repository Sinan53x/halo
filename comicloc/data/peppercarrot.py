"""Pepper&Carrot (CC BY 4.0) fetcher, Inkscape SVG bubble/SFX extractor and splitter.

Source of truth (verified live, Dec 2026): the official public sources mirror
``https://www.peppercarrot.com/0_sources/`` (a checkout of Framagit
``peppercarrot/webcomics``):

- ``episodes.json``                         episode list, page counts, languages
- ``<ep>/lang/<lang>/E<nn>P<pp>.svg``         per-language Inkscape lettering layer
- ``<ep>/lang/gfx_Pepper-and-Carrot_by-David-Revoy_E<nn>P<pp>.png``  text-free art
- ``<ep>/lang/en/ep<nn>_en_transcript.md``    curated speaker + reading-order table
- ``<ep>/lang/<lang>/info.json``             translator credits
- ``1_translation-names-references/<lang>.po``  per-language name glossary

Every translated SVG is a copy of the English one with the text replaced, so
text objects keep their Inkscape ``id``. Alignment is by element id first,
then by spatial overlap. Reading order and speakers come from the curated
English transcript; SFX are the transcript's ``Sound`` rows (geometric skew /
rotation heuristics are the fallback).

CLI::

    python -m comicloc.data.peppercarrot build --out data/peppercarrot
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from comicloc.data import PEPPERCARROT_ATTRIBUTION, PEPPERCARROT_LICENSE, SPLITS
from comicloc.schema import Bubble, CharacterSpec, ComicScene, SFXItem

BASE_URL = "https://www.peppercarrot.com/0_sources"
SOURCE_LANGS: tuple[str, ...] = ("kr", "cn", "ja")
PC_LANG_TO_ISO: dict[str, str] = {"kr": "ko", "cn": "zh", "ja": "ja", "en": "en"}
USER_AGENT = "comicloc-agent-data/0.1 (CC BY 4.0 research dataset builder)"

SVG_NS = "http://www.w3.org/2000/svg"
INKSCAPE_NS = "http://www.inkscape.org/namespaces/inkscape"
SODIPODI_NS = "http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd"
XLINK_NS = "http://www.w3.org/1999/xlink"

# Same blocklist as the official 0_transcripts/svg.py extractor.
LAYER_BLOCKLIST = frozenset({"notes", "translatornotes", "note", "transla-notes"})

_HANGUL = re.compile(r"[ᄀ-ᇿ㄰-㆏가-힯]")
_CJK_ANY = re.compile(r"[ᄀ-ᇿ㄰-㆏가-힯぀-ヿ㐀-䶿一-鿿]")
_CREDITS_RE = re.compile(
    r"peppercarrot\.com|creative\s*commons|cc[-\s]?by|patreon|www\.|https?://|david\s+revoy",
    re.IGNORECASE,
)
# The recurring end-of-episode "Did you know? ... patrons ..." support page is
# boilerplate repeated in every episode; keeping it would leak across splits.
_EPISODE_TITLE_RE = re.compile(r"^\s*episode\s+\d+\s*:", re.IGNORECASE)
_SUPPORT_PAGE_RE = re.compile(r"\bpatron(?:s|age)?\b|patreon|liberapay|tipeee", re.IGNORECASE)

Matrix = tuple[float, float, float, float, float, float]
IDENTITY: Matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)

SPEECH_STYLES: dict[str, str] = {
    "pepper": "energetic, casual young witch",
    "carrot": "cat; nonverbal sounds",
    "thyme": "stern, sarcastic elder witch",
    "cayenne": "cold, curt, intimidating",
    "cumin": "kind, scatterbrained elder",
    "saffron": "haughty, fashionable rival",
    "shichimi": "polite, gentle, formal",
    "coriander": "regal, warm princess",
    "mayor_of_komona": "pompous announcer",
}

# Transcript "Name" column values that are categories rather than speakers.
TRANSCRIPT_CATEGORY_KIND: dict[str, str | None] = {
    "sound": "sfx",
    "writing": "caption",
    "narrator": "narration",
    "note": "caption",
    "credits": None,
    "title": None,
    "<hidden>": None,
}


# --------------------------------------------------------------------------- fetching


class Fetcher:
    """Polite cached HTTP fetcher (stdlib only). 404s are cached as negative entries."""

    def __init__(
        self,
        base_url: str = BASE_URL,
        cache_dir: str | Path | None = None,
        offline: bool = False,
        delay_s: float = 0.05,
        retries: int = 3,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        default_cache = Path(tempfile.gettempdir()) / "comicloc_peppercarrot_cache"
        self.cache_dir = Path(cache_dir) if cache_dir else default_cache
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.offline = offline
        self.delay_s = delay_s
        self.retries = retries
        self.timeout_s = timeout_s
        self.network_requests = 0

    def url(self, rel: str) -> str:
        return f"{self.base_url}/{rel.lstrip('/')}"

    def _cache_path(self, rel: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "__", rel.strip("/"))
        return self.cache_dir / safe

    def get_bytes(self, rel: str) -> bytes | None:
        path = self._cache_path(rel)
        missing = path.with_suffix(path.suffix + ".404")
        if path.exists():
            return path.read_bytes()
        if missing.exists():
            return None
        if self.offline:
            raise FileNotFoundError(f"offline mode and not cached: {rel}")
        last_err: Exception | None = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.url(rel), headers={"User-Agent": USER_AGENT})
                self.network_requests += 1
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    data = resp.read()
                path.write_bytes(data)
                if self.delay_s:
                    time.sleep(self.delay_s)
                return data
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    missing.write_bytes(b"")
                    return None
                last_err = exc
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last_err = exc
            time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"failed to fetch {rel}: {last_err}")

    def get_text(self, rel: str) -> str | None:
        data = self.get_bytes(rel)
        return data.decode("utf-8", errors="replace") if data is not None else None

    def get_json(self, rel: str) -> object | None:
        text = self.get_text(rel)
        if text is None:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None


# --------------------------------------------------------------------------- geometry


def mat_mul(m1: Matrix, m2: Matrix) -> Matrix:
    """Return m1 x m2 (apply m2 first, then m1)."""
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def apply(m: Matrix, x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f = m
    return a * x + c * y + e, b * x + d * y + f


_TRANSFORM_RE = re.compile(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)")


def parse_transform(value: str | None) -> Matrix:
    """Parse an SVG transform list into a single affine matrix."""
    if not value:
        return IDENTITY
    result = IDENTITY
    for name, args_s in _TRANSFORM_RE.findall(value):
        args = [float(v) for v in re.split(r"[\s,]+", args_s.strip()) if v]
        m: Matrix = IDENTITY
        if name == "matrix" and len(args) == 6:
            m = (args[0], args[1], args[2], args[3], args[4], args[5])
        elif name == "translate" and args:
            m = (1.0, 0.0, 0.0, 1.0, args[0], args[1] if len(args) > 1 else 0.0)
        elif name == "scale" and args:
            m = (args[0], 0.0, 0.0, args[1] if len(args) > 1 else args[0], 0.0, 0.0)
        elif name == "rotate" and args:
            r = math.radians(args[0])
            m = (math.cos(r), math.sin(r), -math.sin(r), math.cos(r), 0.0, 0.0)
            if len(args) == 3:
                cx, cy = args[1], args[2]
                m = mat_mul(mat_mul((1, 0, 0, 1, cx, cy), m), (1, 0, 0, 1, -cx, -cy))
        elif name == "skewX" and args:
            m = (1.0, 0.0, math.tan(math.radians(args[0])), 1.0, 0.0, 0.0)
        elif name == "skewY" and args:
            m = (1.0, math.tan(math.radians(args[0])), 0.0, 1.0, 0.0, 0.0)
        result = mat_mul(result, m)
    return result


def transform_box(m: Matrix, x: float, y: float, w: float, h: float) -> tuple[float, float, float, float]:
    """Axis-aligned bounding box [x, y, w, h] of a transformed rectangle."""
    pts = [apply(m, px, py) for px, py in ((x, y), (x + w, y), (x, y + h), (x + w, y + h))]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)


def distortion(m: Matrix) -> tuple[float, float, float]:
    """Return (rotation_deg, skew_deg, scale_ratio) of a matrix's linear part."""
    a, b, c, d, _, _ = m
    sx = math.hypot(a, b) or 1e-9
    sy = math.hypot(c, d) or 1e-9
    rotation = math.degrees(math.atan2(b, a))
    cos_axes = (a * c + b * d) / (sx * sy)
    skew = abs(90.0 - math.degrees(math.acos(max(-1.0, min(1.0, cos_axes)))))
    return rotation, skew, max(sx, sy) / min(sx, sy)


def box_iou(b1: Sequence[float], b2: Sequence[float]) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix = max(0.0, min(x1 + w1, x2 + w2) - max(x1, x2))
    iy = max(0.0, min(y1 + h1, y2 + h2) - max(y1, y2))
    inter = ix * iy
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0


def box_center(b: Sequence[float]) -> tuple[float, float]:
    return b[0] + b[2] / 2.0, b[1] + b[3] / 2.0


# --------------------------------------------------------------------------- SVG text


@dataclass
class TextObject:
    """One Inkscape text object (``flowRoot`` or ``text``) in page coordinates."""

    elem_id: str
    tag: str
    lines: list[str]
    text: str
    bbox: tuple[float, float, float, float]
    font_size: float
    line_height: float
    region_local: tuple[float, float] | None
    rotation_deg: float
    skew_deg: float
    scale_ratio: float
    layer: str
    doc_index: int

    def geometric_capacity(self) -> int:
        """Approximate how many Latin characters fit in this object's text frame."""
        fs = max(self.font_size, 1.0)
        if self.region_local is not None:
            rw, rh = self.region_local
            cols = max(1, int(rw / (0.52 * fs)))
            rows = max(1, int(rh / (self.line_height * fs)))
            return cols * rows
        widest = max((len(line) for line in self.lines), default=len(self.text))
        return max(1, widest * max(1, len(self.lines)))

    @property
    def looks_like_sfx(self) -> bool:
        """Fallback SFX heuristic: short text drawn rotated / skewed / squashed."""
        short = len(self.text) <= 14
        distorted = abs(self.rotation_deg) > 8.0 or self.skew_deg > 8.0 or self.scale_ratio > 1.6
        return short and distorted


def _local(tag: str) -> str:
    return tag.split("}", 1)[1] if "}" in tag else tag


def _style_map(elem: ET.Element) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in (elem.get("style") or "").split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip()] = v.strip()
    for attr in ("font-size", "line-height", "text-anchor", "display"):
        if elem.get(attr) and attr not in out:
            out[attr] = str(elem.get(attr))
    return out


def _parse_length(value: str | None, default: float) -> float:
    if not value:
        return default
    m = re.match(r"\s*([-+]?\d*\.?\d+(?:e[-+]?\d+)?)\s*([a-z%]*)", value, re.IGNORECASE)
    if not m:
        return default
    num, unit = float(m.group(1)), m.group(2).lower()
    if unit == "pt":
        return num * 1.3333
    if unit in ("%", "em"):
        return default * (num / 100.0 if unit == "%" else num)
    return num


def _parse_line_height(value: str | None) -> float | None:
    if not value or value == "normal":
        return None
    m = re.match(r"\s*([-+]?\d*\.?\d+)\s*(%?)", value)
    if not m:
        return None
    num = float(m.group(1))
    lh = num / 100.0 if m.group(2) == "%" else num
    return lh if 0.5 <= lh <= 3.0 else None


def _font_metrics(elem: ET.Element) -> tuple[float, float]:
    """Font size + line height (ratio) from the element or its first styled descendant."""
    size: float | None = None
    lh: float | None = None
    for node in elem.iter():
        style = _style_map(node)
        if size is None and "font-size" in style:
            size = _parse_length(style["font-size"], 40.0)
        if lh is None and "line-height" in style:
            lh = _parse_line_height(style["line-height"])
        if size is not None and lh is not None:
            break
    return (size if size and size > 0 else 40.0), (lh or 1.25)


def _inline_text(elem: ET.Element) -> str:
    """Text of a flowPara/tspan including nested spans (no tail of elem itself)."""
    parts = [elem.text or ""]
    for child in elem:
        if _local(child.tag) in ("tspan", "flowSpan", "textPath"):
            parts.append(_inline_text(child))
        parts.append(child.tail or "")
    return "".join(parts)


def _text_lines(elem: ET.Element) -> list[str]:
    tag = _local(elem.tag)
    lines: list[str] = []
    if tag == "flowRoot":
        for para in elem.iter(f"{{{SVG_NS}}}flowPara"):
            lines.append(_inline_text(para))
    else:
        tspans = [c for c in elem if _local(c.tag) in ("tspan", "textPath")]
        line_spans = [t for t in tspans if t.get(f"{{{SODIPODI_NS}}}role") == "line"]
        if elem.text and elem.text.strip():
            lines.append(elem.text)
        if line_spans or len(tspans) > 1:
            lines.extend(_inline_text(t) for t in tspans)
        elif tspans:
            lines.append(_inline_text(tspans[0]))
    return [re.sub(r"\s+", " ", ln).strip() for ln in lines if ln and ln.strip()]


def _is_wide(ch: str) -> bool:
    return unicodedata.east_asian_width(ch) in ("W", "F")


def join_lines(lines: Sequence[str]) -> str:
    """Join lettering lines; no space between two CJK (non-Hangul) glyphs; repair hyphen breaks."""
    out = ""
    for line in lines:
        if not out:
            out = line
            continue
        prev, nxt = out[-1], line[0]
        cjk_join = _is_wide(prev) and _is_wide(nxt) and not (_HANGUL.match(prev) or _HANGUL.match(nxt))
        out = out + line if cjk_join else f"{out} {line}"
    out = re.sub(r"\s+", " ", out).strip()
    # Same rule as the official transcript extractor: "hyphen- ated" -> "hyphen-ated".
    out = re.sub(r"(\S-)\s(\S)", r"\1\2", out)
    return out


def _page_size(root: ET.Element) -> tuple[float, float]:
    vb = root.get("viewBox")
    if vb:
        parts = [float(v) for v in re.split(r"[\s,]+", vb.strip()) if v]
        if len(parts) == 4 and parts[2] > 0 and parts[3] > 0:
            return parts[2], parts[3]
    return _parse_length(root.get("width"), 2481.0), _parse_length(root.get("height"), 3503.0)


def parse_svg_text_objects(svg: bytes | str) -> tuple[tuple[float, float], list[TextObject]]:
    """Parse all visible lettering objects of an Inkscape page SVG.

    Returns ``((page_w, page_h), objects)`` with bboxes in page coordinates.
    Objects in translator-note layers, ``<defs>`` or hidden subtrees are skipped.
    """
    root = ET.fromstring(svg.encode("utf-8") if isinstance(svg, str) else svg)
    page = _page_size(root)
    by_id = {e.get("id"): e for e in root.iter() if e.get("id")}
    objects: list[TextObject] = []

    def visit(elem: ET.Element, ctm: Matrix, layer: str) -> None:
        tag = _local(elem.tag)
        if tag in ("defs", "metadata", "namedview", "flowRegion"):
            return
        style = _style_map(elem)
        if style.get("display") == "none" or elem.get("visibility") == "hidden":
            return
        m = mat_mul(ctm, parse_transform(elem.get("transform")))
        if tag == "g" and elem.get(f"{{{INKSCAPE_NS}}}groupmode") == "layer":
            layer = (elem.get(f"{{{INKSCAPE_NS}}}label") or "").strip()
            if layer.lower() in LAYER_BLOCKLIST:
                return
        if tag in ("flowRoot", "text"):
            obj = _build_text_object(elem, m, layer, len(objects), by_id)
            if obj is not None:
                objects.append(obj)
            return
        for child in elem:
            visit(child, m, layer)

    visit(root, IDENTITY, "")
    return page, objects


def _build_text_object(
    elem: ET.Element, m: Matrix, layer: str, index: int, by_id: Mapping[str | None, ET.Element]
) -> TextObject | None:
    lines = _text_lines(elem)
    text = join_lines(lines)
    if not text:
        return None
    fs, lh = _font_metrics(elem)
    region: tuple[float, float, float, float] | None = None
    if _local(elem.tag) == "flowRoot":
        for reg in elem.iter(f"{{{SVG_NS}}}flowRegion"):
            for shape in reg:
                if _local(shape.tag) in ("rect", "use"):
                    target = shape
                    if _local(shape.tag) == "use":
                        href = shape.get(f"{{{XLINK_NS}}}href") or shape.get("href") or ""
                        target = by_id.get(href.lstrip("#"), shape)
                    w = _parse_length(target.get("width"), 0.0)
                    h = _parse_length(target.get("height"), 0.0)
                    if w > 0 and h > 0:
                        rm = parse_transform(target.get("transform"))
                        x0, y0, rw, rh = transform_box(
                            rm, _parse_length(target.get("x"), 0.0), _parse_length(target.get("y"), 0.0), w, h
                        )
                        region = (x0, y0, rw, rh)
                    break
            break
    else:
        shape_ref = re.search(r"url\(#([^)]+)\)", _style_map(elem).get("shape-inside", ""))
        target = by_id.get(shape_ref.group(1)) if shape_ref else None
        if target is not None and _local(target.tag) == "rect":
            region = (
                _parse_length(target.get("x"), 0.0),
                _parse_length(target.get("y"), 0.0),
                _parse_length(target.get("width"), 0.0),
                _parse_length(target.get("height"), 0.0),
            )
            if region[2] <= 0 or region[3] <= 0:
                region = None
    if region is not None:
        local_box = region
    else:
        x = _parse_length(elem.get("x"), float("nan"))
        y = _parse_length(elem.get("y"), float("nan"))
        first = next((c for c in elem if _local(c.tag) == "tspan"), None)
        if (math.isnan(x) or math.isnan(y)) and first is not None:
            x = _parse_length(first.get("x"), 0.0)
            y = _parse_length(first.get("y"), 0.0)
        x = 0.0 if math.isnan(x) else x
        y = 0.0 if math.isnan(y) else y
        width = max(sum(1.0 if _is_wide(ch) else 0.55 for ch in ln) for ln in lines) * fs
        height = len(lines) * lh * fs
        anchor = _style_map(elem).get("text-anchor", "start")
        if first is not None and "text-anchor" in _style_map(first):
            anchor = _style_map(first)["text-anchor"]
        x0 = x - width / 2.0 if anchor == "middle" else (x - width if anchor == "end" else x)
        local_box = (x0, y - 0.8 * fs, width, height)
    bbox = transform_box(m, *local_box)
    rotation, skew, ratio = distortion(m)
    return TextObject(
        elem_id=str(elem.get("id") or f"obj{index}"),
        tag=_local(elem.tag),
        lines=lines,
        text=text,
        bbox=bbox,
        font_size=fs,
        line_height=lh,
        region_local=(region[2], region[3]) if region else None,
        rotation_deg=rotation,
        skew_deg=skew,
        scale_ratio=ratio,
        layer=layer,
        doc_index=index,
    )


# --------------------------------------------------------------------------- transcripts & names


@dataclass(frozen=True)
class TranscriptRow:
    page: int
    name: str
    position: int
    concatenate: bool
    text: str


def text_key(text: str) -> str:
    """Matching key robust to whitespace, hyphenation, case and ellipsis style."""
    t = unicodedata.normalize("NFKC", text).replace("\\|", "|").replace("…", "...")
    return re.sub(r"[\s\-‐–—]+", "", t).lower()


def parse_transcript(markdown: str) -> dict[int, list[TranscriptRow]]:
    """Parse an official ``epNN_<lang>_transcript.md`` table into rows per page."""
    pages: dict[int, list[TranscriptRow]] = defaultdict(list)
    page: int | None = None
    for raw in markdown.splitlines():
        line = raw.strip()
        m = re.match(r"^###\s*P(\d+)", line)
        if m:
            page = int(m.group(1))
            continue
        if page is None or "|" not in line or line.startswith(("Name|", "----")):
            continue
        cells = re.split(r"(?<!\\)\|", line)
        if len(cells) < 4:
            continue
        try:
            position = int(cells[1].strip())
        except ValueError:
            continue
        pages[page].append(
            TranscriptRow(
                page=page,
                name=cells[0].strip(),
                position=position,
                concatenate=cells[2].strip().lower() == "true",
                text=cells[3].strip().replace("\\|", "|"),
            )
        )
    return dict(pages)


def parse_po(text: str) -> dict[str, str]:
    """Minimal gettext .po parser returning {msgid: msgstr} (multi-line strings supported)."""
    entries: dict[str, str] = {}
    msgid: list[str] | None = None
    msgstr: list[str] | None = None
    current: list[str] | None = None

    def flush() -> None:
        if msgid is not None and msgstr is not None:
            key = "".join(msgid)
            if key:
                entries[key] = "".join(msgstr)

    def unquote(s: str) -> str:
        s = s.strip()
        if s.startswith('"') and s.endswith('"'):
            s = s[1:-1]
        return s.replace('\\"', '"').replace("\\n", "\n").replace("\\\\", "\\")

    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("msgid "):
            flush()
            msgid, msgstr = [unquote(line[6:])], None
            current = msgid
        elif line.startswith("msgstr "):
            msgstr = [unquote(line[7:])]
            current = msgstr
        elif line.startswith('"') and current is not None:
            current.append(unquote(line))
        elif not line:
            current = None
    flush()
    return entries


def clean_name(name: str) -> str:
    """'(Miss) Saffron' -> 'Saffron' (same cleanup as the official extractor)."""
    return re.sub(r"\(.+?\)", "", name).strip()


def name_glossary(po_entries: Mapping[str, str]) -> dict[str, str]:
    """{english_name: translated_name} for character / place names with a translation."""
    skip = {"Title", "Sound", "Writing", "Narrator", "Note", "Credits", "&"}
    out: dict[str, str] = {}
    for en, tr in po_entries.items():
        if en in skip or not tr:
            continue
        en_c, tr_c = clean_name(en), clean_name(tr)
        if en_c and tr_c and "\n" not in en_c and len(en_c) <= 40:
            out[en_c] = tr_c
    return out


def slugify(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_") or "unknown"


# --------------------------------------------------------------------------- linguistics & budgets

_HAEYO = re.compile(r"(요|죠)$")
_BANMAL = re.compile(r"(아|어|야|지|다|해|자|네|냐|니|군|구나|래|게|거든|걸|까|라|봐|줘|돼|와|마|나|고|며|면|데|잖아)$")
_CLAUSE_SPLIT = re.compile(r"[.!?…~♪♥,\"'”’“‘()\[\]\-–—*]+")
_JONG_BIEUP = 17  # index of final consonant ㅂ in a precomposed Hangul syllable


def _has_final_bieup(ch: str) -> bool:
    code = ord(ch) - 0xAC00
    return 0 <= code < 11172 and code % 28 == _JONG_BIEUP


def _clause_level(clause: str) -> str:
    t = clause.strip()
    if len(t) >= 3 and t.endswith(("니다", "니까")) and (_has_final_bieup(t[-3]) or t[-3] in "습읍"):
        return "hapsyo"
    if t.endswith(("십시오", "시오", "소서")) or (len(t) >= 3 and t.endswith("시다") and _has_final_bieup(t[-3])):
        return "hapsyo"
    if _HAEYO.search(t):
        return "haeyo"
    syllables = len(re.findall(r"[\uAC00-\uD7AF]", t))
    if syllables >= 3 and _BANMAL.search(t):
        return "banmal"
    return "neutral"


def korean_honorific(text: str) -> str | None:
    """Heuristic Korean speech level: hapsyo | haeyo | banmal | neutral (None if no Hangul).

    Clauses are scanned from the end; the last clause with a recognisable
    sentence ending decides (so a trailing vocative or ellipsis is skipped).
    """
    if not _HANGUL.search(text):
        return None
    for clause in reversed([c for c in _CLAUSE_SPLIT.split(text) if c.strip()]):
        level = _clause_level(clause)
        if level != "neutral":
            return level
    return "neutral"


def compute_char_budget(reference_en: str | None, geometric_capacity: int | None, *, is_sfx: bool = False) -> int:
    """Realistic English character budget for a bubble.

    The budget always fits the official English lettering (so the human
    reference is a valid answer) and allows modest slack, bounded above by the
    geometric capacity of the English text frame.
    """
    n = len(reference_en) if reference_en else 0
    if is_sfx:
        return max(4, n + 2) if n else max(4, min(geometric_capacity or 12, 16))
    if not n:
        return max(8, min(geometric_capacity or 40, 240))
    lo = math.ceil(n * 1.1) + 2
    hi = math.ceil(n * 1.5) + 4
    if geometric_capacity is None:
        return lo
    return max(lo, min(geometric_capacity, hi))


# --------------------------------------------------------------------------- alignment


@dataclass
class AlignedItem:
    src: TextObject
    en: TextObject | None
    method: str  # id | spatial | none
    category: str  # dialogue | sfx | caption | narration | drop
    speaker: str | None = None
    position: float | None = None


def align_objects(src_objs: Sequence[TextObject], en_objs: Sequence[TextObject], page: tuple[float, float]) -> list[AlignedItem]:
    """Align translated text objects to English ones: by Inkscape id, then spatially."""
    en_by_id: dict[str, TextObject] = {}
    for o in en_objs:
        en_by_id.setdefault(o.elem_id, o)
    used: set[int] = set()
    items: list[AlignedItem] = []
    pending: list[TextObject] = []
    for s in src_objs:
        e = en_by_id.get(s.elem_id)
        if e is not None and id(e) not in used:
            used.add(id(e))
            items.append(AlignedItem(src=s, en=e, method="id", category="dialogue"))
        else:
            pending.append(s)
    diag = math.hypot(*page)
    for s in pending:
        best: TextObject | None = None
        best_score = 0.0
        for e in en_objs:
            if id(e) in used:
                continue
            iou = box_iou(s.bbox, e.bbox)
            (sx, sy), (ex, ey) = box_center(s.bbox), box_center(e.bbox)
            dist = math.hypot(sx - ex, sy - ey) / diag
            score = iou + max(0.0, 0.06 - dist) * 5.0
            if score > best_score:
                best, best_score = e, score
        if best is not None and best_score >= 0.1:
            used.add(id(best))
            items.append(AlignedItem(src=s, en=best, method="spatial", category="dialogue"))
        else:
            items.append(AlignedItem(src=s, en=None, method="none", category="dialogue"))
    return items


def annotate_with_transcript(items: list[AlignedItem], rows: Sequence[TranscriptRow]) -> int:
    """Attach speaker/category/position from English transcript rows. Returns #matched."""
    queue: dict[str, deque[TranscriptRow]] = defaultdict(deque)
    for r in sorted(rows, key=lambda r: r.position):
        queue[text_key(r.text)].append(r)
    matched = 0
    for it in items:
        en_text = it.en.text if it.en else None
        row = None
        if en_text is not None and queue.get(text_key(en_text)):
            row = queue[text_key(en_text)].popleft()
        if row is not None:
            matched += 1
            it.position = float(row.position)
            kind = TRANSCRIPT_CATEGORY_KIND.get(row.name.lower(), "dialogue")
            it.category = kind if kind is not None else "drop"
            it.speaker = row.name if kind == "dialogue" else None
        else:
            it.category = _fallback_category(it)
    return matched


def _fallback_category(it: AlignedItem) -> str:
    probe = it.en.text if it.en else it.src.text
    if _CREDITS_RE.search(probe) or _CREDITS_RE.search(it.src.text):
        return "drop"
    ref = it.en or it.src
    return "sfx" if ref.looks_like_sfx else "dialogue"


def reading_order(items: list[AlignedItem], page_h: float) -> list[AlignedItem]:
    """Order by transcript position; unmatched items slot in by spatial (row-band, LTR) order."""

    def spatial_key(it: AlignedItem) -> tuple[int, float]:
        box = it.en.bbox if it.en else it.src.bbox
        cx, cy = box_center(box)
        return int(cy // (page_h * 0.06)), cx

    spatial = sorted(items, key=spatial_key)
    last_pos = 0.0
    keyed: list[tuple[float, int, AlignedItem]] = []
    for rank, it in enumerate(spatial):
        if it.position is not None:
            last_pos = it.position
            keyed.append((it.position, rank, it))
        else:
            keyed.append((last_pos + 0.5, rank, it))
    return [k[2] for k in sorted(keyed, key=lambda k: (k[0], k[1]))]


# --------------------------------------------------------------------------- scene building


@dataclass
class EpisodeInfo:
    folder: str
    number: int
    total_pages: int
    languages: list[str]

    @property
    def episode_id(self) -> str:
        return f"pc_ep{self.number:02d}"

    def svg_rel(self, lang: str, page: int) -> str:
        return f"{self.folder}/lang/{lang}/E{self.number:02d}P{page:02d}.svg"

    def gfx_url(self, page: int) -> str:
        return f"{BASE_URL}/{self.folder}/lang/gfx_Pepper-and-Carrot_by-David-Revoy_E{self.number:02d}P{page:02d}.png"

    def render_url(self, lang: str, page: int) -> str:
        return f"{BASE_URL}/{self.folder}/low-res/{lang}_Pepper-and-Carrot_by-David-Revoy_E{self.number:02d}P{page:02d}.jpg"

    @property
    def transcript_rel(self) -> str:
        return f"{self.folder}/lang/en/ep{self.number:02d}_en_transcript.md"


@dataclass
class PageStats:
    text_objects: int = 0
    aligned_by_id: int = 0
    aligned_spatial: int = 0
    unaligned: int = 0
    transcript_matched: int = 0
    dropped: int = 0


def build_page_scene(
    *,
    episode: EpisodeInfo,
    page: int,
    lang: str,
    src_svg: bytes,
    en_svg: bytes,
    transcript_rows: Sequence[TranscriptRow],
    names: Mapping[str, str],
    episode_title: str,
    translators: Sequence[str] = (),
    split: str = "train",
) -> tuple[ComicScene | None, PageStats]:
    """Build one validated ``ComicScene`` for (episode, page, language)."""
    stats = PageStats()
    page_size, src_objs = parse_svg_text_objects(src_svg)
    _, en_objs = parse_svg_text_objects(en_svg)
    stats.text_objects = len(src_objs)
    if any(_SUPPORT_PAGE_RE.search(o.text) for o in en_objs):
        stats.dropped = len(src_objs)
        return None, stats
    items = align_objects(src_objs, en_objs, page_size)
    stats.transcript_matched = annotate_with_transcript(items, transcript_rows)
    for it in items:
        if it.method == "id":
            stats.aligned_by_id += 1
        elif it.method == "spatial":
            stats.aligned_spatial += 1
        else:
            stats.unaligned += 1
    kept: list[AlignedItem] = []
    for it in items:
        # Drop credits/titles and anything with no source-script content (numbers, untranslated Latin).
        is_title = bool(it.en and _EPISODE_TITLE_RE.match(it.en.text))
        if it.category == "drop" or is_title or not _CJK_ANY.search(it.src.text):
            stats.dropped += 1
            continue
        kept.append(it)
    if not kept:
        return None, stats

    iso = PC_LANG_TO_ISO[lang]
    bubbles: list[Bubble] = []
    sfx: list[SFXItem] = []
    speakers: dict[str, str] = {}
    for it in reading_order(kept, page_size[1]):
        ref = it.en.text if it.en else None
        geom = (it.en or it.src).geometric_capacity()
        bbox = [round(v, 1) for v in it.src.bbox]
        if it.category == "sfx":
            sfx.append(
                SFXItem(
                    id=f"s{len(sfx) + 1:02d}",
                    order=len(sfx) + 1,
                    text_src=it.src.text,
                    char_budget=compute_char_budget(ref, geom, is_sfx=True),
                    bbox=bbox,
                    reference_en=ref,
                )
            )
            continue
        kind = it.category
        if kind == "dialogue" and ref and sum(c.isalpha() for c in ref) >= 3 and ref.upper() == ref:
            kind = "shout"
        speaker_id = slugify(it.speaker) if it.speaker else None
        if it.speaker and speaker_id:
            speakers[speaker_id] = it.speaker
        bubbles.append(
            Bubble(
                id=f"b{len(bubbles) + 1:02d}",
                order=len(bubbles) + 1,
                text_src=it.src.text,
                char_budget=compute_char_budget(ref, geom),
                kind=kind,
                speaker=speaker_id,
                addressee=None,
                honorific_level=korean_honorific(it.src.text) if iso == "ko" and kind in ("dialogue", "shout") else None,
                bbox=bbox,
                reference_en=ref,
            )
        )

    characters: list[CharacterSpec] = []
    for sid, en_name in speakers.items():
        parts = [p.strip() for p in en_name.split("&")] if "&" in en_name else [en_name]
        src_name = " & ".join(names.get(clean_name(p), clean_name(p)) for p in parts)
        characters.append(
            CharacterSpec(id=sid, name_src=src_name, name_en=en_name, speech_style=SPEECH_STYLES.get(sid, "neutral"))
        )
    all_src = " ".join([b.text_src for b in bubbles] + [s.text_src for s in sfx])
    glossary: dict[str, str] = {}
    for en_name, tr_name in sorted(names.items()):
        if tr_name and tr_name != en_name and (tr_name in all_src or en_name in speakers.values()):
            glossary[tr_name] = en_name
    speaker_names = sorted({c.name_en for c in characters})
    summary = f'Pepper&Carrot episode {episode.number} "{episode_title}", page {page}'
    if speaker_names:
        summary += ": " + ", ".join(speaker_names) + " speak."
    else:
        summary += "."
    scene = ComicScene(
        scene_id=f"{episode.episode_id}_p{page:02d}_{lang}",
        episode_id=episode.episode_id,
        page_num=page,
        source_lang=iso,
        target_lang="en",
        source="peppercarrot",
        license=PEPPERCARROT_LICENSE,
        attribution=PEPPERCARROT_ATTRIBUTION,
        split=split,
        bubbles=bubbles,
        sfx=sfx,
        glossary_seed=glossary,
        characters=characters,
        genre="fantasy",
        panel_summary=summary,
        extra={
            "pc_lang": lang,
            "episode_title": episode_title,
            "svg_url": f"{BASE_URL}/{episode.svg_rel(lang, page)}",
            "en_svg_url": f"{BASE_URL}/{episode.svg_rel('en', page)}",
            "gfx_url": episode.gfx_url(page),
            "render_url": episode.render_url(lang, page),
            "translators": list(translators),
            "alignment": {"id": stats.aligned_by_id, "spatial": stats.aligned_spatial, "none": stats.unaligned},
            "changes": "Text extracted from official SVG lettering; aligned to English; budgets/honorifics derived.",
        },
    )
    validate_scene(scene)
    return scene, stats


def validate_scene(scene: ComicScene) -> None:
    """Round-trip through the shared schema and check invariants. Raises ValueError."""
    clone = ComicScene.from_dict(json.loads(scene.to_json()))
    if clone.to_dict() != scene.to_dict():
        raise ValueError(f"{scene.scene_id}: schema round-trip mismatch")
    if scene.split not in SPLITS:
        raise ValueError(f"{scene.scene_id}: bad split {scene.split}")
    ids = [b.id for b in scene.bubbles] + [s.id for s in scene.sfx]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError(f"{scene.scene_id}: empty or duplicate item ids")
    for b in scene.bubbles:
        if not b.text_src.strip():
            raise ValueError(f"{scene.scene_id}/{b.id}: empty text_src")
        if b.reference_en and len(b.reference_en) > b.char_budget:
            raise ValueError(f"{scene.scene_id}/{b.id}: reference exceeds char_budget")


# --------------------------------------------------------------------------- inventory & extraction


def _person_names(entries: Iterable[str]) -> list[str]:
    return [re.sub(r"\s*<[^>]*>", "", e).strip() for e in entries if e and e.strip()]


def fetch_inventory(fetcher: Fetcher) -> list[EpisodeInfo]:
    data = fetcher.get_json("episodes.json")
    if not isinstance(data, list):
        raise RuntimeError("episodes.json missing or malformed")
    episodes: list[EpisodeInfo] = []
    for row in data:
        folder = str(row["name"])
        m = re.match(r"ep(\d+)_", folder)
        if not m:
            continue
        episodes.append(
            EpisodeInfo(
                folder=folder,
                number=int(m.group(1)),
                total_pages=int(row.get("total_pages", 0)),
                languages=sorted(str(lang) for lang in row.get("translated_languages", [])),
            )
        )
    return sorted(episodes, key=lambda e: e.number)


@dataclass
class EpisodeResult:
    episode: EpisodeInfo
    title: str
    scenes: list[ComicScene] = field(default_factory=list)
    stats: dict[str, dict[str, int]] = field(default_factory=dict)
    translators: dict[str, list[str]] = field(default_factory=dict)
    pages: list[dict[str, object]] = field(default_factory=list)


def extract_episode(
    fetcher: Fetcher,
    episode: EpisodeInfo,
    names_by_lang: Mapping[str, Mapping[str, str]],
    langs: Sequence[str] = SOURCE_LANGS,
    workers: int = 4,
) -> EpisodeResult:
    """Download and parse every page of one episode for the requested source languages."""
    langs = [lang for lang in langs if lang in episode.languages]
    transcript = parse_transcript(fetcher.get_text(episode.transcript_rel) or "")
    title = episode.folder.split("_", 1)[1].replace("-", " ")
    for row in transcript.get(0, []):
        if row.name.lower() == "title":
            title = re.sub(r"^Episode\s+\d+\s*:\s*", "", row.text).strip() or title
    result = EpisodeResult(episode=episode, title=title)
    for lang in langs:
        info = fetcher.get_json(f"{episode.folder}/lang/{lang}/info.json")
        credits = info.get("credits", {}) if isinstance(info, dict) else {}
        people = _person_names(credits.get("translation", []) + credits.get("proofreading", []))
        result.translators[lang] = people

    pages = list(range(1, episode.total_pages + 1))
    jobs = [(lang, p) for p in pages for lang in ["en", *langs]]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        blobs = dict(zip(jobs, pool.map(lambda j: fetcher.get_bytes(episode.svg_rel(j[0], j[1])), jobs)))

    for lang in langs:
        agg = PageStats()
        scenes = 0
        for p in pages:
            en_svg, src_svg = blobs.get(("en", p)), blobs.get((lang, p))
            if en_svg is None or src_svg is None:
                continue
            scene, st = build_page_scene(
                episode=episode,
                page=p,
                lang=lang,
                src_svg=src_svg,
                en_svg=en_svg,
                transcript_rows=transcript.get(p, []),
                names=names_by_lang.get(lang, {}),
                episode_title=title,
                translators=result.translators.get(lang, []),
            )
            for k in vars(agg):
                setattr(agg, k, getattr(agg, k) + getattr(st, k))
            if scene is not None:
                result.scenes.append(scene)
                scenes += 1
        lang_scenes = [s for s in result.scenes if s.extra["pc_lang"] == lang]
        result.stats[lang] = {
            "scenes": scenes,
            "bubbles": sum(len(s.bubbles) for s in lang_scenes),
            "sfx": sum(len(s.sfx) for s in lang_scenes),
            "bubbles_with_reference": sum(1 for s in lang_scenes for b in s.bubbles if b.reference_en),
            **vars(agg),
        }
    for p in pages:
        result.pages.append(
            {
                "page_num": p,
                "gfx_url": episode.gfx_url(p),
                "svg": {lang: f"{BASE_URL}/{episode.svg_rel(lang, p)}" for lang in ["en", *langs] if blobs.get((lang, p))},
            }
        )
    return result


# --------------------------------------------------------------------------- splitting


def _rank(ids: Iterable[str], salt: str) -> list[str]:
    return sorted(ids, key=lambda e: hashlib.sha256(f"{salt}:{e}".encode()).hexdigest())


def assign_episode_splits(
    episode_langs: Mapping[str, Iterable[str]],
    *,
    n_val: int = 3,
    n_eval_ko: int = 5,
    n_eval_cjk_only: int = 2,
    salt: str = "comicloc-peppercarrot-v1",
    holdout_eligible: Iterable[str] | None = None,
) -> dict[str, str]:
    """Deterministically assign whole episodes to train/val/eval.

    - ``eval``: ``n_eval_ko`` Korean-aligned episodes + ``n_eval_cjk_only``
      episodes that only exist in Chinese/Japanese (generalisation probe).
    - ``val``: ``n_val`` further Korean-aligned episodes.
    - everything else is ``train``. An episode never appears in two splits.
    - ``holdout_eligible`` (optional) restricts val/eval candidates, e.g. to
      dialogue-rich episodes; near-wordless episodes then stay in train.
    """
    eligible = set(episode_langs) if holdout_eligible is None else set(holdout_eligible)
    ko = [e for e, langs in episode_langs.items() if {"ko", "kr"} & set(langs) and e in eligible]
    cjk_only = [e for e, langs in episode_langs.items() if not ({"ko", "kr"} & set(langs)) and e in eligible]
    ko_ranked = _rank(ko, salt)
    assignment = {e: "train" for e in episode_langs}
    for e in ko_ranked[:n_eval_ko]:
        assignment[e] = "eval"
    for e in ko_ranked[n_eval_ko : n_eval_ko + n_val]:
        assignment[e] = "val"
    for e in _rank(cjk_only, salt)[:n_eval_cjk_only]:
        assignment[e] = "eval"
    return assignment


def split_by_episode(scenes: Iterable[ComicScene], assignment: Mapping[str, str]) -> dict[str, list[ComicScene]]:
    """Partition scenes by their episode's split. Never splits an episode."""
    out: dict[str, list[ComicScene]] = {s: [] for s in SPLITS}
    for scene in scenes:
        if scene.episode_id not in assignment:
            raise KeyError(f"episode {scene.episode_id} has no split assignment")
        split = assignment[scene.episode_id]
        if split not in SPLITS:
            raise ValueError(f"invalid split {split!r}")
        scene.split = split
        out[split].append(scene)
    for rows in out.values():
        rows.sort(key=lambda s: s.scene_id)
    assert_no_episode_leakage(out)
    return out


def assert_no_episode_leakage(splits: Mapping[str, Iterable[ComicScene]]) -> None:
    seen: dict[str, str] = {}
    for split, rows in splits.items():
        for s in rows:
            prev = seen.setdefault(s.episode_id, split)
            if prev != split:
                raise AssertionError(f"episode {s.episode_id} leaks across {prev} and {split}")


# --------------------------------------------------------------------------- build


MIN_HOLDOUT_BUBBLES = 30


def build_dataset(
    out_dir: str | Path,
    *,
    episodes: Sequence[str] | None = None,
    cache_dir: str | Path | None = None,
    offline: bool = False,
    workers: int = 4,
    langs: Sequence[str] = SOURCE_LANGS,
    log: bool = True,
) -> dict[str, object]:
    """End-to-end: inventory -> download -> parse -> split -> write JSONL + inventory.json."""
    fetcher = Fetcher(cache_dir=cache_dir, offline=offline)
    inventory = fetch_inventory(fetcher)
    if episodes:
        wanted = set(episodes)
        inventory = [e for e in inventory if e.episode_id in wanted or e.folder in wanted]
    names_by_lang = {lang: name_glossary(parse_po(fetcher.get_text(f"1_translation-names-references/{lang}.po") or "")) for lang in langs}

    results: list[EpisodeResult] = []
    for ep in inventory:
        res = extract_episode(fetcher, ep, names_by_lang, langs=langs, workers=workers)
        results.append(res)
        if log:
            summary = ", ".join(f"{k}:{v['scenes']}sc/{v['bubbles']}b/{v['sfx']}sfx" for k, v in res.stats.items())
            print(f"[peppercarrot] {ep.episode_id} {res.title!r}: {summary}", file=sys.stderr)

    episode_langs = {r.episode.episode_id: {PC_LANG_TO_ISO[lang] for lang in r.stats if r.stats[lang]["scenes"]} for r in results}
    episode_langs = {k: v for k, v in episode_langs.items() if v}
    # Only dialogue-rich episodes (>= MIN_HOLDOUT_BUBBLES in KO, else ZH) may be held out.
    rich = {
        r.episode.episode_id
        for r in results
        if max((r.stats[lang]["bubbles"] for lang in ("kr", "cn") if lang in r.stats), default=0) >= MIN_HOLDOUT_BUBBLES
    }
    assignment = assign_episode_splits(episode_langs, holdout_eligible=rich)
    splits = split_by_episode([s for r in results for s in r.scenes if s.episode_id in assignment], assignment)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as fh:
            for scene in rows:
                fh.write(scene.to_json() + "\n")

    totals: dict[str, object] = {
        "episodes_listed": len(inventory),
        "episodes_with_scenes": len(episode_langs),
        "scenes": sum(len(v) for v in splits.values()),
        "bubbles": sum(len(s.bubbles) for v in splits.values() for s in v),
        "sfx": sum(len(s.sfx) for v in splits.values() for s in v),
        "bubbles_with_reference": sum(1 for v in splits.values() for s in v for b in s.bubbles if b.reference_en),
        "by_split": {
            k: {
                "episodes": sorted({s.episode_id for s in v}),
                "scenes": len(v),
                "bubbles": sum(len(s.bubbles) for s in v),
                "sfx": sum(len(s.sfx) for s in v),
            }
            for k, v in splits.items()
        },
        "by_lang": {
            PC_LANG_TO_ISO[lang]: {
                "episodes": sum(1 for r in results if r.stats.get(lang, {}).get("scenes")),
                "scenes": sum(r.stats.get(lang, {}).get("scenes", 0) for r in results),
                "bubbles": sum(r.stats.get(lang, {}).get("bubbles", 0) for r in results),
                "sfx": sum(r.stats.get(lang, {}).get("sfx", 0) for r in results),
                "aligned_by_id": sum(r.stats.get(lang, {}).get("aligned_by_id", 0) for r in results),
                "aligned_spatial": sum(r.stats.get(lang, {}).get("aligned_spatial", 0) for r in results),
                "unaligned": sum(r.stats.get(lang, {}).get("unaligned", 0) for r in results),
            }
            for lang in langs
        },
    }
    inventory_doc: dict[str, object] = {
        "source": "peppercarrot",
        "source_url": BASE_URL,
        "upstream_repository": "https://framagit.org/peppercarrot/webcomics",
        "license": PEPPERCARROT_LICENSE,
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": PEPPERCARROT_ATTRIBUTION,
        "split_policy": (
            "whole-episode; eval = 5 KO-aligned + 2 CN/JA-only episodes, val = 3 KO-aligned episodes; "
            f"holdouts drawn from episodes with >= {MIN_HOLDOUT_BUBBLES} KO (or ZH) bubbles; "
            "sha256-ranked with salt comicloc-peppercarrot-v1"
        ),
        "totals": totals,
        "episodes": [
            {
                "episode_id": r.episode.episode_id,
                "folder": r.episode.folder,
                "title": r.title,
                "total_pages": r.episode.total_pages,
                "languages": [lang for lang in ("en", *langs) if lang in r.episode.languages],
                "split": assignment.get(r.episode.episode_id),
                "transcript_url": f"{BASE_URL}/{r.episode.transcript_rel}",
                "translators": r.translators,
                "stats": r.stats,
                "pages": r.pages,
            }
            for r in results
        ],
        "network_requests": fetcher.network_requests,
    }
    (out / "inventory.json").write_text(json.dumps(inventory_doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return inventory_doc


def load_jsonl(path: str | Path) -> list[ComicScene]:
    with Path(path).open(encoding="utf-8") as fh:
        return [ComicScene.from_dict(json.loads(line)) for line in fh if line.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pepper&Carrot CC BY 4.0 extractor")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="download, parse, split and write JSONL")
    b.add_argument("--out", default="data/peppercarrot")
    b.add_argument("--episodes", default="", help="comma-separated pc_epNN ids or folders (default: all)")
    b.add_argument("--cache-dir", default=None)
    b.add_argument("--offline", action="store_true", help="use cached files only")
    b.add_argument("--workers", type=int, default=4)
    inv = sub.add_parser("inventory", help="print the live episode inventory")
    inv.add_argument("--cache-dir", default=None)
    args = parser.parse_args(argv)
    if args.cmd == "inventory":
        for ep in fetch_inventory(Fetcher(cache_dir=args.cache_dir)):
            have = [lang for lang in ("kr", "cn", "ja", "en") if lang in ep.languages]
            print(f"{ep.episode_id}\t{ep.total_pages}p\t{','.join(have)}\t{ep.folder}")
        return 0
    doc = build_dataset(
        args.out,
        episodes=[e for e in args.episodes.split(",") if e] or None,
        cache_dir=args.cache_dir,
        offline=args.offline,
        workers=args.workers,
    )
    print(json.dumps(doc["totals"], ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
