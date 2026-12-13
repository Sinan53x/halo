"""Frozen ``gfx-only`` comic re-lettering renderer and Lovable demo bundle exporter.

The renderer is identical for every checkpoint: it only reads bubble bboxes
and char budgets from the scene and the English text from each output, so any
visual difference between Base and Trained comes from the model alone.

* SVG output needs no dependencies; PNG output is added when Pillow is installed.
* Speech balloons auto-expand around the wrapped text (never spilling) with a
  status ring: green = fits ``char_budget``, red = overflow or leftover source
  script (with a ``+N``/``CJK`` badge), orange dashed = missing. SFX render as
  bold italic caps with a white halo and a small status tag.
* ``demo_bundle.json`` holds per-bubble geometry, text, status and scene metrics
  for the side-by-side interactive demo.

    python -m comicloc.eval.render_comic --eval-file eval.jsonl \\
        --base-report reports/base.json --trained-report reports/trained.json --out-dir demo/
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Any
from xml.sax.saxutils import escape

from comicloc.eval.metrics import score_scene
from comicloc.schema import ComicScene

BUNDLE_VERSION = "comicloc-demo-v1"
COLORS = {"fit": "#1a9e55", "overflow": "#d7263d", "residual": "#d7263d", "missing": "#f08a24"}
CHAR_W = 0.56  # average glyph width / font size for layout estimates
LINE_H = 1.2
PAD = 8
FONT_SIZES = range(20, 8, -1)

# Speech-balloon geometry. Pepper&Carrot gfx-only bboxes are *tight text* boxes
# (as small as 15x6 px), so balloons size themselves from the wrapped text and
# are clamped into the page, never from the raw bbox alone.
INK = "#1a1a1a"
PAD_X, PAD_Y = 14.0, 10.0
MIN_BUBBLE_W = 160.0  # never wrap speech text into a column narrower than this
MIN_BUBBLE_H = 46.0
MAX_BUBBLE_W = 420.0
FIT_TOLERANCE = 1.3  # balloons may grow this much past the bbox height before shrinking the font
WIDEN_FACTOR = 1.8  # ...and this much before widening the balloon instead
BAND_H, BAND_BOT = 46.0, 30.0
# Comic SFX lettering
SFX_SIZES = range(34, 11, -2)
SFX_CHAR_W = 0.66  # bold italic caps are wider than body text
# Panel identity, derived from the variant key only (never from model output).
VARIANT_LABELS = {"base": "BASE (Qwen3-4B-Instruct-2507)", "trained": "TRAINED (ComicLoc R2 WC-GRPO-40)"}
VARIANT_ACCENTS = {"base": "#d7263d", "trained": "#1a9e55"}
DEFAULT_ACCENT = "#5f6b7a"
MISSING_TEXT = "— missing —"


@dataclass
class Placed:
    id: str
    kind: str  # bubble | sfx
    bbox: list[float]
    balloon: list[float] | None  # expanded [x, y, w, h] enclosing the rendered text (None for free SFX)
    text: str
    status: str
    length: int
    char_budget: int
    font_size: int
    lines: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "kind": self.kind, "bbox": self.bbox, "balloon": self.balloon,
            "text_en": self.text, "status": self.status,
            "length": self.length, "char_budget": self.char_budget, "overflow": max(0, self.length - self.char_budget),
            "font_size": self.font_size, "lines": self.lines,
        }


def wrap(text: str, max_chars: int) -> list[str]:
    lines: list[str] = []
    cur = ""
    for word in text.split():
        while len(word) > max_chars:
            if cur:
                lines.append(cur)
                cur = ""
            lines.append(word[:max_chars])
            word = word[max_chars:]
        cand = f"{cur} {word}".strip()
        if len(cand) <= max_chars:
            cur = cand
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def layout_text(text: str, w: float, h: float) -> tuple[int, list[str]]:
    """Largest font size whose wrapped text fits the box; else the smallest size (overflowing)."""
    for fs in FONT_SIZES:
        max_chars = max(1, int((w - 2 * PAD) / (CHAR_W * fs)))
        lines = wrap(text, max_chars)
        if len(lines) * fs * LINE_H <= h - 2 * PAD:
            return fs, lines
    fs = FONT_SIZES[-1]
    return fs, wrap(text, max(1, int((w - 2 * PAD) / (CHAR_W * fs))))


def _auto_bbox(i: int, budget: int) -> list[float]:
    w = min(340, 110 + 5 * budget)
    h = 50 + 22 * math.ceil(budget / max(6, int(w / 10)))
    return [30.0 + (i % 2) * 390, 30.0 + (i // 2) * 190, float(w), float(h)]


def bubble_layout(text: str, w: float, h: float) -> tuple[int, list[str], list[float]]:
    """Font, wrapped lines and [w, h] of a speech balloon that fully encloses ``text``.

    The wrap width never drops below ``MIN_BUBBLE_W`` (a tight Korean text bbox
    would otherwise produce one-character columns). The font is the largest size
    whose wrapped text fits inside ``max(h, MIN_BUBBLE_H)`` (with ``FIT_TOLERANCE``
    headroom); when even the smallest font overflows, the balloon widens a little
    and then grows taller so no line ever escapes the white body.
    """
    wrap_w = max(float(w), MIN_BUBBLE_W)
    cap = max(float(h), MIN_BUBBLE_H)
    while True:
        lines: list[str] = [""]
        need_h = cap
        for fs in FONT_SIZES:
            max_chars = max(4, int((wrap_w - 2 * PAD_X) / (CHAR_W * fs)))
            lines = wrap(text, max_chars)
            need_h = len(lines) * fs * LINE_H + 2 * PAD_Y
            if need_h <= cap * FIT_TOLERANCE:
                return fs, lines, [wrap_w, max(float(h), need_h)]
        if wrap_w < MAX_BUBBLE_W and need_h > cap * WIDEN_FACTOR and len(lines) > 4:
            wrap_w = min(MAX_BUBBLE_W, wrap_w * 1.35)
            continue
        return FONT_SIZES[-1], lines, [wrap_w, max(float(h), need_h)]


def sfx_layout(text: str, w: float, h: float) -> tuple[int, list[str]]:
    """Largest bold-caps size that reads cleanly over the artwork near the bbox."""
    t = (text or "").strip().upper() or "SFX"
    for fs in SFX_SIZES:
        if len(t) * SFX_CHAR_W * fs <= max(float(w) * 1.7, 110.0):
            return fs, [t]
    return SFX_SIZES[-1], [t]


def _fit_rect(rect: list[float], width: float, height: float) -> list[float]:
    """Shift a balloon so it stays inside the page, between the two bands."""
    x, y, w, h = rect
    w, h = min(w, width - 8), min(h, height - BAND_H - BAND_BOT - 12)
    x = min(max(x, 4.0), width - w - 4)
    y = min(max(y, BAND_H + 6.0), height - BAND_BOT - 6 - h)
    return [x, y, w, h]


def _resolve_overlaps(placed: list[Placed], width: int, height: int) -> None:
    """Nudge overlapping balloons apart along the axis of least penetration."""
    rects = [p.balloon for p in placed if p.balloon is not None]
    for _ in range(30):
        moved = False
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                a, b = rects[i], rects[j]
                ox = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
                oy = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
                if ox <= 2 or oy <= 2:
                    continue
                moved = True
                if ox < oy:
                    push = ox / 2 + 1
                    sign = -1.0 if a[0] + a[2] / 2 <= b[0] + b[2] / 2 else 1.0
                    a[0], b[0] = a[0] + sign * push, b[0] - sign * push
                else:
                    push = oy / 2 + 1
                    sign = -1.0 if a[1] + a[3] / 2 <= b[1] + b[3] / 2 else 1.0
                    a[1], b[1] = a[1] + sign * push, b[1] - sign * push
        for i, r in enumerate(rects):
            rects[i] = _fit_rect(r, width, height)
        if not moved:
            break
    for p, r in zip((p for p in placed if p.balloon is not None), rects):
        p.balloon = r


def place(scene: ComicScene, raw_output: Any) -> tuple[list[Placed], dict[str, Any]]:
    score = score_scene(scene, raw_output)
    by_id = {it["id"]: it for it in score.items}
    placed: list[Placed] = []
    units = [("bubble", u) for u in sorted(scene.bubbles, key=lambda b: b.order)]
    units += [("sfx", u) for u in sorted(scene.sfx, key=lambda s: s.order)]
    for i, (kind, u) in enumerate(units):
        it = by_id[u.id]
        bbox = list(u.bbox) if u.bbox else _auto_bbox(i, u.char_budget)
        if it["missing"]:
            status = "missing"
        elif it["residual_script"]:
            status = "residual"
        elif not it["fits"]:
            status = "overflow"
        else:
            status = "fit"
        balloon = None
        if kind == "sfx" and not it["missing"]:
            fs, lines = sfx_layout(it["text_en"], bbox[2], bbox[3])
        else:
            display = MISSING_TEXT if it["missing"] else (it["text_en"] or "—")
            fs, lines, size = bubble_layout(display, bbox[2], bbox[3])
            balloon = [bbox[0] + bbox[2] / 2 - size[0] / 2, bbox[1] + bbox[3] / 2 - size[1] / 2, size[0], size[1]]
        placed.append(Placed(u.id, kind, bbox, balloon, it["text_en"], status, it["length"], u.char_budget, fs, lines))
    d = score.to_dict()
    summary = {
        "fit": sum(p.status == "fit" for p in placed),
        "overflow": sum(p.status == "overflow" for p in placed),
        "residual": sum(p.status == "residual" for p in placed),
        "missing": sum(p.status == "missing" for p in placed),
        "json_valid": d["json_valid"],
        "parse_errors": d["parse_errors"],
        "bubble_coverage": d["bubble_coverage"],
        "sfx_coverage": d["sfx_coverage"],
        "zero_residual": d["zero_residual"],
        "bubble_fit": d["bubble_fit"],
        "glossary_consistency": d["glossary_consistency"],
        "injection_pass": d["injection_pass"],
        "sentence_chrf_pp": d["sentence_chrf_pp"],
    }
    return placed, summary


def page_size(scene: ComicScene, placed: list[Placed], image_path: str | None) -> tuple[int, int]:
    if image_path:
        try:
            from PIL import Image  # type: ignore

            with Image.open(image_path) as im:
                return im.size
        except Exception:
            pass
    boxes = [p.balloon if p.balloon is not None else p.bbox for p in placed]
    w = max([b[0] + b[2] for b in boxes] + [400]) + 30
    h = max([b[1] + b[3] + 30 for b in boxes] + [400]) + 30
    return int(w), int(h)


# ---------------------------------------------------------------------------
# SVG (zero dependencies)
# ---------------------------------------------------------------------------
def _status_label(p: Placed) -> str | None:
    if p.status == "fit":
        return "FIT" if p.kind == "sfx" else None
    if p.status == "missing":
        return None  # the dashed capsule already says so
    if p.status == "residual":
        return "CJK"
    return f"+{p.length - p.char_budget}" if p.length > p.char_budget else "BOX"


def _svg_balloon(p: Placed, width: int, height: int) -> list[str]:
    x, y, w, h = p.balloon or p.bbox
    color = COLORS[p.status]
    r = min(min(w, h) * 0.42, 30.0)
    parts: list[str] = []
    if p.status == "missing":
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r:.1f}" '
            f'fill="#ffffff" fill-opacity="0.82" stroke="{color}" stroke-width="2.5" stroke-dasharray="9 6"/>'
        )
    else:
        parts.append(f'<rect x="{x + 3:.1f}" y="{y + 4:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r:.1f}" fill="#000" fill-opacity="0.24"/>')
        parts.append(
            f'<rect x="{x - 3:.1f}" y="{y - 3:.1f}" width="{w + 6:.1f}" height="{h + 6:.1f}" rx="{r + 3:.1f}" '
            f'fill="none" stroke="{color}" stroke-width="3"/>'
        )
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r:.1f}" '
            f'fill="#ffffff" fill-opacity="0.96" stroke="{INK}" stroke-width="2"/>'
        )
    total_h = len(p.lines) * p.font_size * LINE_H
    y0 = y + h / 2 - total_h / 2 + p.font_size * 0.82
    fill = "#8a5a14" if p.status == "missing" else "#111"
    weight = "600" if p.status != "missing" else "500"
    for i, line in enumerate(p.lines):
        parts.append(
            f'<text x="{x + w / 2:.1f}" y="{y0 + i * p.font_size * LINE_H:.1f}" text-anchor="middle" '
            f'font-family="Comic Neue, Comic Sans MS, Arial, sans-serif" font-size="{p.font_size}" '
            f'font-weight="{weight}" fill="{fill}">{escape(line)}</text>'
        )
    label = _status_label(p)
    if label:
        lx = min(x + w - 34, width - 50)
        ly = min(max(y - 11, BAND_H + 4), height - BAND_BOT - 26)
        parts.append(f'<rect x="{lx:.1f}" y="{ly:.1f}" width="46" height="22" rx="7" fill="{color}"/>')
        parts.append(f'<text x="{lx + 23:.1f}" y="{ly + 16:.1f}" text-anchor="middle" font-family="Arial, sans-serif" '
                     f'font-size="13" font-weight="800" fill="#fff">{label}</text>')
    return parts


def _svg_sfx(p: Placed, width: int, height: int) -> list[str]:
    fs = p.font_size
    t = p.lines[0] if p.lines else ""
    tw = len(t) * SFX_CHAR_W * fs
    cx = min(max(p.bbox[0] + p.bbox[2] / 2, tw / 2 + 8), width - tw / 2 - 8)
    cy = min(max(p.bbox[1] + p.bbox[3] / 2, BAND_H + fs), height - BAND_BOT - fs * 0.6)
    sfx_text = (
        f'<text x="0" y="{fs * 0.36:.1f}" text-anchor="middle" font-family="Arial Black, Arial, sans-serif" '
        f'font-size="{fs}" font-weight="900" font-style="italic" fill="{INK}" stroke="#ffffff" '
        f'stroke-width="{fs * 0.22:.1f}" paint-order="stroke" stroke-linejoin="round">{escape(t)}</text>'
    )
    parts = [f'<g transform="translate({cx:.1f},{cy:.1f}) skewX(-9)">', sfx_text, "</g>"]
    label = _status_label(p)
    if label:
        color = COLORS[p.status]
        lw = 14 + len(label) * 9
        lx = min(max(cx + tw / 2 + 6, 4), width - lw - 4)
        ly = min(max(cy - fs * 0.9 - 22, BAND_H + 4), height - BAND_BOT - 24)
        parts.append(f'<rect x="{lx:.1f}" y="{ly:.1f}" width="{lw}" height="20" rx="10" fill="{color}"/>')
        parts.append(f'<text x="{lx + lw / 2:.1f}" y="{ly + 14.5:.1f}" text-anchor="middle" font-family="Arial, sans-serif" '
                     f'font-size="11.5" font-weight="800" fill="#fff">{label}</text>')
    return parts


def _svg_group(placed: list[Placed], title: str, chip: str, accent: str, width: int, height: int,
               image_href: str | None, dx: int = 0) -> str:
    clip = f"clip{dx}"
    parts = [f'<g transform="translate({dx},0)">', f'<clipPath id="{clip}"><rect x="0" y="0" width="{width}" height="{height}"/></clipPath>',
             f'<g clip-path="url(#{clip})">']
    if image_href:
        parts.append(f'<image href="{escape(image_href)}" x="0" y="0" width="{width}" height="{height}"/>')
    else:
        parts.append(f'<rect x="0" y="0" width="{width}" height="{height}" fill="#f4f1ea" stroke="#222" stroke-width="3"/>')
    for p in placed:
        parts += _svg_balloon(p, width, height) if p.balloon is not None else _svg_sfx(p, width, height)
    # header band: accent bar + variant label + fit chip
    parts.append(f'<rect x="0" y="0" width="{width}" height="{BAND_H}" fill="#141416" fill-opacity="0.94"/>')
    parts.append(f'<rect x="0" y="0" width="8" height="{BAND_H}" fill="{accent}"/>')
    parts.append(f'<text x="20" y="{BAND_H / 2 + 6:.0f}" font-family="Arial, sans-serif" font-size="17" '
                 f'font-weight="800" fill="#ffffff" letter-spacing="0.4">{escape(title)}</text>')
    chip_w = 18 + len(chip) * 8.4
    parts.append(f'<rect x="{width - chip_w - 12:.1f}" y="9" width="{chip_w:.1f}" height="{BAND_H - 18}" '
                 f'rx="{(BAND_H - 18) / 2}" fill="{accent}"/>')
    parts.append(f'<text x="{width - chip_w / 2 - 12:.1f}" y="{BAND_H / 2 + 5:.0f}" text-anchor="middle" '
                 f'font-family="Arial, sans-serif" font-size="14" font-weight="800" fill="#ffffff">{escape(chip)}</text>')
    # footer band: status legend + frozen-renderer note
    parts.append(f'<rect x="0" y="{height - BAND_BOT}" width="{width}" height="{BAND_BOT}" fill="#141416" fill-opacity="0.9"/>')
    lx = 14.0
    for name, color in (("fit", COLORS["fit"]), ("overflow", COLORS["overflow"]), ("missing", COLORS["missing"])):
        parts.append(f'<circle cx="{lx + 4:.0f}" cy="{height - BAND_BOT / 2:.0f}" r="4" fill="{color}"/>')
        parts.append(f'<text x="{lx + 13:.0f}" y="{height - BAND_BOT / 2 + 4:.0f}" font-family="Arial, sans-serif" '
                     f'font-size="11" fill="#ffffff" fill-opacity="0.85">{name}</text>')
        lx += 16 + len(name) * 7.4
    parts.append(f'<text x="{width - 12}" y="{height - BAND_BOT / 2 + 4:.0f}" text-anchor="end" '
                 f'font-family="Arial, sans-serif" font-size="11" fill="#ffffff" fill-opacity="0.55">'
                 f'frozen gfx-only renderer · identical for both checkpoints</text>')
    parts.append("</g></g>")
    return "\n".join(parts)


def render_svg(panels: list[tuple[str, str, str, list[Placed]]], width: int, height: int, image_href: str | None) -> str:
    gap = 24
    total_w = len(panels) * width + (len(panels) - 1) * gap
    body = "\n".join(
        _svg_group(pl, title, chip, accent, width, height, image_href, i * (width + gap))
        for i, (title, chip, accent, pl) in enumerate(panels)
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="{height}" '
        f'viewBox="0 0 {total_w} {height}">\n{body}\n</svg>\n'
    )


# ---------------------------------------------------------------------------
# PNG (optional Pillow)
# ---------------------------------------------------------------------------
_FONT_CANDIDATES = {
    "regular": (
        "DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf", "arial.ttf",
    ),
    "bold": (
        "DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf", "arialbd.ttf",
    ),
    "bolditalic": (
        "DejaVuSans-BoldOblique.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf",
        "/Library/Fonts/Arial Bold Italic.ttf", "arialbi.ttf",
    ),
}


def _font(size: int, style: str = "regular"):
    from PIL import ImageFont  # type: ignore

    for cand in [*_FONT_CANDIDATES[style], *_FONT_CANDIDATES["regular"]]:
        try:
            return ImageFont.truetype(cand, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def pillow_available() -> bool:
    try:
        import PIL  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def _rounded_rect_path(x: float, y: float, w: float, h: float, r: float, arc_steps: int = 8) -> list[tuple[float, float]]:
    r = max(1.0, min(r, w / 2, h / 2))
    pts = []
    for cx, cy, a0 in ((x + w - r, y + r, -90.0), (x + w - r, y + h - r, 0.0),
                     (x + r, y + h - r, 90.0), (x + r, y + r, 180.0)):
        pts.append((cx + r * math.cos(math.radians(a0)), cy + r * math.sin(math.radians(a0))))
        for k in range(1, arc_steps + 1):
            a = math.radians(a0 + 90.0 * k / arc_steps)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    pts.append(pts[0])
    return pts


def _dashed_path(d, pts: list[tuple[float, float]], fill, width: int, dash: float = 9.0, gap: float = 6.0) -> None:
    period, dist = dash + gap, 0.0
    for p0, p1 in itertools.pairwise(pts):
        seg = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if seg <= 0:
            continue
        ux, uy = (p1[0] - p0[0]) / seg, (p1[1] - p0[1]) / seg
        s = 0.0
        while s < seg:
            phase = dist % period
            if phase < dash:
                step = min(seg - s, dash - phase)
                d.line([(p0[0] + ux * s, p0[1] + uy * s), (p0[0] + ux * (s + step), p0[1] + uy * (s + step))],
                       fill=fill, width=width)
            else:
                step = min(seg - s, period - phase)
            s += step
            dist += step


def _text_w(d, line: str, font, fs: int) -> float:
    try:
        return d.textlength(line, font=font)
    except Exception:
        return len(line) * fs * CHAR_W


def _pil_balloon(d, p: Placed, width: int, height: int) -> None:
    x, y, w, h = p.balloon or p.bbox
    color = COLORS[p.status]
    r = min(min(w, h) * 0.42, 30.0)
    if p.status == "missing":
        d.rounded_rectangle([x, y, x + w, y + h], radius=r, fill=(255, 255, 255, 210))
        _dashed_path(d, _rounded_rect_path(x, y, w, h, r), color, 3)
    else:
        d.rounded_rectangle([x + 3, y + 4, x + w + 3, y + h + 4], radius=r, fill=(0, 0, 0, 60))
        d.rounded_rectangle([x - 3, y - 3, x + w + 3, y + h + 3], radius=r + 3, outline=color, width=3)
        d.rounded_rectangle([x, y, x + w, y + h], radius=r, fill=(255, 255, 255, 245), outline=INK, width=2)
    font = _font(int(p.font_size), "bold" if p.status != "missing" else "regular")
    total_h = len(p.lines) * p.font_size * LINE_H
    ty = y + h / 2 - total_h / 2
    fill = "#8a5a14" if p.status == "missing" else "#111111"
    for line in p.lines:
        tw = _text_w(d, line, font, p.font_size)
        d.text((x + w / 2 - tw / 2, ty), line, fill=fill, font=font)
        ty += p.font_size * LINE_H
    label = _status_label(p)
    if label:
        lx = min(x + w - 34, width - 50)
        ly = min(max(y - 11, BAND_H + 4), height - BAND_BOT - 26)
        d.rounded_rectangle([lx, ly, lx + 46, ly + 22], radius=7, fill=color)
        lf = _font(13, "bold")
        d.text((lx + 23 - _text_w(d, label, lf, 13) / 2, ly + 4), label, fill="#ffffff", font=lf)


def _pil_sfx(overlay, d, p: Placed, width: int, height: int) -> None:
    from PIL import Image, ImageDraw  # type: ignore

    fs = int(p.font_size)
    t = p.lines[0] if p.lines else ""
    font = _font(fs, "bolditalic")
    tw = _text_w(d, t, font, fs)
    cx = min(max(p.bbox[0] + p.bbox[2] / 2, tw / 2 + 8), width - tw / 2 - 8)
    cy = min(max(p.bbox[1] + p.bbox[3] / 2, BAND_H + fs), height - BAND_BOT - fs * 0.6)
    pad = int(fs * 0.7) + 4
    tile = Image.new("RGBA", (int(tw) + 2 * pad, int(fs * 1.7)), (0, 0, 0, 0))
    td = ImageDraw.Draw(tile)
    try:
        td.text((pad, pad // 2), t, fill=(26, 26, 26, 255), font=font,
                stroke_width=max(2, int(fs * 0.13)), stroke_fill=(255, 255, 255, 238))
    except TypeError:
        td.text((pad, pad // 2), t, fill=(26, 26, 26, 255), font=font)
    shear = 0.22
    sheared = tile.transform((tile.width + int(tile.height * shear), tile.height), Image.AFFINE,
                             (1, -shear, tile.height * shear, 0, 1, 0), resample=Image.BICUBIC)
    overlay.alpha_composite(sheared, (int(cx - sheared.width / 2), int(cy - sheared.height / 2)))
    label = _status_label(p)
    if label:
        color = COLORS[p.status]
        lw = 14 + len(label) * 9
        lx = min(max(cx + tw / 2 + 6, 4), width - lw - 4)
        ly = min(max(cy - fs * 0.9 - 22, BAND_H + 4), height - BAND_BOT - 24)
        d.rounded_rectangle([lx, ly, lx + lw, ly + 20], radius=10, fill=color)
        lf = _font(11, "bold")
        d.text((lx + lw / 2 - _text_w(d, label, lf, 11) / 2, ly + 4), label, fill="#ffffff", font=lf)


def render_png(panels: list[tuple[str, str, str, list[Placed]]], width: int, height: int,
               image_path: str | None, out_path: str) -> str | None:
    if not pillow_available():
        return None
    from PIL import Image, ImageDraw  # type: ignore

    gap = 24
    canvas = Image.new("RGB", (len(panels) * width + (len(panels) - 1) * gap, height), "#ffffff")
    base_img = None
    if image_path:
        try:
            base_img = Image.open(image_path).convert("RGB").resize((width, height))
        except Exception:
            base_img = None
    for k, (title, chip, accent, placed) in enumerate(panels):
        page = base_img.copy() if base_img else Image.new("RGB", (width, height), "#f4f1ea")
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        if not base_img:
            d.rectangle([0, 0, width - 1, height - 1], outline="#222222", width=3)
        for p in placed:
            if p.balloon is not None:
                _pil_balloon(d, p, width, height)
            else:
                _pil_sfx(overlay, d, p, width, height)
        # header band
        d.rectangle([0, 0, width, BAND_H], fill=(20, 20, 22, 240))
        d.rectangle([0, 0, 8, BAND_H], fill=accent)
        d.text((20, BAND_H / 2 - 9), title, fill="#ffffff", font=_font(17, "bold"))
        lf = _font(14, "bold")
        chip_w = 18 + _text_w(d, chip, lf, 14)
        d.rounded_rectangle([width - chip_w - 12, 9, width - 12, BAND_H - 9], radius=(BAND_H - 18) / 2, fill=accent)
        d.text((width - chip_w / 2 - 12 - _text_w(d, chip, lf, 14) / 2, BAND_H / 2 - 8), chip, fill="#ffffff", font=lf)
        # footer band
        d.rectangle([0, height - BAND_BOT, width, height], fill=(20, 20, 22, 230))
        lx = 14.0
        for name, color in (("fit", COLORS["fit"]), ("overflow", COLORS["overflow"]), ("missing", COLORS["missing"])):
            cy = height - BAND_BOT / 2
            d.ellipse([lx, cy - 4, lx + 8, cy + 4], fill=color)
            d.text((lx + 13, cy - 6), name, fill=(255, 255, 255, 216), font=_font(11))
            lx += 16 + len(name) * 7.4
        note = "frozen gfx-only renderer · identical for both checkpoints"
        nf = _font(11)
        d.text((width - 12 - _text_w(d, note, nf, 11), height - BAND_BOT / 2 - 6), note,
               fill=(255, 255, 255, 140), font=nf)
        page = Image.alpha_composite(page.convert("RGBA"), overlay).convert("RGB")
        canvas.paste(page, (k * (width + gap), 0))
    canvas.save(out_path)
    return out_path


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def render_scene(
    scene: ComicScene,
    outputs: dict[str, Any],
    out_dir: str,
    *,
    image_path: str | None = None,
    png: bool = True,
) -> dict[str, Any]:
    """Render each variant (e.g. ``{"base": raw, "trained": raw}``) plus a side-by-side page."""
    os.makedirs(out_dir, exist_ok=True)
    placed_by = {name: place(scene, raw) for name, raw in outputs.items()}
    first = next(iter(placed_by.values()))[0]
    width, height = page_size(scene, first, image_path)
    for placed, _summary in placed_by.values():
        _resolve_overlaps(placed, width, height)
    href = os.path.relpath(image_path, out_dir) if image_path else None
    page: dict[str, Any] = {
        "scene_id": scene.scene_id,
        "source_lang": scene.source_lang,
        "page_size": [width, height],
        "artwork": href,
        "attribution": scene.attribution,
        "license": scene.license,
        "source_bubbles": [
            {"id": u.id, "kind": "bubble" if u in scene.bubbles else "sfx", "text_src": u.text_src,
             "reference_en": u.reference_en, "char_budget": u.char_budget}
            for u in list(scene.bubbles) + list(scene.sfx)
        ],
        "variants": {},
    }
    def panel(name: str, placed: list[Placed], summary: dict[str, Any]) -> tuple[str, str, str, list[Placed]]:
        return (VARIANT_LABELS.get(name, name.upper()), f"fit {summary['fit']}/{len(placed)}",
                VARIANT_ACCENTS.get(name, DEFAULT_ACCENT), placed)

    for name, (placed, summary) in placed_by.items():
        svg_path = os.path.join(out_dir, f"{scene.scene_id}_{name}.svg")
        with open(svg_path, "w", encoding="utf-8") as f:
            f.write(render_svg([panel(name, placed, summary)], width, height, href))
        png_path = render_png([panel(name, placed, summary)], width, height, image_path, svg_path[:-4] + ".png") if png else None
        page["variants"][name] = {
            "svg": os.path.basename(svg_path),
            "png": os.path.basename(png_path) if png_path else None,
            "summary": summary,
            "bubbles": [p.to_dict() for p in placed],
        }
    panels = [panel(n, pl, s) for n, (pl, s) in placed_by.items()]
    sbs = os.path.join(out_dir, f"{scene.scene_id}_side_by_side.svg")
    with open(sbs, "w", encoding="utf-8") as f:
        f.write(render_svg(panels, width, height, href))
    sbs_png = render_png(panels, width, height, image_path, sbs[:-4] + ".png") if png else None
    page["side_by_side"] = {"svg": os.path.basename(sbs), "png": os.path.basename(sbs_png) if sbs_png else None}
    return page


def write_demo_bundle(pages: list[dict[str, Any]], out_dir: str, meta: dict[str, Any] | None = None) -> str:
    bundle = {
        "version": BUNDLE_VERSION,
        "renderer": "comicloc.eval.render_comic (frozen gfx-only)",
        "legend": {"fit": COLORS["fit"], "overflow": COLORS["overflow"], "residual": COLORS["residual"], "missing": COLORS["missing"]},
        "metadata": meta or {},
        "meta": meta or {},
        "pages": pages,
    }
    path = os.path.join(out_dir, "demo_bundle.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, ensure_ascii=False, indent=2)
    return path


def _samples(report: dict[str, Any], seed: str) -> dict[str, str | None]:
    samples = report.get("samples") or {}
    if not samples:
        raise ValueError("report has no samples; rerun run_eval without --no-samples")
    if seed not in samples:
        raise ValueError(f"seed {seed!r} not present in report samples (available: {sorted(samples)})")
    return {s["scene_id"]: s["final_text"] for s in samples[seed]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m comicloc.eval.render_comic", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-file", required=True)
    p.add_argument("--base-report", required=True)
    p.add_argument("--trained-report", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--scene-id", action="append", default=[], help="scene(s) to render; default: top --top-k by fit gain")
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--seed", default=None, help="which seed's samples to render (default: first)")
    p.add_argument("--image-dir", default=None, help="directory with <scene_id>.png/.jpg artwork")
    p.add_argument("--no-png", action="store_true")
    args = p.parse_args(argv)

    from comicloc.eval.run_eval import load_scene_rows

    rows, _ = load_scene_rows(args.eval_file)
    scenes = {r["scene_id"]: ComicScene.from_dict(r) for r in rows}
    with open(args.base_report, encoding="utf-8") as f:
        base_report = json.load(f)
    with open(args.trained_report, encoding="utf-8") as f:
        trained_report = json.load(f)
    if not base_report.get("eval_sha256") or base_report.get("eval_sha256") != trained_report.get("eval_sha256"):
        print("render_comic: ERROR: base/trained reports have different eval_sha256", file=sys.stderr)
        return 2
    base_seeds = set((base_report.get("samples") or {}).keys())
    trained_seeds = set((trained_report.get("samples") or {}).keys())
    if args.seed is not None:
        seed = str(args.seed)
        if seed not in base_seeds or seed not in trained_seeds:
            print(f"render_comic: ERROR: seed {seed!r} must exist in both reports", file=sys.stderr)
            return 2
    else:
        common = sorted(base_seeds & trained_seeds, key=lambda x: (len(x), x))
        if not common:
            print("render_comic: ERROR: reports share no sample seed", file=sys.stderr)
            return 2
        seed = common[0]
    try:
        base = _samples(base_report, seed)
        trained = _samples(trained_report, seed)
    except ValueError as exc:
        print(f"render_comic: ERROR: {exc}", file=sys.stderr)
        return 2
    ids = args.scene_id
    if not ids:
        common = [sid for sid in scenes if sid in base and sid in trained]
        # Most telling pages: Base produced parseable output (so its bubbles are visible) yet Trained fits more.
        rank = {}
        for sid in common:
            b, t = score_scene(scenes[sid], base[sid]), score_scene(scenes[sid], trained[sid])
            rank[sid] = (not b.json_valid, -(t.bubble_fit - b.bubble_fit), sid)
        ids = sorted(common, key=lambda s: rank[s])[: args.top_k]
    pages = []
    for sid in ids:
        img = None
        if args.image_dir:
            for ext in (".png", ".jpg", ".jpeg"):
                cand = os.path.join(args.image_dir, sid + ext)
                if os.path.isfile(cand):
                    img = cand
                    break
        pages.append(render_scene(scenes[sid], {"base": base.get(sid), "trained": trained.get(sid)}, args.out_dir,
                                  image_path=img, png=not args.no_png))
    path = write_demo_bundle(pages, args.out_dir, {
        "eval_file": args.eval_file,
        "base_report": args.base_report,
        "trained_report": args.trained_report,
        "eval_sha256": base_report.get("eval_sha256"),
        "showcase_selection": {
            "seed": seed,
            "scene_ids": list(ids),
            "method": "explicit_scene_id" if args.scene_id else "top_fit_gain",
        },
    })
    print(f"wrote {len(pages)} page(s) and {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
