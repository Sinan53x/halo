import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent as ReactKeyboardEvent, type MouseEvent as ReactMouseEvent, type PointerEvent as ReactPointerEvent } from "react";
import type { BundleMeta, FitStatus, Page, PlacedBubble, SourceBubble, VariantKey } from "../types";
import { asset } from "../useBundle";
import { DISPLAY_NAME } from "../links";
import { cx } from "./ui";

type Mode = "original" | VariantKey | "compare";
type Box = [number, number, number, number];

const statusColor: Record<FitStatus, string> = {
  fit: "bg-fit",
  overflow: "bg-over",
  residual: "bg-over",
  missing: "bg-miss",
};
const statusText: Record<FitStatus, string> = {
  fit: "fits",
  overflow: "too long",
  residual: "untranslated text",
  missing: "no line",
};

const MAX_ZOOM = 4;
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

function outputFor(page: Page, variant: VariantKey, id: string): PlacedBubble | undefined {
  return page.variants[variant].bubbles.find((b) => b.id === id);
}

function boxFor(page: Page, mode: Mode, id: string): Box | null {
  const variant: VariantKey = mode === "base" ? "base" : "trained";
  const placed = outputFor(page, variant, id) ?? outputFor(page, "trained", id) ?? outputFor(page, "base", id);
  if (!placed) return null;
  return mode === "original" ? placed.bbox : (placed.balloon ?? placed.bbox);
}

function baseAnswered(page: Page): boolean {
  return !page.variants.base.summary.parse_errors.includes("no_output");
}

/* ---------------------------------------------------------------------------------------------- page picker */

function PagePicker({ pages, current, onPick }: { pages: Page[]; current: string; onPick: (id: string) => void }) {
  return (
    <div className="no-scrollbar -mx-3 flex gap-2 overflow-x-auto px-3 pb-1 sm:mx-0 sm:px-0 lg:grid lg:grid-cols-1 lg:overflow-visible">
      {pages.map((p) => {
        const active = p.scene_id === current;
        return (
          <button
            key={p.scene_id}
            type="button"
            onClick={() => onPick(p.scene_id)}
            aria-pressed={active}
            className={cx(
              "press flex shrink-0 items-center gap-2 rounded-[6px] border-2 bg-white p-1 pr-3 text-left",
              active ? "border-ink shadow-panel-sm" : "border-ink/15 hover:border-ink/50",
            )}
          >
            <img src={asset(p.original_korean)} alt="" className="h-12 w-9 rounded-[3px] object-cover object-top" />
            <span>
              <span className="block font-mono text-[10.5px] font-semibold uppercase tracking-wider text-ink-mute">
                Ep {p.episode_id.replace("pc_ep", "")} · p{p.page_num}
              </span>
              <span className="block max-w-[9.5rem] truncate text-[13px] font-bold leading-4 text-ink">{p.episode_title}</span>
            </span>
          </button>
        );
      })}
    </div>
  );
}

/* ---------------------------------------------------------------------------------------------- stage */

function ModeSwitch({ mode, onMode, trainedName }: { mode: Mode; onMode: (m: Mode) => void; trainedName: string }) {
  const modes: Array<{ key: Mode; label: string }> = [
    { key: "original", label: "Original" },
    { key: "base", label: "Base" },
    { key: "trained", label: trainedName },
    { key: "compare", label: "Compare" },
  ];
  return (
    <div role="group" aria-label="Which version of the page" className="flex rounded-[6px] border-2 border-ink bg-white p-0.5">
      {modes.map((m) => (
        <button
          key={m.key}
          type="button"
          aria-pressed={mode === m.key}
          onClick={() => onMode(m.key)}
          className={cx(
            "press rounded-[3px] px-2.5 py-1.5 text-[13px] font-bold sm:px-3",
            mode === m.key ? "bg-ink text-paper" : "text-ink-soft hover:bg-paper-deep hover:text-ink",
          )}
        >
          {m.label}
        </button>
      ))}
    </div>
  );
}

function ZoomControls({ zoom, onZoom }: { zoom: number; onZoom: (z: number) => void }) {
  const btn = "press flex h-8 w-8 items-center justify-center rounded-[3px] font-mono text-base font-bold text-ink enabled:hover:bg-paper-deep disabled:opacity-30";
  return (
    <div role="group" aria-label="Zoom" className="flex items-center rounded-[6px] border-2 border-ink bg-white p-0.5">
      <button type="button" className={btn} onClick={() => onZoom(zoom - 1)} disabled={zoom <= 1} aria-label="Zoom out">−</button>
      <button type="button" className="press h-8 min-w-[3.25rem] rounded-[3px] px-1 font-mono text-xs font-semibold text-ink-soft hover:bg-paper-deep" onClick={() => onZoom(1)} aria-label="Fit page">
        {zoom === 1 ? "fit" : `${zoom}×`}
      </button>
      <button type="button" className={btn} onClick={() => onZoom(zoom + 1)} disabled={zoom >= MAX_ZOOM} aria-label="Zoom in">+</button>
    </div>
  );
}

function Layers({ page, mode, split }: { page: Page; mode: Mode; split: number }) {
  const art = asset(page.artwork);
  const alt = `${page.episode_title}, page ${page.page_num}`;
  // An SVG loaded through <img> cannot fetch its own <image href>, so the artwork is drawn underneath and the lettering layer on top.
  const lettered = (variant: VariantKey, style?: CSSProperties) => (
    <div className="absolute inset-0" style={style}>
      <img src={art} alt="" draggable={false} className="absolute inset-0 h-full w-full select-none" />
      <img src={asset(page.variants[variant].svg)} alt={`${alt}, ${variant} lettering`} draggable={false} className="absolute inset-0 h-full w-full select-none" />
    </div>
  );
  if (mode === "original") {
    return <img src={asset(page.original_korean)} alt={`${alt}, original Korean lettering`} draggable={false} className="absolute inset-0 h-full w-full select-none" />;
  }
  if (mode === "compare") {
    return (
      <>
        {lettered("trained")}
        {lettered("base", { clipPath: `inset(0 ${100 - split * 100}% 0 0)` })}
      </>
    );
  }
  return lettered(mode);
}

function Stage({
  page,
  mode,
  selectedId,
  onSelect,
  zoom,
  setZoom,
  focus,
  setFocus,
}: {
  page: Page;
  mode: Mode;
  selectedId: string;
  onSelect: (id: string) => void;
  zoom: number;
  setZoom: (z: number) => void;
  focus: [number, number];
  setFocus: (f: [number, number]) => void;
}) {
  const [w, h] = page.page_size;
  const viewport = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; y: number; f: [number, number]; moved: boolean; kind: "pan" | "split" } | null>(null);
  const [dragging, setDragging] = useState(false);
  const [split, setSplit] = useState(0.5);

  useEffect(() => setSplit(0.5), [page.scene_id]);

  const tx = clamp(0.5 - focus[0] * zoom, 1 - zoom, 0);
  const ty = clamp(0.5 - focus[1] * zoom, 1 - zoom, 0);
  const splitScreenX = tx + split * zoom;

  const onPointerDown = (e: ReactPointerEvent<HTMLDivElement>, kind: "pan" | "split") => {
    if (e.button !== 0) return;
    if (kind === "pan" && zoom === 1) return;
    drag.current = { x: e.clientX, y: e.clientY, f: focus, moved: false, kind };
    // Capture only the divider right away; the page is captured once a pan starts, so plain clicks still reach the balloons.
    if (kind === "split") {
      e.currentTarget.setPointerCapture(e.pointerId);
      e.stopPropagation();
    }
  };
  const onPointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    const d = drag.current;
    const rect = viewport.current?.getBoundingClientRect();
    if (!d || !rect) return;
    const dx = e.clientX - d.x;
    const dy = e.clientY - d.y;
    if (!d.moved && Math.hypot(dx, dy) > 5) {
      d.moved = true;
      setDragging(true);
      if (d.kind === "pan") viewport.current?.setPointerCapture(e.pointerId);
    }
    if (!d.moved) return;
    if (d.kind === "split") {
      setSplit(clamp(((e.clientX - rect.left) / rect.width - tx) / zoom, 0, 1));
    } else {
      setFocus([clamp(d.f[0] - dx / (rect.width * zoom), 0, 1), clamp(d.f[1] - dy / (rect.height * zoom), 0, 1)]);
    }
  };
  const onPointerUp = () => {
    // Leave `moved` readable for the click that follows a drag, then clear.
    window.setTimeout(() => (drag.current = null), 0);
    setDragging(false);
  };
  const wasDrag = () => drag.current?.moved === true;

  const onDoubleClick = (e: ReactMouseEvent<HTMLDivElement>) => {
    const rect = viewport.current?.getBoundingClientRect();
    if (!rect) return;
    if (zoom > 1) {
      setZoom(1);
      return;
    }
    setFocus([(e.clientX - rect.left) / rect.width, (e.clientY - rect.top) / rect.height]);
    setZoom(2);
  };

  const onSplitKey = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? 0.1 : 0.03;
    if (e.key === "ArrowLeft") setSplit((s) => clamp(s - step, 0, 1));
    else if (e.key === "ArrowRight") setSplit((s) => clamp(s + step, 0, 1));
    else if (e.key === "Home") setSplit(0);
    else if (e.key === "End") setSplit(1);
    else return;
    e.preventDefault();
  };

  const ids = page.source_bubbles.map((b) => b.id);

  return (
    <div
      ref={viewport}
      className={cx("relative mx-auto w-full overflow-hidden bg-paper-deep", zoom > 1 ? cx("touch-none", dragging ? "cursor-grabbing" : "cursor-grab") : "touch-manipulation")}
      style={{ aspectRatio: `${w} / ${h}`, maxWidth: `max(300px, calc((100svh - 190px) * ${w / h}))` }}
      onPointerDown={(e) => onPointerDown(e, "pan")}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerUp}
      onDoubleClick={onDoubleClick}
    >
      <div
        className="absolute inset-0 origin-top-left"
        style={{
          transform: `translate(${tx * 100}%, ${ty * 100}%) scale(${zoom})`,
          transition: dragging ? "none" : "transform 240ms var(--ease-out)",
        }}
      >
        <Layers page={page} mode={mode} split={split} />
        {mode === "original"
          ? null
          : ids.map((id) => {
          const box = boxFor(page, mode, id);
          if (!box) return null;
          const [x, y, bw, bh] = box;
          const selected = id === selectedId;
          return (
            <button
              key={id}
              type="button"
              aria-label={`Inspect bubble ${id}`}
              aria-pressed={selected}
              onClick={(e) => {
                e.stopPropagation();
                if (!wasDrag()) onSelect(id);
              }}
              onDoubleClick={(e) => e.stopPropagation()}
              className={cx(
                "absolute rounded-[40%] outline-none transition-[box-shadow,background-color] duration-150",
                selected
                  ? "z-10 bg-caption/20 shadow-[0_0_0_3px_#ffe066,0_0_0_5px_#16151a]"
                  : "hover:bg-caption/15 hover:shadow-[0_0_0_2px_#16151a] focus-visible:shadow-[0_0_0_3px_#e4572e]",
              )}
              style={{ left: `${(x / w) * 100}%`, top: `${(y / h) * 100}%`, width: `${(bw / w) * 100}%`, height: `${(bh / h) * 100}%` }}
            />
          );
        })}
      </div>

      {mode === "compare" ? (
        <div
          role="slider"
          tabIndex={0}
          aria-label="Base and trained divider"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(split * 100)}
          aria-valuetext={`${Math.round(split * 100)}% base`}
          onKeyDown={onSplitKey}
          onPointerDown={(e) => onPointerDown(e, "split")}
          className="group absolute inset-y-0 z-20 flex w-11 -translate-x-1/2 cursor-ew-resize touch-none justify-center"
          style={{ left: `${clamp(splitScreenX, 0, 1) * 100}%` }}
        >
          <span className="h-full w-[3px] bg-ink shadow-[0_0_0_1.5px_#ffe066]" />
          <span className="absolute top-1/2 flex h-9 w-9 -translate-y-1/2 items-center justify-center rounded-full border-2 border-ink bg-caption font-mono text-xs font-bold text-ink shadow-panel-sm group-focus-visible:ring-2 group-focus-visible:ring-accent group-focus-visible:ring-offset-2">
            ⇆
          </span>
        </div>
      ) : null}
      {mode === "compare" ? (
        <>
          <span className="caption pointer-events-none absolute bottom-2 left-2 z-10">Base</span>
          <span className="caption pointer-events-none absolute bottom-2 right-2 z-10">{DISPLAY_NAME}</span>
        </>
      ) : null}
    </div>
  );
}

/* ---------------------------------------------------------------------------------------------- inspector */

function BudgetMeter({ length, budget, status }: { length: number; budget: number; status: FitStatus }) {
  const scale = Math.max(budget * 1.5, length, 1);
  return (
    <div className="mt-2">
      <div className="relative h-2 rounded-full bg-ink/10">
        <div className={cx("absolute inset-y-0 left-0 rounded-full", statusColor[status])} style={{ width: `${(length / scale) * 100}%` }} />
        <div className="absolute -top-1 bottom-[-4px] w-[2px] bg-ink" style={{ left: `${(budget / scale) * 100}%` }} title={`limit ${budget}`} />
      </div>
      <p className="mt-1 font-mono text-[11px] text-ink-mute">
        {length}/{budget} characters{length > budget ? ` · ${length - budget} over` : ""}
      </p>
    </div>
  );
}

function OutputBlock({ who, tone, out, page }: { who: string; tone: "base" | "trained"; out: PlacedBubble | undefined; page: Page }) {
  const status: FitStatus = out?.status ?? "missing";
  const text = out?.text_en?.trim();
  const noAnswer = tone === "base" && !baseAnswered(page);
  return (
    <div className="border-t-2 border-dashed border-ink/15 pt-3">
      <div className="mb-1 flex items-center justify-between gap-2">
        <p className={cx("text-[11px] font-bold uppercase tracking-[0.14em]", tone === "base" ? "text-ink-mute" : "text-ink")}>{who}</p>
        <span className="flex items-center gap-1.5 text-[11px] font-semibold text-ink-soft">
          <span className={cx("h-2 w-2 rounded-full", statusColor[status])} />
          {statusText[status]}
        </span>
      </div>
      {text ? (
        <>
          <p className="font-comic text-[17px] font-bold leading-6 text-ink">{text}</p>
          {out ? <BudgetMeter length={out.length} budget={out.char_budget} status={status} /> : null}
        </>
      ) : (
        <p className="rounded-[4px] border-2 border-dashed border-miss/60 bg-miss/5 px-2 py-1.5 text-[13px] leading-5 text-ink-soft">
          {noAnswer ? "Blank. The model returned no final answer for this page on this run, so the bubble stays empty." : "Blank. The answer had no line for this bubble."}
        </p>
      )}
    </div>
  );
}

function Inspector({ page, source, trainedName }: { page: Page; source: SourceBubble; trainedName: string }) {
  const speaker = page.characters.find((c) => c.id === source.speaker);
  const trained = outputFor(page, "trained", source.id);
  return (
    <aside className="panel overflow-hidden" aria-live="polite">
      <div className="flex items-center justify-between gap-3 border-b-2 border-ink bg-ink px-4 py-2.5 text-paper">
        <p className="font-mono text-sm font-semibold">
          {source.id} <span className="text-paper/50">· {source.kind === "sfx" ? "sound effect" : "speech"}</span>
        </p>
        <p className="truncate text-xs text-paper/70">
          {speaker ? speaker.name_en : null}
          {speaker && source.honorific_level ? " · " : null}
          {source.honorific_level ?? null}
        </p>
      </div>
      <div className="space-y-3 p-4">
        <div>
          <p className="mb-1 text-[11px] font-bold uppercase tracking-[0.14em] text-ink-mute">Korean source</p>
          <p className="korean text-lg font-bold leading-7 text-ink">{source.text_src}</p>
          <p className="mt-1 font-mono text-[11px] text-ink-mute">
            limit {source.char_budget} characters{trained?.lines.length ? ` · lettered as ${trained.lines.length} line${trained.lines.length > 1 ? "s" : ""}` : ""}
          </p>
        </div>
        <OutputBlock who="Base Qwen3-4B" tone="base" out={outputFor(page, "base", source.id)} page={page} />
        <OutputBlock who={trainedName} tone="trained" out={trained} page={page} />
        <div className="rounded-[4px] bg-teal/10 px-3 py-2">
          <p className="mb-0.5 text-[11px] font-bold uppercase tracking-[0.14em] text-teal">Official English reference</p>
          <p className="font-comic text-[15px] font-bold leading-5 text-ink">{source.reference_en ?? "No reference for this bubble."}</p>
        </div>
      </div>
    </aside>
  );
}

function BubbleStrip({ page, selectedId, onSelect }: { page: Page; selectedId: string; onSelect: (id: string) => void }) {
  const ref = useRef<HTMLDivElement>(null);
  const [moreLeft, setMoreLeft] = useState(false);
  const [moreRight, setMoreRight] = useState(false);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const update = () => {
      setMoreLeft(el.scrollLeft > 4);
      setMoreRight(el.scrollLeft + el.clientWidth < el.scrollWidth - 4);
    };
    const onWheel = (e: WheelEvent) => {
      if (Math.abs(e.deltaY) <= Math.abs(e.deltaX)) return;
      const next = clamp(el.scrollLeft + e.deltaY, 0, el.scrollWidth - el.clientWidth);
      if (next !== el.scrollLeft) {
        e.preventDefault();
        el.scrollLeft = next;
      }
    };
    update();
    el.addEventListener("wheel", onWheel, { passive: false });
    el.addEventListener("scroll", update, { passive: true });
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => {
      el.removeEventListener("wheel", onWheel);
      el.removeEventListener("scroll", update);
      ro.disconnect();
    };
  }, [page.scene_id]);

  useEffect(() => {
    const el = ref.current;
    const chip = el?.querySelector<HTMLElement>(`[data-bubble="${selectedId}"]`);
    if (!el || !chip) return;
    const c = chip.getBoundingClientRect();
    const s = el.getBoundingClientRect();
    const dx = c.left < s.left ? c.left - s.left - 8 : c.right > s.right ? c.right - s.right + 8 : 0;
    if (dx) {
      const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      el.scrollBy({ left: dx, behavior: reduce ? "auto" : "smooth" });
    }
  }, [selectedId, page.scene_id]);

  const nudge = (dir: 1 | -1) => {
    const el = ref.current;
    if (!el) return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    el.scrollBy({ left: dir * Math.round(el.clientWidth * 0.7), behavior: reduce ? "auto" : "smooth" });
  };

  return (
    <div className="relative border-t-2 border-ink bg-white">
      <div
        ref={ref}
        className={cx(
          "no-scrollbar flex gap-1 overflow-x-auto p-1.5",
          moreLeft && "[mask-image:linear-gradient(to_right,transparent,#000_8%,#000_100%)]",
          moreRight && "[mask-image:linear-gradient(to_right,#000_92%,transparent)]",
          moreLeft && moreRight && "[mask-image:linear-gradient(to_right,transparent,#000_8%,#000_92%,transparent)]",
        )}
        role="group"
        aria-label="Bubbles on this page"
      >
        {page.source_bubbles.map((b) => {
          const base = outputFor(page, "base", b.id)?.status ?? "missing";
          const trained = outputFor(page, "trained", b.id)?.status ?? "missing";
          const active = b.id === selectedId;
          return (
            <button
              key={b.id}
              type="button"
              data-bubble={b.id}
              onClick={() => onSelect(b.id)}
              aria-pressed={active}
              title={`base: ${statusText[base]} · ${DISPLAY_NAME}: ${statusText[trained]}`}
              className={cx(
                "press flex shrink-0 items-center gap-1.5 rounded-[4px] px-2 py-1 font-mono text-xs font-semibold",
                active ? "bg-ink text-paper" : "text-ink-soft hover:bg-paper-deep",
              )}
            >
            <span className="flex gap-0.5" aria-hidden>
              <span className={cx("h-2 w-2 rounded-full", statusColor[base])} />
              <span className={cx("h-2 w-2 rounded-full", statusColor[trained])} />
            </span>
            {b.id}
          </button>
          );
        })}
      </div>
      {moreLeft || moreRight ? (
        <>
          <button
            type="button"
            onClick={() => nudge(-1)}
            disabled={!moreLeft}
            aria-label="Show earlier bubbles"
            className="press absolute left-1 top-1/2 grid h-7 w-7 -translate-y-1/2 place-items-center rounded-[4px] border-2 border-ink bg-white font-display text-sm font-black text-ink shadow-[2px_2px_0_rgba(26,23,20,0.25)] disabled:opacity-0"
          >
            ‹
          </button>
          <button
            type="button"
            onClick={() => nudge(1)}
            disabled={!moreRight}
            aria-label="Show more bubbles"
            className="press absolute right-1 top-1/2 grid h-7 w-7 -translate-y-1/2 place-items-center rounded-[4px] border-2 border-ink bg-white font-display text-sm font-black text-ink shadow-[2px_2px_0_rgba(26,23,20,0.25)] disabled:opacity-0"
          >
            ›
          </button>
        </>
      ) : null}
    </div>
  );
}

/* ---------------------------------------------------------------------------------------------- tab */

function ProvenanceLine({ page, mode, trainedName }: { page: Page; mode: Mode; trainedName: string }) {
  const seed = page.seed ? `run ${page.seed}` : "saved run";
  const s = page.variants;
  const n = page.source_bubbles.length;
  if (mode === "original") {
    return (
      <>
        <span className="caption">Original</span>
        <span>
          Korean lettering from Pepper&amp;Carrot. The model never sees this image, only the extracted text. Bubble markers are hidden here: the
          Korean scan uses a different page layout, so the saved bubble boxes would land in the wrong spots. The strip below still inspects every bubble.
        </span>
      </>
    );
  }
  const parts: Array<[string, VariantKey]> = mode === "compare" ? [["Base", "base"], [trainedName, "trained"]] : [[mode === "base" ? "Base" : trainedName, mode]];
  return (
    <>
      <span className="caption">Saved output · {seed}</span>
      <span>
        {parts.map(([label, v], i) => (
          <span key={v}>
            {i ? " · " : ""}
            {label} fits <b className="text-ink">{s[v].summary.fit}/{n}</b>
          </span>
        ))}
        . Typeset from the evaluation&apos;s saved answers by a fixed lettering script.
      </span>
    </>
  );
}

export function ShowcaseTab({ pages, meta }: { pages: Page[]; meta: BundleMeta }) {
  const shortName = DISPLAY_NAME;
  const [pageId, setPageId] = useState(pages[0]?.scene_id ?? "");
  const page = useMemo(() => pages.find((p) => p.scene_id === pageId) ?? pages[0], [pageId, pages]);
  const [mode, setMode] = useState<Mode>("trained");
  const [selectedId, setSelectedId] = useState(page?.source_bubbles[0]?.id ?? "");
  const [zoom, setZoomRaw] = useState(1);
  const [focus, setFocus] = useState<[number, number]>([0.5, 0.5]);

  useEffect(() => {
    setSelectedId(page?.source_bubbles[0]?.id ?? "");
    setZoomRaw(1);
    setFocus([0.5, 0.5]);
  }, [page?.scene_id, page?.source_bubbles]);

  const focusOn = useCallback(
    (id: string) => {
      if (!page) return;
      const box = boxFor(page, mode, id);
      if (!box) return;
      const [w, h] = page.page_size;
      setFocus([(box[0] + box[2] / 2) / w, (box[1] + box[3] / 2) / h]);
    },
    [page, mode],
  );

  const select = (id: string) => {
    setSelectedId(id);
    if (zoom > 1) focusOn(id);
  };
  const setZoom = (z: number) => {
    const next = clamp(z, 1, MAX_ZOOM);
    if (next > 1 && zoom === 1 && selectedId) focusOn(selectedId);
    setZoomRaw(next);
  };

  if (!page) return <div className="panel p-8 text-ink-soft">No pages are present in the demo bundle.</div>;

  const source = page.source_bubbles.find((b) => b.id === selectedId) ?? page.source_bubbles[0];
  if (!source) return <div className="panel p-8 text-ink-soft">This page has no bubbles in the demo bundle.</div>;
  const blankBase = pages.filter((p) => !baseAnswered(p)).length;
  const held = meta.metrics.eval_sets.find((e) => e.key === "held_out");

  return (
    <section aria-label="Held-out pages">
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1fr)_380px] lg:items-start xl:gap-6">
        <div className="min-w-0">
          <div className="mx-auto w-full" style={{ maxWidth: `max(320px, calc((100svh - 190px) * ${page.page_size[0] / page.page_size[1]}))` }}>
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <ModeSwitch mode={mode} onMode={setMode} trainedName={shortName} />
              <ZoomControls zoom={zoom} onZoom={setZoom} />
            </div>
            <div className="panel halftone overflow-hidden bg-paper-deep">
              <Stage page={page} mode={mode} selectedId={source.id} onSelect={select} zoom={zoom} setZoom={setZoom} focus={focus} setFocus={setFocus} />
              <BubbleStrip page={page} selectedId={source.id} onSelect={select} />
            </div>
            <p className="mt-2 flex flex-wrap items-center gap-x-2 gap-y-1 text-[13px] leading-5 text-ink-soft">
              <ProvenanceLine page={page} mode={mode} trainedName={shortName} />
            </p>
            <p className="mt-1 hidden font-mono text-[11px] text-ink-mute sm:block">Double-click to zoom · drag to pan · click a bubble to inspect it</p>
          </div>
        </div>

        <div className="min-w-0 space-y-3 lg:sticky lg:top-[calc(var(--nav-h)+12px)]">
          <PagePicker pages={pages} current={page.scene_id} onPick={setPageId} />
          <Inspector page={page} source={source} trainedName={shortName} />
          {blankBase ? (
            <p className="rounded-[4px] border-l-4 border-miss bg-white px-3 py-2 text-[12.5px] leading-5 text-ink-soft">
              <b className="text-ink">Selected examples.</b> These {pages.length} pages were picked for the demo. On {blankBase === pages.length ? "all of them" : `${blankBase} of them`} the base
              model returned no final answer on this saved run, so its bubbles are blank. That is a real recorded failure, though worse than the
              untrained model&apos;s average. See{" "}
              <a href="#results" className="font-semibold text-ink underline decoration-2 underline-offset-2">Results</a> for scores across {held ? `all ${held.n_scenes}` : "all"} unseen scenes{held?.seeds ? ` (${held.seeds.length} runs each)` : ""}.
            </p>
          ) : null}
          <div className="flex flex-wrap gap-x-3 gap-y-1 px-1 text-[11px] text-ink-mute">
            <span className="flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-fit" />fits the limit</span>
            <span className="flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-over" />too long</span>
            <span className="flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-miss" />no line</span>
            <span>Dots under each bubble: left = Base, right = {DISPLAY_NAME}.</span>
          </div>
        </div>
      </div>
    </section>
  );
}
