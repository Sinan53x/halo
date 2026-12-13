import { useCallback, useEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { createPortal } from "react-dom";
import type { EpisodeLedgerTerm, EpisodePage, EpisodeReaderBundle, EpisodeUnit, EpisodeUnitOutput, VariantKey } from "../types";
import { asset } from "../useBundle";
import { cx, FitPill, TonePill } from "./ui";

type LoadState = { status: "loading" } | { status: "error"; message: string } | { status: "ready"; episode: EpisodeReaderBundle };

const EPISODE_JSON = "episode_ep37/episode.json";

function useEpisode(): LoadState {
  const [state, setState] = useState<LoadState>({ status: "loading" });
  useEffect(() => {
    let alive = true;
    fetch(asset(EPISODE_JSON))
      .then((r) => {
        if (!r.ok) throw new Error(`${EPISODE_JSON}: HTTP ${r.status}`);
        return r.json() as Promise<EpisodeReaderBundle>;
      })
      .then((episode) => alive && setState({ status: "ready", episode }))
      .catch((e: unknown) => alive && setState({ status: "error", message: e instanceof Error ? e.message : String(e) }));
    return () => {
      alive = false;
    };
  }, []);
  return state;
}

function ratioTone(hits: number, total: number): "good" | "bad" | "warn" | "neutral" {
  if (total === 0) return "neutral";
  if (hits === total) return "good";
  return hits === 0 ? "bad" : "warn";
}

const toneText = { good: "text-fit-ink", bad: "text-over-ink", warn: "text-miss-ink", neutral: "text-ink-mute" } as const;
const toneCell = {
  good: "border-fit/30 bg-fit/10 text-fit-ink",
  bad: "border-over/30 bg-over/10 text-over-ink",
  warn: "border-miss/30 bg-miss/10 text-miss-ink",
  neutral: "border-ink/10 bg-ink/5 text-ink-mute",
} as const;

function Highlight({ text, terms }: { text: string; terms: string[] }) {
  if (!terms.length) return <>{text}</>;
  const parts: ReactNode[] = [];
  let rest = text;
  let key = 0;
  while (rest) {
    let at = -1;
    let term = "";
    for (const t of terms) {
      const i = rest.indexOf(t);
      if (i !== -1 && (at === -1 || i < at)) {
        at = i;
        term = t;
      }
    }
    if (at === -1) {
      parts.push(rest);
      break;
    }
    if (at > 0) parts.push(rest.slice(0, at));
    parts.push(<mark key={key++} className="rounded bg-gold/35 px-0.5 text-ink">{term}</mark>);
    rest = rest.slice(at + term.length);
  }
  return <>{parts}</>;
}

/* ------------------------------------------------------------------------------------------------------------ */

function ScoreRow({ label, base, trained, total, hint }: { label: string; base: number; trained: number; total: number; hint: string }) {
  return (
    <div className="grid grid-cols-[minmax(0,1fr)_auto_auto] items-center gap-x-4 border-t border-ink/10 py-2.5 first:border-t-0">
      <div className="min-w-0">
        <p className="text-sm font-semibold text-ink">{label}</p>
        <p className="text-xs text-ink-mute">{hint}</p>
      </div>
      <p className={cx("w-16 text-right font-display text-xl font-black tabular-nums", toneText[ratioTone(base, total)])}>
        {base}<span className="text-sm text-ink-mute">/{total}</span>
      </p>
      <p className={cx("w-16 text-right font-display text-xl font-black tabular-nums", toneText[ratioTone(trained, total)])}>
        {trained}<span className="text-sm text-ink-mute">/{total}</span>
      </p>
    </div>
  );
}

function EpisodeHeader({ episode }: { episode: EpisodeReaderBundle }) {
  const s = episode.stats;
  return (
    <div className="card mb-5 overflow-hidden">
      <div className="h-1.5 border-b-2 border-ink bg-caption" />
      <div className="grid gap-6 p-5 lg:grid-cols-[minmax(0,1fr)_420px] lg:p-6">
        <div>
          <div className="mb-3 flex flex-wrap gap-2">
            <TonePill tone="accent">unseen test episode</TonePill>
            <TonePill tone="neutral">run (seed {episode.seed})</TonePill>
            <TonePill tone="neutral">{s.pages} consecutive pages</TonePill>
            <TonePill tone="good">{episode.license.replace("CC-BY-", "CC BY ")}</TonePill>
          </div>
          <h3 className="font-serif text-2xl font-black leading-tight text-ink">About this episode</h3>
          <p className="mt-1 font-mono text-xs uppercase tracking-[0.16em] text-ink-mute">
            Korean → English · {s.pages} consecutive unseen test pages · run {episode.seed}
          </p>
          <p className="mt-4 max-w-2xl text-sm leading-6 text-ink-soft">{episode.held_out_note}</p>
          <div className="mt-4 grid grid-cols-3 gap-2 sm:max-w-md">
            {[
              [s.bubbles, "bubbles"],
              [s.sfx, "sound effects"],
              [s.glossary_terms_tracked, "locked terms"],
            ].map(([value, label]) => (
              <div key={label} className="rounded-xl border border-ink/10 bg-paper/60 px-3 py-2">
                <p className="font-display text-2xl font-black tabular-nums text-ink">{value}</p>
                <p className="text-[11px] font-semibold uppercase tracking-wide text-ink-mute">{label}</p>
              </div>
            ))}
          </div>
          <p className="mt-4 text-xs leading-5 text-ink-mute">
            Artwork and Korean lettering: {episode.attribution}. Korean translation by {episode.translators.join(", ")}. Re-lettered by the same
            fixed lettering script used for every render on this site; the English lines come verbatim from the models' saved answers in{" "}
            <span className="font-mono">{episode.models.base.report}</span> and <span className="font-mono">{episode.models.trained.report}</span>.
          </p>
        </div>
        <div className="rounded-2xl border border-ink/10 bg-paper/50 p-4">
          <div className="grid grid-cols-[minmax(0,1fr)_auto_auto] gap-x-4 pb-2">
            <p className="label">Episode scorecard</p>
            <p className="label w-16 text-right text-over-ink">Base</p>
            <p className="label w-16 text-right text-fit-ink">ComicLoc-4B</p>
          </div>
          <ScoreRow label="Units that fit" base={s.base.fit} trained={s.trained.fit} total={s.units} hint="bubbles and sound effects that fit the space, no text left untranslated" />
          <ScoreRow label="Valid pages" base={s.base.valid_pages} trained={s.trained.valid_pages} total={s.pages} hint="the model's answer passes all format and completeness checks" />
          <ScoreRow label="Answered pages" base={s.base.answered_pages} trained={s.trained.answered_pages} total={s.pages} hint="the model produced an answer at all" />
          <ScoreRow
            label="Locked-term hits"
            base={s.base.glossary_hits}
            trained={s.trained.glossary_hits}
            total={s.glossary_occurrences}
            hint="a locked name or term in the Korean kept its required English form"
          />
          <p className="mt-2 text-[11px] leading-4 text-ink-mute">
            Base: {episode.models.base.label}. ComicLoc-4B: {episode.models.trained.label}.
          </p>
        </div>
      </div>
    </div>
  );
}

function PageStrip({ pages, index, onSelect }: { pages: EpisodePage[]; index: number; onSelect: (i: number) => void }) {
  return (
    <div className="mb-4 flex flex-col gap-3 rounded-2xl border border-ink/10 bg-white p-2 shadow-sm sm:flex-row sm:items-stretch">
      <div className="grid flex-1 grid-cols-4 gap-1.5 md:grid-cols-8">
        {pages.map((p, i) => {
          const units = p.n_bubbles + p.n_sfx;
          const active = i === index;
          return (
            <button
              key={p.scene_id}
              type="button"
              onClick={() => onSelect(i)}
              aria-pressed={active}
              aria-label={`Page ${p.page_num}: base fit ${p.variants.base.fit} of ${units}, trained fit ${p.variants.trained.fit} of ${units}`}
              className={cx(
                "press rounded-xl border px-2 py-2 text-left",
                active ? "border-ink bg-ink text-paper shadow-[3px_3px_0_rgba(26,23,20,0.18)]" : "border-ink/10 bg-paper/40 text-ink hover:border-ink/30 hover:bg-paper-deep",
              )}
            >
              <span className="block font-display text-base font-black leading-5">Page {p.page_num}</span>
              <span className="mt-1 flex flex-wrap gap-x-2 font-mono text-[11px] font-semibold tabular-nums">
                <span className={active ? "text-paper/60" : "text-ink-mute"}>B {p.variants.base.fit}/{units}</span>
                <span className={active ? "text-[#6fe0a1]" : "text-fit"}>T {p.variants.trained.fit}/{units}</span>
              </span>
            </button>
          );
        })}
      </div>
      <p className="self-end px-1 font-mono text-[10px] leading-4 text-ink-mute sm:self-center sm:px-2">
        units that fit: B = Base, T = ComicLoc-4B
      </p>
      <div className="flex items-center gap-1.5 sm:flex-col sm:justify-center">
        <button
          type="button"
          onClick={() => onSelect(index - 1)}
          disabled={index === 0}
          className="press flex-1 rounded-xl border border-ink/10 bg-white px-4 py-2 text-sm font-semibold text-ink enabled:hover:bg-paper-deep disabled:opacity-35 sm:w-24"
        >
          ← Prev
        </button>
        <button
          type="button"
          onClick={() => onSelect(index + 1)}
          disabled={index === pages.length - 1}
          className="press flex-1 rounded-xl border border-ink/10 bg-white px-4 py-2 text-sm font-semibold text-ink enabled:hover:bg-paper-deep disabled:opacity-35 sm:w-24"
        >
          Next →
        </button>
      </div>
    </div>
  );
}

function verdict(v: { json_valid: boolean; answered: boolean; parse_errors: string[] }): string {
  if (!v.answered) return "no answer emitted";
  if (!v.json_valid) return `rejected: ${v.parse_errors.join(", ").replace(/_/g, " ")}`;
  return "valid";
}

type Half = "both" | "base" | "trained";

// The side-by-side sheet is two pages with a 16px gutter: base on the left, trained on the right.
const GUTTER = 16;

function halfStyle(half: Half, w: number): { aspect: number; img: CSSProperties } {
  if (half === "both") return { aspect: 0, img: { inset: 0, width: "100%", height: "100%" } };
  const pw = (w - GUTTER) / 2;
  const scale = w / pw;
  const left = half === "base" ? 0 : -((pw + GUTTER) / pw) * 100;
  return { aspect: pw, img: { top: 0, left: `${left}%`, width: `${scale * 100}%`, height: "100%" } };
}

function Lightbox({ src, alt, onClose }: { src: string; alt: string; onClose: () => void }) {
  const closeRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    const prev = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const root = document.getElementById("root");
    root?.setAttribute("inert", "");
    return () => {
      window.removeEventListener("keydown", onKey);
      document.body.style.overflow = prev;
      root?.removeAttribute("inert");
      previous?.focus();
    };
  }, [onClose]);
  return createPortal(
    <div role="dialog" aria-modal="true" aria-label={alt} className="fixed inset-0 z-[60] overflow-auto bg-ink/95" onClick={onClose}>
      <button ref={closeRef} type="button" onClick={onClose} className="press fixed right-3 top-3 z-10 rounded-[4px] border-2 border-paper bg-ink px-3 py-1.5 text-sm font-bold text-paper">
        Close · Esc
      </button>
      <img src={src} alt={alt} className="mx-auto block w-full max-w-none sm:w-[1360px]" onClick={(e) => e.stopPropagation()} />
    </div>,
    document.body,
  );
}

function PageViewer({ page, total, labels }: { page: EpisodePage; total: number; labels: Record<VariantKey, string> }) {
  const [w, h] = page.side_by_side.size;
  const units = page.n_bubbles + page.n_sfx;
  const b = page.variants.base;
  const t = page.variants.trained;
  const [half, setHalf] = useState<Half>(() => (typeof window !== "undefined" && window.matchMedia("(max-width: 640px)").matches ? "trained" : "both"));
  const [zoomed, setZoomed] = useState(false);
  const crop = halfStyle(half, w);
  const src = asset(page.side_by_side.jpg);
  const alt = `Episode page ${page.page_num}: base re-lettering on the left, trained re-lettering on the right`;
  const halves: Array<[Half, string]> = [["both", "Side by side"], ["base", "Base"], ["trained", "Trained"]];
  return (
    <div className="panel overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b-2 border-ink bg-white px-2 py-1.5">
        <div role="group" aria-label="Which half to show" className="flex rounded-[4px] bg-paper-deep p-0.5">
          {halves.map(([key, label]) => (
            <button
              key={key}
              type="button"
              aria-pressed={half === key}
              onClick={() => setHalf(key)}
              className={cx("press rounded-[3px] px-2.5 py-1 text-[13px] font-bold", half === key ? "bg-ink text-paper" : "text-ink-soft hover:text-ink")}
            >
              {label}
            </button>
          ))}
        </div>
        <button type="button" onClick={() => setZoomed(true)} className="press rounded-[4px] px-2 py-1 text-[13px] font-bold text-ink underline decoration-2 underline-offset-4 hover:bg-paper-deep">
          Full size ⤢
        </button>
      </div>
      <button
        type="button"
        onClick={() => setZoomed(true)}
        aria-label={`Open page ${page.page_num} at full size`}
        className="relative mx-auto block w-full cursor-zoom-in overflow-hidden bg-paper-deep"
        style={{
          aspectRatio: `${half === "both" ? w : crop.aspect} / ${h}`,
          maxWidth: half === "both" ? undefined : `calc((100svh - 160px) * ${crop.aspect / h})`,
        }}
      >
        <img key={page.scene_id} src={src} alt={alt} className="absolute max-w-none" style={crop.img} />
      </button>
      <div className="grid gap-1 border-t-2 border-ink bg-ink px-3 py-2 text-paper sm:grid-cols-[auto_minmax(0,1fr)_minmax(0,1fr)] sm:items-center sm:gap-4">
        <p className="font-mono text-xs uppercase tracking-[0.14em] text-paper/70">
          page {page.page_num}/{total}
        </p>
        <p className="text-xs text-paper/80">
          <span className="font-bold text-[#ff8a95]">{labels.base}</span> fits {b.fit}/{units} · {verdict(b)}
        </p>
        <p className="text-xs text-paper/80">
          <span className="font-bold text-[#6fe0a1]">{labels.trained}</span> fits {t.fit}/{units} · {verdict(t)}
        </p>
      </div>
      {zoomed ? <Lightbox src={src} alt={alt} onClose={() => setZoomed(false)} /> : null}
    </div>
  );
}

function OutputCell({ out }: { out: EpisodeUnitOutput }) {
  return (
    <div className="min-w-0">
      {out.text_en ? (
        <p className="font-comic text-[15px] font-bold leading-5 text-ink">{out.text_en}</p>
      ) : (
        <p className="text-sm italic text-ink-mute">no line</p>
      )}
      <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
        <FitPill status={out.status} />
        {out.status !== "missing" ? (
          <span className="font-mono text-[11px] text-ink-mute">
            {out.length} chars{out.overflow > 0 ? ` · ${out.overflow} over` : ""}
          </span>
        ) : null}
      </div>
    </div>
  );
}

function UnitRow({ unit, glossary }: { unit: EpisodeUnit; glossary: Record<string, string> }) {
  return (
    <div className="grid gap-3 border-t border-ink/10 px-4 py-3 first:border-t-0 md:grid-cols-[72px_minmax(0,1.1fr)_minmax(0,1fr)_minmax(0,1fr)_minmax(0,1fr)]">
      <div className="flex items-center gap-2 md:block">
        <p className="font-mono text-sm font-bold text-ink">{unit.id}</p>
        <p className="font-mono text-[11px] text-ink-mute">{unit.kind === "sfx" ? "sound effect" : unit.role ?? "bubble"}</p>
        <p className="font-mono text-[11px] text-ink-mute">limit {unit.char_budget} chars</p>
      </div>
      <div className="min-w-0">
        <p className="label mb-1 md:hidden">Korean</p>
        <p className="korean text-[15px] font-semibold leading-6 text-ink">
          <Highlight text={unit.text_src} terms={unit.terms} />
        </p>
        {unit.terms.length ? (
          <div className="mt-1 flex flex-wrap gap-1">
            {unit.terms.map((src) => (
              <span key={src} className="chip border border-gold/40 bg-gold/10 text-ink-soft">
                <span className="korean">{src}</span> → {glossary[src] ?? "?"}
              </span>
            ))}
          </div>
        ) : null}
      </div>
      <div className="min-w-0">
        <p className="label mb-1 text-over-ink md:hidden">Base</p>
        <OutputCell out={unit.base} />
      </div>
      <div className="min-w-0">
        <p className="label mb-1 text-fit-ink md:hidden">ComicLoc-4B</p>
        <OutputCell out={unit.trained} />
      </div>
      <div className="min-w-0">
        <p className="label mb-1 text-teal md:hidden">Official translation</p>
        <p className="font-comic text-[15px] font-bold leading-5 text-teal">{unit.reference_en ?? "—"}</p>
      </div>
    </div>
  );
}

function DialogueInspector({ page, open, onToggle }: { page: EpisodePage; open: boolean; onToggle: () => void }) {
  const glossary: Record<string, string> = { ...page.glossary_seed };
  for (const c of page.characters) if (!(c.name_src in glossary)) glossary[c.name_src] = c.name_en;
  const termUnits = page.units.filter((u) => u.terms.length).length;
  return (
    <div className="card mt-5 overflow-hidden">
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={open}
        className="flex w-full flex-wrap items-center justify-between gap-3 p-4 text-left transition-colors hover:bg-paper/50"
      >
        <div>
          <p className="label">Dialogue &amp; Glossary Inspector · page {page.page_num}</p>
          <h3 className="font-display text-2xl font-black text-ink">
            {page.n_bubbles} bubbles{page.n_sfx ? ` + ${page.n_sfx} SFX` : ""}, line by line
          </h3>
        </div>
        <div className="flex items-center gap-2">
          {termUnits ? <TonePill tone="accent">{termUnits} with locked terms</TonePill> : null}
          <span className="chip border border-ink/10 bg-ink/5 text-ink-soft">{open ? "Hide" : "Show"}</span>
        </div>
      </button>
      {open ? (
        <div className="border-t border-ink/10">
          <div className="hidden grid-cols-[72px_minmax(0,1.1fr)_minmax(0,1fr)_minmax(0,1fr)_minmax(0,1fr)] gap-3 bg-paper-deep/60 px-4 py-2 md:grid">
            <p className="label">Unit</p>
            <p className="label">Korean source</p>
            <p className="label text-over-ink">Base output</p>
            <p className="label text-fit-ink">ComicLoc-4B output</p>
            <p className="label text-teal">Official translation</p>
          </div>
          {page.units.map((u) => (
            <UnitRow key={u.id} unit={u} glossary={glossary} />
          ))}
        </div>
      ) : null}
    </div>
  );
}

function LedgerCell({ term, pageNum, active, onJump }: { term: EpisodeLedgerTerm; pageNum: number; active: boolean; onJump: () => void }) {
  const entry = term.pages.find((p) => p.page_num === pageNum);
  if (!entry) {
    return <div className={cx("flex h-full items-center justify-center rounded-lg text-ink/20", active && "bg-ink/5")}>·</div>;
  }
  const n = entry.occurrences;
  const title = [
    `Page ${pageNum}: ${n}× ${term.src} (${entry.bubble_ids.join(", ")})`,
    `Base: ${entry.base_renderings.map((r) => r ?? "—").join(" | ")}`,
    `Trained: ${entry.trained_renderings.map((r) => r ?? "—").join(" | ")}`,
  ].join("\n");
  return (
    <button
      type="button"
      onClick={onJump}
      title={title}
      className={cx("press flex w-full flex-col gap-0.5 rounded-lg p-1 hover:bg-paper-deep", active && "bg-ink/5 ring-1 ring-ink/20")}
    >
      <span className={cx("rounded border px-1 font-mono text-[10px] font-bold tabular-nums", toneCell[ratioTone(entry.base_hits, n)])}>
        B {entry.base_hits}/{n}
      </span>
      <span className={cx("rounded border px-1 font-mono text-[10px] font-bold tabular-nums", toneCell[ratioTone(entry.trained_hits, n)])}>
        T {entry.trained_hits}/{n}
      </span>
    </button>
  );
}

const kindLabel = { character: "character", term: "world term", interjection: "interjection" } as const;

function ContinuityLedger({ episode, pageNum, onJump }: { episode: EpisodeReaderBundle; pageNum: number; onJump: (page: number) => void }) {
  const pageNums = episode.pages.map((p) => p.page_num);
  const grid = `minmax(150px,1.4fr) repeat(${pageNums.length}, minmax(44px,1fr)) minmax(86px,auto)`;
  return (
    <div className="card mt-5 overflow-hidden">
      <div className="border-b border-ink/10 p-4">
        <p className="label">Cross-Page Continuity Ledger</p>
        <h3 className="font-display text-2xl font-black text-ink">Does every name stay the same from page 1 to page {pageNums.length}?</h3>
        <p className="mt-2 max-w-3xl text-sm leading-6 text-ink-soft">
          Each row is a locked name or term from the episode. A cell counts the bubbles on that page whose Korean contains the term, and how many of
          them each model rendered with the required English form, the same rule the scoring checks. Click a cell to open that page; hover for the
          exact renderings.
        </p>
      </div>
      <div className="overflow-x-auto">
        <div className="min-w-[760px]">
          <div className="grid gap-1 bg-paper-deep/60 px-4 py-2" style={{ gridTemplateColumns: grid }}>
            <p className="label">Term</p>
            {pageNums.map((n) => (
              <p key={n} className={cx("label text-center", n === pageNum && "text-ink")}>
                P{n}
              </p>
            ))}
            <p className="label text-right">Episode</p>
          </div>
          {episode.ledger.map((term) => (
            <div
              key={term.src}
              className={cx("grid items-stretch gap-1 border-t border-ink/10 px-4 py-1.5", term.kind === "interjection" && "opacity-60")}
              style={{ gridTemplateColumns: grid }}
            >
              <div className="min-w-0 py-1">
                <p className="truncate text-sm font-bold text-ink">
                  {term.en} <span className="korean font-semibold text-ink-mute">{term.src}</span>
                </p>
                <p className="font-mono text-[10px] uppercase tracking-wide text-ink-mute">{kindLabel[term.kind]}</p>
              </div>
              {pageNums.map((n) => (
                <LedgerCell key={n} term={term} pageNum={n} active={n === pageNum} onJump={() => onJump(n)} />
              ))}
              <div className="flex flex-col items-end justify-center gap-0.5 font-mono text-[11px] font-bold tabular-nums">
                {term.occurrences ? (
                  <>
                    <span className={toneText[ratioTone(term.base_hits, term.occurrences)]}>B {term.base_hits}/{term.occurrences}</span>
                    <span className={toneText[ratioTone(term.trained_hits, term.occurrences)]}>T {term.trained_hits}/{term.occurrences}</span>
                  </>
                ) : (
                  <span className="text-right font-sans text-[10px] font-medium leading-3 text-ink-mute">cast only, never in a bubble</span>
                )}
              </div>
            </div>
          ))}
        </div>
      </div>
      <p className="border-t border-ink/10 px-4 py-3 text-xs leading-5 text-ink-mute">
        Locked-term totals (Base vs ComicLoc-4B): {episode.stats.base.glossary_hits}/{episode.stats.glossary_occurrences} vs{" "}
        {episode.stats.trained.glossary_hits}/{episode.stats.glossary_occurrences}. The 아 → Ah pair is shown faded and left out of the totals
        because it can match inside unrelated Korean words.
      </p>
    </div>
  );
}

/* ------------------------------------------------------------------------------------------------------------ */

function shortModel(label: string): string {
  const inner = /\(([^)]+)\)/.exec(label)?.[1];
  return (inner ?? label).replace(/^ComicLoc\s+/, "").replace(/-Instruct-\d+$/, "");
}

function roundOf(text: string | undefined): string | null {
  return text ? (/\bR(\d+)\b/i.exec(text)?.[1] ?? null) : null;
}

function ProvenanceBanner({ episode, championLabel }: { episode: EpisodeReaderBundle; championLabel?: string }) {
  const trained = episode.models.trained;
  const epRound = roundOf(trained.label) ?? roundOf(trained.report);
  const champRound = roundOf(championLabel);
  const champName = championLabel?.split(" · ")[0];
  const current = epRound !== null && champRound !== null && epRound === champRound;
  return (
    <div className={cx("mb-3 flex flex-wrap items-start gap-x-2 gap-y-1 rounded-[4px] border-l-4 bg-white px-3 py-2 text-[13px] leading-5 text-ink-soft", current ? "border-fit" : "border-miss")}>
      <span className="caption">Saved output · run {episode.seed}</span>
      {current ? (
        <span>
          Right half: <b className="text-ink">{shortModel(trained.label)}</b>, the model shown on every other page of this site. Left half: untrained base.
        </span>
      ) : (
        <span>
          <b className="text-ink">Historical render.</b> The right half is {shortModel(trained.label)}
          {epRound ? ` (Round ${epRound})` : ""}, an earlier checkpoint
          {champName ? `, not ${champName}` : ""}. Its numbers below belong to that checkpoint only.
        </span>
      )}
      <span className="basis-full font-mono text-[11px] text-ink-mute">
        {episode.models.base.report} · {trained.report}
      </span>
    </div>
  );
}

function Reader({ episode, championLabel }: { episode: EpisodeReaderBundle; championLabel?: string }) {
  const pages = episode.pages;
  const [index, setIndex] = useState(0);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const go = useCallback((i: number) => setIndex(Math.max(0, Math.min(pages.length - 1, i))), [pages.length]);
  const labels: Record<VariantKey, string> = { base: shortModel(episode.models.base.label), trained: shortModel(episode.models.trained.label) };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
      const el = e.target as HTMLElement | null;
      if (el && (el.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName))) return;
      if (document.querySelector('[role="dialog"]')) return;
      if (e.key === "ArrowLeft") setIndex((i) => Math.max(0, i - 1));
      else if (e.key === "ArrowRight") setIndex((i) => Math.min(pages.length - 1, i + 1));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [pages.length]);

  useEffect(() => {
    for (const p of [pages[index - 1], pages[index + 1]]) {
      if (p) new Image().src = asset(p.side_by_side.jpg);
    }
  }, [index, pages]);

  const page = pages[index];
  const jumpTo = (pageNum: number) => {
    const i = pages.findIndex((p) => p.page_num === pageNum);
    if (i !== -1) {
      go(i);
      setInspectorOpen(true);
      document.getElementById("episode-reader-strip")?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  };

  if (!page) return <p className="card p-6 text-sm text-ink-soft">This episode bundle has no pages.</p>;

  return (
    <>
      <ProvenanceBanner episode={episode} championLabel={championLabel} />
      <div id="episode-reader-strip" className="scroll-mt-20">
        <PageStrip pages={pages} index={index} onSelect={go} />
      </div>
      <PageViewer page={page} total={pages.length} labels={labels} />
      <p className="mt-2 hidden text-center font-mono text-[11px] text-ink-mute sm:block">← / → arrow keys turn the page · click the page for full size</p>
      <div className="mt-6">
        <EpisodeHeader episode={episode} />
      </div>
      <DialogueInspector page={page} open={inspectorOpen} onToggle={() => setInspectorOpen((o) => !o)} />
      <ContinuityLedger episode={episode} pageNum={page.page_num} onJump={jumpTo} />
    </>
  );
}

export function EpisodeReaderTab({ championLabel }: { championLabel?: string } = {}) {
  const state = useEpisode();
  const ep = state.status === "ready" ? state.episode : null;
  return (
    <section>
      <div className="mb-3 flex flex-col gap-1 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="caption-muted mb-2">Held-out · {ep ? `${ep.stats.pages} consecutive pages` : "full episode"}</p>
          <h2 className="font-serif text-[28px] font-black leading-tight tracking-tight text-ink sm:text-4xl">
            Episode {ep ? ep.episode_id.replace("pc_ep", "") : "37"}
            {ep ? <span className="italic">: {ep.episode_title}</span> : null}
          </h2>
        </div>
        <p className="max-w-md text-[13px] leading-5 text-ink-soft">
          Every page re-lettered twice by the same fixed lettering script. No line is retouched; where a model returned nothing, the bubble is left blank and marked.
        </p>
      </div>
      {state.status === "loading" ? <div className="panel halftone h-96 animate-pulse" /> : null}
      {state.status === "error" ? (
        <div className="panel p-8 text-center">
          <p className="font-serif text-2xl font-black text-over-ink">Could not load the episode.</p>
          <p className="mt-2 font-mono text-sm text-ink-soft">{state.message}</p>
          <p className="mt-2 text-sm text-ink-mute">Expected data/episode_ep37/episode.json next to index.html.</p>
        </div>
      ) : null}
      {ep ? <Reader episode={ep} championLabel={championLabel} /> : null}
    </section>
  );
}
