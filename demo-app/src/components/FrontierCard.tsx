import { useState } from "react";
import type { BundleMeta, FrontierSplit, HeadToHead } from "../types";
import { cx, formatNumber, formatPercent, modelName, TonePill } from "./ui";

const LABEL: Record<string, string> = {
  comicloc_score: "Overall score",
  answered_rate: "Answered rate",
  json_valid_rate: "Valid JSON",
  bubble_coverage_rate: "Bubble coverage",
  zero_residual_script_rate: "No untranslated text",
  bubble_fit_rate: "Bubble fit",
  glossary_consistency_rate: "Name consistency",
  sfx_coverage_rate: "Sound effects (SFX)",
  chrf_pp: "Text overlap (chrF++)",
  mean_tool_calls: "Tool calls / page",
  tool_error_rate: "Tool error rate",
  mean_turns: "Turns / page",
};

// 4B bars use the fit green; GPT-4.1 uses ink, so the pair reads apart without relying on hue alone.
const LOCAL = "#1a9e55";
const CLOUD = "#16151a";

function fmt(metric: string, v: number): string {
  if (metric === "chrf_pp") return formatNumber(v, 2);
  if (metric === "mean_tool_calls" || metric === "mean_turns") return formatNumber(v, 2);
  if (metric === "tool_error_rate") return formatPercent(v, 2);
  if (metric === "comicloc_score") return formatNumber(v, 4);
  return formatPercent(v);
}

function domain(row: HeadToHead): number {
  if (row.metric === "chrf_pp") return 100;
  if (row.lower_is_better) return Math.max(row.a, row.b) * 1.15 || 1;
  return 1;
}

function Bar({ value, max, color }: { value: number; max: number; color: string }) {
  return (
    <div className="h-2 rounded-full bg-ink/[0.07]">
      <div className="h-full rounded-full" style={{ width: `${Math.max(0.8, Math.min(1, value / max) * 100)}%`, backgroundColor: color }} />
    </div>
  );
}

function Row({ row }: { row: HeadToHead }) {
  const max = domain(row);
  const winner = row.winner === "a" ? "4B wins" : row.winner === "b" ? "GPT-4.1 leads" : "tie";
  return (
    <div className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-1 py-2.5 sm:grid-cols-[170px_minmax(0,1fr)_96px]">
      <div className="col-span-2 flex items-center justify-between gap-2 sm:col-span-1 sm:block">
        <p className="text-sm font-semibold text-ink">{LABEL[row.metric] ?? row.metric}</p>
        <p className="font-mono text-[10px] uppercase tracking-wide text-ink-mute">{row.lower_is_better ? "lower is better" : "higher is better"}</p>
      </div>
      <div className="space-y-1">
        <div className="grid grid-cols-[minmax(0,1fr)_64px] items-center gap-2">
          <Bar value={row.a} max={max} color={LOCAL} />
          <span className="text-right font-mono text-xs font-bold text-ink">{fmt(row.metric, row.a)}</span>
        </div>
        <div className="grid grid-cols-[minmax(0,1fr)_64px] items-center gap-2">
          <Bar value={row.b} max={max} color={CLOUD} />
          <span className="text-right font-mono text-xs text-ink-soft">{fmt(row.metric, row.b)}</span>
        </div>
      </div>
      <span
        className={cx(
          "justify-self-end rounded-full px-2 py-0.5 font-mono text-[10px] font-bold uppercase",
          row.winner === "a" ? "bg-fit/15 text-fit" : row.winner === "b" ? "bg-ink/10 text-ink-soft" : "bg-paper-deep text-ink-mute",
        )}
      >
        {winner}
      </span>
    </div>
  );
}

function names(rows: HeadToHead[]): string {
  return rows.map((r) => {
    const label = LABEL[r.metric] ?? r.metric;
    return label.charAt(0).toLowerCase() + label.slice(1);
  }).join(", ");
}

export function FrontierCard({ meta, compact = false }: { meta: BundleMeta; compact?: boolean }) {
  const ref = meta.metrics.frontier_reference;
  const available = (["held_out", "fresh_unseen"] as const).filter((k) => ref?.splits[k]);
  const [splitKey, setSplitKey] = useState(available[0]);
  if (!ref || !splitKey) return null;
  const split = ref.splits[splitKey] as FrontierSplit;
  const model = modelName(ref.model);
  const comp = split.head_to_head.find((r) => r.metric === "comicloc_score");
  const rows = split.head_to_head.filter((r) => r.metric !== "comicloc_score");
  const wins = rows.filter((r) => r.winner === "a");
  const losses = rows.filter((r) => r.winner === "b");
  const ties = rows.filter((r) => r.winner === "tie");
  const champion = meta.metrics.eval_sets.find((s) => s.key === splitKey)?.runs.find((r) => r.key === split.champion_key);
  const seedIx = champion?.seeds?.indexOf(ref.seeds?.[0] ?? -1) ?? -1;
  const championSeed = seedIx >= 0 ? champion?.metrics?.comicloc_score?.values?.[seedIx] : undefined;
  const splitName = splitKey === "held_out" ? `${split.reference.n_scenes}-scene unseen Pepper&Carrot test set` : `${split.reference.n_scenes} newer Korean, Chinese & Japanese scenes`;
  const otherKey = available.find((k) => k !== splitKey);
  const otherSplit = otherKey ? (ref.splits[otherKey] as FrontierSplit) : undefined;
  const otherComp = otherSplit?.head_to_head.find((r) => r.metric === "comicloc_score");
  const otherName = otherKey === "held_out" ? "unseen test" : "newer scenes";
  const d = comp ? comp.a - comp.b : 0;
  const sd = split.champion_std ?? 0;
  const verb = sd > 0 && Math.abs(d) <= 2 * sd ? "matches" : d > 0 ? "edges" : "trails";
  return (
    <div className="card overflow-hidden">
      <div className="bg-ink p-5 text-paper sm:p-6">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="font-mono text-xs uppercase tracking-[0.12em] text-gold sm:tracking-[0.22em]">4B local vs frontier cloud {model}</p>
            <h3 className="mt-2 max-w-3xl font-display text-3xl font-black leading-tight sm:text-4xl">
              {comp && split.ratio !== null
                ? verb === "matches"
                  ? `A local 4B model scores within run-to-run variation of ${model} on the ${splitName}: ${formatNumber(comp.a, 3)} vs ${formatNumber(comp.b, 3)}.`
                  : `A local 4B model ${verb} ${model} on the ${splitName}: ${formatNumber(comp.a, 3)} vs ${formatNumber(comp.b, 3)}.`
                : `A local 4B model reaches ${split.ratio !== null ? formatPercent(split.ratio) : "n/a"} of ${model} on the ${splitName}.`}
            </h3>
            {otherComp ? (
              <p className="mt-2 font-mono text-xs text-paper/60">
                {otherName}: {formatNumber(otherComp.a, 3)} vs {formatNumber(otherComp.b, 3)} ·{" "}
                {otherComp.a >= otherComp.b ? "the 4B leads" : `${model} leads`}
              </p>
            ) : null}
          </div>
          {available.length > 1 ? (
            <div className="seg seg-dark">
              {available.map((k) => (
                <button key={k} type="button" aria-pressed={splitKey === k} onClick={() => setSplitKey(k)}>
                  {k === "held_out" ? "Unseen test" : "Newer scenes"}
                </button>
              ))}
            </div>
          ) : null}
        </div>
        <div className="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-[4px] bg-white/5 p-4">
            <p className="font-mono text-[11px] uppercase tracking-wide text-paper/60">ComicLoc-4B · local champion</p>
            <p className="font-display text-4xl font-black tabular-nums" style={{ color: "#5fd08f" }}>{comp ? formatNumber(comp.a, 3) : "n/a"}</p>
            <p className="font-mono text-[11px] text-paper/60">
              {split.champion_label.split(" · ")[0]} · {champion?.seeds?.length ?? 3} runs{split.champion_std !== null ? ` · ± ${formatNumber(split.champion_std, 3)}` : ""}
            </p>
          </div>
          <div className="rounded-[4px] bg-white/5 p-4">
            <p className="font-mono text-[11px] uppercase tracking-wide text-paper/60">{model} · frontier cloud</p>
            <p className="font-display text-4xl font-black tabular-nums">{comp ? formatNumber(comp.b, 3) : "n/a"}</p>
            <p className="font-mono text-[11px] text-paper/60">
              {ref.seeds?.length ?? 1} run (seed {ref.seeds?.join(", ")}) · {ref.keyless ? "needs no API key" : "requires API key"}
            </p>
          </div>
          <div className="rounded-[4px] bg-white/5 p-4">
            <p className="font-mono text-[11px] uppercase tracking-wide text-paper/60">4B wins</p>
            <p className="font-display text-4xl font-black tabular-nums text-paper">
              {wins.length}/{rows.length}
            </p>
            <p className="font-mono text-[11px] text-paper/60">format &amp; robustness sub-metrics</p>
          </div>
          <div className="rounded-[4px] bg-white/5 p-4">
            <p className="font-mono text-[11px] uppercase tracking-wide text-paper/60">{model} leads</p>
            <p className="font-display text-4xl font-black tabular-nums text-paper">
              {losses.length}/{rows.length}
            </p>
            <p className="font-mono text-[11px] text-paper/60">quality sub-metrics{ties.length ? ` · ${ties.length} tied` : ""}</p>
          </div>
        </div>
        <div className="mt-4 flex flex-wrap gap-2">
          <TonePill tone="warn">cloud-model reference · not the official no-key benchmark</TonePill>
          <span className="chip border border-white/15 bg-white/5 text-paper/80">
            sha {split.reference.eval_sha256?.slice(0, 8)} · same scenes as the 3-run table
          </span>
        </div>
      </div>

      {compact ? null : (
        <div className="grid gap-0 lg:grid-cols-[1.25fr_0.75fr]">
          <div className="divide-y divide-ink/10 px-5 py-2">
            <div className="flex flex-wrap gap-4 py-2 text-xs text-ink-soft">
              <span className="flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: LOCAL }} />
                ComicLoc-4B ({split.champion_label.split(" · ")[0]}, 3-run mean)
              </span>
              <span className="flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: CLOUD }} />
                {model} (seed {ref.seeds?.join(", ")})
              </span>
            </div>
            {rows.map((row) => (
              <Row key={row.metric} row={row} />
            ))}
          </div>
          <div className="space-y-3 border-t border-ink/10 bg-paper-deep/60 p-5 text-sm leading-6 text-ink-soft lg:border-l lg:border-t-0">
            <p>
              <strong className="text-ink">Where the 4B agent wins:</strong> {wins.length ? names(wins) : "none on this split"}.
              {ties.length ? ` Tied on ${names(ties)}.` : ""}
            </p>
            <p>
              <strong className="text-ink">Where {model} leads:</strong> {losses.length ? names(losses) : "nothing"}. Those remain the open quality gaps.
            </p>
            <p>
              <strong className="text-ink">How to read it.</strong> {model} ran once through the same pipeline, tools and generation settings
              {ref.generation ? ` (temperature ${ref.generation.temperature}, top-p ${ref.generation.top_p}, ${ref.generation.max_turns} turns max)` : ""}
              {ref.keyless ? ", and needed no API key" : ", and needed a paid API key"}. It is a reference point, not a leaderboard entry. The champion&apos;s run {ref.seeds?.[0]} alone scores{" "}
              {championSeed !== undefined ? formatNumber(championSeed, 4) : "n/a"}.
            </p>
            <p>
              <strong className="text-ink">No parity claim.</strong> A ratio under 100% is a real gap, and even 100% on one run over{" "}
              {split.reference.n_scenes} scenes would not prove equivalence - the measured numbers above are the claim, nothing more.
            </p>
            <p className="font-mono text-[11px] leading-5 text-ink-mute">source: {ref.sources.join(" · ")}</p>
          </div>
        </div>
      )}
    </div>
  );
}
