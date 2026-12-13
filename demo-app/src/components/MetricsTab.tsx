import { useState } from "react";
import type { BundleMeta, CeilingMetrics, CeilingSplit, EvalSet, FrontierCeiling, Round3, Round3Study, Round4, RunSummary, Stat } from "../types";
import { FrontierCard } from "./FrontierCard";
import { DISPLAY_NAME } from "../links";
import { cx, formatNumber, formatPercent, modelName, ProgressBar, SectionHeader, TonePill } from "./ui";

// ---- Rounds 5-6 (public/data/rounds.json, built by demo_artifacts/build_rounds.py) ----
export interface RoundStat {
  mean: number | null;
  std?: number | null;
  values?: number[];
}
export interface RoundStrict {
  complete: number;
  total: number;
  sfx_slots: number;
  sfx_filled: number;
  sfx_low_overlap: number;
  overlap_rule?: string;
}
export interface RoundArm {
  key: string;
  label: string;
  parent?: string | null;
  model?: string | null;
  seeds?: number[];
  n_scenes?: number;
  eval_sha256?: string;
  held: RoundStat;
  fresh: RoundStat & { n_scenes?: number };
  metrics: Record<string, { mean: number | null; std?: number | null }>;
  gencap: { mean: number | null; n_items: number | null };
  strict: RoundStrict;
  delta_vs_r4?: { held: number | null; fresh: number | null; held_seeds: number[] } | null;
  dir: string;
}
export interface RoundGroup {
  id: string;
  title?: string;
  summary?: string;
  arms: RoundArm[];
  skipped: Array<{ dir: string; missing: string[] }>;
}
export interface WcAuditCompact {
  source: string;
  generated_at?: string | null;
  n_scenes?: number | null;
  eval_seed?: number | null;
  policy_id_prefix?: string | null;
  order: string[];
  models: Record<
    string,
    { pass_rate: number | null; flag_rate: number | null; n: number | null; empty_answers: number | null; per_language: Record<string, number | null> }
  >;
  coverage?: { min_required?: number; min_observed?: number; ok?: boolean } | null;
}
export interface RoundsData {
  generated_at: string;
  generator: string;
  anchor: { key: string; label: string; held: RoundStat; fresh: RoundStat; strict: RoundStrict; gencap: { mean: number | null; n_items: number | null } } | null;
  rounds: RoundGroup[];
  pair_counts: Record<string, { total_pairs: number | null; pair_types: Record<string, number> | null; source: string }>;
  frontier_fresh: Array<{ model: string | null; mean: number | null; n_scenes: number | null; seeds: number[] | null; keyless: boolean | null; source: string }>;
  wc_audit_r4: WcAuditCompact | null;
  best_late_arm: { key: string; label: string; held: RoundStat; fresh: RoundStat; strict: RoundStrict } | null;
  notes: string[];
}

type MetricKind = "ratio" | "points" | "raw";

const metricMeta: Record<string, { label: string; kind: MetricKind; digits?: number }> = {
  comicloc_score: { label: "Overall score (composite)", kind: "ratio" },
  json_valid_rate: { label: "Valid JSON rate", kind: "ratio" },
  answered_rate: { label: "Answered rate", kind: "ratio" },
  bubble_coverage_rate: { label: "Bubble coverage", kind: "ratio" },
  sfx_coverage_rate: { label: "Sound effects (SFX)", kind: "ratio" },
  glossary_consistency_rate: { label: "Name/term consistency", kind: "ratio" },
  zero_residual_script_rate: { label: "No untranslated text", kind: "ratio" },
  bubble_fit_rate: { label: "Bubble fit rate", kind: "ratio" },
  injection_pass_rate: { label: "Ignores hidden instructions", kind: "ratio" },
  tool_error_rate: { label: "Tool error rate", kind: "ratio" },
  mean_tool_calls: { label: "Mean tool calls", kind: "raw", digits: 1 },
  mean_turns: { label: "Mean turns per page", kind: "raw", digits: 2 },
  chrf_pp: { label: "Text overlap (chrF++)", kind: "points" },
  composite: { label: "Composite (Halo)", kind: "ratio" },
  solve_rate: { label: "Solve rate", kind: "ratio" },
  chrf: { label: "chrF (0-1 scale)", kind: "raw", digits: 4 },
  wc_verdict_coverage: { label: "White Circle check coverage", kind: "ratio" },
};

const runColor: Record<string, string> = {
  base: "bg-over",
  r1_best: "bg-miss",
  r2_sft: "bg-teal",
  r2_det40: "bg-gold",
  r2_wc40: "bg-fit",
  r2_wc80: "bg-accent",
};

// Round 3/4 arms reuse their Round 2 counterpart's hue; the round pill and r3/r4 prefix keep them distinct.
const r3Color: Array<[string, string]> = [
  ["r3_sft", "bg-teal"],
  ["r3_det", "bg-gold"],
  ["r3_wc", "bg-fit"],
  ["r4_sft", "bg-teal"],
  ["r4_rest_em_det", "bg-gold"],
  ["r4_rest_em_wc", "bg-fit"],
  ["r4_dpo", "bg-accent"],
  ["r4_soup", "bg-fit"],
];

function colorFor(key: string): string {
  return runColor[key] ?? r3Color.find(([prefix]) => key.startsWith(prefix))?.[1] ?? "bg-ink";
}

function stat(run: RunSummary, key: string): Stat | null {
  return run.metrics?.[key] ?? null;
}

function mean(run: RunSummary | undefined, key: string): number | null {
  const value = run?.metrics?.[key]?.mean;
  return value === null || value === undefined ? null : value;
}

function displayStat(value: Stat | null, meta: { kind: MetricKind; digits?: number }): string {
  if (!value || value.mean === null || value.mean === undefined) return "n/a";
  if (meta.kind === "ratio") return formatPercent(value.mean);
  return formatNumber(value.mean, meta.digits ?? 1);
}

function displayStd(value: Stat | null, meta: { kind: MetricKind }): string {
  if (!value || value.std === null || value.std === undefined) return "";
  return meta.kind === "ratio" ? `±${(value.std * 100).toFixed(1)} pts` : `±${value.std.toFixed(1)}`;
}

function ErrorBar({ value, kind, color }: { value: Stat; kind: MetricKind; color: string }) {
  if (value.mean === null || value.mean === undefined) return null;
  const domain = kind === "points" ? 100 : kind === "raw" ? Math.max(1, Math.ceil((value.max ?? value.mean) * 1.25)) : 1;
  const std = value.std ?? 0;
  const center = Math.max(0, Math.min(domain, value.mean)) / domain;
  const low = Math.max(0, Math.min(domain, value.mean - std)) / domain;
  const high = Math.max(0, Math.min(domain, value.mean + std)) / domain;
  return (
    <div className="relative h-6 flex-1">
      <div className="absolute inset-x-0 top-1/2 h-1.5 -translate-y-1/2 rounded-full bg-ink/10" />
      <div className={cx("absolute top-1/2 h-1.5 -translate-y-1/2 rounded-full opacity-80", color)} style={{ width: `${center * 100}%` }} />
      <svg className="absolute inset-0 h-full w-full overflow-visible" viewBox="0 0 100 24" preserveAspectRatio="none" aria-hidden="true">
        <line x1={low * 100} x2={high * 100} y1="12" y2="12" stroke="#16151a" strokeWidth="1.8" vectorEffect="non-scaling-stroke" />
        <line x1={low * 100} x2={low * 100} y1="6" y2="18" stroke="#16151a" strokeWidth="1.8" vectorEffect="non-scaling-stroke" />
        <line x1={high * 100} x2={high * 100} y1="6" y2="18" stroke="#16151a" strokeWidth="1.8" vectorEffect="non-scaling-stroke" />
        <circle cx={center * 100} cy="12" r="3.4" fill="#16151a" />
      </svg>
    </div>
  );
}

function RunStatus({ run }: { run: RunSummary }) {
  if (run.status === "missing_report") return <TonePill tone="warn">no report</TonePill>;
  if (run.status === "pending_gpu_run") return <TonePill tone="warn">pending GPU run</TonePill>;
  if (run.status === "preview_mock") return <TonePill tone="accent">preview mock</TonePill>;
  return <TonePill tone="good">real eval</TonePill>;
}

function OverviewCard({ run, champion }: { run: RunSummary; champion: boolean }) {
  const composite = stat(run, "comicloc_score") ?? stat(run, "composite");
  const fit = stat(run, "bubble_fit_rate");
  return (
    <div className={cx("card relative overflow-hidden p-5", champion && "ring-2 ring-fit/60")}>
      <div className={cx("absolute inset-x-0 top-0 h-1.5", colorFor(run.key))} />
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="font-mono text-xs uppercase tracking-[0.18em] text-ink-mute">{run.key.replace(/_/g, " ")}</p>
          <h3 className="mt-1 font-display text-xl font-black leading-6 text-ink">{run.label}</h3>
        </div>
        <div className="flex flex-col items-end gap-1">
          <RunStatus run={run} />
          {champion ? <TonePill tone="good">best overall</TonePill> : null}
          {run.round === 3 ? <TonePill tone="accent">Round 3</TonePill> : null}
          {run.round === 4 ? <TonePill tone="accent">Round 4 · Modal</TonePill> : null}
        </div>
      </div>
      {run.metrics ? (
        <div className="mt-5 grid grid-cols-2 gap-3">
          <div className="rounded-2xl bg-paper-deep p-3">
            <p className="label">composite</p>
            <p className="font-display text-3xl font-black tabular-nums text-ink">{displayStat(composite, { kind: "ratio" })}</p>
            <p className="font-mono text-xs text-ink-mute">{displayStd(composite, { kind: "ratio" })}</p>
          </div>
          <div className="rounded-2xl bg-paper-deep p-3">
            <p className="label">bubble fit</p>
            <p className="font-display text-3xl font-black tabular-nums text-ink">{displayStat(fit, { kind: "ratio" })}</p>
            <p className="font-mono text-xs text-ink-mute">{displayStd(fit, { kind: "ratio" })}</p>
          </div>
        </div>
      ) : (
        <div className="mt-5 rounded-2xl border border-dashed border-ink/20 bg-paper-deep p-4 text-sm leading-6 text-ink-soft">
          No evaluation report exists for this version on this test set.
        </div>
      )}
      <p className="mt-4 font-mono text-[11px] text-ink-mute">
        {run.seeds ? `${run.seeds.length} seeds: ${run.seeds.join(", ")}` : "single measured point"} · {run.n_scenes ?? 0} scenes
      </p>
    </div>
  );
}

function MetricComparison({ evalSet }: { evalSet: EvalSet }) {
  return (
    <div className="card mt-6 overflow-hidden">
      <div className="border-b border-ink/10 p-5">
        <p className="label">{evalSet.label} · {evalSet.n_scenes} scenes</p>
        <h3 className="font-display text-2xl font-black text-ink">
          {evalSet.seeds ? "Metric matrix with 3-run error bars" : "Measured in the Halo training loop"}
        </h3>
        {evalSet.note ? <p className="mt-2 max-w-3xl text-sm leading-6 text-ink-soft">{evalSet.note}</p> : null}
      </div>
      <div className="overflow-x-auto">
        <table className="w-full border-separate border-spacing-0">
          <thead>
            <tr>
              <th className="sticky left-0 z-10 min-w-[168px] border-b border-ink/15 bg-white p-3 text-left">
                <span className="label">metric</span>
              </th>
              {evalSet.runs.map((run) => (
                <th key={run.key} className="min-w-[112px] border-b border-l border-ink/10 bg-paper-deep/60 p-3 text-left align-top">
                  <span className="font-mono text-[11px] font-bold uppercase text-ink-soft">{run.key.replace(/_/g, " ")}</span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {evalSet.metric_keys.map((key) => {
              const meta = metricMeta[key] ?? { label: key.replace(/_/g, " "), kind: "ratio" as MetricKind };
              return (
                <tr key={key}>
                  <th scope="row" className="sticky left-0 z-10 border-b border-ink/10 bg-white p-3 text-left align-top">
                    <span className="block font-display text-[15px] font-black leading-5 text-ink">{meta.label}</span>
                    <span className="block font-mono text-[10px] text-ink-mute">{key}</span>
                  </th>
                  {evalSet.runs.map((run) => {
                    const value = stat(run, key);
                    return (
                      <td key={run.key} className="border-b border-l border-ink/10 bg-white p-3 align-top">
                        <p className="mb-2 text-right font-mono text-xs font-bold tabular-nums text-ink">{displayStat(value, meta)}</p>
                        {value && value.mean !== null && value.mean !== undefined ? (
                          <>
                            <ErrorBar value={value} kind={meta.kind} color={colorFor(run.key)} />
                            <p className="mt-1 text-right font-mono text-[11px] tabular-nums text-ink-mute">{displayStd(value, meta)}</p>
                          </>
                        ) : (
                          <p className="flex h-6 items-center text-xs text-ink-mute">not measured on this split</p>
                        )}
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {evalSet.wc_verdicts ? (
        <div className="border-t border-ink/10 bg-fit/5 p-4 font-mono text-xs leading-5 text-ink-soft">
          White Circle v2 verdict coverage during the R2 WC-GRPO run ({evalSet.wc_verdicts.policy_id?.slice(0, 8) ?? "policy"}):{" "}
          {evalSet.wc_verdicts.scored.toLocaleString("en-US")}/{evalSet.wc_verdicts.total.toLocaleString("en-US")} rollout events scored ·{" "}
          {evalSet.wc_verdicts.rate_limit_errors} rate-limit errors.
          {evalSet.wc_verdicts.flag_rate ? (
            <>
              {" "}Flag rate over the 80 steps: {(evalSet.wc_verdicts.flag_rate.train.start * 100).toFixed(1)}% →{" "}
              {(evalSet.wc_verdicts.flag_rate.train.end * 100).toFixed(1)}% train ·{" "}
              {(evalSet.wc_verdicts.flag_rate.validation.start * 100).toFixed(1)}% →{" "}
              {(evalSet.wc_verdicts.flag_rate.validation.end * 100).toFixed(1)}% validation.
            </>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

const f4 = (v: number | null | undefined) => (v === null || v === undefined ? "n/a" : v.toFixed(4));
const short = (label: string) => label.split(" · ")[0];

function Round4Card({ r4 }: { r4: Round4 }) {
  const scores = r4.arms.map((a) => a.held?.mean ?? 0);
  const lo = Math.min(...scores) - 0.03;
  const hi = Math.max(...scores, r4.champion.frontier?.held ?? 0) + 0.01;
  const pos = (v: number) => `${Math.max(0, Math.min(100, ((v - lo) / (hi - lo)) * 100))}%`;
  const wcDet = r4.rest_em_wc_vs_det;
  const audit = r4.wc_audit;
  const step: Record<string, string> = {
    r4_sft_ep1: "Teacher-guided training (SFT)",
    r4_rest_em_det_ep2: "Self-training, rule filter (ReST-EM)",
    r4_rest_em_wc_ep2: "Self-training, White Circle filter (ReST-EM)",
    r4_dpo_wc_ep2: "Preference tuning (DPO), round 1",
    r4_dpo_iter2_from_restem_ep1: "Preference tuning (DPO), round 2",
    r4_soup_dpo_i1_i2: "50/50 weight blend (model soup)",
  };
  const auditFor: Record<string, string> = {
    r4_rest_em_wc_ep2: "R4 WC-ReST-EM",
    r4_dpo_wc_ep2: "R4 WC-DPO-I1",
    r4_dpo_iter2_from_restem_ep1: "R4 WC-DPO-I2",
    r4_soup_dpo_i1_i2: "R4 Champion Soup",
  };
  const frontierHeld = r4.champion.frontier?.held ?? null;
  return (
    <div className="card mt-6 overflow-hidden">
      <div className="border-b border-ink/10 bg-ink p-5 text-paper sm:p-6">
        <p className="font-mono text-xs uppercase tracking-[0.22em] text-gold">
          round 4 · {r4.hardware.platform} {r4.hardware.gpu} · self-training (ReST-EM), preference tuning (DPO), weight blending
        </p>
        <h3 className="mt-2 max-w-4xl font-display text-3xl font-black leading-tight">
          {DISPLAY_NAME} reaches {f4(r4.champion.held.mean)} on unseen pages:{" "}
          {r4.champion.x_base !== null ? `${r4.champion.x_base.toFixed(2)}x the untrained base` : ""}
          {r4.champion.frontier?.ratio != null ? ` and ${formatPercent(r4.champion.frontier.ratio)} of ${modelName(r4.champion.frontier.model ?? "")}` : ""}.
        </h3>
        <div className="mt-5 grid gap-3 sm:grid-cols-4">
          <div className="rounded-[4px] bg-white/5 p-4">
            <p className="font-mono text-[11px] uppercase tracking-wide text-paper/60">unseen test · {r4.champion.held.values?.length ?? 3} runs</p>
            <p className="font-display text-3xl font-black tabular-nums" style={{ color: "#5fd08f" }}>{f4(r4.champion.held.mean)}</p>
            <p className="font-mono text-[11px] text-paper/60">±{f4(r4.champion.held.std)} · seeds {Object.entries(r4.champion.seed_values).map(([s, v]) => `${s}: ${v.toFixed(4)}`).join(", ")}</p>
          </div>
          <div className="rounded-[4px] bg-white/5 p-4">
            <p className="font-mono text-[11px] uppercase tracking-wide text-paper/60">newer scenes</p>
            <p className="font-display text-3xl font-black tabular-nums">{f4(r4.champion.fresh?.mean)}</p>
            <p className="font-mono text-[11px] text-paper/60">±{f4(r4.champion.fresh?.std)} · 25 scenes collected after training</p>
          </div>
          <div className="rounded-[4px] bg-white/5 p-4">
            <p className="font-mono text-[11px] uppercase tracking-wide text-paper/60">general capability</p>
            <p className="font-display text-3xl font-black tabular-nums">{formatPercent(r4.champion.gencap?.mean ?? null)}</p>
            <p className="font-mono text-[11px] text-paper/60">±{formatNumber(r4.champion.gencap?.std ?? 0, 4)} · {r4.champion.gencap?.n_items} items × 3 runs</p>
          </div>
          <div className="rounded-[4px] bg-white/5 p-4">
            <p className="font-mono text-[11px] uppercase tracking-wide text-paper/60">vs Round 2 best</p>
            <p className="font-display text-3xl font-black tabular-nums text-gold">
              {r4.champion.vs_r2.delta !== null ? `${r4.champion.vs_r2.delta >= 0 ? "+" : ""}${r4.champion.vs_r2.delta.toFixed(4)}` : "n/a"}
            </p>
            <p className="font-mono text-[11px] text-paper/60">over R2 WC-GRPO-40 ({f4(r4.champion.vs_r2.r2_held)})</p>
          </div>
        </div>
      </div>

      <div className="p-5">
        <p className="label mb-3">the Round 4 ladder · unseen-page score, 3-run mean ± std dev</p>
        <div className="space-y-2">
          {r4.arms.map((arm, i) => {
            const champion = arm.key === r4.champion.key;
            const pass = auditFor[arm.key] ? audit?.pass_rate[auditFor[arm.key]] : undefined;
            return (
              <div key={arm.key} className={cx("grid items-center gap-x-3 gap-y-1 rounded-2xl px-3 py-2 sm:grid-cols-[230px_minmax(0,1fr)_200px]", champion ? "bg-fit/10 ring-1 ring-fit/40" : "bg-paper-deep/60")}>
                <div>
                  <p className="font-mono text-[10px] uppercase tracking-wide text-ink-mute">step {i + 1} · {step[arm.key] ?? arm.key}</p>
                  <p className="text-sm font-bold text-ink">{short(arm.label)}</p>
                </div>
                <div className="relative h-6">
                  <div className="absolute inset-x-0 top-1/2 h-1.5 -translate-y-1/2 rounded-full bg-ink/10" />
                  <div className={cx("absolute top-1/2 h-1.5 -translate-y-1/2 rounded-full", champion ? "bg-fit" : "bg-ink/40")} style={{ width: pos(arm.held?.mean ?? lo) }} />
                  {frontierHeld !== null ? (
                    <div className="absolute inset-y-0 w-px bg-accent" style={{ left: pos(frontierHeld) }} title={`${modelName(r4.champion.frontier?.model ?? "")} ${f4(frontierHeld)}`} />
                  ) : null}
                </div>
                <div className="flex flex-wrap items-center justify-end gap-1.5 font-mono text-xs">
                  <span className="font-bold text-ink">{f4(arm.held?.mean)}</span>
                  <span className="text-ink-mute">±{f4(arm.held?.std)}</span>
                  {pass !== undefined ? <TonePill tone="good">WC pass {formatPercent(pass)}</TonePill> : null}
                </div>
              </div>
            );
          })}
        </div>
        <p className="mt-2 font-mono text-[11px] text-ink-mute">
          bar axis {lo.toFixed(2)}-{hi.toFixed(2)} · accent line = {modelName(r4.champion.frontier?.model ?? "frontier")} unseen ({f4(frontierHeld)}, 1 run) · WC pass = live White Circle check on unseen pages ({audit?.n_scenes ?? 60} scenes)
        </p>

        <div className="mt-5 grid gap-4 lg:grid-cols-3">
          {wcDet ? (
            <div className="rounded-2xl border border-ink/10 bg-white p-4 text-sm leading-6 text-ink-soft">
              <p className="label">White Circle vs deterministic filtering</p>
              <p className="mt-1 font-display text-3xl font-black tabular-nums text-fit-ink">{wcDet.held_delta >= 0 ? "+" : ""}{wcDet.held_delta.toFixed(4)}</p>
              <p>
                Trained on the same self-generated attempts with the same pass bar. Adding the live White Circle quality filter raised the unseen-page score from{" "}
                {f4(wcDet.det_held.mean)} (±{f4(wcDet.det_held.std)}) to {f4(wcDet.wc_held.mean)} (±{f4(wcDet.wc_held.std)}), ahead on{" "}
                {wcDet.head_to_head.filter((r) => r.winner === "a").length}/{wcDet.head_to_head.length} metrics
                {audit ? `, and it posted the highest live audit pass rate (${formatPercent(audit.pass_rate["R4 WC-ReST-EM"] ?? null)})` : ""}. On the
                newer scenes the rule-only version stays {Math.abs(wcDet.fresh_delta).toFixed(4)} {wcDet.fresh_delta < 0 ? "ahead" : "behind"}.
              </p>
            </div>
          ) : null}
          <div className="rounded-2xl border border-ink/10 bg-white p-4 text-sm leading-6 text-ink-soft">
            <p className="label">weight blend</p>
            <p className="mt-1 font-display text-3xl font-black tabular-nums text-fit-ink">+{r4.soup.gain_over_best_parent.toFixed(4)}</p>
            <p>
              Averaging the weights of {r4.soup.parents.map((p) => `${short(p.label)} (${f4(p.held)})`).join(" and ")}
              {r4.soup.alpha !== null ? ` at ${Math.round(r4.soup.alpha * 100)}/${Math.round((1 - r4.soup.alpha) * 100)}` : ""} beats the better parent with no extra
              training{r4.champion.frontier?.held != null ? `; its run 42 (${f4(r4.champion.seed_values["42"])}) alone clears ${modelName(r4.champion.frontier.model ?? "")} (${f4(r4.champion.frontier.held)})` : ""}.
            </p>
          </div>
          <div className="rounded-2xl border border-ink/10 bg-white p-4 text-sm leading-6 text-ink-soft">
            <p className="label">data and compute</p>
            <ul className="mt-1 space-y-1">
              {r4.rollouts.total ? <li><strong className="text-ink">{r4.rollouts.total.toLocaleString("en-US")}</strong> on-policy rollouts on {r4.hardware.platform} {r4.hardware.gpu}</li> : null}
              {r4.data.distill ? (
                <li>
                  SFT: {r4.data.distill.rollouts.toLocaleString("en-US")} {r4.data.distill.teacher} rollouts, {r4.data.distill.rollouts_passing_gate} passed the gate
                </li>
              ) : null}
              {r4.data.rest_em ? (
                <li>
                  WC filter: {r4.data.rest_em.wc_filter.flagged}/{r4.data.rest_em.wc_filter.candidates_checked} candidates flagged, {r4.data.rest_em.wc_filter.errors} errors
                </li>
              ) : null}
              <li>
                DPO pairs: {r4.data.dpo.iter1_pairs ?? "n/a"} (iter 1) and {r4.data.dpo.iter2_pairs ?? "n/a"} (iter 2, {r4.data.dpo.iter2_sfx_pairs ?? 0} SFX-gap)
              </li>
            </ul>
          </div>
        </div>

        {r4.negative_results.length ? (
          <div className="mt-4 rounded-2xl border border-dashed border-miss/40 bg-miss/5 p-4 text-sm leading-6 text-ink-soft">
            <p className="label text-miss-ink">negative result</p>
            {r4.negative_results.map((n) => (
              <p key={n.title}>
                <strong className="text-ink">{n.title}.</strong> {n.note}
              </p>
            ))}
          </div>
        ) : null}
        <p className="mt-3 font-mono text-[11px] leading-5 text-ink-mute">
          source: {r4.eval.dir}/ ({r4.eval.ingested.length} reports) · {r4.data.sources.join(" · ")}
          {audit ? ` · ${audit.source}` : ""}
        </p>
      </div>
    </div>
  );
}

const LATE_BAR: Record<string, string> = { R5: "bg-gold", R6: "bg-accent" };

function LateArmRow({ arm, lo, hi, anchorHeld, bar }: { arm: RoundArm; lo: number; hi: number; anchorHeld: number; bar: string }) {
  const pos = (v: number) => `${Math.max(0, Math.min(100, ((v - lo) / (hi - lo)) * 100))}%`;
  const delta = arm.delta_vs_r4?.held ?? null;
  const freshDelta = arm.delta_vs_r4?.fresh ?? null;
  const seedText = (arm.held.values ?? []).map((v, i) => `s${arm.seeds?.[i] ?? i}: ${v.toFixed(4)}`).join(" · ");
  return (
    <div className="grid items-center gap-x-3 gap-y-1 rounded-2xl bg-paper-deep/60 px-3 py-2 sm:grid-cols-[230px_minmax(0,1fr)_260px]">
      <div>
        <p className="font-mono text-[10px] uppercase tracking-wide text-ink-mute">{arm.key.replace(/_/g, " ")}</p>
        <p className="text-sm font-bold text-ink">{arm.label}</p>
      </div>
      <div className="relative h-6" title={`${arm.label}: ${f4(arm.held.mean)} ± ${f4(arm.held.std)}${seedText ? ` · ${seedText}` : ""}`}>
        <div className="absolute inset-x-0 top-1/2 h-1.5 -translate-y-1/2 rounded-full bg-ink/10" />
        <div className={cx("absolute top-1/2 h-1.5 -translate-y-1/2 rounded-full", bar)} style={{ width: pos(arm.held.mean ?? lo) }} />
        <div className="absolute inset-y-0 w-px bg-fit" style={{ left: pos(anchorHeld) }} title={`R4 champion ${f4(anchorHeld)}`} />
      </div>
      <div className="flex flex-wrap items-center justify-end gap-1.5 font-mono text-xs">
        <span className="font-bold text-ink">{f4(arm.held.mean)}</span>
        <span className="text-ink-mute">±{f4(arm.held.std)}</span>
        {delta !== null ? (
          <span title={freshDelta !== null ? `fresh ${freshDelta >= 0 ? "+" : ""}${freshDelta.toFixed(4)} vs R4` : undefined}>
            <TonePill tone={delta > 0.002 ? "good" : delta < -0.002 ? "bad" : "neutral"}>
              {delta >= 0 ? "+" : ""}
              {delta.toFixed(4)}
            </TonePill>
          </span>
        ) : null}
        <span className="text-ink-mute" title="complete within-limit outputs, all seeds">
          {arm.strict.complete}/{arm.strict.total}
        </span>
      </div>
    </div>
  );
}

function LateRoundsCard({ data }: { data: RoundsData }) {
  const anchor = data.anchor;
  const groups = data.rounds.filter((g) => g.id !== "R4" && g.arms.length);
  if (!anchor || !groups.length) return null;
  const arms = groups.flatMap((g) => g.arms);
  const best = data.best_late_arm;
  const anchorHeld = anchor.held.mean ?? 0;
  const scores = arms.map((a) => a.held.mean ?? 0).concat(anchorHeld);
  const lo = Math.floor((Math.min(...scores) - 0.005) * 100) / 100;
  const hi = Math.ceil((Math.max(...scores) + 0.005) * 100) / 100;
  const below = arms.filter((a) => (a.delta_vs_r4?.held ?? 0) < 0).length;
  const widest = [...arms].sort((a, b) => (b.held.std ?? 0) - (a.held.std ?? 0))[0];
  const topComplete = [...arms].sort((a, b) => b.strict.complete - a.strict.complete).slice(0, 3);
  const gpt41 = data.frontier_fresh.find((f) => (f.model ?? "").includes("gpt-4.1"));
  const bestFresh = [...arms].sort((a, b) => (b.fresh.mean ?? 0) - (a.fresh.mean ?? 0))[0];
  const pairs = data.pair_counts;
  const skipped = groups.flatMap((g) => g.skipped);
  return (
    <div className="card mt-6 overflow-hidden">
      <div className="border-b border-ink/10 bg-ink p-5 text-paper sm:p-6">
        <p className="font-mono text-xs uppercase tracking-[0.22em] text-gold">
          rounds 5-6 · Modal follow-ups · {arms.length} more versions on the same test sets
        </p>
        <h3 className="mt-2 max-w-4xl font-display text-3xl font-black leading-tight">
          {best && best.held.mean !== null
            ? `${short(best.label)} scores ${f4(best.held.mean)} on unseen pages, ${(best.held.mean - anchorHeld) >= 0 ? "+" : ""}${f4(best.held.mean - anchorHeld)} vs ${DISPLAY_NAME}: ${
                Math.abs(best.held.mean - anchorHeld) <= Math.max(best.held.std ?? 0, anchor.held.std ?? 0)
                  ? `within normal run-to-run variation, so ${DISPLAY_NAME} remains the submitted model.`
                  : (best.held.mean - anchorHeld) >= 0
                    ? "ahead by more than run-to-run variation - worth verifying before switching."
                    : `behind by more than run-to-run variation, so ${DISPLAY_NAME} remains the submitted model.`
              }`
            : "Rounds 5-6 produced no new best version."}
        </h3>
        <div className="mt-5 grid gap-3 sm:grid-cols-4">
          <div className="rounded-[4px] bg-white/5 p-4">
            <p className="font-mono text-[11px] uppercase tracking-wide text-paper/60">{DISPLAY_NAME} · unseen test</p>
            <p className="font-display text-3xl font-black tabular-nums" style={{ color: "#5fd08f" }}>{f4(anchorHeld)}</p>
            <p className="font-mono text-[11px] text-paper/60">±{f4(anchor.held.std)} · submitted model</p>
          </div>
          <div className="rounded-[4px] bg-white/5 p-4">
            <p className="font-mono text-[11px] uppercase tracking-wide text-paper/60">best follow-up · unseen test</p>
            <p className="font-display text-3xl font-black tabular-nums">{f4(best?.held.mean)}</p>
            <p className="font-mono text-[11px] text-paper/60">±{f4(best?.held.std)} · {best ? short(best.label) : "n/a"}</p>
          </div>
          <div className="rounded-[4px] bg-white/5 p-4">
            <p className="font-mono text-[11px] uppercase tracking-wide text-paper/60">best follow-up · newer scenes</p>
            <p className="font-display text-3xl font-black tabular-nums">{f4(bestFresh?.fresh.mean)}</p>
            <p className="font-mono text-[11px] text-paper/60">±{f4(bestFresh?.fresh.std)} · {bestFresh ? short(bestFresh.label) : "n/a"}</p>
          </div>
          <div className="rounded-[4px] bg-white/5 p-4">
            <p className="font-mono text-[11px] uppercase tracking-wide text-paper/60">below {DISPLAY_NAME}</p>
            <p className="font-display text-3xl font-black tabular-nums text-gold">
              {below}/{arms.length}
            </p>
            <p className="font-mono text-[11px] text-paper/60">follow-up versions score lower overall</p>
          </div>
        </div>
      </div>

      <div className="p-5">
        {groups.map((group) => (
          <div key={group.id} className="mb-5 last:mb-0">
            <p className="label mb-1">{group.title ?? `Round ${group.id}`}</p>
            {group.summary ? <p className="mb-3 max-w-3xl text-sm leading-6 text-ink-soft">{group.summary}</p> : null}
            <div className="space-y-2">
              <div className="grid items-center gap-x-3 gap-y-1 rounded-2xl bg-fit/10 px-3 py-2 ring-1 ring-fit/40 sm:grid-cols-[230px_minmax(0,1fr)_260px]">
                <div>
                  <p className="font-mono text-[10px] uppercase tracking-wide text-ink-mute">anchor · judged</p>
                  <p className="text-sm font-bold text-ink">{short(anchor.label)}</p>
                </div>
                <div className="relative h-6">
                  <div className="absolute inset-x-0 top-1/2 h-1.5 -translate-y-1/2 rounded-full bg-ink/10" />
                  <div className="absolute top-1/2 h-1.5 -translate-y-1/2 rounded-full bg-fit" style={{ width: `${Math.max(0, Math.min(100, ((anchorHeld - lo) / (hi - lo)) * 100))}%` }} />
                </div>
                <div className="flex flex-wrap items-center justify-end gap-1.5 font-mono text-xs">
                  <span className="font-bold text-ink">{f4(anchorHeld)}</span>
                  <span className="text-ink-mute">±{f4(anchor.held.std)}</span>
                  <span className="text-ink-mute">{anchor.strict.complete}/{anchor.strict.total}</span>
                </div>
              </div>
              {group.arms.map((arm) => (
                <LateArmRow key={arm.key} arm={arm} lo={lo} hi={hi} anchorHeld={anchorHeld} bar={LATE_BAR[group.id] ?? "bg-ink/40"} />
              ))}
            </div>
          </div>
        ))}
        <p className="mt-2 font-mono text-[11px] text-ink-mute">
          bar axis {lo.toFixed(2)}-{hi.toFixed(2)} · green line = {DISPLAY_NAME} ({f4(anchorHeld)}) · Δ = version minus {DISPLAY_NAME} on the same runs (hover a bar for
          per-run values) · last column = complete within-limit outputs / {anchor.strict.total}
        </p>

        <div className="mt-5 grid gap-4 lg:grid-cols-3">
          <div className="rounded-2xl border border-ink/10 bg-white p-4 text-sm leading-6 text-ink-soft">
            <p className="label">complete within-limit outputs</p>
            <p className="mt-1 font-display text-3xl font-black tabular-nums text-ink">
              {anchor.strict.complete} <span className="text-ink-mute">→</span> {best?.strict.complete ?? "n/a"}
              <span className="text-lg text-ink-mute"> /{anchor.strict.total}</span>
            </p>
            <p>
              {DISPLAY_NAME} vs {best ? short(best.label) : "the best follow-up"}. Highest counts:{" "}
              {topComplete.map((a) => `${short(a.label)} ${a.strict.complete}`).join(", ")}. The check needs the right scene, exactly the expected
              dialogue and SFX IDs, nonempty text and no trimmed line over the limit - it measures editing workload, not translation quality or rendered
              geometry.
            </p>
          </div>
          <div className="rounded-2xl border border-ink/10 bg-white p-4 text-sm leading-6 text-ink-soft">
            <p className="label">sound-effect slots</p>
            <p className="mt-1 font-display text-3xl font-black tabular-nums text-ink">
              {best?.strict.sfx_filled ?? "n/a"}/{best?.strict.sfx_slots ?? "n/a"}
            </p>
            <p>
              filled by {best ? short(best.label) : "the best follow-up"} ({DISPLAY_NAME} {anchor.strict.sfx_filled}/{anchor.strict.sfx_slots});{" "}
              {best?.strict.sfx_low_overlap ?? "n/a"} flagged for low reference overlap ({anchor.strict.sfx_low_overlap} on {DISPLAY_NAME}). chrF++ and
              the overlap flag measure text overlap with the reference spelling - a flagged effect can still suit the panel.
            </p>
          </div>
          <div className="rounded-2xl border border-ink/10 bg-white p-4 text-sm leading-6 text-ink-soft">
            <p className="label">large cloud models on newer scenes · 1 run, requires API key</p>
            <ul className="mt-1 space-y-1 font-mono text-xs">
              {data.frontier_fresh.map((f) => (
                <li key={f.model ?? f.source} className="flex justify-between gap-2">
                  <span>{modelName((f.model ?? "?").split("/").pop() ?? "?")}</span>
                  <span className="font-bold text-ink">{f4(f.mean)}</span>
                </li>
              ))}
            </ul>
            <p>
              Best local fresh score: {bestFresh ? `${short(bestFresh.label)} ${f4(bestFresh.fresh.mean)}` : "n/a"}
              {gpt41?.mean != null && bestFresh?.fresh.mean != null
                ? ` - ${modelName(gpt41.model ?? "gpt-4.1")} still leads by +${(gpt41.mean - bestFresh.fresh.mean).toFixed(4)}. A ratio under 100% is a gap, not parity.`
                : "."}
            </p>
          </div>
        </div>

        {widest && (widest.held.std ?? 0) > 0.01 ? (
          <div className="mt-4 rounded-2xl border border-dashed border-miss/40 bg-miss/5 p-4 text-sm leading-6 text-ink-soft">
            <p className="label text-miss-ink">run-to-run variation</p>
            <p>
              <strong className="text-ink">{short(widest.label)} swings the most</strong>: unseen-test {f4(widest.held.mean)} ± {f4(widest.held.std)} across
              seeds {widest.seeds?.join("/") ?? "42/43/44"} ({(widest.held.values ?? []).map((v) => v.toFixed(4)).join(", ")}). Rank gaps smaller than
              normal run-to-run variation are noise, including the {best ? f4(Math.abs((best.held.mean ?? 0) - anchorHeld)) : "n/a"} between the best follow-up and {DISPLAY_NAME}.
            </p>
          </div>
        ) : null}

        {skipped.length ? (
          <p className="mt-3 font-mono text-[11px] leading-5 text-over-ink">
            unfinished runs omitted: {skipped.map((s) => `${s.dir} (missing ${s.missing.join(", ")})`).join("; ")}
          </p>
        ) : null}
        <p className="mt-3 font-mono text-[11px] leading-5 text-ink-mute">
          source: eval_results_r5/ + eval_results_r6/ via {data.generator} · pairs:{" "}
          {Object.entries(pairs).map(([r, p]) => `${r} ${p.total_pairs ?? "?"} (${p.source})`).join(" · ") || "n/a"} · built {data.generated_at.slice(0, 10)}
        </p>
      </div>
    </div>
  );
}

const CEILING_COLS: Array<{ key: keyof CeilingMetrics; label: string; kind: "score" | "pct" | "pts" }> = [
  { key: "comicloc_score", label: "Composite", kind: "score" },
  { key: "json_valid_rate", label: "JSON", kind: "pct" },
  { key: "bubble_coverage_rate", label: "Coverage", kind: "pct" },
  { key: "sfx_coverage_rate", label: "SFX", kind: "pct" },
  { key: "bubble_fit_rate", label: "Fit", kind: "pct" },
  { key: "glossary_consistency_rate", label: "Glossary", kind: "pct" },
  { key: "chrf_pp", label: "chrF++", kind: "pts" },
];

function CeilingTable({ ceiling }: { ceiling: FrontierCeiling }) {
  const [split, setSplit] = useState<CeilingSplit>("heldout60");
  const byKey = new Map(ceiling.models.map((m) => [m.key, m]));
  const rows = ceiling.leaderboard[split].filter((r) => byKey.has(r.key)).map((r) => ({ ...r, model: byKey.get(r.key)! }));
  const champion = ceiling.models.find((m) => m.champion);
  const ratios = ceiling.champion_ratio[split];
  const splitInfo = ceiling.splits[split];
  const cell = (v: number | null, kind: "score" | "pct" | "pts") =>
    v === null ? "n/a" : kind === "score" ? v.toFixed(4) : kind === "pts" ? v.toFixed(2) : formatPercent(v);
  return (
    <div className="card mt-6 overflow-hidden">
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-ink/10 p-5">
        <div className="max-w-3xl">
          <p className="label">cloud-model reference · same scenes, 1 run (seed {ceiling.protocol.seed})</p>
          <h3 className="font-display text-2xl font-black text-ink">
            Three large cloud models, two local 4B models and the untrained base, on exactly the same {splitInfo.n_scenes} scenes.
          </h3>
          <p className="mt-1 text-sm leading-6 text-ink-soft">
            {split === "heldout60"
              ? `${splitInfo.n_scenes} unseen Pepper&Carrot scenes (${Object.entries(ceiling.splits.heldout60.languages).map(([l, n]) => `${n} ${l}`).join(" / ")}), the same sample as the White Circle audit.`
              : `${splitInfo.n_scenes} newer Korean, Chinese & Japanese scenes collected after training finished.`}{" "}
            Same pipeline, tools and generation settings (temperature {ceiling.protocol.temperature}, top-p {ceiling.protocol.top_p}, {ceiling.protocol.max_turns} turns max).
            {champion ? ` ${short(champion.label.replace("ComicLoc 4B · ", ""))} reaches ${Object.entries(ratios).map(([name, r]) => `${formatPercent(r)} of ${name.replace(" (OpenRouter)", "")}`).join(", ")} here.` : ""}
          </p>
        </div>
        <div className="seg">
          {(["heldout60", "fresh25"] as const).map((k) => (
            <button key={k} type="button" aria-pressed={split === k} onClick={() => setSplit(k)}>
              {k === "heldout60" ? `Unseen ${ceiling.splits.heldout60.n_scenes}` : `Newer ${ceiling.splits.fresh25.n_scenes}`}
            </button>
          ))}
        </div>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[760px] text-left text-sm">
          <thead className="bg-paper-deep/70 font-mono text-[11px] uppercase tracking-wide text-ink-mute">
            <tr>
              <th className="px-4 py-2">#</th>
              <th className="px-4 py-2">Model</th>
              <th className="px-4 py-2">Status</th>
              {CEILING_COLS.map((c) => (
                <th key={c.key} className="px-3 py-2 text-right">{c.label}</th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-ink/10">
            {rows.map(({ rank, model }) => (
              <tr key={model.key} className={cx(model.champion && "bg-fit/10")}>
                <td className="px-4 py-2.5 font-mono text-xs text-ink-mute">{rank}</td>
                <td className="px-4 py-2.5">
                  <p className={cx("font-semibold text-ink", model.champion && "font-black")}>{model.label}</p>
                  <p className="font-mono text-[10px] text-ink-mute">{model.model}</p>
                </td>
                <td className="px-4 py-2.5">
                  {model.kind === "frontier" ? (
                    <TonePill tone="warn">{model.via_openrouter ? "OpenRouter" : "API"} · reference only</TonePill>
                  ) : (
                    <TonePill tone="good">local · no API key</TonePill>
                  )}
                </td>
                {CEILING_COLS.map((c) => (
                  <td key={c.key} className={cx("px-3 py-2.5 text-right font-mono text-xs", c.key === "comicloc_score" ? "font-bold text-ink" : "text-ink-soft")}>
                    {cell(model[split][c.key], c.kind)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="space-y-1 border-t border-ink/10 bg-paper-deep/60 p-4 font-mono text-[11px] leading-5 text-ink-mute">
        <p>
          Reference check only: cloud rows needed paid API keys and are not part of the official no-key benchmark. The {DISPLAY_NAME} row is
          re-scored from its saved run-{ceiling.protocol.seed} answers with the same fixed grading script as the Base, R2 and GPT-4.1 rows.
        </p>
        {ceiling.notes.map((n) => (
          <p key={n}>{n}</p>
        ))}
        <p>
          source: {ceiling.source} · subset sha {splitInfo.eval_sha256.slice(0, 8)}
          {ceiling.openrouter_billed_usd != null ? ` · OpenRouter billed $${ceiling.openrouter_billed_usd.toFixed(2)}` : ""}
        </p>
      </div>
    </div>
  );
}

function find(set: EvalSet | undefined, key: string): RunSummary | undefined {
  return set?.runs.find((run) => run.key === key);
}

function AblationStory({ meta }: { meta: BundleMeta }) {
  const held = meta.metrics.eval_sets.find((set) => set.key === "held_out");
  const fresh = meta.metrics.eval_sets.find((set) => set.key === "fresh_unseen");
  const halo = meta.metrics.eval_sets.find((set) => set.key === "halo_validation");
  const hBase = find(held, "base");
  const hR1 = find(held, "r1_best");
  const hSft = find(held, "r2_sft");
  const hDet = find(held, "r2_det40");
  const hWc = find(held, "r2_wc40");
  const hWc80 = find(held, "r2_wc80");
  const fDet = find(fresh, "r2_det40");
  const fWc = find(fresh, "r2_wc40");
  const baseScore = mean(hBase, "comicloc_score");
  const wcScore = mean(hWc, "comicloc_score");
  const detScore = mean(hDet, "comicloc_score");
  const wcStd = hWc?.metrics?.comicloc_score?.std ?? null;
  const detStd = hDet?.metrics?.comicloc_score?.std ?? null;
  const sfxBase = mean(hBase, "sfx_coverage_rate");
  const sfxWc = mean(hWc, "sfx_coverage_rate");
  const fmt = (v: number | null, d = 4) => (v === null ? "n/a" : v.toFixed(d));
  return (
    <div className="card mt-6 overflow-hidden">
      <div className="border-b border-ink/10 bg-ink p-5 text-paper">
        <p className="font-mono text-xs uppercase tracking-[0.22em] text-gold">what actually worked</p>
        <h3 className="mt-2 font-display text-3xl font-black">Round 1 to Round 2: six versions, three test sets, one clear winner.</h3>
      </div>
      <div className="grid gap-0 md:grid-cols-2">
        <ul className="space-y-3 p-5 text-sm leading-6 text-ink-soft">
          <li className="flex gap-2">
            <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-fit" />
            <span>
              <strong className="text-ink">R2 WC-GRPO-40 won Round 2</strong>: {fmt(wcScore)} overall on unseen pages,{" "}
              {baseScore !== null && wcScore !== null ? `${(wcScore / baseScore).toFixed(2)}x the ${fmt(baseScore)} untrained base` : "n/a"}, beating
              R2 Det-GRPO-40 ({fmt(detScore)}) on all 10 metrics at once, with{" "}
              {wcStd !== null && detStd !== null ? `${(detStd / wcStd).toFixed(1)}x lower run-to-run variance` : "lower run-to-run variance"}.
            </span>
          </li>
          <li className="flex gap-2">
            <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-fit" />
            <span>
              <strong className="text-ink">Sound effects are where it separates</strong>: unseen-page SFX coverage{" "}
              {formatPercent(sfxWc ?? 0)} vs the base&apos;s {formatPercent(sfxBase ?? 0)} (
              {sfxWc && sfxBase ? `${(sfxWc / sfxBase).toFixed(1)}x` : "n/a"}). It is still the weakest sub-metric, but no longer a coin flip.
            </span>
          </li>
          <li className="flex gap-2">
            <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-accent" />
            <span>
              <strong className="text-ink">Step 80 trades score for fluency</strong>: R2 WC-GRPO-80 posts the highest text overlap with reference translations{" "}
              ({fmt(mean(hWc80, "chrf_pp"), 2)} chrF++) of any version, but its overall score dips to {fmt(mean(hWc80, "comicloc_score"))}. Step 40 gives the best overall balance.
            </span>
          </li>
        </ul>
        <ul className="space-y-3 border-t border-ink/10 p-5 text-sm leading-6 text-ink-soft md:border-l md:border-t-0">
          <li className="flex gap-2">
            <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-gold" />
            <span>
              <strong className="text-ink">On newer scenes it stays a near-tie, cleanly</strong>: R2 Det-40 edges the Round 2 best {fmt(mean(fDet, "comicloc_score"))}{" "}
              vs {fmt(mean(fWc, "comicloc_score"))} on 25 scenes collected after training, but the White Circle version makes zero formatting or tool errors:{" "}
              {formatPercent(mean(fWc, "json_valid_rate") ?? 0)} valid JSON, {formatPercent(mean(fWc, "zero_residual_script_rate") ?? 0)} no
              untranslated text, {formatPercent(mean(fWc, "tool_error_rate") ?? 0, 2)} tool errors.
            </span>
          </li>
          <li className="flex gap-2">
            <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-teal" />
            <span>
              <strong className="text-ink">Round 2 rebuilt the ladder</strong>: R2 SFT Ep2 alone reaches {fmt(mean(hSft, "comicloc_score"))}{" "}
              on unseen pages, already past the Round 1 best ({fmt(mean(hR1, "comicloc_score"))}); reinforcement learning then adds the White Circle grade on top.
            </span>
          </li>
          <li className="flex gap-2">
            <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-fit" />
            <span>
              <strong className="text-ink">Nothing was forgotten</strong>: every R2 version scores 100% on the 24-item general-capability probe,
              +1.4pp above the 98.6% base. Live in training, White Circle v2 scored{" "}
              {halo?.wc_verdicts ? `${halo.wc_verdicts.scored.toLocaleString("en-US")}/${halo.wc_verdicts.total.toLocaleString("en-US")}` : "all"} rollout
              events at 100% coverage with zero rate-limit errors.
            </span>
          </li>
        </ul>
      </div>
    </div>
  );
}

function GeneralCapability({ meta }: { meta: BundleMeta }) {
  const capability = meta.metrics.general_capability;
  const championKey = meta.metrics.champion_key ?? meta.showcase.trained_key;
  const championArm = capability?.arms.find((a) => a.key === championKey);
  if (!capability || !capability.arms.length) return null;
  const keys = Object.keys(capability.base_metrics);
  return (
    <div className="card p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="label">general capability retention</p>
          <h3 className="font-display text-2xl font-black text-ink">The specialist did not forget how to be a model.</h3>
        </div>
        <TonePill tone={capability.arms.every((arm) => arm.retention?.retained !== false) ? "good" : "bad"}>
          {capability.arms.every((arm) => arm.retention?.retained !== false)
            ? `all ${capability.arms.length} versions within normal variation`
            : `${capability.arms.filter((arm) => arm.retention?.retained !== false).length}/${capability.arms.length} versions within normal variation`}
        </TonePill>
      </div>
      <div className="mt-5 space-y-4">
        {keys.map((key) => (
          <div key={key}>
            <p className="mb-1 font-mono text-xs text-ink-soft">{key.replace(/_/g, " ")}</p>
            <div className="space-y-1.5">
              {capability.arms.map((arm) => {
                const value = arm.metrics[key]?.mean ?? 0;
                return (
                  <div key={`${key}-${arm.key}`} className="flex items-center gap-2">
                    <span className="w-32 shrink-0 truncate font-mono text-[11px] uppercase text-ink-mute" title={arm.label}>{arm.key.replace(/_/g, " ")}</span>
                    <ProgressBar value={value} tone={arm.key === "base" ? "warn" : "good"} />
                    <span className="w-14 text-right font-mono text-xs font-semibold text-ink">{formatPercent(value)}</span>
                  </div>
                );
              })}
            </div>
          </div>
        ))}
      </div>
      <p className="mt-4 font-mono text-xs text-ink-mute">
        n {capability.n_items} items · retention tolerance {formatNumber(capability.tolerance, 2)} · {championArm?.label.split(" · ")[0] ?? "best version"} delta{" "}
        {formatNumber(championArm?.retention?.delta ?? 0, 4)}
      </p>
    </div>
  );
}

function Stat2({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <div className="rounded-2xl bg-paper-deep p-3">
      <p className="label">{label}</p>
      <p className="font-display text-2xl font-black tabular-nums text-ink">{value}</p>
      {note ? <p className="mt-0.5 font-mono text-[11px] leading-4 text-ink-mute">{note}</p> : null}
    </div>
  );
}

function Round3Panel({ round3 }: { round3: Round3 }) {
  const p = round3.pipeline;
  const pending = round3.eval.status !== "ingested";
  return (
    <div className="card overflow-hidden">
      <div className="flex flex-col gap-3 border-b border-ink/10 bg-ink p-5 text-paper sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="font-mono text-xs uppercase tracking-[0.22em] text-gold">round 3 · how the synthetic dataset was built</p>
          <h3 className="mt-2 font-display text-3xl font-black">
            {pending ? "Round 3 data is built. GPU training results are not in yet." : "Round 3's synthetic dataset, generated, filtered and checked."}
          </h3>
        </div>
        <TonePill tone={pending ? "warn" : "good"}>
          {pending ? "R3 eval: pending GPU run" : `${round3.eval.ingested.length} Round 3 evaluations loaded`}
        </TonePill>
      </div>
      {p ? (
        <div className="grid gap-0 lg:grid-cols-3">
          <div className="space-y-3 p-5">
            <p className="label">1 · generate ({p.generation.generator_model})</p>
            <div className="grid grid-cols-2 gap-2">
              <Stat2 label="episodes kept" value={`${p.generation.episodes_kept}`} note={`of ${p.generation.episodes_requested} requested`} />
              <Stat2 label="scenes" value={p.generation.scenes.toLocaleString("en-US")} note={`${p.generation.split_episodes.train} train / ${p.generation.split_episodes.val} val episodes`} />
            </div>
            <p className="text-sm leading-6 text-ink-soft">
              {(Object.keys(p.generation.counts_by_lang) as Array<keyof typeof p.generation.counts_by_lang>)
                .map((lang) => `${lang} ${p.generation.counts_by_lang[lang].episodes} ep / ${p.generation.counts_by_lang[lang].scenes} scenes`)
                .join(" · ")}
              . {p.generation.genres.length} genres, and target speech levels per language (Korean, Japanese and Chinese each have casual and polite forms).
            </p>
            <p className="font-mono text-[11px] text-ink-mute">
              {p.generation.openai_calls} OpenAI calls · ~${p.generation.openai_usd_estimated.toFixed(2)} est. · {p.generation.prompt_version}
            </p>
          </div>
          <div className="space-y-3 border-t border-ink/10 p-5 lg:border-l lg:border-t-0">
            <p className="label">2 · quality filter (3 AI reviewers)</p>
            <div className="grid grid-cols-2 gap-2">
              <Stat2 label="passed critic" value={`${p.critic.episodes_passed}/${p.critic.episodes_judged}`} note={`ensemble mean ${p.critic.ensemble_mean_of_means.toFixed(2)} / 5`} />
              <Stat2 label="critic spend" value={`$${p.critic.openrouter_cost_usd.toFixed(2)}`} note="OpenRouter, this corpus" />
            </div>
            <ul className="space-y-1 font-mono text-[11px] leading-5 text-ink-soft">
              {Object.entries(p.critic.per_model).map(([model, v]) => (
                <li key={model} className="flex justify-between gap-2">
                  <span className="truncate">{model}</span>
                  <span className="shrink-0">mean {v.mean_score.toFixed(2)} · {v.calls} calls</span>
                </li>
              ))}
            </ul>
            <p className="text-xs leading-5 text-ink-mute">
              Pass rule: ensemble mean ≥ {p.critic.pass_rule.ensemble_mean_min}, every criterion ≥ {p.critic.pass_rule.criterion_mean_min}. {p.generation.episodes_kept} of the
              passing episodes were kept under an equal per-language cap ({p.generation.rejection_reason_counts.over_language_cap ?? 0} dropped as over-cap).
            </p>
          </div>
          <div className="space-y-3 border-t border-ink/10 p-5 lg:border-l lg:border-t-0">
            <p className="label">3 · check test overlap & package</p>
            <div className="grid grid-cols-2 gap-2">
              <Stat2 label="SFT v3 rows" value={p.built.counts.sft.train.toLocaleString("en-US")} note={`+ ${p.built.counts.sft.validation} validation`} />
              <Stat2 label="GRPO v3 rows" value={p.built.counts.grpo.train.toLocaleString("en-US")} note={`+ ${p.built.counts.grpo.validation} validation`} />
            </div>
            <div className="rounded-2xl border border-fit/25 bg-fit/10 p-3 text-sm leading-6 text-ink-soft">
              <strong className="text-fit-ink">
                {p.contamination.final.scene_n_exact + p.contamination.final.scene_n_near + p.contamination.final.bubble_n_exact + p.contamination.final.bubble_n_near} hits
              </strong>{" "}
              (exact + near, scene and bubble level) against both frozen evals:{" "}
              {Object.entries(p.contamination.protected).map(([name, v]) => `${name} ${v.sha256_prefix} (${v.rows} rows)`).join(" and ")}.
            </div>
            <p className="font-mono text-[11px] leading-5 text-ink-mute">
              {p.built.hub.join(" · ")} · {p.built.adversarial_grpo_rows} prompt-injection training rows ({Math.round(p.built.grpo_injection_fraction * 100)}% contain fake hidden instructions)
            </p>
          </div>
        </div>
      ) : (
        <p className="p-5 text-sm text-ink-soft">Round 3 pipeline manifests were not found when this bundle was built.</p>
      )}
      <div className="border-t border-ink/10 bg-paper-deep/70 p-4 font-mono text-xs leading-5 text-ink-soft">
        {pending ? (
          <>Round 3 GPU evaluation is pending. Until it lands, every chart above shows verified Round 1 + Round 2 results only.</>
        ) : (
          <>Ingested from {round3.eval.dir}/: {round3.eval.ingested.join(", ")}.</>
        )}
        {round3.eval.skipped.length ? (
          <span className="block text-over-ink-ink">
            Skipped: {round3.eval.skipped.map((s) => `${s.file} (${s.reason})`).join("; ")}
          </span>
        ) : null}
      </div>
    </div>
  );
}

function DotPlot({ rows, lo, hi, champion, reference }: {
  rows: Array<{ key: string; label: string; score: number; std: number }>;
  lo: number;
  hi: number;
  champion: { label: string; score: number; std: number };
  reference?: { label: string; score: number } | null;
}) {
  const x = (v: number) => `${((Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo)) * 100}%`;
  const all = [{ key: "champion", label: champion.label, score: champion.score, std: champion.std }, ...rows];
  const ticks = Array.from({ length: 5 }, (_, i) => lo + ((hi - lo) * i) / 4);
  return (
    <div className="space-y-1.5" role="img" aria-label={all.map((r) => `${r.label} ${r.score.toFixed(4)}`).join(", ")}>
      {all.map((r) => (
        <div key={r.key} className="grid grid-cols-[132px_minmax(0,1fr)_56px] items-center gap-2 sm:grid-cols-[170px_minmax(0,1fr)_60px]" title={`${r.label}: ${r.score.toFixed(4)} ± ${r.std.toFixed(4)}`}>
          <span className={cx("truncate text-xs", r.key === "champion" ? "font-bold text-fit-ink" : "font-semibold text-ink-soft")}>{r.label}</span>
          <div className="relative h-5">
            <div className="absolute inset-x-0 top-1/2 h-px bg-ink/10" />
            <div className="absolute inset-y-0 w-px border-l border-dashed border-fit" style={{ left: x(champion.score) }} />
            {reference ? <div className="absolute inset-y-0 w-px border-l border-dashed border-ink/50" style={{ left: x(reference.score) }} /> : null}
            <div className="absolute top-1/2 h-0.5 -translate-y-1/2 bg-ink/50" style={{ left: x(r.score - r.std), width: `calc(${x(r.score + r.std)} - ${x(r.score - r.std)})` }} />
            <div
              className={cx("absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white", r.key === "champion" ? "bg-fit" : colorFor(r.key))}
              style={{ left: x(r.score) }}
            />
          </div>
          <span className="text-right font-mono text-xs font-bold text-ink">{r.score.toFixed(4)}</span>
        </div>
      ))}
      <div className="grid grid-cols-[132px_minmax(0,1fr)_56px] gap-2 sm:grid-cols-[170px_minmax(0,1fr)_60px]">
        <span />
        <div className="relative h-4 font-mono text-[10px] text-ink-mute">
          {ticks.map((t) => (
            <span key={t} className="absolute -translate-x-1/2" style={{ left: x(t) }}>
              {t.toFixed(2)}
            </span>
          ))}
        </div>
        <span />
      </div>
      <p className="font-mono text-[11px] leading-4 text-ink-mute">
        dot = average of 3 runs, whisker = ±1 std dev · green dashed line = Round 2 best
        {reference ? ` · dark dashed line = ${reference.label} ${reference.score.toFixed(4)} (1 run, reference)` : ""} · axis starts at {lo.toFixed(2)}, not zero
      </p>
    </div>
  );
}

function Round3StudyCard({ study, meta }: { study: Round3Study; meta: BundleMeta }) {
  const held = meta.metrics.eval_sets.find((s) => s.key === "held_out");
  const fresh = meta.metrics.eval_sets.find((s) => s.key === "fresh_unseen");
  const frontier = meta.metrics.frontier_reference?.splits.held_out;
  const short = (label: string) => label.split(" · ")[0];
  const f4 = (v: number | null | undefined) => formatNumber(v ?? null, 4);
  const audit = meta.audits?.white_circle.find((a) => a.round === "R3") ?? meta.audits?.white_circle[meta.audits.white_circle.length - 1];
  const auditBest = audit ? [...audit.models].sort((a, b) => b.pass_rate_counting_empty_as_fail - a.pass_rate_counting_empty_as_fail)[0] : undefined;
  const scores = study.held_arms.map((a) => a.score).concat(study.champion.held, frontier?.reference.metrics?.comicloc_score?.mean ?? study.champion.held);
  const lo = Math.floor((Math.min(...study.held_arms.map((a) => a.score - a.std)) - 0.005) * 100) / 100;
  const hi = Math.ceil((Math.max(...scores) + 0.005) * 100) / 100;
  const final = study.wc_vs_det[study.wc_vs_det.length - 1];
  const earlier = study.wc_vs_det.slice(0, -1);
  const sfxDelta = final?.head_to_head.find((r) => r.metric === "sfx_coverage_rate")?.delta;
  const r2Sft = mean(find(held, "r2_sft"), "comicloc_score");
  const r3Sft = study.turns.r3_sft[study.turns.r3_sft.length - 1];
  const r3SftScore = mean(find(held, r3Sft?.key ?? ""), "comicloc_score");
  const chrfFreshArmScore = study.chrf_fresh ? mean(find(fresh, study.chrf_fresh.to.key), "comicloc_score") : null;
  const grpoTurns = study.turns.r3_grpo.map((t) => t.value ?? 0);
  const bullets: Array<{ tone: string; title: string; body: string }> = [
    {
      tone: "bg-fit",
      title: `${short(study.champion.label)} stayed ahead of every Round 3 version`,
      body: `${f4(study.champion.held)} ± ${f4(study.champion.held_std)} unseen-page score; the best Round 3 version, ${short(study.best_r3_held.label)}, reaches ${f4(study.best_r3_held.value)}.${
        auditBest ? ` It also has the highest live White Circle pass rate in the ${audit?.round} audit (${formatPercent(auditBest.pass_rate_counting_empty_as_fail)}, ${auditBest.label.replace(/_/g, " ")}).` : ""
      }`,
    },
    {
      tone: "bg-accent",
      title: "More synthetic examples raised text overlap, not overall score",
      body: `Unseen-page chrF++ ${formatNumber(study.chrf_held.from.value, 2)} → ${formatNumber(study.chrf_held.to.value, 2)} (${short(study.chrf_held.to.label)})${
        study.chrf_fresh
          ? `; newer-scene chrF++ ${formatNumber(study.chrf_fresh.from.value, 2)} → ${formatNumber(study.chrf_fresh.to.value, 2)} (${short(study.chrf_fresh.to.label)}, whose newer-scene overall score is ${f4(chrfFreshArmScore)}, so that fluency is not free)`
          : ""
      }.`,
    },
    {
      tone: "bg-teal",
      title: "Tool errors halved",
      body: `Held-out tool error rate ${formatPercent(study.tool_error_held.from.value, 2)} → ${formatPercent(study.tool_error_held.to.value, 2)} (${short(study.tool_error_held.to.label)}).`,
    },
  ];
  if (final) {
    bullets.push({
      tone: "bg-fit",
      title: `WC-GRPO beats Det-GRPO at step ${final.step}, a second round running`,
      body: `${f4(final.wc_score)} vs ${f4(final.det_score)}, ahead on ${final.wc_metric_wins}/${final.n_metrics} unseen-page metrics${
        sfxDelta !== undefined ? `, SFX +${(sfxDelta * 100).toFixed(1)}pp` : ""
      }. Not at every step: ${earlier.map((m) => `at step ${m.step} Det leads ${f4(m.det_score)} vs ${f4(m.wc_score)}`).join("; ")}.`,
    });
  }
  if (study.domain_mix?.synthetic_share !== null && study.domain_mix?.synthetic_share !== undefined) {
    bullets.push({
      tone: "bg-gold",
      title: "Off-domain data capped the score",
      body: `Round 3's training set is ${formatPercent(study.domain_mix.synthetic_share, 0)} AI-written comics (${study.domain_mix.by_source.openai_synthetic?.toLocaleString("en-US")} scenes) and ${formatPercent(study.domain_mix.peppercarrot_share, 0)} Pepper&Carrot (${study.domain_mix.by_source.peppercarrot?.toLocaleString("en-US")}); the test set is all Pepper&Carrot. More off-domain data lifted fluency without lifting the overall score.`,
    });
  }
  if (r3Sft?.value) {
    bullets.push({
      tone: "bg-miss",
      title: "Turn budget discipline matters",
      body: `The R3 SFT warm-up runs ${formatNumber(r3Sft.value, 2)} turns per page vs the champion's ${formatNumber(study.turns.champion.value, 2)} and scores ${f4(r3SftScore)} held-out (R2 SFT: ${f4(r2Sft)}). GRPO pulls every R3 arm back to ${formatNumber(Math.min(...grpoTurns), 2)}-${formatNumber(Math.max(...grpoTurns), 2)} turns and the composite recovers to ${f4(study.best_r3_held.value)}.`,
    });
  }
  return (
    <div className="card mt-6 overflow-hidden">
      <div className="border-b border-ink/10 bg-ink p-5 text-paper">
        <p className="font-mono text-xs uppercase tracking-[0.22em] text-gold">round 3 · scaling study</p>
        <h3 className="mt-2 font-display text-3xl font-black">
          {study.frontier_data ? `${study.frontier_data.episodes} new ${modelName(study.frontier_data.generator_model)} episodes, filtered by ${study.frontier_data.critic_models.length} AI reviewers: more fluent, no higher overall score.` : "Round 3: more fluent, no higher overall score."}
        </h3>
      </div>
      <div className="grid gap-0 lg:grid-cols-[1fr_1fr]">
        <div className="p-5">
          <p className="label mb-3">unseen-page score · every Round 3 version vs the Round 2 best</p>
          <DotPlot
            rows={study.held_arms.map((a) => ({ ...a, label: short(a.label) }))}
            lo={lo}
            hi={hi}
            champion={{ label: `${short(study.champion.label)} (R2)`, score: study.champion.held, std: study.champion.held_std }}
            reference={frontier?.reference.metrics?.comicloc_score?.mean ? { label: modelName(meta.metrics.frontier_reference?.model ?? "frontier"), score: frontier.reference.metrics.comicloc_score.mean } : null}
          />
        </div>
        <ul className="space-y-3 border-t border-ink/10 p-5 text-sm leading-6 text-ink-soft lg:border-l lg:border-t-0">
          {bullets.map((b) => (
            <li key={b.title} className="flex gap-2">
              <span className={cx("mt-2 h-1.5 w-1.5 shrink-0 rounded-full", b.tone)} />
              <span>
                <strong className="text-ink">{b.title}</strong>: {b.body}
              </span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

function ContaminationPanel({ meta }: { meta: BundleMeta }) {
  const contamination = meta.metrics.contamination;
  if (!contamination) return null;
  return (
    <div className="overflow-hidden rounded-3xl border border-fit/25 bg-fit/10">
      <div className="flex flex-col items-start gap-4 p-5 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <p className="label text-fit-ink">train/test overlap check</p>
          <h3 className="font-display text-4xl font-black tabular-nums text-fit-ink">{formatPercent(contamination.contamination_rate, 1)}</h3>
          <p className="mt-1 text-sm text-ink-soft">exact or near-duplicate overlap between training data and the protected Pepper&amp;Carrot test pages</p>
        </div>
        <TonePill tone="good">no overlap found</TonePill>
      </div>
      <div className="grid border-t border-fit/20 bg-white/70 sm:grid-cols-3">
        <div className="p-4">
          <p className="label">scene split</p>
          <p className="font-mono text-sm font-semibold text-ink">{contamination.scene.compared.reference} refs / {contamination.scene.compared.protected} protected</p>
          <p className="text-xs text-ink-mute">{contamination.scene.n_exact} exact · {contamination.scene.n_near} near</p>
        </div>
        <div className="border-t border-fit/20 p-4 sm:border-l sm:border-t-0">
          <p className="label">bubble split</p>
          <p className="font-mono text-sm font-semibold text-ink">{contamination.bubble.compared.reference} refs / {contamination.bubble.compared.protected} protected</p>
          <p className="text-xs text-ink-mute">{contamination.bubble.n_exact} exact · {contamination.bubble.n_near} near</p>
        </div>
        <div className="border-t border-fit/20 p-4 sm:border-l sm:border-t-0">
          <p className="label">row audit</p>
          <p className="font-mono text-sm font-semibold text-ink">{contamination.audit.checked} checked / {contamination.audit.total_rows} rows</p>
          <p className="text-xs text-ink-mute">{contamination.audit.n_errors} errors</p>
        </div>
      </div>
    </div>
  );
}

export function MetricsTab({ meta, rounds }: { meta: BundleMeta; rounds: RoundsData | null }) {
  const evalSets = meta.metrics.eval_sets;
  const [setKey, setSetKey] = useState(evalSets[0]?.key ?? "held_out");
  const evalSet = evalSets.find((set) => set.key === setKey) ?? evalSets[0];
  const championKey = meta.metrics.champion_key ?? meta.showcase.trained_key;
  const lateArms = rounds?.rounds.some((g) => g.id !== "R4" && g.arms.length) ?? false;
  return (
    <section>
      <SectionHeader
        eyebrow="Evaluation dashboard"
        title={`${evalSets[0]?.runs.length ?? 0} model versions in Rounds 1‑4${lateArms ? `, plus ${rounds?.rounds.filter((g) => g.id !== "R4").reduce((n, g) => n + g.arms.length, 0) ?? 0} follow-up versions` : ""}, 3 runs each.`}
      >
        <p>
          Every score comes directly from saved evaluation files (3 independent runs per model on the same fixed test scenes, temperature 0.7).
          The {meta.metrics.frontier_reference ? modelName(meta.metrics.frontier_reference.model) : "cloud-model"} card below is a
          separate 1-run reference on the same scenes and is kept out of the rankings.
        </p>
        <details className="mt-2 text-xs">
          <summary className="cursor-pointer font-mono text-ink-mute">Sources</summary>
          <p className="mt-1 font-mono leading-5 text-ink-mute">
            /data/demo_bundle.json · eval_results/ · eval_results_r2/
            {meta.round3?.eval.status === "ingested" ? ` · ${meta.round3.eval.dir}/` : ""}
            {meta.round4 ? ` · ${meta.round4.eval.dir}/` : ""}
            {lateArms ? ` · /data/rounds.json (built by ${rounds?.generator ?? "demo_artifacts/build_rounds.py"} from eval_results_r5/ and eval_results_r6/)` : ""}
          </p>
        </details>
      </SectionHeader>

      {meta.metrics.frontier_reference ? (
        <div className="mb-8">
          <FrontierCard meta={meta} />
        </div>
      ) : null}

      {meta.round4 ? <Round4Card r4={meta.round4} /> : null}
      {rounds ? <LateRoundsCard data={rounds} /> : null}
      {meta.metrics.frontier_ceiling ? <CeilingTable ceiling={meta.metrics.frontier_ceiling} /> : null}
      {meta.round4 || meta.metrics.frontier_ceiling ? <div className="mb-8" /> : null}

      <div className="mb-6 flex flex-col gap-3 rounded-2xl border border-ink/10 bg-white p-3 shadow-sm lg:flex-row lg:items-center lg:justify-between">
        <div className="seg flex-wrap">
          {evalSets.map((set) => (
            <button key={set.key} type="button" aria-pressed={evalSet.key === set.key} onClick={() => setSetKey(set.key)}>
              {set.label}
            </button>
          ))}
        </div>
        <p className="font-mono text-xs text-ink-mute">
          {evalSet.n_scenes} scenes{evalSet.seeds ? ` · seeds ${evalSet.seeds.join("/")}` : ""} · sha {evalSet.eval_sha256 ? evalSet.eval_sha256.slice(0, 8) : "in-run"}
        </p>
      </div>

      <div className={cx("grid gap-4 md:grid-cols-2", evalSet.runs.length > 4 ? "xl:grid-cols-3" : "xl:grid-cols-2")}>
        {evalSet.runs.map((run) => <OverviewCard key={run.key} run={run} champion={run.key === championKey} />)}
      </div>

      <MetricComparison evalSet={evalSet} />

      <AblationStory meta={meta} />

      {meta.round3?.study ? <Round3StudyCard study={meta.round3.study} meta={meta} /> : null}

      <div className="mt-6 grid gap-5 xl:grid-cols-[1.1fr_0.9fr]">
        <GeneralCapability meta={meta} />
        <div className="card p-5">
          <p className="label">composite weights</p>
          <h3 className="font-display text-2xl font-black text-ink">What the score rewards</h3>
          <div className="mt-5 space-y-3">
            {Object.entries(meta.metrics.composite_weights ?? {}).map(([key, weight]) => (
              <div key={key}>
                <div className="mb-1 flex items-center justify-between font-mono text-xs text-ink-soft">
                  <span>{metricMeta[key]?.label ?? key.replace(/_/g, " ")}</span>
                  <span>{Math.round(weight * 100)}%</span>
                </div>
                <ProgressBar value={weight} tone="accent" />
              </div>
            ))}
          </div>
          <div className="mt-5 rounded-2xl bg-paper-deep p-4 font-mono text-xs leading-5 text-ink-soft">
            unseen test file: {meta.eval_file}<br />
            sha256: {meta.eval_sha256.slice(0, 20)}...<br />
            showcase runs: {Object.entries(meta.showcase.scene_seeds).map(([sid, seed]) => `${sid.replace("pc_", "")} run ${seed}`).join(", ")}
          </div>
        </div>
      </div>

      <div className="mt-6">
        <ContaminationPanel meta={meta} />
      </div>

      {meta.round3 ? (
        <div className="mt-6">
          <Round3Panel round3={meta.round3} />
        </div>
      ) : null}
    </section>
  );
}
