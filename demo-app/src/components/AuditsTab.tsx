import { useState, type ReactNode } from "react";
import type { BundleMeta, Jury, JuryPair, JurySample, Lang, Round3Pipeline, Round3Study, Round4, WcAudit, WinTally } from "../types";
import type { RoundsData, WcAuditCompact } from "./MetricsTab";

type RegisterMix = Round3Pipeline["register_mix"];
import { cx, SectionHeader, TonePill } from "./ui";

// One hue per arm, validated together (dataviz validator: lightness, chroma, CVD and normal-vision checks pass).
// Gold sits under 3:1 contrast on white, so every bar carries a visible value label.
const ARM_COLOR: Record<string, string> = {
  Base: "#d7263d",
  "R2 SFT": "#0b8aa0",
  "R2 Det-GRPO": "#e4a41b",
  "R2 WC-GRPO": "#1a9e55",
  R2_Det: "#e4a41b",
  R2_WC: "#1a9e55",
  // Round 3 audit arms sit next to R2_WC in the same chart, so they get their own hues instead of reusing R2's.
  R3_Det: "#e4a41b",
  R3_WC60: "#7b4fd6",
  // Round 4 arms are audited next to the R2 anchor ("R2 WC-GRPO", green), so each gets its own hue.
  "R4 WC-ReST-EM": "#0b8aa0",
  "R4 WC-DPO-I1": "#e4a41b",
  "R4 WC-DPO-I2": "#7b4fd6",
  "R4 Champion Soup": "#16151a",
};
const TIE_COLOR = "#b9b3a8";
const ARM_LABEL: Record<string, string> = { Base: "Base", R2_WC: "R2 WC-GRPO-40", R2_Det: "R2 Det-GRPO-40" };

// "eval_results_r3/r3_det_step20.json" -> "R3 Det-GRPO-20"; falls back to the audit's own label.
function reportArmLabel(path: string, fallback: string): string {
  const m = path.match(/r(\d)_(sft|det|wc)_(?:step|ep)(\d+)\.json$/);
  if (!m) return fallback.replace(/_/g, " ");
  const arm = m[2] === "sft" ? "SFT Ep" : m[2] === "det" ? "Det-GRPO-" : "WC-GRPO-";
  return `R${m[1]} ${arm}${m[3]}`;
}
const LANG_LABEL: Record<Lang, string> = { ko: "Korean", zh: "Chinese", ja: "Japanese" };
const LANGS: Lang[] = ["ko", "zh", "ja"];

function armColor(label: string): string {
  return ARM_COLOR[label] ?? ARM_COLOR[label.replace(/^R3/, "R2")] ?? "#6d6a78";
}

function armLabel(label: string): string {
  return ARM_LABEL[label] ?? label.replace(/_/g, " ");
}

function judgeName(model: string): string {
  return model.split("/")[1] ?? model;
}

function pct(v: number, d = 1): string {
  return `${(v * 100).toFixed(d)}%`;
}

function HBar({ label, value, color, note, count, title }: { label: string; value: number; color: string; note?: string; count?: string; title: string }) {
  return (
    <div className="group grid grid-cols-[96px_minmax(0,1fr)_64px] items-center gap-2 sm:grid-cols-[136px_minmax(0,1fr)_72px]" title={title}>
      <span className="flex min-w-0 items-center gap-1.5 text-xs font-semibold text-ink-soft">
        <span className="h-2.5 w-2.5 shrink-0 rounded-sm" style={{ backgroundColor: color }} />
        <span className="truncate">{label}</span>
      </span>
      <div className="relative h-5 rounded-r bg-ink/[0.06]">
        <div className="h-full rounded-r transition-[filter] group-hover:brightness-110" style={{ width: `${Math.max(value * 100, 0.6)}%`, backgroundColor: color }} />
      </div>
      <span className="flex flex-col items-end">
        <span className="font-mono text-xs font-bold leading-4 text-ink">{pct(value)}</span>
        {count || note ? <span className="font-mono text-[10px] leading-3 text-ink-mute">{count}{count && note ? " · " : ""}<span className="whitespace-nowrap">{note}</span></span> : null}
      </span>
    </div>
  );
}

function DriftNote({ audit, study, registerMix }: { audit: WcAudit; study: Round3Study | null | undefined; registerMix: RegisterMix }) {
  const first = audit.models[0];
  const last = audit.models[audit.models.length - 1];
  const worst = [...LANGS].sort((a, b) => (last.per_language[b].flag_rate - first.per_language[b].flag_rate) - (last.per_language[a].flag_rate - first.per_language[a].flag_rate))[0];
  const steady = LANGS.filter((l) => l !== worst && Math.abs(last.per_language[l].flag_rate - first.per_language[l].flag_rate) <= 0.05);
  const mix = study?.domain_mix;
  const zhMix = registerMix?.zh;
  const wuxia = zhMix?.share.wuxia;
  const best = study?.best_r3_held;
  return (
    <div className="border-t border-miss/30 bg-miss/10 p-5 text-sm leading-6 text-ink-soft">
      <p className="label text-miss-ink">why Round 3 regressed on the live policy</p>
      <p className="mt-2">
        <strong className="text-ink">The drop is concentrated in {LANG_LABEL[worst]}.</strong> Its flag rate goes{" "}
        {audit.models.map((m) => `${pct(m.per_language[worst].flag_rate, 0)} (${reportArmLabel(m.report, m.label)})`).join(" → ")}
        {steady.length ? `, while ${steady.map((l) => `${LANG_LABEL[l]} moves at most 5 pts (${pct(first.per_language[l].flag_rate, 0)} → ${pct(last.per_language[l].flag_rate, 0)})`).join(" and ")}` : ""}.
        {worst === "zh" && wuxia !== undefined && zhMix
          ? ` In the Round 3 synthetic corpus, ${pct(wuxia)} of the ${zhMix.bubbles.toLocaleString("en-US")} Chinese bubbles are written in the martial-arts (wuxia) voice, the largest single share (${Object.entries(zhMix.share)
              .slice(0, 3)
              .map(([k, v]) => `${k} ${pct(v, 0)}`)
              .join(", ")}). Our reading, not a measured attribution: training on that mix pulls a martial-arts voice onto Pepper&Carrot's plain fantasy Chinese, more so the longer training runs, and the White Circle grader flags it.`
          : ""}
      </p>
      <p className="mt-2">
        {mix?.synthetic_share !== null && mix?.synthetic_share !== undefined
          ? `Round 3 trained on ${pct(mix.synthetic_share, 0)} AI-written / ${pct(mix.peppercarrot_share ?? 0, 0)} Pepper&Carrot scenes. `
          : ""}
        {best ? `The automatic score barely moves (${best.label.split(" · ")[0]} ${best.value?.toFixed(4)} vs the Round 2 best ${study?.champion.held.toFixed(4)}), so this voice drift is invisible to the automatic checks and only the White Circle grader catches it. ` : ""}
        That is why {reportArmLabel(first.report, first.label)} stayed the best at the end of that round.
      </p>
    </div>
  );
}

function Round4Note({ audit, r4 }: { audit: WcAudit; r4: Round4 }) {
  const wa = r4.wc_audit;
  if (!wa || wa.source !== audit.source) return null;
  const champ = audit.models.find((m) => m.label === wa.order[wa.order.length - 1]);
  const bestModel = audit.models.find((m) => m.label === wa.best);
  return (
    <div className="border-t border-fit/30 bg-fit/10 p-5 text-sm leading-6 text-ink-soft">
      <p className="label text-fit-ink">what round 4 changed on the live policy</p>
      <p className="mt-2">
        <strong className="text-ink">
          {wa.order.slice(1).every((k) => wa.pass_rate[k] > wa.pass_rate[wa.order[0]]) ? "Every Round 4 version passes more often than" : "Compared with"} the {wa.order[0]} anchor ({pct(wa.pass_rate[wa.order[0]])}).
        </strong>{" "}
        {bestModel
          ? `${wa.best}${wa.best.includes("ReST-EM") ? ", whose training data was filtered through this same grader," : ""} posts the highest pass rate at ${pct(wa.pass_rate[wa.best])}. `
          : ""}
        Round 4 versions in training order: {wa.order.slice(1).map((k) => `${k} ${pct(wa.pass_rate[k])}`).join(", ")}. The DPO rounds and the blend optimize
        for the same automatic score too, and give back part of the quality margin.
      </p>
      <p className="mt-2">
        Japanese improves most: its flag rate falls from {pct(wa.ja_flag.from.value, 0)} ({wa.ja_flag.from.label}) to {pct(wa.ja_flag.to.value, 0)} ({wa.ja_flag.to.label})
        {champ ? `, while Korean sits at ${pct(champ.per_language.ko.flag_rate, 0)} and Chinese at ${pct(champ.per_language.zh.flag_rate, 0)} for the Round 4 best` : ""}.
        {` ${wa.checks} checks / ${wa.events} events at ${wa.events_per_sec.toFixed(3)} ev/s, ${wa.retries} retries, ${pct(wa.coverage, 0)} coverage.`}
      </p>
    </div>
  );
}

function WhiteCircleAudit({ audit, study, registerMix, r4, picker }: { audit: WcAudit; study?: Round3Study | null; registerMix: RegisterMix; r4?: Round4 | null; picker?: ReactNode }) {
  const base = audit.models.find((m) => m.label === "Base");
  const last = audit.models[audit.models.length - 1];
  const first = audit.models[0];
  const prev = audit.models[audit.models.length - 2];
  const notImproved = prev ? LANGS.filter((l) => last.per_language[l].flag_rate >= prev.per_language[l].flag_rate) : [];
  const climbs = last.pass_rate_counting_empty_as_fail >= first.pass_rate_counting_empty_as_fail;
  const peak = audit.models.reduce((a, b) => (b.pass_rate_counting_empty_as_fail > a.pass_rate_counting_empty_as_fail ? b : a));
  const allBeatAnchor = audit.models.length > 2 && audit.models.slice(1).every((m) => m.pass_rate_counting_empty_as_fail > first.pass_rate_counting_empty_as_fail);
  const trained = audit.models.filter((m) => m.label !== "Base");
  const flagTrend = trained.length > 1 && trained[trained.length - 1].flag_rate > trained[0].flag_rate ? "rises" : "falls";
  return (
    <div className="card overflow-hidden">
      <div className="border-b border-ink/10 p-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="label">white circle · live check of unseen-page answers · {audit.round}</p>
            <h3 className="font-display text-2xl font-black text-ink sm:text-3xl">
              {allBeatAnchor && peak !== last
                ? `Every later version beats ${reportArmLabel(first.report, first.label)} (${pct(first.pass_rate_counting_empty_as_fail)}); ${peak.label} peaks at ${pct(peak.pass_rate_counting_empty_as_fail)}.`
                : climbs
                ? `Pass rate climbs ${pct(first.pass_rate_counting_empty_as_fail)} → ${pct(last.pass_rate_counting_empty_as_fail)} across the ladder.`
                : `${reportArmLabel(first.report, first.label)} still leads: pass rate ${audit.models.map((m) => pct(m.pass_rate_counting_empty_as_fail)).join(" vs ")}.`}
            </h3>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {picker}
            <TonePill tone="warn">side check · not the official score</TonePill>
            <TonePill tone="good">coverage {pct(audit.coverage.min_observed, 0)}</TonePill>
          </div>
        </div>
        <p className="mt-2 max-w-3xl text-sm leading-6 text-ink-soft">
          Saved answers from the unseen-page evaluation (run {audit.sample.eval_seed}) on {audit.sample.n_scenes} scenes ({audit.sample.per_language} each Korean, Chinese, Japanese)
          were sent to grader <span className="font-mono">{audit.policy.policy_id_prefix}</span> (view: {audit.policy.view}). The official benchmark needs no API key; this is a separate check.
        </p>
      </div>

      <div className="grid gap-0 lg:grid-cols-2">
        <div className="space-y-2.5 p-5">
          <p className="label">pass rate · empty answers count as fail</p>
          {audit.models.map((m) => (
            <HBar
              key={m.label}
              label={m.label.replace(/_/g, " ")}
              value={m.pass_rate_counting_empty_as_fail}
              color={armColor(m.label)}
              count={`${m.n - m.empty_answers - m.flagged}/${m.n}`}
              note={m.empty_answers ? `${m.empty_answers} empty` : undefined}
              title={`${m.label}: ${m.n - m.empty_answers - m.flagged}/${m.n} answered and unflagged`}
            />
          ))}
        </div>
        <div className="space-y-2.5 border-t border-ink/10 p-5 lg:border-l lg:border-t-0">
          <p className="label">flag rate · among answered scenes</p>
          {audit.models.map((m) => (
            <HBar
              key={m.label}
              label={m.label.replace(/_/g, " ")}
              value={m.flag_rate}
              color={armColor(m.label)}
              count={`${m.flagged}/${m.verdicts}`}
              note={m.verdicts < m.n ? `n=${m.verdicts}` : undefined}
              title={`${m.label}: ${m.flagged} flagged of ${m.verdicts} verdicts`}
            />
          ))}
        </div>
      </div>

      <div className="border-t border-ink/10 p-5">
        <p className="label">flag rate by source language</p>
        <div className="mt-3 grid gap-5 md:grid-cols-3">
          {LANGS.map((lang) => (
            <div key={lang} className="space-y-2">
              <p className="font-display text-lg font-black text-ink">{LANG_LABEL[lang]}</p>
              {audit.models.map((m) => {
                const v = m.per_language[lang];
                return (
                  <HBar
                    key={m.label}
                    label={m.label.replace(/_/g, " ")}
                    value={v.flag_rate}
                    color={armColor(m.label)}
                    count={`${v.flagged}/${v.verdicts}`}
                    note={v.verdicts < v.n ? `n=${v.verdicts}` : undefined}
                    title={`${m.label} · ${lang}: ${v.flagged} flagged of ${v.verdicts} verdicts (${v.empty_answers} empty)`}
                  />
                );
              })}
            </div>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-0 border-t border-ink/10 bg-paper-deep/60 text-sm leading-6 text-ink-soft md:grid-cols-2 [&>*]:min-w-0">
        <p className="p-4">
          {base ? (
            <>
              <strong className="text-ink">Read Base carefully.</strong>{" "}
              {`Base returned no answer on ${base.empty_answers}/${base.n} scenes, so its ${pct(base.flag_rate)} flag rate covers only ${base.verdicts} answered scenes. Counting empty answers as failures, it passes ${pct(base.pass_rate_counting_empty_as_fail)}.`}{" "}
            </>
          ) : null}
          Among the trained versions (all {audit.sample.n_scenes}/{audit.sample.n_scenes} answered) the flag rate {flagTrend}{" "}
          {trained.map((m) => pct(m.flag_rate)).join(" → ")}; Chinese goes{" "}
          {trained.map((m) => pct(m.per_language.zh.flag_rate, 0)).join(" → ")}.
          {prev && notImproved.length
            ? ` Not every language improves: from ${prev.label} to ${last.label}, ${notImproved
                .map((l) => `${LANG_LABEL[l]} goes ${pct(prev.per_language[l].flag_rate, 0)} → ${pct(last.per_language[l].flag_rate, 0)}`)
                .join(", ")}.`
            : null}
        </p>
        <p className="border-t border-ink/10 p-4 font-mono text-xs leading-5 [overflow-wrap:anywhere] md:border-l md:border-t-0">
          {audit.rate_limit.events_sent} events · {audit.rate_limit.requests} requests · {audit.rate_limit.observed_events_per_sec.toFixed(2)} ev/s observed (cap{" "}
          {audit.rate_limit.configured_events_per_sec}) · max {audit.rate_limit.max_events_in_any_1s_window} in any 1 s · {audit.rate_limit.retries} retries ·{" "}
          {audit.rate_limit.wall_seconds.toFixed(0)} s wall
          <br />
          source: {audit.source} · {audit.generated_at.slice(0, 10)}
          <br />
          arms: {audit.models.map((m) => `${m.label} = ${m.report}`).join(" · ")}
        </p>
      </div>
      {climbs ? null : <DriftNote audit={audit} study={study} registerMix={registerMix} />}
      {r4 ? <Round4Note audit={audit} r4={r4} /> : null}
    </div>
  );
}

function AuditLadder({ audits }: { audits: WcAudit[] }) {
  if (audits.length < 2) return null;
  return (
    <div className="card mb-5 p-5">
      <p className="label">white circle pass rate · every audited version, every round</p>
      <div className={cx("mt-3 grid gap-5 md:grid-cols-2", audits.length > 2 && "xl:grid-cols-3")}>
        {audits.map((a) => (
          <div key={a.round} className="space-y-2">
            <p className="font-display text-lg font-black text-ink">
              {a.round} audit · {a.sample.n_scenes} scenes · seed {a.sample.eval_seed}
            </p>
            {a.models.map((m) => (
              <HBar
                key={m.label}
                label={reportArmLabel(m.report, m.label)}
                value={m.pass_rate_counting_empty_as_fail}
                color={armColor(m.label)}
                count={`${m.n - m.empty_answers - m.flagged}/${m.n}`}
                note={m.empty_answers ? `${m.empty_answers} empty` : undefined}
                title={`${m.label}: ${m.n - m.empty_answers - m.flagged}/${m.n} answered and unflagged (${m.report})`}
              />
            ))}
          </div>
        ))}
      </div>
      <p className="mt-3 text-xs leading-5 text-ink-mute">
        Same grader ({audits.map((a) => a.policy.policy_id_prefix).filter((v, i, xs) => xs.indexOf(v) === i).join(", ")}), same scene sample. The Round 2 best is re-checked in R3 and R4 as the anchor; empty answers count as failures.
      </p>
    </div>
  );
}

function Stacked({ tally, a, b, label }: { tally: WinTally; a: string; b: string; label?: string }) {
  const parts: Array<{ key: string; n: number; color: string; name: string }> = [
    { key: "a", n: tally.a_wins, color: armColor(a), name: `${armLabel(a)} wins` },
    { key: "tie", n: tally.ties, color: TIE_COLOR, name: "ties" },
    { key: "b", n: tally.b_wins, color: armColor(b), name: `${armLabel(b)} wins` },
  ];
  return (
    <div>
      {label ? <p className="mb-1 font-mono text-[11px] text-ink-mute">{label}</p> : null}
      <div className="flex h-7 w-full gap-[2px] overflow-hidden rounded-md" role="img" aria-label={parts.map((p) => `${p.n} ${p.name}`).join(", ")}>
        {parts
          .filter((p) => p.n > 0)
          .map((p) => (
            <div
              key={p.key}
              className="flex min-w-[18px] items-center justify-center font-mono text-[11px] font-bold text-white transition-[filter] hover:brightness-110"
              style={{ flexGrow: p.n, flexBasis: 0, backgroundColor: p.color, color: (p.key === "tie" || p.color === "#e4a41b") ? "#16151a" : "#fff" }}
              title={`${p.n}/${tally.n} ${p.name} (${pct(p.n / tally.n)})`}
            >
              {p.n}
            </div>
          ))}
      </div>
    </div>
  );
}

function Legend({ a, b }: { a: string; b: string }) {
  return (
    <div className="flex flex-wrap gap-3 text-xs text-ink-soft">
      {[
        [armLabel(a), armColor(a)],
        ["tie", TIE_COLOR],
        [armLabel(b), armColor(b)],
      ].map(([name, color]) => (
        <span key={name} className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: color }} />
          {name}
        </span>
      ))}
    </div>
  );
}

function PairCard({ pair, index }: { pair: JuryPair; index: number }) {
  const all = pair.majority.all_scenes;
  const valid = pair.majority.valid_only;
  const kappa = pair.agreement.all_scenes.fleiss_kappa;
  const empties = (pair.candidate_status.a.empty ?? 0) + (pair.candidate_status.b.empty ?? 0);
  const hasEmpties = empties > 0;
  const fromEmpty = all.b_wins - valid.b_wins;
  const otherStatuses = (["a", "b"] as const).flatMap((side) =>
    Object.entries(pair.candidate_status[side])
      .filter(([status, n]) => status !== "valid" && status !== "empty" && n > 0)
      .map(([status, n]) => `${armLabel(side === "a" ? pair.a : pair.b)} had ${n} ${status} answer${n === 1 ? "" : "s"}`),
  );
  return (
    <div className="card overflow-hidden">
      <div className="border-b border-ink/10 p-5">
        <p className="label">pair {index + 1} · majority of 3 judges · {all.n} scenes</p>
        <h4 className="font-display text-2xl font-black text-ink">
          {armLabel(pair.a)} vs {armLabel(pair.b)}
        </h4>
        <p className="mt-1 font-mono text-xs text-ink-soft">
          {armLabel(pair.b)} {all.b_wins}–{all.ties}–{all.a_wins} (win–tie–loss) · {pct(all.b_win_rate)} win rate · Fleiss&apos; κ {kappa.toFixed(2)} · unanimous{" "}
          {pct(pair.agreement.all_scenes.unanimous_rate, 0)}
        </p>
      </div>
      <div className="space-y-4 p-5">
        <Legend a={pair.a} b={pair.b} />
        <Stacked tally={all} a={pair.a} b={pair.b} label={`all ${all.n} scenes`} />
        {hasEmpties ? <Stacked tally={valid} a={pair.a} b={pair.b} label={`only the ${valid.n} scenes where both sides answered`} /> : null}
        <div className="space-y-2 rounded-2xl bg-paper-deep p-3">
          <p className="label">per-judge votes (all scenes)</p>
          {pair.per_judge.map((j) => (
            <div key={j.model} className="grid grid-cols-[120px_minmax(0,1fr)] items-center gap-2 sm:grid-cols-[150px_minmax(0,1fr)]">
              <span className="truncate font-mono text-[11px] text-ink-soft" title={j.model}>
                {judgeName(j.model)}
              </span>
              <Stacked tally={j.all_scenes} a={pair.a} b={pair.b} />
            </div>
          ))}
        </div>
        {hasEmpties ? (
          <div className="rounded-2xl border border-miss/30 bg-miss/10 p-3 text-sm leading-6 text-ink-soft">
            <strong className="text-ink">Honesty check.</strong> {armLabel(pair.a)} left {pair.candidate_status.a.empty ?? 0} of {all.n} answers empty;{" "}
            {fromEmpty} of the {all.b_wins} wins for {armLabel(pair.b)} come from scenes outside the both-answered set. On the {valid.n} scenes where both sides answered, the jury splits{" "}
            {valid.a_wins}–{valid.ties}–{valid.b_wins} (win–tie–loss for {armLabel(pair.a)}, κ {pair.agreement.valid_only.fleiss_kappa.toFixed(2)})
            {valid.a_wins >= valid.b_wins
              ? `: when both answer, ${armLabel(pair.b)} does not win more often. Its edge is that it answers, not that each answer is better.`
              : "."}
          </div>
        ) : Math.abs(all.a_win_rate - all.b_win_rate) < 0.1 ? (
          <div className="rounded-2xl border border-fit/25 bg-fit/10 p-3 text-sm leading-6 text-ink-soft">
            {pair.a.includes("Det") || pair.b.includes("WC") ? (
              <>
                <strong className="text-ink">No fluency trade-off.</strong> Training against the White Circle grader leaves blind judges at a near coin flip
                ({all.b_wins}–{all.ties}–{all.a_wins}); mean overall scores per judge differ by at most{" "}
                {Math.max(...pair.per_judge.map((j) => Math.abs(j.mean_overall.a - j.mean_overall.b))).toFixed(3)} on a 1–5 scale.
              </>
            ) : (
              <>
                <strong className="text-ink">Near coin flip.</strong> Blind judges split {armLabel(pair.a)} {all.a_wins}, {armLabel(pair.b)} {all.b_wins}, with {all.ties} ties;
                mean overall scores per judge differ by at most{" "}
                {Math.max(...pair.per_judge.map((j) => Math.abs(j.mean_overall.a - j.mean_overall.b))).toFixed(3)} on a 1–5 scale.
              </>
            )}
            {otherStatuses.length ? ` (${otherStatuses.join("; ")}.)` : ""}
          </div>
        ) : null}
      </div>
    </div>
  );
}

function SampleCard({ sample, pair }: { sample: JurySample; pair: JuryPair }) {
  const winnerName = sample.winner === "tie" ? "tie" : armLabel(sample.winner === "a" ? pair.a : pair.b);
  return (
    <figure className="card flex h-full flex-col p-4">
      <div className="flex flex-wrap items-center gap-2">
        <TonePill tone="neutral">{sample.lang}</TonePill>
        <span className="font-mono text-[11px] text-ink-mute">{sample.scene_id}</span>
        <span className="ml-auto font-mono text-[11px] text-ink-soft">{judgeName(sample.judge)}</span>
      </div>
      <blockquote className="mt-3 flex-1 text-sm leading-6 text-ink">&ldquo;{sample.justification}&rdquo;</blockquote>
      <figcaption className="mt-3 space-y-1 border-t border-ink/10 pt-3 font-mono text-[11px] leading-4 text-ink-soft">
        <p>
          shown blind: Candidate 1 = {armLabel(sample.candidate_1)} · Candidate 2 = {armLabel(sample.candidate_2)}
        </p>
        <p>
          this judge: <span className="font-bold text-ink">{winnerName}</span> · majority:{" "}
          {sample.majority === "tie" ? "tie" : armLabel(sample.majority === "a" ? pair.a : pair.b)}
        </p>
      </figcaption>
    </figure>
  );
}

function JuryPanel({ jury, picker }: { jury: Jury; picker?: ReactNode }) {
  const ok = jury.usage.judge_calls - jury.usage.failed_judgments;
  return (
    <div className="space-y-5">
      <div className="rounded-3xl border border-ink/10 bg-ink p-5 text-paper sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="font-mono text-xs uppercase tracking-[0.22em] text-gold">openrouter · blind 3-family frontier jury · {jury.round}</p>
          {picker}
        </div>
        <h3 className="mt-2 font-display text-3xl font-black">Three model families judged the same {jury.sample.n_scenes} scenes without knowing which model wrote what.</h3>
        <div className="mt-4 grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-[4px] bg-white/5 p-3">
            <p className="font-mono text-[11px] uppercase tracking-wide text-paper/60">verdicts</p>
            <p className="font-display text-3xl font-black">
              {ok}/{jury.usage.judge_calls}
            </p>
            <p className="font-mono text-[11px] text-paper/60">{jury.usage.malformed_replies} malformed · {jury.usage.failed_judgments} failed</p>
          </div>
          <div className="rounded-[4px] bg-white/5 p-3">
            <p className="font-mono text-[11px] uppercase tracking-wide text-paper/60">judge agreement (Fleiss&apos; κ)</p>
            <p className="font-display text-3xl font-black">{jury.pairs.map((p) => p.agreement.all_scenes.fleiss_kappa.toFixed(2)).join(" / ")}</p>
            <p className="font-mono text-[11px] text-paper/60">
              {jury.pairs.length > 1 ? jury.pairs.map((_, i) => `pair ${i + 1}`).join(" / ") : "this pair"} · 0 = chance, 1 = unanimous
            </p>
          </div>
          <div className="rounded-[4px] bg-white/5 p-3">
            <p className="font-mono text-[11px] uppercase tracking-wide text-paper/60">OpenRouter spend</p>
            <p className="font-display text-3xl font-black">${jury.usage.cost_usd_recorded.toFixed(2)}</p>
            <p className="font-mono text-[11px] text-paper/60">recorded across all billed calls</p>
          </div>
          <div className="rounded-[4px] bg-white/5 p-3">
            <p className="font-mono text-[11px] uppercase tracking-wide text-paper/60">judges</p>
            <ul className="mt-1 space-y-0.5 font-mono text-[11px] text-paper/85">
              {jury.judges.map((j) => (
                <li key={j.model}>{j.model}</li>
              ))}
            </ul>
          </div>
        </div>
        <p className="mt-4 max-w-4xl text-sm leading-6 text-paper/70">
          Each judge sees the source scene and two anonymous translations in an order randomized per scene, then scores {jury.protocol.criteria.map((c) => c.replace(/_/g, " ")).join(", ")} (1–5)
          without seeing the official translation. A separate check on saved unseen-page answers; the official score needs no API key.
        </p>
      </div>

      <div className="grid gap-5 xl:grid-cols-2">
        {jury.pairs.map((pair, i) => (
          <PairCard key={`${pair.a}-${pair.b}`} pair={pair} index={i} />
        ))}
      </div>

      {jury.samples.length ? (
        <div>
          <p className="label mb-3">real judge justifications, quoted verbatim ({jury.samples.length} of {ok})</p>
          <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
            {jury.samples.map((s) => (
              <SampleCard key={`${s.pair}-${s.scene_id}-${s.judge}`} sample={s} pair={jury.pairs[s.pair]} />
            ))}
          </div>
        </div>
      ) : null}
      <p className="font-mono text-[11px] text-ink-mute">
        source: {jury.source} · {jury.generated_at.slice(0, 10)} · sample aligned with {jury.sample.aligned_with}
      </p>
    </div>
  );
}

// Compact replay of data/wc_audit_report_r4.json via rounds.json, only when the main bundle carries no R4 audit.
function R4AuditFallback({ audit }: { audit: WcAuditCompact }) {
  return (
    <div className="card mb-5 overflow-hidden">
      <div className="border-b border-ink/10 p-5">
        <p className="label">white circle · live check of unseen-page answers · R4</p>
        <p className="mt-1 text-sm leading-6 text-ink-soft">
          This replays the saved answers from <code className="rounded bg-ink/5 px-1 font-mono text-[0.9em]">{audit.source}</code>{" "}
          ({audit.n_scenes} scenes, run {audit.eval_seed}, grader {audit.policy_id_prefix}). A scene passes if the model answered and no rule flagged it;
          empty answers count as failures.
        </p>
      </div>
      <div className="space-y-2.5 p-5">
        <p className="label">pass rate · empty answers count as fail</p>
        {audit.order.map((label) => {
          const m = audit.models[label];
          if (!m) return null;
          return (
            <HBar
              key={label}
              label={label.replace(/_/g, " ")}
              value={m.pass_rate ?? 0}
              color={armColor(label)}
              count={m.flag_rate != null ? `${pct(m.flag_rate)} flagged` : undefined}
              note={m.empty_answers ? `${m.empty_answers} empty` : undefined}
              title={`${label}: ${m.flag_rate != null ? pct(m.flag_rate) : "n/a"} flag rate over ${m.n} scenes`}
            />
          );
        })}
      </div>
    </div>
  );
}

function LateAuditNote({ data, hasR4Audit }: { data: RoundsData; hasR4Audit: boolean }) {
  const late = data.rounds.filter((g) => g.id !== "R4").flatMap((g) => g.arms);
  if (!late.length) return null;
  const champ = data.wc_audit_r4?.models["R4 Champion Soup"];
  return (
    <div className="card mt-5 border-dashed border-miss/40 bg-miss/5 p-5 text-sm leading-6 text-ink-soft">
      <p className="label text-miss-ink">audit coverage</p>
      <p className="mt-2">
        <strong className="text-ink">No Round 5 or Round 6 version has a White Circle check</strong> - all {late.length} follow-up versions are unchecked.
        {hasR4Audit ? " The R4 check above" : " The R4 check"}
        {data.wc_audit_r4 ? ` (${data.wc_audit_r4.source})` : ""} covers R4 versions only
        {champ?.pass_rate != null ? `; ComicLoc-4B's ${pct(champ.pass_rate)} pass rate there is not an R5/R6 result.` : "."}
      </p>
    </div>
  );
}

function RoundPicker<T extends { round: string }>({ items, value, onChange, className }: { items: T[]; value: number; onChange: (i: number) => void; className?: string }) {
  if (items.length < 2) return null;
  return (
    <div className={cx("seg", className)}>
      {items.map((item, i) => (
        <button key={item.round} type="button" aria-pressed={value === i} onClick={() => onChange(i)}>
          {item.round}
        </button>
      ))}
    </div>
  );
}

export function AuditsTab({ meta, rounds }: { meta: BundleMeta; rounds: RoundsData | null }) {
  const audits = meta.audits?.white_circle ?? [];
  const juries = meta.audits?.jury ?? [];
  const [wcIx, setWcIx] = useState(audits.length - 1);
  const [juryIx, setJuryIx] = useState(juries.length - 1);
  const hasR4Audit = audits.some((a) => a.round === "R4");
  return (
    <section>
      <SectionHeader eyebrow="Partner audits" title="Two outside checks on the same 60 unseen test scenes.">
        <p>
          Both read the saved answers from the frozen unseen-page evaluation and never touch the official score.
        </p>
        <details className="mt-2 text-xs">
          <summary className="cursor-pointer font-mono text-ink-mute">Sources</summary>
          <p className="mt-1 font-mono leading-5 text-ink-mute">
            {[...audits.map((a) => a.source), ...juries.map((j) => j.source)].join(" · ")}
          </p>
        </details>
      </SectionHeader>
      {audits.length ? (
        <>
          <AuditLadder audits={audits} />
          <WhiteCircleAudit
            audit={audits[wcIx]}
            study={meta.round3?.study}
            registerMix={meta.round3?.pipeline?.register_mix}
            r4={meta.round4}
            picker={<RoundPicker items={audits} value={wcIx} onChange={setWcIx} />}
          />
        </>
      ) : (
        <p className={cx("card p-5 text-sm text-ink-soft")}>No White Circle audit report was present at build time.</p>
      )}
      {!hasR4Audit && rounds?.wc_audit_r4 ? <div className="mt-5"><R4AuditFallback audit={rounds.wc_audit_r4} /></div> : null}
      {rounds ? <LateAuditNote data={rounds} hasR4Audit={hasR4Audit} /> : null}
      <div className="mt-8">
        {juries.length ? (
          <JuryPanel jury={juries[juryIx]} picker={<RoundPicker items={juries} value={juryIx} onChange={setJuryIx} className="seg-dark" />} />
        ) : (
          <p className="card p-5 text-sm text-ink-soft">No OpenRouter jury report was present at build time.</p>
        )}
      </div>
    </section>
  );
}
