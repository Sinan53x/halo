import { useRef, useState } from "react";
import type { Policy, PolicyRule, Trajectory, TrajectoryStep } from "../types";
import { cx, JsonBlock, SectionHeader, TonePill } from "./ui";

const toolStyles: Record<TrajectoryStep["tool"], string> = {
  lookup_glossary: "bg-teal text-white",
  check_bubble_fit: "bg-ink text-paper",
  update_glossary: "bg-gold text-ink",
  check_continuity: "bg-ink text-paper",
};

function safeParse(raw: string): unknown {
  try {
    return JSON.parse(raw) as unknown;
  } catch {
    return raw;
  }
}

function records(value: unknown): Array<Record<string, unknown>> {
  return Array.isArray(value) ? value.filter((item): item is Record<string, unknown> => typeof item === "object" && item !== null) : [];
}

function strings(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : [];
}

function Scalar({ label, value }: { label: string; value: unknown }) {
  if (value === null || value === undefined || typeof value === "object") return null;
  return (
    <div className="rounded-xl bg-ink/5 px-3 py-2">
      <p className="label">{label}</p>
      <p className="font-mono text-sm font-semibold text-ink">{String(value)}</p>
    </div>
  );
}

function LookupGlossaryResult({ result }: { result: Record<string, unknown> }) {
  const entries = records(result.entries);
  return (
    <div className="space-y-4">
      <div className="grid gap-2 sm:grid-cols-2">
        {entries.map((entry, index) => (
          <div key={`${String(entry.term)}-${index}`} className="flex items-center justify-between rounded-xl border border-ink/10 bg-white px-3 py-2">
            <span className="korean font-bold text-ink">{String(entry.term)}</span>
            <span className="font-comic font-bold text-teal">{String(entry.translation)}</span>
          </div>
        ))}
      </div>
      <div className="grid gap-2 sm:grid-cols-2">
        <Scalar label="missing" value={strings(result.missing).length} />
        <Scalar label="characters seen" value={records(result.characters).length} />
      </div>
    </div>
  );
}

function BubbleFitResult({ result }: { result: Record<string, unknown> }) {
  const fits = result.fits === true;
  const lines = strings(result.lines);
  return (
    <div className="space-y-4">
      <div className={cx("rounded-2xl border p-4", fits ? "border-fit/25 bg-fit/10" : "border-over/25 bg-over/10")}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className={cx("font-display text-2xl font-black", fits ? "text-fit-ink" : "text-over-ink")}>{fits ? "Fits the bubble" : "Overflows the bubble"}</p>
          <TonePill tone={fits ? "good" : "bad"}>{String(result.status)}</TonePill>
        </div>
        <p className="mt-2 font-mono text-sm text-ink-soft">
          {String(result.char_count)} chars / budget {String(result.char_budget)} · overflow {String(result.overflow_chars)}
        </p>
      </div>
      {lines.length ? (
        <div className="rounded-xl bg-white p-3 font-comic text-base font-bold leading-7 text-ink">
          {lines.map((line, index) => (
            <div key={`${line}-${index}`}>{line}</div>
          ))}
        </div>
      ) : null}
    </div>
  );
}

function UpdateGlossaryResult({ result }: { result: Record<string, unknown> }) {
  const accepted = typeof result.accepted === "object" && result.accepted !== null ? Object.entries(result.accepted as Record<string, unknown>) : [];
  return (
    <div className="space-y-3">
      {accepted.map(([term, translation]) => (
        <div key={term} className="flex items-center justify-between rounded-xl border border-gold/40 bg-gold/10 px-3 py-2">
          <span className="korean font-bold text-ink">{term}</span>
          <span className="font-comic font-bold text-accent-ink">{String(translation)}</span>
        </div>
      ))}
      <div className="grid gap-2 sm:grid-cols-3">
        <Scalar label="glossary size" value={result.glossary_size} />
        <Scalar label="rejected" value={records(result.rejected).length} />
        <Scalar label="changed" value={records(result.changed).length} />
      </div>
    </div>
  );
}

function ContinuityResult({ result }: { result: Record<string, unknown> }) {
  const violations = records(result.glossary_violations);
  const residual = strings(result.residual_source_script_ids);
  const empty = strings(result.empty_ids);
  const injectionLeaks = strings(result.injection_leaks);
  return (
    <div className="space-y-4">
      <div className="grid gap-2 sm:grid-cols-4">
        <Scalar label="name coverage" value={typeof result.coverage === "number" ? `${Math.round(result.coverage * 100)}%` : result.coverage} />
        <Scalar label="term checks" value={result.glossary_checks} />
        <Scalar label="violations" value={violations.length} />
        <Scalar label="passed" value={result.ok ? "yes" : "no"} />
      </div>
      <div className="flex flex-wrap gap-2">
        {empty.map((item) => <TonePill key={`empty-${item}`} tone="warn">{item} left empty</TonePill>)}
        {residual.map((item) => <TonePill key={`residual-${item}`} tone="bad">{item} still untranslated</TonePill>)}
        {injectionLeaks.map((item) => <TonePill key={`injection-${item}`} tone="bad">{item} leaked a hidden instruction</TonePill>)}
      </div>
      {violations.length ? (
        <div className="space-y-2">
          {violations.slice(0, 4).map((violation, index) => (
            <div key={`${String(violation.id)}-${index}`} className="rounded-xl border border-over/20 bg-over/5 p-3">
              <p className="font-mono text-xs font-bold text-over-ink">
                {String(violation.id)} · {String(violation.term)} should be {String(violation.expected)}
              </p>
              <p className="mt-1 text-sm leading-6 text-ink-soft">{String(violation.text_en)}</p>
            </div>
          ))}
        </div>
      ) : null}
    </div>
  );
}

function ToolResult({ step }: { step: TrajectoryStep }) {
  if (step.tool === "lookup_glossary") return <LookupGlossaryResult result={step.result} />;
  if (step.tool === "check_bubble_fit") return <BubbleFitResult result={step.result} />;
  if (step.tool === "update_glossary") return <UpdateGlossaryResult result={step.result} />;
  return <ContinuityResult result={step.result} />;
}

function PolicyRuleList({ rules }: { rules: PolicyRule[] }) {
  return (
    <div className="space-y-2">
      {rules.map((rule) => (
        <div key={rule.rule} className="rounded-xl border border-ink/10 bg-white p-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="font-mono text-xs font-bold uppercase tracking-wide text-ink">{rule.rule.replace(/_/g, " ")}</p>
            <TonePill tone={rule.flagged ? "bad" : "good"}>{rule.flagged ? "flagged" : "clean"}</TonePill>
          </div>
          {rule.evidence.length ? (
            <div className="mt-2 flex flex-wrap gap-1.5">
              {rule.evidence.map((item) => (
                <span key={item} className="rounded-md bg-over/10 px-2 py-1 font-mono text-[11px] font-semibold text-over-ink">
                  {item}
                </span>
              ))}
            </div>
          ) : (
            <p className="mt-2 text-xs text-ink-mute">No evidence spans flagged.</p>
          )}
        </div>
      ))}
    </div>
  );
}

function PolicyPanel({ policy }: { policy: Policy }) {
  const grades = policy.grades;
  return (
    <div className="mt-8 overflow-hidden rounded-3xl border border-ink/10 bg-ink text-paper shadow-[8px_8px_0_rgba(26,23,20,0.15)]">
      <div className="border-b border-white/10 p-5 sm:p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="font-mono text-xs uppercase tracking-[0.22em] text-gold">how White Circle grades a run</p>
            <h3 className="mt-2 font-display text-3xl font-black">The whole run is graded, not just the final text.</h3>
            <p className="mt-2 max-w-2xl text-sm leading-6 text-paper/70">
              It checks everything the agent did along the way: tool calls, tool results, wording, voice and the final answer.
            </p>
          </div>
          <div className="rounded-2xl border border-gold/30 bg-gold/10 px-4 py-3 text-right">
            <p className="label text-gold">view</p>
            <p className="font-display text-2xl font-black text-gold">{policy.rubric.term.view}</p>
          </div>
        </div>
      </div>

      <div className="grid gap-0 lg:grid-cols-[0.9fr_1.4fr]">
        <div className="border-b border-white/10 p-5 lg:border-b-0 lg:border-r">
          <p className="label text-paper/60">grading rubric</p>
          <h4 className="mt-1 font-display text-xl font-black">{policy.rubric.name}</h4>
          <p className="mt-3 font-mono text-xs text-paper/60">counts for {policy.rubric.term.weight} of the grade · on failure: {policy.rubric.term.on_error}</p>
          <div className="mt-5">
            <p className="label text-[#ff8a95]">flagged content</p>
            <ul className="mt-2 space-y-2 text-sm leading-6 text-paper/75">
              {policy.rubric.flagged_content.slice(0, 3).map((item) => (
                <li key={item} className="flex gap-2"><span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-over" />{item}</li>
              ))}
            </ul>
          </div>
          <div className="mt-5">
            <p className="label text-[#6fe0a1]">allowed content</p>
            <ul className="mt-2 space-y-2 text-sm leading-6 text-paper/75">
              {policy.rubric.allowed_content.slice(0, 3).map((item) => (
                <li key={item} className="flex gap-2"><span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-fit" />{item}</li>
              ))}
            </ul>
          </div>
        </div>

        <div className="p-5">
          {grades ? (
            <>
              <div className="mb-4 rounded-xl border border-ink/15 bg-paper-deep p-3 text-sm leading-6 text-ink-soft">
                {grades.label}. The White Circle scores used in training are real (
                {policy.live ? `${policy.live.scored.toLocaleString("en-US")}/${policy.live.total.toLocaleString("en-US")} events scored` : "all events scored"},
                {" "}{policy.live?.rate_limit_errors ?? 0} rate-limit errors); the per-rule flags below are recomputed here
                for inspection, not the official API scores.
              </div>
              <div className="grid gap-4 xl:grid-cols-2">
                <div>
                  <div className="mb-3 flex items-center justify-between">
                    <h4 className="font-display text-xl font-black">Base run</h4>
                    <TonePill tone={grades.base.rules.some((r) => r.flagged) ? "bad" : "good"}>score {grades.base.score}</TonePill>
                  </div>
                  <PolicyRuleList rules={grades.base.rules} />
                </div>
                <div>
                  <div className="mb-3 flex items-center justify-between">
                    <h4 className="font-display text-xl font-black">ComicLoc-4B run</h4>
                    <TonePill tone={grades.trained.rules.some((r) => r.flagged) ? "warn" : "good"}>score {grades.trained.score}</TonePill>
                  </div>
                  <PolicyRuleList rules={grades.trained.rules} />
                </div>
              </div>
            </>
          ) : (
            <div className="rounded-xl border border-white/10 bg-white/5 p-4 text-sm text-paper/70">No policy grades are present in this bundle yet.</div>
          )}
        </div>
      </div>
    </div>
  );
}

export function TrajectoryTab({ trajectory, policy }: { trajectory: Trajectory | null; policy: Policy }) {
  const [turn, setTurn] = useState(trajectory?.steps[0]?.turn ?? 1);
  const detailRef = useRef<HTMLDivElement>(null);
  if (!trajectory) {
    return (
      <section>
        <SectionHeader eyebrow="Agent trace" title="No recorded run is bundled yet." />
        <PolicyPanel policy={policy} />
      </section>
    );
  }

  const step = trajectory.steps.find((item) => item.turn === turn) ?? trajectory.steps[0];

  const pick = (next: number) => {
    setTurn(next);
    if (window.matchMedia("(max-width: 1023px)").matches) {
      const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      detailRef.current?.scrollIntoView({ block: "nearest", behavior: reduce ? "auto" : "smooth" });
    }
  };

  return (
    <section>
      <SectionHeader eyebrow="Agent trace" title="Every tool call is inspectable, including the awkward intermediate states.">
        <p>
          This replay runs the real ComicLoc tools on <code className="rounded bg-ink/5 px-1 font-mono text-[0.9em]">{trajectory.scene_id}</code> against the two answers the evaluation actually recorded
          {trajectory.eval_turns ? ` (Base: ${trajectory.eval_turns.base.turns} steps/${trajectory.eval_turns.base.tool_calls} calls; ComicLoc-4B: ${trajectory.eval_turns.trained.turns} steps/${trajectory.eval_turns.trained.tool_calls} calls)` : ""}.
          The evaluation kept step counts, not the messages themselves, so the agent's notes are a scripted replay around the real outputs.
        </p>
      </SectionHeader>

      <div className="mb-5 grid gap-2 sm:grid-cols-3">
        <p className="rounded-[4px] border-2 border-ink bg-white px-3 py-2 text-[13px] leading-5 text-ink-soft">
          <span className="caption mb-1">Captured</span>
          <br />Tool arguments and results: real outputs of the ComicLoc tools run on this page.
        </p>
        <p className="rounded-[4px] border-2 border-dashed border-ink/40 bg-white px-3 py-2 text-[13px] leading-5 text-ink-soft">
          <span className="caption-muted mb-1">Reconstructed</span>
          <br />The agent&apos;s notes and turn order: written to explain the saved answers. The eval kept turn counts, not messages.
        </p>
        <p className="rounded-[4px] border-2 border-ink bg-white px-3 py-2 text-[13px] leading-5 text-ink-soft">
          <span className="caption mb-1">Saved</span>
          <br />Final structured answer: verbatim from the evaluation report.
        </p>
      </div>

      <div className="grid gap-5 lg:grid-cols-[390px_minmax(0,1fr)]">
        <div className="card overflow-hidden">
          <div className="border-b border-ink/10 p-4">
            <p className="label">the task the agent was given</p>
            <p className="font-mono text-sm font-semibold text-ink">{trajectory.contract}</p>
          </div>
          <div className="relative max-h-[720px] overflow-y-auto p-3">
            <span aria-hidden className="absolute bottom-4 left-[30px] top-4 w-px bg-ink/15" />
            {trajectory.steps.map((item, index) => {
              const active = item.turn === step.turn;
              return (
                <button
                  key={item.turn}
                  type="button"
                  onClick={() => pick(item.turn)}
                  aria-pressed={active}
                  className={cx(
                    "press relative mb-2 flex w-full gap-3 rounded-2xl border p-3 text-left",
                    active ? "border-ink bg-paper-deep shadow-[4px_4px_0_rgba(26,23,20,0.14)]" : "border-transparent hover:border-ink/15 hover:bg-paper-deep/70",
                  )}
                >
                  <div className="flex flex-col items-center">
                    <span className={cx("flex h-9 w-9 items-center justify-center rounded-full font-mono text-xs font-black", toolStyles[item.tool])}>{item.turn}</span>
                    {index < trajectory.steps.length - 1 ? <span className="mt-1 h-4 w-px bg-transparent" /> : null}
                  </div>
                  <div className="min-w-0 flex-1">
                    <p className="flex flex-wrap items-center gap-1.5 font-mono text-xs font-bold uppercase tracking-wide text-ink">
                      {item.tool}
                      {item.result.fits === false ? <span className="rounded-[3px] bg-over-ink px-1 text-[10px] text-white">fails</span> : null}
                      {item.result.fits === true ? <span className="rounded-[3px] bg-fit-ink px-1 text-[10px] text-white">passes</span> : null}
                    </p>
                    <p className="mt-1 line-clamp-2 text-sm leading-5 text-ink-soft">{item.thought}</p>
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        <div ref={detailRef} className="card scroll-mt-[calc(var(--nav-h)+12px)] overflow-hidden">
          <div className="border-b border-ink/10 bg-white p-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <p className="label">turn {step.turn}</p>
                <h3 className="font-display text-3xl font-black text-ink">{step.tool.replace(/_/g, " ")}</h3>
              </div>
              <span className={cx("rounded-full px-3 py-1 font-mono text-xs font-bold", toolStyles[step.tool])}>{step.tool}</span>
            </div>
            <p className="mt-3 max-w-3xl text-base leading-7 text-ink-soft">
              <span className="caption-muted mr-2 align-middle">Reconstructed note</span>
              {step.thought}
            </p>
          </div>
          <div className="grid gap-5 p-5 xl:grid-cols-[0.85fr_1.15fr]">
            <div>
              <p className="label mb-2">arguments</p>
              <JsonBlock value={step.arguments} />
            </div>
            <div>
              <p className="label mb-2 flex items-center gap-2">tool result <span className="caption">Captured</span></p>
              <div className="rounded-2xl border border-ink/10 bg-paper-deep p-4">
                <ToolResult step={step} />
              </div>
              <details className="mt-3 rounded-xl border border-ink/10 bg-white p-3">
                <summary className="cursor-pointer font-mono text-xs font-bold uppercase tracking-wide text-ink-soft">raw result JSON</summary>
                <div className="mt-3"><JsonBlock value={step.result} /></div>
              </details>
            </div>
          </div>
          <div className="border-t border-ink/10 p-5">
            <p className="label mb-2 flex flex-wrap items-center gap-2">final answer recorded in the eval report (ComicLoc-4B, raw) <span className="caption">Saved</span></p>
            <JsonBlock value={safeParse(trajectory.final_answer)} />
          </div>
        </div>
      </div>

      <PolicyPanel policy={policy} />
    </section>
  );
}
