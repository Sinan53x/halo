import type { ReactNode } from "react";
import type { BundleMeta } from "../types";
import { DISPLAY_NAME } from "../links";
import { cx, formatNumber, formatPercent, SectionHeader, TonePill } from "./ui";

// Numbers not carried by the bundle come from the frozen evaluation record for the R4 decision
// (data/wc_audit_report_r4.json, data/built-r5|r6 manifests, frontier ceiling summary).

const MODEL_ID = "Sinanxv/comicloc-qwen3-4b-r4-champion";
const REPRO_CMD = `bash scripts/run_full_eval.sh --eval-file hf://datasets/Sinanxv/comicloc-scenes/eval.jsonl --trained ${MODEL_ID}`;

const links = [
  { label: "Code · Sinan53x/halo, branch work", href: "https://github.com/Sinan53x/halo/tree/work" },
  { label: "Reproduction · docs/REPRODUCE.md", href: "https://github.com/Sinan53x/halo/blob/work/docs/REPRODUCE.md" },
  { label: `Model · ${MODEL_ID}`, href: `https://huggingface.co/${MODEL_ID}` },
  { label: "Eval data · Sinanxv/comicloc-scenes", href: "https://huggingface.co/datasets/Sinanxv/comicloc-scenes" },
  { label: "Replay data · Sinanxv/comicloc-r4-replay", href: "https://huggingface.co/datasets/Sinanxv/comicloc-r4-replay" },
  { label: "Space · Sinanxv/comicloc-agent", href: "https://huggingface.co/spaces/Sinanxv/comicloc-agent" },
];

const pageExample = [
  { id: "b02", src: "조금 있다가 백리향이랑, 카옌이랑 커민 대모님들 모시고 …", ref: "I'll be back in a few minutes with Thyme, Cayenne and Cumin.", limit: 68, out: "I'll be back with Thyme, Cayenne, and Cumin godmothers soon.", ok: true },
  { id: "b03", src: "내가 올 때까지 저 나무에다 아무 짓도 하지 마, 알겠 …", ref: "Don't do anything with that tree until I get back, OK?", limit: 72, out: "Don't touch that tree until I get back, okay?", ok: true },
  { id: "s01", src: "푸르르", ref: "BRRrrr", limit: 8, out: "Frrr", ok: true },
  { id: "s07", src: "슈우욱!!", ref: "Shroof!!", limit: 10, out: "Shhooow!!", ok: false },
];

const rounds = [
  {
    round: "R1–R2",
    where: "Halo on Hugging Face Jobs, RTX 6000 PRO",
    body: "Teacher-guided training, then reinforcement learning on comic-translation practice tasks. The score combines automatic checks (valid output, coverage, fit, names, untranslated text, sound effects, hidden-instruction resistance) with one White Circle quality grade over the whole run.",
  },
  {
    round: "R3",
    where: "Halo on Hugging Face Jobs",
    body: "A scaling study with 120 more AI-written episodes and 9 versions. Fluency and tool errors improved, but no version beat Round 2 overall. The new training mix drifted away from the target pages.",
  },
  {
    round: "R4 · judged",
    where: "Modal, one H200, halo:hopper-1.3.0",
    body: "Two branches from Round 2: DPO on White Circle preference pairs (iteration 1), and ReST-EM on 11,408 filtered rollouts followed by DPO (iteration 2). The judged model is an equal weight blend of the two. A GPT-4.1-distilled SFT model supplied some of the rollouts. Merges used Halo, DPO used TRL's trainer inside the Halo image. The evaluation ran with no API key.",
  },
  {
    round: "R5–R6",
    where: "Modal",
    body: "Follow-up DPO. R5 used 1,173 pairs, including Claude Sonnet 5.5 teacher answers aimed at sound effects. R6 used 558 bubble-fit pairs. The R6 blend averages R5-A checkpoint 280 (trained from R4) and R6-B checkpoint 136 (trained from R5-A).",
  },
];

const platforms = [
  { name: "Halo (White Circle)", use: "Training framework and container images", qty: "R1–R3 SFT and environmental GRPO; R4 SFT, merges and eval images" },
  { name: "Modal", use: "R4–R6 training, rollouts and evaluation", qty: "One H200; 11,408 on-policy rollouts; 18 R4 eval reports" },
  { name: "Hugging Face", use: "R1–R3 compute, datasets, models, this Space", qty: "54 eval reports on HF Jobs" },
  { name: "White Circle", use: "R2 reward policy term, R4 ReST-EM filter and DPO labels, two audits", qty: "2,968 reward verdicts; 425 ReST-EM candidates screened" },
  { name: "OpenAI", use: "Synthetic episodes, R4 distillation teacher, frontier reference", qty: "180 episodes; USD 18.49 for distillation" },
  { name: "OpenRouter", use: "Data critics, blind jury, frontier reference, R5 Claude Sonnet 5.5 teacher", qty: "R2 jury USD 2.56, R4 vs R6 jury USD 1.38, frontier USD 4.87; teacher USD 3.44" },
  { name: "Firecrawl, Tavily", use: "SFX and register lexicon shown in this app, not used in training", qty: "47 pages scraped; 15 queries" },
];

function frontierRows(ceiling: BundleMeta["metrics"]["frontier_ceiling"]) {
  return (ceiling?.models ?? [])
    .slice()
    .sort((x, y) => (y.heldout60.comicloc_score ?? 0) - (x.heldout60.comicloc_score ?? 0))
    .map((mo) => ({
      label: mo.champion ? DISPLAY_NAME : mo.label.replace(/ \(OpenRouter\)$/, ""),
      held: mo.heldout60.comicloc_score ?? 0,
      fresh: mo.fresh25.comicloc_score ?? 0,
      ours: mo.champion,
    }));
}

function H({ children }: { children: ReactNode }) {
  return <h4 className="font-display text-2xl font-black text-ink">{children}</h4>;
}

function P({ children }: { children: ReactNode }) {
  return <p className="mt-3 leading-7 text-ink-soft">{children}</p>;
}

function Table({ head, rows, align }: { head: string[]; rows: ReactNode[][]; align?: Array<"left" | "right"> }) {
  const isRight = (i: number) => (align ? align[i] === "right" : i > 0);
  return (
    <div className="mt-4 overflow-x-auto rounded-xl border border-ink/10">
      <table className="w-full min-w-[32rem] text-left text-sm">
        <thead className="bg-paper-deep font-mono text-[11px] uppercase tracking-wide text-ink-soft">
          <tr>{head.map((h, i) => <th key={h} className={cx("px-3 py-2", isRight(i) && "text-right")}>{h}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((row, r) => (
            <tr key={r} className="border-t border-ink/10">
              {row.map((cell, i) => <td key={i} className={cx("px-3 py-2 text-ink", isRight(i) && "text-right font-mono tabular-nums")}>{cell}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function WriteupTab({ meta }: { meta: BundleMeta }) {
  const champ = meta.round4?.champion;
  const heldOut = meta.metrics.eval_sets.find((s) => s.key === "held_out");
  const run = (key: string) => heldOut?.runs.find((r) => r.key === key)?.metrics ?? null;
  const base = run("base");
  const r4 = run(meta.metrics.champion_key ?? "r4_soup_dpo_i1_i2");
  const m = (x: typeof base, k: string) => x?.[k]?.mean ?? null;
  const f4 = (v: number | null) => (v === null ? "n/a" : formatNumber(v, 4));
  const r4Held = champ ? `${f4(champ.held.mean)} ± ${f4(champ.held.std)}` : "0.6360 ± 0.0073";

  return (
    <section>
      <SectionHeader eyebrow="Writeup" title="A 4B agent that letters comic pages it has never seen.">
        <p>
          ComicLoc-Agent translates the Korean, Chinese and Japanese text on a comic page into English that fits each bubble. It checks its own
          lines with four tools and returns strict JSON, one line per bubble ID, which a fixed renderer letters back onto the art. Team lead:{" "}
          <a className="font-semibold text-accent-ink underline" href="https://github.com/Sinan53x">@Sinan53x</a>.
        </p>
      </SectionHeader>

      <div className="mb-6 grid gap-3 sm:grid-cols-3">
        {[
          { k: "overall score, unseen pages", v: `${f4(m(base, "comicloc_score"))} → ${f4(champ?.held.mean ?? m(r4, "comicloc_score"))}`, n: "135 scenes, 51 pages, 3 runs each" },
          { k: "valid JSON answers", v: `${formatPercent(m(base, "json_valid_rate"))} → ${formatPercent(m(r4, "json_valid_rate"))}`, n: `base vs ${DISPLAY_NAME}` },
          { k: "complete, within limit", v: "67 → 166 of 405", n: "every line nonempty and within its limit" },
        ].map((s) => (
          <div key={s.k} className="card p-4">
            <p className="label">{s.k}</p>
            <p className="mt-1 font-display text-2xl font-black tabular-nums text-ink">{s.v}</p>
            <p className="mt-1 text-xs text-ink-soft">{s.n}</p>
          </div>
        ))}
      </div>

      <div className="grid gap-5 xl:grid-cols-[1.25fr_0.75fr]">
        <article className="card overflow-hidden">
          <div className="space-y-9 p-6 sm:p-8">
            <section>
              <H>The problem</H>
              <P>
                A comic line can be a good translation and still fail the page. It has to fit a fixed bubble, keep character names stable across pages,
                and leave no untranslated text behind. The untrained Qwen3-4B model mostly fails before any of that: on the unseen pages it produces a valid JSON
                answer {formatPercent(m(base, "json_valid_rate"))} of the time, so most bubbles stay blank.
              </P>
            </section>

            <section>
              <H>One page, before and after</H>
              <P>
                Pepper&amp;Carrot episode 24, page 6, Korean, run 44. The base model returned no parseable JSON, so all 15 slots are blank.
                {DISPLAY_NAME} filled all 15, and 14 fit their limits. This page was chosen because the base model failed it.
              </P>
              <Table
                head={["ID · source", "reference", "limit", `${DISPLAY_NAME} output`]}
                align={["left", "left", "right", "left"]}
                rows={pageExample.map((r) => [
                  <span key="s"><span className="font-mono text-xs text-ink-soft">{r.id}</span> <span className="korean">{r.src}</span></span>,
                  <span key="r" className="font-sans">{r.ref}</span>,
                  r.limit,
                  <span key="o" className="font-sans">{r.out} {r.ok ? null : <TonePill tone="bad">too long for the bubble</TonePill>}</span>,
                ])}
              />
              <P>
                The sound effects show the weak spot. &ldquo;Frrr&rdquo; is a reasonable effect, but it shares little text with &ldquo;BRRrrr&rdquo;, so
                the overlap metric gives it little credit.
              </P>
            </section>

            <section>
              <H>How the agent checks its work</H>
              <P>
                The tools are <code className="rounded bg-ink/5 px-1 font-mono text-[0.9em]">lookup_glossary</code>, <code className="rounded bg-ink/5 px-1 font-mono text-[0.9em]">update_glossary</code>, <code className="rounded bg-ink/5 px-1 font-mono text-[0.9em]">check_bubble_fit</code> and <code className="rounded bg-ink/5 px-1 font-mono text-[0.9em]">check_continuity</code>.
                On episode 16, page 4, the agent tries &ldquo;I recommend you engage in bold conversation.&rdquo; for bubble b02. The fit tool reports 44
                characters against a 32-character limit. The agent revises to &ldquo;I recommend boldness.&rdquo; (21 characters), records 현자 &rarr;
                &ldquo;the Sage&rdquo; in the glossary and returns JSON.
              </P>
              <P>
                The tool results are real outputs on that page, and the final answer is the one the evaluation recorded. The reports keep only turn and
                call counts, not message bodies, so the assistant turns in the Agent trace tab are a reconstruction built around those outputs, not a
                captured rollout.
              </P>
            </section>

            <section>
              <H>A failure</H>
              <P>
                Episode 26, page 2, run 42. R4 answered every slot but ran over the space on 4 of 13. Both 통 effects (reference &ldquo;BOING&rdquo;) became
                &ldquo;Bang!&rdquo;, &ldquo;좋아!&rdquo; (&ldquo;OK!&rdquo;) became &ldquo;Great!&rdquo; and overflowed, and &ldquo;I so love
                books!&rdquo; became a flat repeat, &ldquo;Books are great!&rdquo;.
              </P>
            </section>

            <section>
              <H>Training</H>
              <div className="mt-4 space-y-3">
                {rounds.map((r) => (
                  <div key={r.round} className="rounded-xl border border-ink/10 p-4">
                    <div className="flex flex-wrap items-baseline justify-between gap-2">
                      <p className="font-display text-lg font-black text-ink">{r.round}</p>
                      <p className="font-mono text-[11px] text-ink-soft">{r.where}</p>
                    </div>
                    <p className="mt-1 text-sm leading-6 text-ink-soft">{r.body}</p>
                  </div>
                ))}
              </div>
            </section>

            <section>
              <H>Results, and why R4 is the judged model</H>
              <Table
                head={["check", "base", DISPLAY_NAME, "R6 blend"]}
                rows={[
                  ["Overall score, unseen pages, 3 runs", "0.2047", r4Held, "0.6375"],
                  ["25 newer Korean & Chinese scenes", "0.6455", f4(champ?.fresh?.mean ?? 0.8405), "0.8456"],
                  ["Complete outputs within every limit", "67/405", "166/405", "193/405"],
                  ["General capability, 24 items", "0.9861", formatNumber(champ?.gencap?.mean ?? 1, 4), "1.0000"],
                ]}
              />
              <P>
                R6 completes 27 more attempts within every limit, but its composite lead is small. A paired bootstrap over pages (10,000 resamples,
                languages and seeds kept together) gives R6 minus R4 = +0.00153, with an approximate 95% interval of &minus;0.00674 to +0.00960. That
                is not distinguishable from zero, and R6 has no verified public checkpoint, so R4 is judged. A Round 3 checkpoint reached 203/405 complete
                outputs with a lower composite, so the count and the composite do not rank checkpoints the same way.
              </P>
              <P>
                The sound-effect overlap score needs context. R4 left 12 of 696 SFX slots empty and 513 had low overlap with the reference. R6 filled all 696 and
                534 had low overlap. The overlap rule can penalize a plausible alternative spelling. It cannot tell whether the sound suits the panel.
              </P>
            </section>

            <section>
              <H>Outside checks</H>
              <P>Three large models compared anonymous R4 and R6 answers on the same 60 scenes at run 42. R4 won 22, R6 won 21 and 17 were ties, including four split decisions. The judges saw the source and both translations without a reference answer. <a className="underline" href="#audits">Inspect the votes</a>.</P>
              <P>
                A live White Circle check of 60 unseen-page answers (run 42) gives pass rates of 75.0% for R2, 88.3% for R4 ReST-EM, 80.0% and 83.3% for
                the two DPO rounds, and 78.3% for {DISPLAY_NAME}. The blend passes less often than its parents. This check is a side study; the
                official evaluation needs no API key.
              </P>
              <P>
                On the same 60 unseen and 25 newer scenes, run 42, large cloud models lead. This reference needs API keys and is not part of the no-key
                benchmark.
              </P>
              <Table
                head={["model", "60 unseen", "25 newer"]}
                rows={frontierRows(meta.metrics.frontier_ceiling).map((r) => [r.ours ? <strong key="l">{r.label}</strong> : r.label, r.held.toFixed(4), r.fresh.toFixed(4)])}
              />
            </section>

            <section>
              <H>Episode 37</H>
              <P>
                The Episode 37 tab shows all eight pages of <em>The Tears of the Phoenix</em> (81 bubbles, 6 sound effects), every one from the unseen test set,
                with {DISPLAY_NAME} outputs from run 42.
              </P>
            </section>

            <section>
              <H>Two additional checks</H>
              <P>On a second H200 run with staged weights, base scored 0.2034 and R4 scored 0.6391 on the same 135 scenes. We then checked 100 new synthetic scenes frozen before scoring. Base scored 0.7380 and R4 scored 0.8458. R4 passed all 75 instruction-injection trials across the three seeds, compared with 51 for base. The 100 scenes share a generator with earlier tests and repeat some lines. They give a narrower check than a new comic series would.</P>
              <P>On an Apple M4, a 4-bit MLX copy ran all eight Episode 37 pages in 7 minutes 6 seconds. All 72 tool calls succeeded. All eight answers parsed, but only three filled every requested line within its length limit. This separate greedy run used quantized weights. The reader shows the original H200 outputs.</P>
            </section>

            <section>
              <H>Limitations</H>
              <ul className="mt-3 list-disc space-y-2 pl-5 leading-7 text-ink-soft">
                <li>Korean, Chinese and Japanese to English only. Tested on Pepper&amp;Carrot pages and AI-written comics, not scanned commercial comics.</li>
                <li>Text extraction and lettering are fixed steps. The model reads extracted text and never sees the image.</li>
                <li>The unseen test set has seven episodes and was reused for picking the best version, so small differences between versions are tentative. The 25-scene set comes from familiar templates.</li>
                <li>The complete-output count checks IDs, nonempty text and length. It does not check translation quality or rendered geometry.</li>
                <li>White Circle is used at training time and needs an account. The evaluation does not.</li>
              </ul>
            </section>

            <section>
              <H>Reproduce</H>
              <P>
                One GPU, no API key. From the project files on the <code className="rounded bg-ink/5 px-1 font-mono text-[0.9em]">work</code> branch of the public fork (setup in <code className="rounded bg-ink/5 px-1 font-mono text-[0.9em]">docs/REPRODUCE.md</code>),
                this scores base and trained on seeds 42, 43 and 44:
              </P>
              <pre className="mt-3 overflow-x-auto rounded-xl bg-ink p-4 font-mono text-xs leading-5 text-paper">{REPRO_CMD}</pre>
              <P>
                <code className="rounded bg-ink/5 px-1 font-mono text-[0.9em]">docs/REPRODUCE.md</code> lists the data revisions, seeds, images, training commands and merges. Rebuild this Space with{" "}
                <code className="rounded bg-ink/5 px-1 font-mono text-[0.9em]">bash hf_space/sync_from_demo.sh</code>.
              </P>
            </section>
          </div>
        </article>

        <aside className="space-y-5">
          <div className="card p-5">
            <p className="label">links</p>
            <ul className="mt-3 space-y-2 text-sm">
              {links.map((l) => (
                <li key={l.href}><a className="break-words font-semibold text-accent-ink underline transition-colors hover:text-ink" href={l.href} target="_blank" rel="noreferrer">{l.label} ↗</a></li>
              ))}
            </ul>
          </div>

          <div className="card overflow-hidden">
            <div className="bg-ink p-5 text-paper">
              <p className="font-mono text-xs uppercase tracking-[0.22em] text-paper/60">credits</p>
              <h3 className="mt-2 font-display text-3xl font-black">Pepper&amp;Carrot</h3>
            </div>
            <div className="space-y-3 p-5 text-sm leading-6 text-ink-soft">
              <p>
                Comic pages, their Korean, Chinese and Japanese translations and the English references are by David Revoy and Pepper&amp;Carrot
                contributors, CC BY 4.0. Our derived text and renders keep that license.
              </p>
              <div className="rounded-xl bg-paper-deep p-3 font-mono text-xs leading-5">
                {meta.attribution}<br />license: {meta.license}
              </div>
              <p>Qwen3-4B-Instruct-2507 by the Qwen team (Apache 2.0). Halo by White Circle. TRL, PEFT and vLLM (Apache 2.0). Code and this Space are Apache 2.0.</p>
              <div className="flex flex-wrap gap-2">
                <TonePill tone="good">CC BY 4.0</TonePill>
                <TonePill tone="neutral">unseen test pages</TonePill>
                <TonePill tone="accent">saved predictions</TonePill>
              </div>
            </div>
          </div>
        </aside>
      </div>

      <div className="mt-8 rounded-3xl border border-ink/10 bg-ink p-5 text-paper sm:p-6">
        <p className="font-mono text-xs uppercase tracking-[0.22em] text-gold">platforms used</p>
        <h3 className="mt-2 font-display text-3xl font-black">What each platform did, and how much.</h3>
        <div className="mt-5 grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
          {platforms.map((p) => (
            <div key={p.name} className="rounded-2xl border border-white/10 bg-white/5 p-4">
              <p className="font-display text-lg font-black">{p.name}</p>
              <p className="mt-1 text-sm leading-6 text-gold">{p.use}</p>
              <p className="mt-2 font-mono text-[12px] leading-5 text-paper/75">{p.qty}</p>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
