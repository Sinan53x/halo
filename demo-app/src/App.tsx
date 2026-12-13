import { useCallback, useEffect, useState } from "react";
import { AuditsTab } from "./components/AuditsTab";
import { EpisodeReaderTab } from "./components/EpisodeReaderTab";
import { LexiconTab } from "./components/LexiconTab";
import { MetricsTab } from "./components/MetricsTab";
import { ShowcaseTab } from "./components/ShowcaseTab";
import { TrajectoryTab } from "./components/TrajectoryTab";
import { WriteupTab } from "./components/WriteupTab";
import { cx, formatNumber } from "./components/ui";
import { DISPLAY_NAME, LINKS } from "./links";
import type { BundleMeta } from "./types";
import { useBundle } from "./useBundle";

type TabKey = "showcase" | "episode" | "trace" | "results" | "audits" | "lexicon" | "writeup";

const tabs: Array<{ key: TabKey; label: string; short: string }> = [
  { key: "showcase", label: "Pages", short: "Pages" },
  { key: "episode", label: "Episode 37", short: "Ep 37" },
  { key: "trace", label: "Agent trace", short: "Trace" },
  { key: "results", label: "Results", short: "Results" },
  { key: "audits", label: "Audits", short: "Audits" },
  { key: "lexicon", label: "Lexicon", short: "Lexicon" },
  { key: "writeup", label: "Writeup", short: "Writeup" },
];

// Older links used the tab names of the first demo; keep them working.
const aliases: Record<string, TabKey> = {
  relettering: "showcase",
  page: "showcase",
  trajectory: "trace",
  metrics: "results",
  evaluation: "results",
  article: "writeup",
};

function tabFromHash(hash: string): TabKey | null {
  const key = decodeURIComponent(hash.replace(/^#\/?/, "")).toLowerCase();
  if (!key) return null;
  if (tabs.some((t) => t.key === key)) return key as TabKey;
  return aliases[key] ?? null;
}

// Hash routing: #writeup etc. deep-link to a section. Hashes that name an element inside a section (in-page anchors) are left alone.
function useHashTab(): TabKey {
  const [tab, setTab] = useState<TabKey>(() => tabFromHash(window.location.hash) ?? "showcase");
  useEffect(() => {
    const onHash = () => {
      const next = tabFromHash(window.location.hash);
      if (next) {
        setTab(next);
        window.scrollTo({ top: 0, behavior: "instant" });
      } else if (!window.location.hash) {
        setTab("showcase");
      }
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  return tab;
}

function TopBar({ tab }: { tab: TabKey }) {
  useEffect(() => {
    document.querySelector('[aria-current="page"]')?.scrollIntoView({ inline: "nearest", block: "nearest" });
  }, [tab]);
  return (
    <header className="sticky top-0 z-50 border-b-2 border-ink bg-ink text-paper">
      <div className="mx-auto flex h-[var(--nav-h)] max-w-[1400px] items-center gap-3 px-3 sm:px-5">
        <a href="#showcase" className="press flex shrink-0 items-center gap-2" aria-label="ComicLoc-Agent, back to pages">
          <span className="relative flex h-8 w-9 items-center justify-center rounded-[50%] border-2 border-paper bg-caption font-comic text-sm font-bold text-ink">
            Ab
            <span className="absolute -bottom-1.5 left-1.5 h-2.5 w-2.5 rotate-45 border-b-2 border-r-2 border-paper bg-caption" />
          </span>
          <span className="hidden font-display text-[17px] font-extrabold tracking-tight sm:inline">ComicLoc-Agent</span>
        </a>
        <nav aria-label="Sections" className="no-scrollbar -mr-3 flex min-w-0 flex-1 items-center gap-0.5 overflow-x-auto pr-3 [mask-image:linear-gradient(to_right,#000_88%,transparent)] sm:mr-0 sm:justify-end sm:pr-0 sm:[mask-image:none]">
          {tabs.map((item) => {
            const active = tab === item.key;
            return (
              <a
                key={item.key}
                href={`#${item.key}`}
                aria-current={active ? "page" : undefined}
                className={cx(
                  "press shrink-0 rounded-[4px] px-2.5 py-1.5 text-[13px] font-semibold sm:px-3 sm:text-sm",
                  active ? "bg-caption text-ink" : "text-paper/70 hover:bg-white/10 hover:text-paper",
                )}
              >
                <span className="sm:hidden">{item.short}</span>
                <span className="hidden sm:inline">{item.label}</span>
              </a>
            );
          })}
        </nav>
      </div>
    </header>
  );
}

function Masthead({ meta }: { meta: BundleMeta }) {
  const champ = meta.round4?.champion;
  const stats: Array<{ value: string; label: string }> = champ
    ? [
        { value: formatNumber(champ.held.mean, 3), label: `unseen-page score (${champ.held.values?.length ?? 3} runs)` },
        { value: champ.x_base != null ? `${champ.x_base.toFixed(1)}×` : "n/a", label: `vs untrained (${formatNumber(champ.base_held, 3)})` },
        { value: champ.gencap ? `${champ.gencap.n_items}/${champ.gencap.n_items}` : "n/a", label: "general checks passed" },
      ]
    : [];
  return (
    <div className="mx-auto max-w-[1400px] px-3 pb-4 pt-5 sm:px-5 sm:pt-7">
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div className="max-w-3xl">
          <div className="mb-2 flex flex-wrap items-center gap-1.5">
            <span className="caption">{DISPLAY_NAME} · Qwen3-4B</span>
            <span className="caption-muted">Korean → English · unseen test pages</span>
          </div>
          <h1 className="font-serif text-[30px] font-black leading-[1.02] tracking-tight text-ink sm:text-[44px]">
            A comic isn&apos;t translated <span className="italic text-accent">until it fits the bubble.</span>
          </h1>
          <p className="mt-2 max-w-2xl text-[15px] leading-6 text-ink-soft">
            A small (4B-parameter) AI agent trained in Halo looks up character names, checks every line against the bubble&apos;s character
            limit, and outputs English ready to typeset. Below are real unseen test pages with the answers the evaluation saved. Pick a bubble
            to compare the Korean source, the untrained model, {DISPLAY_NAME} and the official English.
          </p>
        </div>
        {stats.length ? (
          <dl className="grid shrink-0 grid-cols-3 divide-x-2 divide-ink overflow-hidden rounded-[6px] border-2 border-ink bg-white shadow-panel-sm">
            {stats.map((s) => (
              <div key={s.label} className="flex flex-col-reverse px-3 py-2 sm:px-4">
                <dt className="max-w-[11rem] text-[11px] font-semibold leading-4 text-ink-mute">{s.label}</dt>
                <dd className="font-serif text-2xl font-black tabular-nums leading-7 text-ink sm:text-[28px]">{s.value}</dd>
              </div>
            ))}
          </dl>
        ) : null}
      </div>
    </div>
  );
}

function LoadingState() {
  return (
    <div className="mx-auto grid max-w-[1400px] gap-4 px-3 py-6 sm:px-5 lg:grid-cols-[minmax(0,1fr)_400px]">
      <div className="panel halftone aspect-[1000/1412] max-h-[80vh] animate-pulse" />
      <div className="hidden space-y-3 lg:block">
        <div className="panel h-24 animate-pulse" />
        <div className="panel h-72 animate-pulse" />
      </div>
    </div>
  );
}

export default function App() {
  const bundleState = useBundle();
  const tab = useHashTab();
  const bundle = bundleState.status === "ready" ? bundleState.bundle : null;
  const rounds = bundleState.status === "ready" ? bundleState.rounds : null;
  const championLabel = bundle?.meta.round4?.champion.label;
  const renderTab = useCallback(() => {
    if (!bundle) return null;
    switch (tab) {
      case "showcase":
        return <ShowcaseTab pages={bundle.pages} meta={bundle.meta} />;
      case "episode":
        return <EpisodeReaderTab championLabel={championLabel} />;
      case "trace":
        return <TrajectoryTab trajectory={bundle.meta.trajectory} policy={bundle.meta.policy} />;
      case "results":
        return <MetricsTab meta={bundle.meta} rounds={rounds} />;
      case "audits":
        return <AuditsTab meta={bundle.meta} rounds={rounds} />;
      case "lexicon":
        return bundle.meta.knowledge ? (
          <LexiconTab knowledge={bundle.meta.knowledge} />
        ) : (
          <p className="card p-6 text-sm text-ink-soft">The lexicon was not present when this bundle was built.</p>
        );
      case "writeup":
        return <WriteupTab meta={bundle.meta} />;
    }
  }, [bundle, rounds, championLabel, tab]);

  return (
    <div className="min-h-screen overflow-x-clip bg-paper text-ink selection:bg-caption">
      <TopBar tab={tab} />

      {bundleState.status === "loading" ? <LoadingState /> : null}
      {bundleState.status === "error" ? (
        <div className="mx-auto max-w-3xl px-4 py-16">
          <div className="panel p-8 text-center">
            <p className="font-serif text-3xl font-black text-over-ink">Could not load the demo bundle.</p>
            <p className="mt-3 font-mono text-sm text-ink-soft">{bundleState.message}</p>
            <p className="mt-3 text-sm text-ink-mute">Expected data/demo_bundle.json next to index.html.</p>
          </div>
        </div>
      ) : null}

      {bundle && tab === "showcase" ? <Masthead meta={bundle.meta} /> : null}
      {bundle ? (
        <main className={cx("mx-auto max-w-[1400px] px-3 pb-16 sm:px-5", tab !== "showcase" && "pt-6 sm:pt-8")}>{renderTab()}</main>
      ) : null}

      <footer className="border-t-2 border-ink bg-paper-deep">
        <div className="mx-auto flex max-w-[1400px] flex-col gap-3 px-3 py-5 text-sm text-ink-soft sm:px-5 lg:flex-row lg:items-start lg:justify-between">
          <p className="max-w-3xl leading-6">
            This demo uses saved model outputs and a reconstructed tool trace. The page runs no model and makes no API calls.
            Fixed tools handle text extraction and lettering. The model works with text.
          </p>
          <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-1 font-semibold">
            <a className="underline decoration-2 underline-offset-4 hover:text-ink" href="#writeup">Writeup</a>
            <a className="underline decoration-2 underline-offset-4 hover:text-ink" href="#results">Results</a>
            <a className="underline decoration-2 underline-offset-4 hover:text-ink" href={LINKS.model.href} target="_blank" rel="noreferrer">{LINKS.model.label} ↗</a>
            <a className="underline decoration-2 underline-offset-4 hover:text-ink" href={LINKS.code.href} target="_blank" rel="noreferrer">{LINKS.code.label} ↗</a>
            <a className="underline decoration-2 underline-offset-4 hover:text-ink" href={LINKS.data.href} target="_blank" rel="noreferrer">{LINKS.data.label} ↗</a>
          </div>
        </div>
        <p className="mx-auto max-w-[1400px] px-3 pb-5 font-mono text-[11px] text-ink-mute sm:px-5">
          Artwork: David Revoy and Pepper&amp;Carrot contributors ·{" "}
          <a className="underline" href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">CC BY 4.0</a>
        </p>
      </footer>
    </div>
  );
}
