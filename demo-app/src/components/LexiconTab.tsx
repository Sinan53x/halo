import { useDeferredValue, useEffect, useMemo, useState } from "react";
import type { KnowledgeSummary, Lang, Lexicon, LexiconEntry, LexiconType } from "../types";
import { asset } from "../useBundle";
import { cx, SectionHeader, TonePill } from "./ui";

type LoadState = { status: "loading" } | { status: "error"; message: string } | { status: "ready"; lexicon: Lexicon };

const TYPE_LABEL: Record<LexiconType, string> = { sfx: "Sound effects", term: "Slang / genre terms", register: "Politeness rules" };
const LANG_LABEL: Record<Lang, string> = { ko: "Korean", ja: "Japanese", zh: "Chinese" };
const PAGE = 60;

function useLexicon(file: string): LoadState {
  const [state, setState] = useState<LoadState>({ status: "loading" });
  useEffect(() => {
    let alive = true;
    fetch(asset(file))
      .then((r) => {
        if (!r.ok) throw new Error(`${file}: HTTP ${r.status}`);
        return r.json() as Promise<Lexicon>;
      })
      .then((lexicon) => alive && setState({ status: "ready", lexicon }))
      .catch((e: unknown) => alive && setState({ status: "error", message: e instanceof Error ? e.message : String(e) }));
    return () => {
      alive = false;
    };
  }, [file]);
  return state;
}

function domain(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
}

function haystack(e: LexiconEntry): string {
  return [e.src, e.rom ?? "", e.meaning, e.en.join(" "), e.cat ?? ""].join(" ").toLowerCase();
}

function Tile({ value, label, tone }: { value: string; label: string; tone: string }) {
  return (
    <div className="rounded-2xl border border-ink/10 bg-white p-4 shadow-sm">
      <p className={cx("font-display text-3xl font-black tabular-nums", tone)}>{value}</p>
      <p className="mt-1 text-xs font-semibold uppercase tracking-wide text-ink-mute">{label}</p>
    </div>
  );
}

function Seg<T extends string>({ value, options, onChange, label }: { value: T; options: Array<[T, string]>; onChange: (v: T) => void; label: string }) {
  return (
    <div className="seg flex-wrap" role="group" aria-label={label}>
      {options.map(([key, text]) => (
        <button key={key} type="button" aria-pressed={value === key} onClick={() => onChange(key)}>
          {text}
        </button>
      ))}
    </div>
  );
}

function EntryRow({ entry, url }: { entry: LexiconEntry; url: string | null }) {
  return (
    <li className="grid gap-2 p-4 sm:grid-cols-[minmax(0,180px)_minmax(0,1fr)_auto] sm:items-start">
      <div>
        <p className="korean break-words text-2xl font-bold leading-8 text-ink">{entry.src}</p>
        {entry.rom ? <p className="font-mono text-[11px] text-ink-mute">{entry.rom}</p> : null}
      </div>
      <div className="min-w-0">
        <p className="text-sm leading-6 text-ink">{entry.meaning}</p>
        {entry.en.length ? (
          <div className="mt-1.5 flex flex-wrap gap-1">
            {entry.en.slice(0, 6).map((v) => (
              <span
                key={v}
                className={cx(
                  "rounded-md bg-paper-deep px-1.5 py-0.5 text-xs text-ink-soft",
                  entry.type === "sfx" ? "font-comic font-bold uppercase" : "",
                )}
              >
                {v}
              </span>
            ))}
          </div>
        ) : null}
      </div>
      <div className="flex flex-wrap items-center gap-1.5 sm:flex-col sm:items-end">
        <span className="flex gap-1">
          <TonePill tone="neutral">{entry.lang}</TonePill>
          {entry.cat ? <TonePill tone="neutral">{entry.cat.replace(/_/g, " ")}</TonePill> : null}
        </span>
        <span className="font-mono text-[11px] text-ink-mute">
          {entry.n_src} source{entry.n_src === 1 ? "" : "s"}
          {entry.verified ? " · verified" : ""}
        </span>
        {url ? (
          <a href={url} target="_blank" rel="noopener noreferrer" className="font-mono text-[11px] font-semibold text-teal underline decoration-teal/30 underline-offset-2 hover:decoration-teal">
            {domain(url)} ↗
          </a>
        ) : null}
      </div>
    </li>
  );
}

function Explorer({ lexicon }: { lexicon: Lexicon }) {
  const [lang, setLang] = useState<Lang | "all">("all");
  const [type, setType] = useState<LexiconType | "all">("all");
  const [query, setQuery] = useState("");
  const [limit, setLimit] = useState(PAGE);
  const deferred = useDeferredValue(query.trim().toLowerCase());
  const index = useMemo(() => lexicon.entries.map((e) => ({ e, text: haystack(e) })), [lexicon]);
  const matches = useMemo(
    () =>
      index
        .filter(({ e, text }) => (lang === "all" || e.lang === lang) && (type === "all" || e.type === type) && (!deferred || text.includes(deferred)))
        .map(({ e }) => e),
    [index, lang, type, deferred],
  );
  useEffect(() => setLimit(PAGE), [lang, type, deferred]);

  return (
    <div className="card overflow-hidden">
      <div className="space-y-3 border-b border-ink/10 p-4">
        <div className="flex flex-col gap-3 xl:flex-row xl:items-center">
          <Seg label="Language" value={lang} onChange={setLang} options={[["all", "All"], ["ko", "Korean"], ["ja", "Japanese"], ["zh", "Chinese"]]} />
          <Seg
            label="Type"
            value={type}
            onChange={setType}
            options={[["all", "All types"], ["sfx", TYPE_LABEL.sfx], ["term", TYPE_LABEL.term], ["register", TYPE_LABEL.register]]}
          />
          <label className="relative flex-1">
            <span className="sr-only">Search the lexicon</span>
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search 쾅, ドキドキ, 师兄, whoosh, honorific…"
              className="w-full rounded-xl border border-ink/15 bg-paper/60 px-3 py-2.5 text-base text-ink placeholder:text-ink-mute focus:border-accent focus:outline-none sm:text-sm"
            />
          </label>
        </div>
        <p className="font-mono text-xs text-ink-mute" aria-live="polite">
          {matches.length} of {lexicon.entries.length} entries
          {lang !== "all" ? ` · ${LANG_LABEL[lang]}` : ""}
          {type !== "all" ? ` · ${TYPE_LABEL[type]}` : ""}
        </p>
      </div>
      {matches.length ? (
        <ul className="divide-y divide-ink/10">
          {matches.slice(0, limit).map((e, i) => (
            <EntryRow key={`${e.type}-${e.lang}-${e.src}-${i}`} entry={e} url={e.url === null ? null : lexicon.urls[e.url] ?? null} />
          ))}
        </ul>
      ) : (
        <p className="p-6 text-center text-sm text-ink-soft">
          No entries match.{type === "term" && lang === "ja" ? " The murim / wuxia glossary covers Korean and Chinese only." : ""}
        </p>
      )}
      {matches.length > limit ? (
        <div className="border-t border-ink/10 p-3 text-center">
          <button type="button" onClick={() => setLimit((n) => n + PAGE)} className="press rounded-xl bg-ink px-4 py-2 text-sm font-semibold text-paper hover:bg-ink-soft">
            Show {Math.min(PAGE, matches.length - limit)} more
          </button>
        </div>
      ) : null}
    </div>
  );
}

function Provenance({ lexicon }: { lexicon: Lexicon }) {
  const { tavily, firecrawl, copyright } = lexicon.provenance;
  return (
    <div className="space-y-5">
      <div className="card p-5">
        <p className="label">source licenses</p>
        <ul className="mt-3 space-y-1.5 text-sm text-ink-soft">
          {Object.entries(firecrawl.licenses)
            .sort((a, b) => b[1] - a[1])
            .map(([license, n]) => (
              <li key={license} className="flex justify-between gap-3">
                <span>{license === "facts_only_cited_by_url" ? "other (short facts only, cited by URL)" : license}</span>
                <span className="font-mono font-bold text-ink">{n}</span>
              </li>
            ))}
        </ul>
        <p className="mt-3 text-xs leading-5 text-ink-mute">
          {copyright.archived_pages} CC BY / CC BY-SA pages archived verbatim; {copyright.blocked_domains} fan-translation sites blocked. {copyright.archive_rule}
        </p>
      </div>
      <details className="card group p-5">
        <summary className="flex cursor-pointer list-none items-start justify-between gap-3">
          <span>
            <span className="label block">web search · {tavily.n_ok}/{tavily.n_queries} queries answered</span>
            <span className="block font-display text-lg font-black text-ink">Discovery searches (depth: {tavily.search_depth})</span>
          </span>
          <span aria-hidden className="mt-1 text-ink-mute transition-transform duration-150 ease-[var(--ease-out)] group-open:rotate-180">▾</span>
        </summary>
        <ul className="mt-3 space-y-2">
          {tavily.queries.map((q) => (
            <li key={q.id} className="text-sm leading-5 text-ink-soft">
              <span className="font-mono text-[11px] text-ink-mute">
                {q.lang} · {q.topic} · {q.n_results} results
              </span>
              <br />
              {q.query}
            </li>
          ))}
        </ul>
      </details>
      <details className="card group p-5">
        <summary className="flex cursor-pointer list-none items-start justify-between gap-3">
          <span>
            <span className="label block">firecrawl · {firecrawl.n_ok}/{firecrawl.n_pages} pages · {firecrawl.credits_used} credits</span>
            <span className="block font-display text-lg font-black text-ink">Scraped reference pages</span>
          </span>
          <span aria-hidden className="mt-1 text-ink-mute transition-transform duration-150 ease-[var(--ease-out)] group-open:rotate-180">▾</span>
        </summary>
        <ul className="mt-3 max-h-96 space-y-2 overflow-auto pr-1">
          {firecrawl.pages.map((p) => (
            <li key={p.url} className="text-sm leading-5">
              <a href={p.url} target="_blank" rel="noopener noreferrer" className="font-semibold text-teal underline decoration-teal/30 underline-offset-2 hover:decoration-teal">
                {p.title ?? domain(p.url)}
              </a>
              <span className="block font-mono text-[11px] text-ink-mute">
                {domain(p.url)} · {p.license ?? "facts only"} · +{p.contributed_sfx} SFX / +{p.contributed_terms} terms
              </span>
            </li>
          ))}
        </ul>
        <p className="mt-3 text-xs leading-5 text-ink-mute">{firecrawl.credits_note}</p>
      </details>
    </div>
  );
}

export function LexiconTab({ knowledge }: { knowledge: KnowledgeSummary }) {
  const state = useLexicon(knowledge.file);
  const c = knowledge.counts;
  return (
    <section>
      <SectionHeader eyebrow="Knowledge base" title="The vocabulary the model consults: sound effects, slang and politeness rules, gathered from cited public sources.">
        <p>
          {knowledge.tavily_queries} web searches found public reference pages on comic sound effects, martial-arts (murim / wuxia) vocabulary and politeness
          registers; {knowledge.firecrawl_pages} pages were scraped ({knowledge.firecrawl_credits} scraping credits) and an offline tool kept only entries
          that appear word-for-word on their source page. Every row below links to that page.
        </p>
        <p className="mt-2">
          The model looks these up while it translates. None of this vocabulary was used to train the model, it is a reference, not training data.
        </p>
      </SectionHeader>

      <div className="mb-6 grid grid-cols-2 gap-2 md:grid-cols-3 xl:grid-cols-6">
        <Tile value={`${knowledge.tavily_queries}`} label="web searches" tone="text-ink" />
        <Tile value={`${knowledge.firecrawl_pages}`} label="pages scraped" tone="text-ink" />
        <Tile value={`${knowledge.firecrawl_credits}`} label="scraping credits" tone="text-ink" />
        <Tile value={`${c.verified_sfx}`} label={`sound effects · ${c.sfx.ko} Korean / ${c.sfx.ja} Japanese / ${c.sfx.zh} Chinese`} tone="text-fit-ink" />
        <Tile value={`${c.wuxia_total}`} label={`slang / genre terms · ${c.wuxia_terms.ko ?? 0} Korean / ${c.wuxia_terms.zh ?? 0} Chinese`} tone="text-ink" />
        <Tile value={`${c.register_total}`} label="politeness rules" tone="text-ink" />
      </div>

      {state.status === "loading" ? <div className="card h-64 animate-pulse bg-ink/5" /> : null}
      {state.status === "error" ? (
        <div className="card p-6 text-center">
          <p className="font-display text-2xl font-black text-over-ink">Could not load the lexicon.</p>
          <p className="mt-2 font-mono text-sm text-ink-soft">{state.message}</p>
        </div>
      ) : null}
      {state.status === "ready" ? (
        <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_340px]">
          <Explorer lexicon={state.lexicon} />
          <aside className="space-y-5">
            <div className="card p-5">
              <p className="label">register, per language</p>
              <dl className="mt-3 space-y-3">
                {(Object.keys(state.lexicon.register_summary) as Lang[]).map((lang) => (
                  <div key={lang}>
                    <dt className="font-display text-base font-black text-ink">{LANG_LABEL[lang]}</dt>
                    <dd className="text-sm leading-6 text-ink-soft">{state.lexicon.register_summary[lang]}</dd>
                  </div>
                ))}
              </dl>
            </div>
            <Provenance lexicon={state.lexicon} />
          </aside>
        </div>
      ) : null}
      {state.status === "ready" ? (
        <p className="mt-4 font-mono text-[11px] text-ink-mute">
          {state.lexicon.pipeline} · built {state.lexicon.generated.slice(0, 10)} · {state.lexicon.license_note}
        </p>
      ) : null}
    </section>
  );
}
