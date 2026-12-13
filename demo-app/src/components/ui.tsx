import type { ReactNode } from "react";
import type { FitStatus } from "../types";

export function cx(...parts: Array<string | false | null | undefined>): string {
  return parts.filter(Boolean).join(" ");
}

export function Eyebrow({ children }: { children: ReactNode }) {
  return (
    <p className="mb-2 flex items-center gap-2 text-[11px] font-bold uppercase tracking-[0.22em] text-accent-ink">
      <span className="h-1.5 w-1.5 rounded-full bg-accent" />
      {children}
    </p>
  );
}

export function SectionHeader({
  eyebrow,
  title,
  children,
}: {
  eyebrow: string;
  title: string;
  children?: ReactNode;
}) {
  return (
    <div className="mb-6 max-w-3xl">
      <Eyebrow>{eyebrow}</Eyebrow>
      <h2 className="font-display text-3xl font-black leading-tight tracking-tight text-ink sm:text-4xl">{title}</h2>
      {children ? <div className="mt-3 text-sm leading-6 text-ink-soft sm:text-base">{children}</div> : null}
    </div>
  );
}

const fitStyles: Record<FitStatus, string> = {
  fit: "border-fit/25 bg-fit/10 text-fit-ink",
  overflow: "border-over/25 bg-over/10 text-over-ink",
  residual: "border-over/25 bg-over/10 text-over-ink",
  missing: "border-miss/30 bg-miss/10 text-miss-ink",
};

const fitLabel: Record<FitStatus, string> = { fit: "fits", overflow: "too long", residual: "untranslated text", missing: "no line" };

export function FitPill({ status }: { status: FitStatus }) {
  return <span className={cx("chip border uppercase tracking-wide", fitStyles[status])}>{fitLabel[status]}</span>;
}

export function TonePill({ tone, children }: { tone: "good" | "bad" | "warn" | "neutral" | "accent"; children: ReactNode }) {
  const styles = {
    good: "border-fit/25 bg-fit/10 text-fit-ink",
    bad: "border-over/25 bg-over/10 text-over-ink",
    warn: "border-miss/30 bg-miss/10 text-miss-ink",
    neutral: "border-ink/10 bg-ink/5 text-ink-soft",
    accent: "border-accent/25 bg-accent/10 text-accent-ink",
  } satisfies Record<string, string>;
  return <span className={cx("chip border", styles[tone])}>{children}</span>;
}

export function JsonBlock({ value }: { value: unknown }) {
  return (
    <pre className="max-h-80 overflow-auto rounded-xl border border-ink/10 bg-ink p-4 font-mono text-xs leading-5 text-paper shadow-inner">
      {JSON.stringify(value, null, 2)}
    </pre>
  );
}

export function ProgressBar({ value, tone = "accent" }: { value: number; tone?: "accent" | "good" | "bad" | "warn" }) {
  const width = `${Math.max(0, Math.min(1, value)) * 100}%`;
  const color = {
    accent: "bg-accent",
    good: "bg-fit",
    bad: "bg-over",
    warn: "bg-miss",
  }[tone];
  return (
    <div className="h-2 w-full min-w-0 flex-1 overflow-hidden rounded-full bg-ink/10">
      <div className={cx("h-full rounded-full transition-[width] duration-300 ease-[cubic-bezier(0.23,1,0.32,1)]", color)} style={{ width }} />
    </div>
  );
}

export function formatPercent(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  return `${(value * 100).toFixed(digits)}%`;
}

// "gpt-4.1" -> "GPT-4.1" for display; report files keep the provider's lowercase id.
// The non-breaking hyphen (‑) stops "GPT-" / "4.1" wrapping at narrow widths.
export function modelName(id: string): string {
  return id.replace(/^gpt-/i, "GPT‑");
}

export function formatNumber(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  return value.toFixed(digits);
}
