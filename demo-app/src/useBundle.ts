import { useEffect, useState } from "react";
import type { DemoBundle } from "./types";
import type { RoundsData } from "./components/MetricsTab";

export const DATA_BASE = `${import.meta.env.BASE_URL}data/`;

export function asset(path: string): string {
  return DATA_BASE + path;
}

type State = { status: "loading" } | { status: "error"; message: string } | { status: "ready"; bundle: DemoBundle; rounds: RoundsData | null };

export function useBundle(): State {
  const [state, setState] = useState<State>({ status: "loading" });
  useEffect(() => {
    let alive = true;
    Promise.all([
      fetch(asset("demo_bundle.json")).then((r) => {
        if (!r.ok) throw new Error(`demo_bundle.json: HTTP ${r.status}`);
        return r.json() as Promise<DemoBundle>;
      }),
      fetch(asset("rounds.json"))
        .then((r) => (r.ok ? (r.json() as Promise<RoundsData>) : null))
        .catch(() => null),
    ])
      .then(([bundle, rounds]) => alive && setState({ status: "ready", bundle, rounds }))
      .catch((e: unknown) => alive && setState({ status: "error", message: e instanceof Error ? e.message : String(e) }));
    return () => {
      alive = false;
    };
  }, []);
  return state;
}
