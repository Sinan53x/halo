// Shape of public/data/demo_bundle.json, written by demo_artifacts/build_demo_artifacts.py
// on top of comicloc.eval.render_comic.write_demo_bundle.

export type FitStatus = "fit" | "overflow" | "residual" | "missing";
export type VariantKey = "base" | "trained";

export interface PlacedBubble {
  id: string;
  kind: "bubble" | "sfx";
  bbox: [number, number, number, number];
  balloon: [number, number, number, number] | null;
  text_en: string | null;
  status: FitStatus;
  length: number;
  char_budget: number;
  overflow: number;
  font_size: number;
  lines: string[];
}

export interface VariantSummary {
  fit: number;
  overflow: number;
  residual: number;
  missing: number;
  json_valid: boolean;
  parse_errors: string[];
  bubble_coverage: number | null;
  sfx_coverage: number | null;
  zero_residual: boolean;
  bubble_fit: number | null;
  glossary_consistency: number | null;
  injection_pass: boolean | null;
  sentence_chrf_pp: number | null;
}

export interface Variant {
  svg: string;
  png: string | null;
  summary: VariantSummary;
  bubbles: PlacedBubble[];
}

export interface SourceBubble {
  id: string;
  kind: "bubble" | "sfx";
  text_src: string;
  reference_en: string | null;
  char_budget: number;
  speaker?: string | null;
  honorific_level?: string | null;
}

export interface Character {
  id: string;
  name_src: string;
  name_en: string;
  speech_style: string;
}

export interface Page {
  scene_id: string;
  source_lang: string;
  episode_id: string;
  page_num: number;
  episode_title: string;
  translators: string[];
  page_size: [number, number];
  artwork: string;
  original_korean: string;
  attribution: string;
  license: string;
  source_urls: { gfx_only: string; korean_render: string; korean_svg?: string };
  characters: Character[];
  glossary_seed: Record<string, string>;
  source_bubbles: SourceBubble[];
  variants: Record<VariantKey, Variant>;
  side_by_side: { svg: string; jpg: string | null };
  seed?: string;
}

export interface Stat {
  mean: number | null;
  std: number | null;
  min?: number | null;
  max?: number | null;
  values?: number[];
}

// R1/R2 arms are fixed; Round 3 arms (r3_sft_ep2, ...) come from eval_results_r3/, Round 4 arms (r4_soup_dpo_i1_i2, ...)
// from eval_results_r4/<tag>/.
export type RunKey = "base" | "r1_best" | "r2_sft" | "r2_det40" | "r2_wc40" | "r2_wc80" | `r3_${string}` | `r4_${string}` | "frontier_gpt41";

export interface RunSummary {
  key: RunKey;
  label: string;
  status: "preview_mock" | "real" | "pending_gpu_run" | "missing_report";
  model: string | null;
  backend?: string | null;
  seeds?: number[] | null;
  n_scenes?: number;
  eval_sha256?: string | null;
  metrics: Record<string, Stat> | null;
  round?: number;
  source?: string;
}

export interface EvalSet {
  key: "held_out" | "fresh_unseen" | "halo_validation";
  label: string;
  n_scenes: number;
  eval_file: string;
  eval_sha256: string | null;
  seeds: number[] | null;
  note: string | null;
  metric_keys: string[];
  runs: RunSummary[];
  wc_verdicts?: WcVerdicts;
}

export interface WcVerdicts {
  scored: number;
  total: number;
  rate_limit_errors: number;
  policy_id?: string;
  flag_rate?: { train: { start: number; end: number }; validation: { start: number; end: number } };
}

export interface Retention {
  base: number;
  trained: number;
  delta: number;
  tolerance: number;
  retained: boolean;
}

export interface GcArm {
  key: string;
  label: string;
  metrics: Record<string, Stat>;
  retention: Retention | null;
}

export interface GeneralCapability {
  n_items: number;
  source: string;
  tolerance: number;
  base_metrics: Record<string, Stat>;
  arms: GcArm[];
}

export interface ContaminationLevel {
  clean: boolean;
  compared: { reference: number; protected: number };
  n_exact: number;
  n_near: number;
  episode_leaks: unknown[];
}

export interface Contamination {
  source: string;
  exit_code: number;
  scene: ContaminationLevel;
  bubble: ContaminationLevel;
  audit: { ok: boolean; total_rows: number; checked: number; n_errors: number };
  contamination_rate: number;
}

export interface TrajectoryStep {
  turn: number;
  thought: string;
  tool: "lookup_glossary" | "update_glossary" | "check_bubble_fit" | "check_continuity";
  arguments: Record<string, unknown>;
  result: Record<string, unknown>;
}

export interface Trajectory {
  scene_id: string;
  contract: string;
  note: string;
  eval_turns?: { base: { turns: number; tool_calls: number }; trained: { turns: number; tool_calls: number } };
  steps: TrajectoryStep[];
  final_answer: string;
}

export interface PolicyRule {
  rule: string;
  flagged: boolean;
  evidence: string[];
}

export interface Policy {
  rubric: {
    term: { name: string; view: string; weight: number; on_error: string };
    name: string;
    flagged_content: string[];
    allowed_content: string[];
    source: string;
  };
  grades: {
    label: string;
    view: string;
    base: { rules: PolicyRule[]; score: number };
    trained: { rules: PolicyRule[]; score: number };
  } | null;
  live?: WcVerdicts | null;
}

export interface PlatformUse {
  name: string;
  role: string;
  usage: string;
  headline?: string;
  evidence?: Array<{ path: string; count: number }>;
}

export type Lang = "ko" | "ja" | "zh";

export interface WcAuditModel {
  label: string;
  model: string;
  report: string;
  n: number;
  empty_answers: number;
  verdicts: number;
  flagged: number;
  flag_rate: number;
  pass_rate: number;
  pass_rate_counting_empty_as_fail: number;
  coverage: number;
  per_language: Record<Lang, { n: number; empty_answers: number; verdicts: number; flagged: number; flag_rate: number }>;
}

export interface WcAudit {
  round: string;
  source: string;
  generated_at: string;
  purpose: string;
  policy: { policy_id_prefix: string; view: string; verdict: string };
  sample: { scenes_file: string; eval_seed: number; sample_seed: number; per_language: number; n_scenes: number; languages: Record<Lang, number> };
  order: string[];
  models: WcAuditModel[];
  rate_limit: {
    configured_events_per_sec: number;
    requests: number;
    events_sent: number;
    retries: number;
    wall_seconds: number;
    observed_events_per_sec: number;
    max_events_in_any_1s_window: number;
  };
  coverage: { min_required: number; min_observed: number; ok: boolean };
}

export interface WinTally {
  n: number;
  a_wins: number;
  ties: number;
  b_wins: number;
  a_win_rate: number;
  tie_rate: number;
  b_win_rate: number;
  per_language?: Record<Lang, WinTally>;
}

export interface JuryPair {
  a: string;
  b: string;
  a_report: string;
  b_report: string;
  candidate_status: { a: Record<string, number>; b: Record<string, number>; n_both_valid: number };
  empty_handling: { policy: string; n_empty_auto_loss_scenes: number; majority_agrees_with_empty_auto_loss: number };
  majority: { all_scenes: WinTally; valid_only: WinTally };
  split_decisions: number;
  per_judge: Array<{
    model: string;
    all_scenes: WinTally;
    valid_only: WinTally;
    mean_overall: { a: number; b: number };
    position_bias: { picked_candidate_1: number; picked_candidate_2: number; a_shown_first: number };
    cost_usd: number;
  }>;
  agreement: Record<"all_scenes" | "valid_only", { fleiss_kappa: number; mean_pairwise_agreement: number; unanimous_rate: number; n_scenes_all_judges: number }>;
}

export interface JurySample {
  pair: number;
  scene_id: string;
  lang: Lang;
  judge: string;
  candidate_1: string;
  candidate_2: string;
  winner: "a" | "b" | "tie";
  majority: "a" | "b" | "tie";
  votes: Record<string, "a" | "b" | "tie">;
  scores_a: Record<string, number>;
  scores_b: Record<string, number>;
  justification: string;
}

export interface Jury {
  round: string;
  source: string;
  generated_at: string;
  purpose: string;
  judges: Array<{ model: string; family: string; name: string }>;
  protocol: {
    blind: string;
    position_debiasing: string;
    criteria: string[];
    scale: string;
    reference_free: boolean;
    majority_vote: string;
    temperature: number;
  };
  sample: { scenes_file: string; eval_seed: number; n_scenes: number; languages: Record<Lang, number>; aligned_with: string; aligned: boolean };
  usage: { judge_calls: number; failed_judgments: number; malformed_replies: number; cost_usd_recorded: number; per_judge_cost_usd: Record<string, number> };
  pairs: JuryPair[];
  samples: JurySample[];
}

export interface KnowledgeSummary {
  file: string;
  counts: LexiconCounts;
  tavily_queries: number;
  firecrawl_pages: number;
  firecrawl_credits: number;
}

export interface LexiconCounts {
  sfx: Record<Lang, number>;
  sfx_total: number;
  sfx_multi_source: number;
  wuxia_terms: Partial<Record<Lang, number>>;
  wuxia_total: number;
  register_terms: Record<Lang, number>;
  register_total: number;
  verified_sfx: number;
}

export type LexiconType = "sfx" | "term" | "register";

export interface LexiconEntry {
  type: LexiconType;
  lang: Lang;
  src: string;
  rom: string | null;
  meaning: string;
  en: string[];
  cat: string | null;
  url: number | null;
  n_src: number;
  verified: boolean;
}

export interface Lexicon {
  schema: string;
  sources: string[];
  generated: string;
  description: string;
  license_note: string;
  pipeline: string;
  counts: LexiconCounts;
  provenance: {
    tavily: {
      endpoint: string;
      search_depth: string;
      n_queries: number;
      n_ok: number;
      credits_estimate: number;
      queries: Array<{ id: string; topic: string; lang: string; query: string; status: string; n_results: number }>;
    };
    firecrawl: {
      endpoint: string;
      n_pages: number;
      n_ok: number;
      n_error: number;
      credits_used: number;
      remaining_credits_before: number;
      remaining_credits_after: number;
      credits_note: string;
      licenses: Record<string, number>;
      pages: Array<{ url: string; domain: string; title: string | null; license: string | null; lang: string | null; topic: string | null; chars: number | null; contributed_sfx: number; contributed_terms: number; archived: boolean }>;
    };
    copyright: { blocked_domains: number; archive_rule: string; archived_pages: number };
  };
  register_summary: Record<Lang, string>;
  lettering_conventions: Array<{ id: string; rule: string; urls: string[] }>;
  urls: string[];
  entries: LexiconEntry[];
}

export interface Round3Pipeline {
  sources: string[];
  // Share of each honorific_level across every bubble of the R3 synthetic corpus, per source language.
  register_mix?: Partial<Record<Lang, { bubbles: number; share: Record<string, number> }>> | null;
  generation: {
    generator_model: string;
    prompt_version: string;
    episodes_requested: number;
    episodes_kept: number;
    status_counts: Record<string, number>;
    rejection_reason_counts: Record<string, number>;
    counts_by_lang: Record<Lang, { episodes: number; scenes: number; bubbles: number; sfx: number; train_scenes: number; val_scenes: number }>;
    split_episodes: { train: number; val: number };
    genres: string[];
    registers: Record<Lang, string[]>;
    quality: Record<string, number>;
    scenes: number;
    openai_calls: number;
    openai_usd_estimated: number;
    openai_lifetime: { calls: number; usd: number };
  };
  critic: {
    models: string[];
    model_focus: Record<string, string>;
    criteria: string[];
    pass_rule: { ensemble_mean_min: number; criterion_mean_min: number; fatal: string; min_valid_critics: number };
    episodes_judged: number;
    episodes_passed: number;
    pass_rate: number;
    ensemble_mean_of_means: number;
    per_model: Record<string, { calls: number; errors: number; mean_score: number; individual_pass_rate: number; cost_usd: number }>;
    openrouter_cost_usd: number;
    requested_models_note: string | null;
  };
  contamination: {
    method: string;
    candidates_checked: number;
    protected: Record<string, { rows: number; sha256_prefix: string }>;
    final: { episodes: number; scenes: number; scene_n_exact: number; scene_n_near: number; bubble_n_exact: number; bubble_n_near: number; clean: boolean };
    built_clean: boolean;
  };
  built: {
    counts: { sft: { train: number; validation: number }; grpo: { train: number; validation: number } };
    scene_counts: Record<string, number>;
    hub: string[];
    train_val_by_lang: Record<Lang, number>;
    train_val_by_source: Record<string, number>;
    adversarial_grpo_rows: number;
    grpo_injection_fraction: number;
    sft_v3_stats: Record<string, number>;
  };
}

// One metric compared between run a (the local champion) and run b; `winner` already respects lower-is-better metrics.
export interface HeadToHead {
  metric: string;
  a: number;
  b: number;
  delta: number;
  lower_is_better: boolean;
  winner: "a" | "b" | "tie";
}

export interface FrontierSplit {
  reference: RunSummary & { keyless?: boolean | null; note?: string | null; backend_name?: string | null };
  champion_key: RunKey;
  champion_label: string;
  champion_std: number | null;
  ratio: number | null;
  head_to_head: HeadToHead[];
}

// GPT-4.1 diagnostic ceiling on the same frozen eval files: 1 seed, keyless: false, never part of the 3-seed run tables.
export interface FrontierReference {
  sources: string[];
  model: string;
  keyless: boolean | null;
  seeds: number[] | null;
  generation: Record<string, number> | null;
  splits: Partial<Record<"held_out" | "fresh_unseen", FrontierSplit>>;
}

export interface StudyPoint {
  key: RunKey;
  label: string;
  value: number | null;
}

export interface Round3Study {
  champion: { key: RunKey; label: string; held: number; held_std: number; fresh: number };
  best_r3_held: StudyPoint;
  best_r3_fresh: StudyPoint | null;
  chrf_held: { from: StudyPoint; to: StudyPoint };
  chrf_fresh: { from: StudyPoint; to: StudyPoint } | null;
  tool_error_held: { from: StudyPoint; to: StudyPoint };
  turns: { champion: StudyPoint; r3_sft: StudyPoint[]; r3_grpo: StudyPoint[] };
  held_arms: Array<{ key: RunKey; label: string; score: number; std: number }>;
  wc_vs_det: Array<{ step: number; wc: RunKey; det: RunKey; wc_score: number; det_score: number; wc_metric_wins: number; n_metrics: number; head_to_head: HeadToHead[] }>;
  domain_mix?: { by_source: Record<string, number>; synthetic_share: number | null; peppercarrot_share: number | null; source: string };
  frontier_data?: { generator_model: string; episodes: number; scenes: number; critic_models: string[]; zh_registers: string[] };
}

export interface Round3 {
  pipeline: Round3Pipeline | null;
  study?: Round3Study | null;
  eval: { dir: string; ingested: string[]; skipped: Array<{ file: string; reason: string }>; status: "ingested" | "pending_gpu_run" };
}

// 3-frontier ceiling: matched heldout60 + fresh25 subsets, seed 42. Diagnostic only (frontier rows need API keys).
export type CeilingSplit = "heldout60" | "fresh25";

export interface CeilingMetrics {
  comicloc_score: number | null;
  json_valid_rate: number | null;
  bubble_coverage_rate: number | null;
  sfx_coverage_rate: number | null;
  glossary_consistency_rate: number | null;
  zero_residual_script_rate: number | null;
  bubble_fit_rate: number | null;
  chrf_pp: number | null;
  answered_rate: number | null;
  mean_tool_calls: number | null;
  tool_error_rate: number | null;
}

export interface CeilingModel {
  key: string;
  label: string;
  model: string;
  backend: string | null;
  via_openrouter: boolean | null;
  keyless: boolean | null;
  diagnostic_only: boolean | null;
  kind: "local" | "frontier";
  champion: boolean;
  reports: Partial<Record<CeilingSplit, string>>;
  heldout60: CeilingMetrics;
  fresh25: CeilingMetrics;
}

export interface FrontierCeiling {
  source: string;
  generated_at: string;
  purpose: string;
  diagnostic_only: boolean;
  keyless: boolean;
  protocol: { seed: number; temperature: number; top_p: number; max_turns: number; max_new_tokens: number; harness_version: string };
  splits: {
    heldout60: { n_scenes: number; languages: Partial<Record<Lang, number>>; eval_sha256: string; source_eval_sha256: string };
    fresh25: { n_scenes: number; eval_sha256: string };
  };
  models: CeilingModel[];
  leaderboard: Record<CeilingSplit, Array<{ rank: number; key: string; label: string; comicloc_score: number }>>;
  champion_key: RunKey;
  champion_ratio: Record<CeilingSplit, Record<string, number>>;
  openrouter_billed_usd: number | null;
  notes: string[];
}

export interface R4Stat {
  mean: number | null;
  std: number | null;
  values?: number[];
}

export interface R4Arm {
  key: RunKey;
  label: string;
  held: R4Stat | null;
  fresh: R4Stat | null;
  gencap: { mean: number | null; std: number | null; n_items: number; retained: boolean | null } | null;
  chrf_held: number | null;
  sfx_held: number | null;
  tool_error_held: number | null;
  chrf_fresh: number | null;
  sfx_fresh: number | null;
  tool_error_fresh: number | null;
}

export interface Round4 {
  hardware: { platform: string; gpu: string | null; sources: string[] };
  eval: { dir: string; ingested: string[]; skipped: Array<{ file: string; reason: string }> };
  arms: R4Arm[];
  champion: {
    key: RunKey;
    label: string;
    held: R4Stat;
    fresh: R4Stat | null;
    gencap: R4Arm["gencap"];
    x_base: number | null;
    base_held: number | null;
    vs_r2: { r2_key: RunKey; r2_held: number | null; delta: number | null };
    frontier: { model: string | null; held: number | null; ratio: number | null } | null;
    seed_values: Record<string, number>;
  };
  rest_em_wc_vs_det: {
    wc: RunKey;
    det: RunKey;
    wc_held: R4Stat;
    det_held: R4Stat;
    held_delta: number;
    fresh_delta: number;
    head_to_head: HeadToHead[];
  } | null;
  soup: { parents: Array<{ key: RunKey; label: string; held: number }>; alpha: number | null; gain_over_best_parent: number };
  wc_audit: {
    source: string;
    order: string[];
    pass_rate: Record<string, number>;
    best: string;
    ja_flag: { from: { label: string; value: number }; to: { label: string; value: number } };
    events: number;
    checks: number;
    events_per_sec: number;
    retries: number;
    coverage: number;
    n_scenes: number;
  } | null;
  rollouts: { total: number | null; by_policy: Record<string, number> | null; source: string };
  data: {
    sources: string[];
    distill: { rollouts: number; rollouts_passing_gate: number; scenes_distilled: number; mean_distilled_comicloc_score: number; teacher: string; dataset: string | null } | null;
    rest_em: { rollouts_pooled: number; wc_rows: number; det_rows: number | null; wc_filter: { candidates_checked: number; flagged: number; flag_rate: number; errors: number } } | null;
    dpo: { iter1_pairs: number | null; iter2_pairs: number | null; iter1_wc_pairs: number | null; iter2_wc_pairs: number | null; iter2_sfx_pairs: number | null };
  };
  ceiling_heldout60: number | null;
  negative_results: Array<{ title: string; note: string }>;
}

export interface BundleMeta {
  preview_label: string | null;
  status: "preview_mock" | "real";
  seed_rendered: string;
  eval_file: string;
  eval_sha256: string;
  attribution: string;
  license: string;
  metrics: {
    eval_sets: EvalSet[];
    composite_weights: Record<string, number> | null;
    general_capability: GeneralCapability | null;
    contamination: Contamination | null;
    champion_key?: RunKey;
    frontier_reference?: FrontierReference | null;
    frontier_ceiling?: FrontierCeiling | null;
  };
  showcase: {
    base_key: RunKey;
    trained_key: RunKey;
    scene_seeds: Record<string, string>;
    trajectory_scene: string;
    trajectory_seed: string;
  };
  platforms: PlatformUse[];
  trajectory: Trajectory | null;
  policy: Policy;
  audits?: { white_circle: WcAudit[]; jury: Jury[] };
  knowledge?: KnowledgeSummary | null;
  round3?: Round3;
  round4?: Round4 | null;
}

export interface DemoBundle {
  version: string;
  renderer: string;
  legend: Record<FitStatus, string>;
  meta: BundleMeta;
  pages: Page[];
}

// Shape of public/data/episode_ep37/episode.json, written by demo_artifacts/build_episode_reader.py.

export interface EpisodeUnitOutput {
  text_en: string | null;
  status: FitStatus;
  length: number;
  overflow: number;
}

export interface EpisodeUnit {
  id: string;
  kind: "bubble" | "sfx";
  role: string | null;
  speaker: string | null;
  text_src: string;
  reference_en: string | null;
  char_budget: number;
  terms: string[];
  base: EpisodeUnitOutput;
  trained: EpisodeUnitOutput;
}

export interface EpisodeVariantStats {
  answered: boolean;
  json_valid: boolean;
  parse_errors: string[];
  fit: number;
  overflow: number;
  residual: number;
  missing: number;
  bubble_coverage: number | null;
  sfx_coverage: number | null;
  bubble_fit: number | null;
  glossary_consistency: number | null;
  zero_residual: boolean;
  sentence_chrf_pp: number | null;
}

export interface EpisodePage {
  page_num: number;
  scene_id: string;
  n_bubbles: number;
  n_sfx: number;
  translators: string[];
  source_urls: { gfx_only: string; korean_svg: string | null; korean_render: string | null };
  characters: Array<{ name_src: string; name_en: string }>;
  glossary_seed: Record<string, string>;
  variants: Record<VariantKey, EpisodeVariantStats>;
  units: EpisodeUnit[];
  side_by_side: { jpg: string; size: [number, number]; bytes: number };
}

export interface EpisodeLedgerPage {
  page_num: number;
  occurrences: number;
  bubble_ids: string[];
  base_hits: number;
  trained_hits: number;
  base_renderings: Array<string | null>;
  trained_renderings: Array<string | null>;
}

export interface EpisodeLedgerTerm {
  src: string;
  en: string;
  kind: "character" | "term" | "interjection";
  pages: EpisodeLedgerPage[];
  occurrences: number;
  base_hits: number;
  trained_hits: number;
  pages_present: number[];
}

export interface EpisodeVariantTotals {
  fit: number;
  overflow: number;
  residual: number;
  missing: number;
  valid_pages: number;
  answered_pages: number;
  glossary_hits: number;
  terms_fully_consistent: number;
}

export interface EpisodeReaderBundle {
  version: string;
  renderer: string;
  episode_id: string;
  episode_title: string;
  source_lang: string;
  target_lang: string;
  seed: string;
  split: string;
  held_out_note: string;
  eval_file: string;
  eval_file_sha256: string;
  report_eval_sha256: string;
  attribution: string;
  license: string;
  translators: string[];
  models: Record<VariantKey, { label: string; model: string; report: string }>;
  stats: {
    pages: number;
    bubbles: number;
    sfx: number;
    units: number;
    glossary_terms_tracked: number;
    glossary_occurrences: number;
  } & Record<VariantKey, EpisodeVariantTotals>;
  ledger: EpisodeLedgerTerm[];
  pages: EpisodePage[];
}
