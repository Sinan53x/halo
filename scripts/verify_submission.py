#!/usr/bin/env python3
"""Pre-submission gate for ComicLoc-Agent (Halo Competition, track ft-hf).

    python3 scripts/verify_submission.py [--repo DIR] [--halo-root DIR] [--manifest YAML] [--final] [--json]

Checks, each reported as an error (exit 1) or a warning:
  configs     every configs/*.yaml parses; every top-level key of a training config is declared by a dataclass that
              its Halo entry point parses (read from the Halo checkout's source with `ast`, never imported), or, for
              the upstream TRL/transformers dataclasses that are not in the Halo tree, used by a recipe Halo ships for
              the same entry point; every reward term key is a field of its halo/rewards/terms.py class.
  ablation    the det and White Circle GRPO configs differ only in `rewards` and `output_dir`.
  manifest    competition/submission.yaml when present, else competition_draft/submission.yaml (override with
              --manifest), holds exactly the keys of Halo's template with the template's types; schema 1, track ft-hf,
              known partner tracks, 40-hex base_commit, extra values quoted strings, no credentials in public URLs.
  repo        no file over 10 MB, all files under 100 MB together, no symlink, submodule or nested .git, no secret.
  datasets    every *.jsonl row carries the ComicScene metadata, CC BY 4.0 attribution for Pepper&Carrot, generator
              provenance for synthetic rows, and no episode spans two splits; dataset cards name CC BY 4.0.
  eval        finetune.eval_command calls scripts through an interpreter and neither it nor the eval code reads an
              API key.

--final requires final_review: true and turns TODO markers and missing measurements into errors.
Needs only the standard library and PyYAML.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HALO_ROOT = REPO_ROOT if (REPO_ROOT / "halo").is_dir() else REPO_ROOT.parent / "halo-competition"

BASE_COMMIT = "d18283633f241412d888c2d9a3c3858698be38bd"
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TOTAL_BYTES = 100 * 1024 * 1024

# Training config -> Halo entry point it runs through (scripts/train_comicloc_env_grpo.py runs the stock env script).
CONFIG_ENTRYPOINTS = {
    "sft_qwen3_4b_lora.yaml": "sft",
    "sft_qwen3_4b_lora_r2.yaml": "sft",
    "sft_qwen3_4b_lora_r3.yaml": "sft",
    "grpo_env_qwen3_4b_det.yaml": "grpo/environmental",
    "grpo_env_qwen3_4b_whitecircle.yaml": "grpo/environmental",
    "grpo_env_qwen3_4b_det_r2.yaml": "grpo/environmental",
    "grpo_env_qwen3_4b_whitecircle_r2.yaml": "grpo/environmental",
    "grpo_env_qwen3_4b_det_r3.yaml": "grpo/environmental",
    "grpo_env_qwen3_4b_whitecircle_r3.yaml": "grpo/environmental",
}
# det/White Circle ablation pairs: each pair may differ only in `rewards` and `output_dir`.
ABLATION_PAIRS = (
    ("grpo_env_qwen3_4b_det.yaml", "grpo_env_qwen3_4b_whitecircle.yaml"),
    ("grpo_env_qwen3_4b_det_r2.yaml", "grpo_env_qwen3_4b_whitecircle_r2.yaml"),
    ("grpo_env_qwen3_4b_det_r3.yaml", "grpo_env_qwen3_4b_whitecircle_r3.yaml"),
)
# Policy spec -> (sibling WC GRPO config, env-module function that must equal its `sets`, optional weight override).
POLICY_PAIRS = (
    ("whitecircle_policy.yaml", "grpo_env_qwen3_4b_whitecircle.yaml", "policies_file", None),
    ("whitecircle_policy_r2.yaml", "grpo_env_qwen3_4b_whitecircle_r2.yaml", "policies_file_r2", None),
    ("whitecircle_policy_r2.yaml", "grpo_env_qwen3_4b_whitecircle_r3.yaml", "policies_file_r2", 0.20),
)
ENTRYPOINTS = {
    "sft": ("scripts/training/sft.py", ("examples/sft",)),
    "grpo/environmental": ("scripts/training/grpo/environmental.py", ("examples/grpo/environmental",)),
}
# Keys of the upstream TRL/transformers dataclasses accepted without a Halo recipe using them. Empty on purpose: every
# key must be visible in the Halo checkout itself. (`seed` is left at TrainingArguments' default, 42.)
UPSTREAM_TRAINING_ARGUMENTS: frozenset[str] = frozenset()
PLACEHOLDERS = ("HF_NAMESPACE", "WHITECIRCLE_ENV_ID", "WHITECIRCLE_POLICY_ID")

TRACK_RE = re.compile(r"^(opt|ft)-(gpt-oss|gemma|mistral|inkling|meta|nemotron|hf)$")
PARTNER_TRACKS = {"modal", "baseten", "nebius", "openrouter", "firecrawl", "lovable", "white-circle"}
HARDWARE = {"H100", "H200", "B200", "B300", "RTX 6000 PRO"}
EXPECTED_PARTNERS = {"modal", "openrouter", "firecrawl", "white-circle"}
TODO_RE = re.compile(r"\bTODO\b")
EXPECTED_WC_SELECTORS = [
    {"type": "message", "field": "content"},
    {"type": "message", "field": "delta"},
    {"type": "tool", "field": "arguments"},
    {"type": "tool", "field": "output"},
]
URL_RE = re.compile(r"https?://[^\s)\]>'\"]+")
URL_CREDENTIAL_KEY_RE = re.compile(r"(?i)(^|[-_])(token|api[-_]?key|secret|password|signature|credential)([-_]|$)")

KEY_ENV_VARS = (
    "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "WHITECIRCLE_API_KEY", "WHITECIRCLE_ENV_ID", "NEBIUS_API_KEY",
    "WHITECIRCLE_POLICY_ID", "OPENROUTER_API_KEY", "FIRECRAWL_API_KEY", "TAVILY_API_KEY", "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET", "OPENAI_API_KEY", "WANDB_API_KEY",
)
KEYED_CLIENT_MODULES = ("whitecircle", "openai", "firecrawl", "modal", "wandb")

SECRET_PATTERNS = {
    "HuggingFace token": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "White Circle key": re.compile(r"\bwc-[A-Za-z0-9_\-]{20,}"),
    "OpenRouter key": re.compile(r"\bsk-or-v1-[A-Za-z0-9]{32,}"),
    "OpenAI-style key": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{32,}"),
    "Firecrawl key": re.compile(r"\bfc-[a-f0-9]{32}\b"),
    "Tavily key": re.compile(r"\btvly-[A-Za-z0-9_\-]{20,}"),
    "Modal token": re.compile(r"\b(?:ak|as)-[A-Za-z0-9]{20,}\b"),
    "AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    "key assignment": re.compile(
        r"(?i)\b(?:" + "|".join(KEY_ENV_VARS) + r")\s*[=:]\s*[\"']?(?!\$)[A-Za-z0-9_\-]{24,}"
    ),
}
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", "node_modules"}

SCENE_REQUIRED = (
    "scene_id", "episode_id", "page_num", "source_lang", "target_lang", "source", "license", "attribution", "split",
    "bubbles",
)
SYNTHETIC_SOURCES = ("nebius_synthetic", "openai_synthetic", "fresh_eval_synthetic")
SPLITS = ("train", "val", "eval")


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    verified: dict[str, Any] = field(default_factory=dict)

    def error(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


# ---------------------------------------------------------------------------------------------------------------------
# Halo schema, read from source
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class _ClassInfo:
    bases: list[str]
    fields: set[str]
    is_dataclass: bool


def _decorator_name(node: ast.expr) -> str:
    target = node.func if isinstance(node, ast.Call) else node
    if isinstance(target, ast.Attribute):
        return target.attr
    return target.id if isinstance(target, ast.Name) else ""


def _base_name(node: ast.expr) -> str:
    if isinstance(node, ast.Subscript):
        node = node.value
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ""


def _is_classvar(annotation: ast.expr) -> bool:
    return "ClassVar" in ast.unparse(annotation)


def _init_false(value: ast.expr | None) -> bool:
    if not (isinstance(value, ast.Call) and _decorator_name(value) == "field"):
        return False
    return any(kw.arg == "init" and isinstance(kw.value, ast.Constant) and kw.value.value is False for kw in value.keywords)


def index_halo_classes(halo_root: Path) -> dict[str, _ClassInfo]:
    """Every class in halo/ with its base names and (for dataclasses) its init fields, by class name."""
    index: dict[str, _ClassInfo] = {}
    for path in sorted((halo_root / "halo").rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            fields = {
                stmt.target.id
                for stmt in node.body
                if isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and not _is_classvar(stmt.annotation)
                and not _init_false(stmt.value)
            }
            info = _ClassInfo(
                bases=[_base_name(b) for b in node.bases],
                fields=fields,
                is_dataclass=any(_decorator_name(d) == "dataclass" for d in node.decorator_list),
            )
            # halo/configs wins a name clash: it is where the parsed argument classes live.
            if node.name not in index or "/configs/" in path.as_posix():
                index[node.name] = info
    return index


def resolve_fields(name: str, index: dict[str, _ClassInfo], external: set[str]) -> set[str]:
    """Init fields of `name` and its bases inside halo/; names of bases outside halo/ go to `external`."""
    info = index.get(name)
    if info is None:
        external.add(name)
        return set()
    fields = set(info.fields) if info.is_dataclass else set()
    for base in info.bases:
        if base and base not in ("object", "ValidatedConfig", "Generic", "Protocol"):
            fields |= resolve_fields(base, index, external)
    return fields


def parsed_argument_classes(entry_script: Path) -> list[str]:
    """Class names the entry point hands to `parse_script_args(...)`."""
    tree = ast.parse(entry_script.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _decorator_name(node) == "parse_script_args":
            return [_base_name(arg) for arg in node.args]
    raise ValueError(f"{entry_script}: no parse_script_args(...) call found")


def shipped_recipe_keys(halo_root: Path, example_dirs: tuple[str, ...]) -> set[str]:
    keys: set[str] = set()
    for rel in example_dirs:
        for path in sorted((halo_root / rel).rglob("*.yaml")):
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8"))
            except yaml.YAMLError:
                continue
            if isinstance(data, dict):
                keys |= set(data)
    return keys


@dataclass
class EntrypointSchema:
    entrypoint: str
    classes: list[str]
    halo_fields: set[str]
    external_classes: set[str]
    recipe_keys: set[str]

    def source_of(self, key: str) -> str | None:
        if key in self.halo_fields:
            return "halo-dataclass"
        if key in self.recipe_keys:
            return "shipped-recipe"
        if key in UPSTREAM_TRAINING_ARGUMENTS:
            return "transformers.TrainingArguments"
        return None


def load_entrypoint_schema(halo_root: Path, entrypoint: str, index: dict[str, _ClassInfo]) -> EntrypointSchema:
    script, example_dirs = ENTRYPOINTS[entrypoint]
    classes = parsed_argument_classes(halo_root / script)
    external: set[str] = set()
    halo_fields: set[str] = set()
    for cls in classes:
        halo_fields |= resolve_fields(cls, index, external)
    return EntrypointSchema(entrypoint, classes, halo_fields, external, shipped_recipe_keys(halo_root, example_dirs))


def reward_term_fields(halo_root: Path) -> dict[str, set[str]]:
    """{source: allowed keys} for the environment-arm reward terms, read from halo/rewards/terms.py."""
    tree = ast.parse((halo_root / "halo" / "rewards" / "terms.py").read_text(encoding="utf-8"))
    classes: dict[str, tuple[list[str], set[str], str | None]] = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        source = None
        fields: set[str] = set()
        for stmt in node.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                if _is_classvar(stmt.annotation):
                    if stmt.target.id == "source" and isinstance(stmt.value, ast.Constant):
                        source = stmt.value.value
                else:
                    fields.add(stmt.target.id)
        classes[node.name] = ([_base_name(b) for b in node.bases], fields, source)

    def collect(name: str) -> set[str]:
        bases, fields, _ = classes.get(name, ([], set(), None))
        out = set(fields)
        for base in bases:
            out |= collect(base)
        return out

    return {src: collect(name) | {"source"} for name, (_, _, src) in classes.items() if src}


# ---------------------------------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------------------------------


def _load_yaml(path: Path, report: Report) -> Any:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        report.error(f"{path.name}: YAML does not parse: {exc}")
        return None


def check_configs(repo: Path, halo_root: Path | None, report: Report) -> None:
    config_dir = repo / "configs"
    loaded: dict[str, Any] = {}
    for path in sorted(config_dir.glob("*.yaml")):
        data = _load_yaml(path, report)
        if data is not None and not isinstance(data, dict):
            report.error(f"{path.name}: top level must be a mapping")
            continue
        loaded[path.name] = data
    for name in CONFIG_ENTRYPOINTS:
        if name not in loaded:
            report.error(f"configs/{name} is missing")

    if halo_root is None or not (halo_root / "halo").is_dir():
        report.error(f"Halo checkout not found at {halo_root}: pass --halo-root to validate config keys")
        return

    index = index_halo_classes(halo_root)
    schemas = {ep: load_entrypoint_schema(halo_root, ep, index) for ep in ENTRYPOINTS}
    terms = reward_term_fields(halo_root)
    verified: dict[str, dict[str, str]] = {}

    for name, entrypoint in CONFIG_ENTRYPOINTS.items():
        data = loaded.get(name)
        if not data:
            continue
        schema = schemas[entrypoint]
        sources: dict[str, str] = {}
        for key in data:
            src = schema.source_of(key)
            if src is None:
                report.error(
                    f"configs/{name}: key '{key}' is declared by none of {schema.classes} in the Halo tree nor used by "
                    f"any shipped {entrypoint} recipe; Halo refuses undeclared keys"
                )
            else:
                sources[key] = src
        verified[name] = sources
        _check_config_values(name, data, report)
        for i, term in enumerate(data.get("rewards") or []):
            source = term.get("source") if isinstance(term, dict) else None
            if source not in terms:
                report.error(f"configs/{name}: rewards[{i}] has unknown source {source!r}; known: {sorted(terms)}")
                continue
            unknown = sorted(set(term) - terms[source])
            if unknown:
                report.error(f"configs/{name}: rewards[{i}] ({source}) has undeclared keys {unknown}")
    report.verified["config_keys"] = verified
    report.verified["entrypoints"] = {
        ep: {"classes": s.classes, "halo_fields": len(s.halo_fields), "upstream_classes": sorted(s.external_classes)}
        for ep, s in schemas.items()
    }

    _check_ablation(loaded, report)
    for spec_name, grpo_name, func_name, weight_override in POLICY_PAIRS:
        spec = loaded.get(spec_name)
        if spec is None:
            if spec_name == "whitecircle_policy.yaml":
                report.error(f"configs/{spec_name} is missing or not a mapping")
            continue
        _check_policy_spec(
            spec,
            loaded.get(grpo_name),
            report,
            repo,
            spec_name=spec_name,
            func_name=func_name,
            weight_override=weight_override,
        )


def _check_config_values(name: str, data: dict[str, Any], report: Report) -> None:
    if data.get("model_name_or_path") != MODEL_ID:
        report.error(f"configs/{name}: model_name_or_path must be {MODEL_ID}")
    if str(data.get("report_to")).lower() not in ("none", "[]"):
        report.error(f"configs/{name}: report_to must be none (the rerun has no logging service)")
    for ds in data.get("dataset") or []:
        if not str(ds).startswith("HF_NAMESPACE/") and "/" not in str(ds):
            report.warn(f"configs/{name}: dataset {ds!r} is neither a Hub id nor the HF_NAMESPACE placeholder")
    if name.startswith("grpo_env"):
        if data.get("environment_type") != "comicloc":
            report.error(f"configs/{name}: environment_type must be 'comicloc'")
        lr = data.get("learning_rate")
        if not isinstance(lr, float) or lr > 5e-5:
            report.warn(f"configs/{name}: learning_rate {lr} is high for LoRA GRPO")


def _check_ablation(loaded: dict[str, Any], report: Report) -> None:
    allowed = {"rewards", "output_dir"}
    for det_name, wc_name in ABLATION_PAIRS:
        det = loaded.get(det_name)
        wc = loaded.get(wc_name)
        if not (isinstance(det, dict) and isinstance(wc, dict)):
            continue
        differing = sorted(k for k in set(det) | set(wc) if k not in allowed and det.get(k) != wc.get(k))
        if differing:
            report.error(f"{det_name} vs {wc_name} differ outside {sorted(allowed)}: {differing}")
        det_sources = [t.get("source") for t in det.get("rewards") or []]
        wc_terms = [t for t in wc.get("rewards") or [] if t.get("source") == "whitecircle"]
        if det_sources != ["environment"]:
            report.error(f"{det_name} must use only the environment reward, has {det_sources}")
        if len(wc_terms) != 1:
            report.error(f"{wc_name} must carry exactly one whitecircle term, has {len(wc_terms)}")
        elif wc_terms[0].get("view") != "full":
            report.error(f"{wc_name} whitecircle term must use view: full")
        if wc_terms and wc_terms[0].get("max_concurrency") != 1:
            report.error(f"{wc_name} whitecircle term must keep max_concurrency: 1 under the 5 checks/sec promotional cap")
        if not any(t.get("source") == "environment" for t in wc.get("rewards") or []):
            report.error(f"{wc_name} must keep the deterministic environment reward")


def _check_policy_spec(
    spec: Any,
    wc: Any,
    report: Report,
    repo: Path = REPO_ROOT,
    *,
    spec_name: str = "whitecircle_policy.yaml",
    func_name: str = "policies_file",
    weight_override: float | None = None,
) -> None:
    if not isinstance(spec, dict):
        report.error(f"configs/{spec_name} is missing or not a mapping")
        return
    sets = spec.get("sets")
    if not isinstance(sets, dict) or not sets:
        report.error(f"{spec_name}: `sets` must map set names to policy lists")
        return
    for set_name, policies in sets.items():
        for i, policy in enumerate(policies or []):
            if not (isinstance(policy, dict) and policy.get("name") and policy.get("flagged_content")):
                report.error(f"{spec_name}: sets.{set_name}[{i}] needs name and flagged_content")
            unknown = set(policy) - {"name", "flagged_content", "allowed_content", "role_list", "event_selector_list"} if isinstance(policy, dict) else set()
            if unknown:
                report.error(f"{spec_name}: sets.{set_name}[{i}] has unknown keys {sorted(unknown)}")
            if isinstance(policy, dict):
                if "applies_to" in policy:
                    report.error(f"{spec_name}: sets.{set_name}[{i}] must omit applies_to; selectors decide coverage")
                if policy.get("role_list") != []:
                    report.error(f"{spec_name}: sets.{set_name}[{i}] must use role_list: []")
                if policy.get("event_selector_list") != EXPECTED_WC_SELECTORS:
                    report.error(
                        f"{spec_name}: sets.{set_name}[{i}] event_selector_list must be exactly "
                        f"{EXPECTED_WC_SELECTORS}"
                    )
    term = spec.get("term") or {}
    wc_terms = [t for t in (wc or {}).get("rewards") or [] if t.get("source") == "whitecircle"]
    if len(wc_terms) == 1:
        for key, value in term.items():
            expected = weight_override if (key == "weight" and weight_override is not None) else value
            if wc_terms[0].get(key) != expected:
                report.error(f"{spec_name} term.{key}={expected!r} differs from the GRPO config's term")
    _check_policy_matches_env_module(sets, report, repo, spec_name=spec_name, func_name=func_name)


def _check_policy_matches_env_module(
    sets: dict, report: Report, repo: Path, *, spec_name: str = "whitecircle_policy.yaml", func_name: str = "policies_file"
) -> None:
    """The YAML spec must equal comicloc/env/whitecircle_policy.py's `func_name`, the env's single source."""
    module_path = repo / "comicloc" / "env" / "whitecircle_policy.py"
    if not module_path.is_file():
        report.warn("comicloc/env/whitecircle_policy.py not present: policy spec not cross-checked")
        return
    try:
        spec_obj = importlib.util.spec_from_file_location("comicloc_whitecircle_policy_check", module_path)
        module = importlib.util.module_from_spec(spec_obj)
        spec_obj.loader.exec_module(module)
        policies_file = getattr(module, func_name)
    except Exception as exc:  # noqa: BLE001  any import failure is a finding, not a crash
        report.error(f"cannot import comicloc.env.whitecircle_policy.{func_name}: {exc}")
        return
    if policies_file() != sets:
        report.error(f"configs/{spec_name} `sets` drifted from comicloc/env/whitecircle_policy.py {func_name}()")


def _template_keys(halo_root: Path | None) -> dict[str, Any] | None:
    if halo_root is None:
        return None
    # Do not validate an edited copy of the manifest against itself.
    if (halo_root / ".git").exists():
        for revision in ("halo/competition", BASE_COMMIT):
            source = _git_output(halo_root, ["show", f"{revision}:competition/submission.yaml"])
            if source.returncode == 0:
                return yaml.safe_load(source.stdout)
    path = halo_root / "competition" / "submission.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None


def _type_matches(template: Any, value: Any) -> bool:
    if template is None:  # numbers the participant fills in
        return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool))
    if isinstance(template, bool):
        return isinstance(value, bool)
    if isinstance(template, int):
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, type(template))


def default_manifest_path(repo: Path) -> Path:
    """The real submission manifest when it exists, otherwise the draft this repository carries."""
    real = repo / "competition" / "submission.yaml"
    return real if real.is_file() else repo / "competition_draft" / "submission.yaml"


def scan_public_urls(text: str, rel: Path | str, report: Report) -> None:
    """Reject credentials embedded in public HTTPS URLs: userinfo or credential-looking query parameters."""
    for match in URL_RE.finditer(text):
        url = match.group(0).rstrip(".,;")
        try:
            from urllib.parse import parse_qsl, urlsplit

            parts = urlsplit(url)
        except ValueError:
            continue
        lineno = text.count("\n", 0, match.start()) + 1
        if parts.username or parts.password:
            report.error(f"{rel}:{lineno}: public URL embeds userinfo credentials")
        for key, value in parse_qsl(parts.query, keep_blank_values=True):
            if value and URL_CREDENTIAL_KEY_RE.search(key):
                report.error(f"{rel}:{lineno}: public URL carries credential-like query parameter {key!r}")


def _git_output(repo: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)


def _check_base_commit_ancestry(repo: Path, base_commit: str, report: Report) -> None:
    """In a git work tree, prove HEAD descends from the Halo base commit named by the manifest."""
    if not (repo / ".git").exists():
        report.verified["base_commit_ancestry"] = "skipped (not a git work tree)"
        return
    if not re.fullmatch(r"[0-9a-f]{40}", str(base_commit)):
        return  # the malformed value is already a manifest error
    object_check = _git_output(repo, ["cat-file", "-e", f"{base_commit}^{{commit}}"])
    if object_check.returncode != 0:
        report.error(f"manifest: base_commit {base_commit} is not an object in this git repository")
        return
    ancestry = _git_output(repo, ["merge-base", "--is-ancestor", base_commit, "HEAD"])
    if ancestry.returncode != 0:
        report.error(f"manifest: HEAD does not descend from base_commit {base_commit}")
        return
    report.verified["base_commit_ancestry"] = f"HEAD descends from {base_commit}"


def check_manifest(
    repo: Path,
    halo_root: Path | None,
    final: bool,
    report: Report,
    manifest_path: Path | None = None,
) -> None:
    path = (manifest_path or default_manifest_path(repo)).resolve()
    if not path.is_file():
        report.error(f"submission manifest is missing at {path}")
        return
    try:
        rel_path: Path | str = path.relative_to(repo)
    except ValueError:
        rel_path = path
    report.verified["manifest_path"] = str(rel_path)
    text = path.read_text(encoding="utf-8")
    scan_public_urls(text, rel_path, report)
    data = _load_yaml(path, report)
    if not isinstance(data, dict):
        return
    template = _template_keys(halo_root)
    if template is None:
        report.error("Halo's competition/submission.yaml template not found: cannot compare keys")
    else:
        _compare_to_template(data, template, "", report)

    if data.get("schema") != 1:
        report.error("manifest: schema must be 1")
    if not TRACK_RE.match(str(data.get("track", ""))) or data.get("track") != "ft-hf":
        report.error(f"manifest: track must be ft-hf, got {data.get('track')!r}")
    partners = data.get("partner_tracks") or []
    if not set(partners) <= PARTNER_TRACKS:
        report.error(f"manifest: unknown partner tracks {sorted(set(partners) - PARTNER_TRACKS)}")
    if set(partners) != EXPECTED_PARTNERS:
        report.warn(f"manifest: partner_tracks {sorted(partners)} differ from the plan {sorted(EXPECTED_PARTNERS)}")
    if not re.search(r'^base_commit: "[0-9a-f]{40}"$', text, flags=re.MULTILINE):
        report.error('manifest: base_commit must be on its own line as base_commit: "<40 lowercase hex>"')
    elif data.get("base_commit") != BASE_COMMIT:
        report.warn(f"manifest: base_commit {data.get('base_commit')} is not the setup commit {BASE_COMMIT}")
    _check_base_commit_ancestry(repo, str(data.get("base_commit", "")), report)
    hardware = (data.get("run") or {}).get("hardware", "")
    if hardware and hardware not in HARDWARE:
        report.error(f"manifest: run.hardware {hardware!r} not one of {sorted(HARDWARE)}")
    gpus = (data.get("run") or {}).get("gpus")
    if not (isinstance(gpus, int) and 1 <= gpus <= 8):
        report.error("manifest: run.gpus must be an int from 1 to 8")
    extra = data.get("extra") or {}
    if extra.get("model") != MODEL_ID:
        report.error(f"manifest: extra.model must be {MODEL_ID!r}")
    for key, value in extra.items():
        if not isinstance(value, str):
            report.error(f"manifest: extra.{key} must be a quoted string")
    if data.get("final_review") is True and not data.get("writeup"):
        report.error("manifest: final_review: true needs writeup")
    if final and data.get("final_review") is not True:
        report.error("manifest (final): final_review must be true for the one judged submission")

    finetune = data.get("finetune") or {}
    paths = {f"finetune.{k}": finetune.get(k, "") for k in ("recipe", "dataset_code")}
    paths["run.config"] = (data.get("run") or {}).get("config", "")
    for field_name, rel in paths.items():
        if rel and not str(rel).startswith("http") and not (repo / str(rel)).exists():
            # Other builders' modules land later; only the final push must have every path.
            (report.error if final else report.warn)(f"manifest: {field_name} path {rel!r} does not exist yet")

    result = data.get("result") or {}
    todos = [line.strip() for line in text.splitlines() if TODO_RE.search(line.split("#", 1)[0])]
    missing = [k for k in ("baseline", "value", "repeats", "seed") if result.get(k) is None]
    if (repeats := result.get("repeats")) is not None and repeats < 3:
        report.error("manifest: result.repeats must be at least 3")
    if final:
        for line in todos:
            report.error(f"manifest (final): TODO left: {line}")
        if missing:
            report.error(f"manifest (final): unmeasured result fields {missing}")
        if not str(finetune.get("post", "")).startswith("https://x.com/"):
            report.error("manifest (final): finetune.post must be the X post address")
    else:
        if todos:
            report.warn(f"manifest: {len(todos)} TODO value(s) left (allowed until the final push)")
        if missing:
            report.warn(f"manifest: result fields still unmeasured: {missing}")
    report.verified["manifest_todos"] = todos

    if (data.get("run") or {}).get("command") != finetune.get("eval_command"):
        report.error("manifest: run.command must match the measured ft-hf finetune.eval_command")
    _check_eval_command(repo, str(finetune.get("eval_command", "")), report)
    md = path.with_name("SUBMISSION.md")
    if not md.is_file():
        report.error(f"{md} is missing")
    else:
        body = md.read_text(encoding="utf-8")
        for needle in ("ft-hf", MODEL_ID, str(finetune.get("eval_command", "")) or "run_full_eval.sh"):
            if needle not in body:
                report.error(f"SUBMISSION.md does not mention {needle!r} from the manifest")


def _compare_to_template(data: dict, template: dict, prefix: str, report: Report) -> None:
    missing = sorted(set(template) - set(data))
    extra = sorted(set(data) - set(template))
    if missing:
        report.error(f"manifest: missing template keys {[prefix + k for k in missing]}")
    if extra:
        report.error(f"manifest: keys not in the template {[prefix + k for k in extra]} (only `extra` may add keys)")
    for key in set(template) & set(data):
        t, v = template[key], data[key]
        if key == "extra" and not prefix:
            if not isinstance(v, dict):
                report.error("manifest: extra must be a mapping")
            continue
        if isinstance(t, dict):
            if not isinstance(v, dict):
                report.error(f"manifest: {prefix}{key} must be a mapping")
            else:
                _compare_to_template(v, t, f"{prefix}{key}.", report)
        elif not _type_matches(t, v):
            report.error(f"manifest: {prefix}{key} must keep the template type {type(t).__name__}, got {v!r}")


def _check_eval_command(repo: Path, command: str, report: Report) -> None:
    if not command:
        report.error("manifest: finetune.eval_command is empty")
        return
    if not re.match(r"^(bash|sh|python3?|uv run)\s", command):
        report.error("manifest: eval_command must call its script through an interpreter (bash ... / python3 ...)")
    if re.search(r"\$\{?(" + "|".join(KEY_ENV_VARS) + r")\b", command):
        report.error("manifest: eval_command references an API key variable")
    if re.search(r"--report_to[= ](?!none)", command):
        report.error("manifest: eval_command must not log to a service")
    sources: list[Path] = []
    for token in command.split():
        if token.endswith((".sh", ".py")) and (repo / token).is_file():
            sources.append(repo / token)
    eval_pkg = repo / "comicloc" / "eval"
    if eval_pkg.is_dir():
        sources.extend(sorted(eval_pkg.rglob("*.py")))
    else:
        report.warn("comicloc/eval is not present yet: eval keylessness checked on the shell entry only")
    report.verified["eval_sources_scanned"] = [str(p.relative_to(repo)) for p in sources]
    for path in sources:
        _scan_for_key_reads(path, repo, report)


def _scan_for_key_reads(path: Path, repo: Path, report: Report) -> None:
    rel = path.relative_to(repo)
    text = path.read_text(encoding="utf-8", errors="replace")
    for lineno, line in enumerate(text.splitlines(), 1):
        code = line.split("#", 1)[0] if path.suffix in (".py", ".sh") else line
        for var in KEY_ENV_VARS:
            if var not in code:
                continue
            # Stripping a key from the environment is how the shell entry proves keylessness; that is allowed.
            if re.search(rf"(-u\s+{var}\b|unset\s+[A-Z_ \t]*\b{var}\b)", code):
                continue
            if re.search(rf"(environ\.get|getenv)\(\s*[\"']{var}[\"']\s*,\s*[\"'][^\"']+[\"']", code):
                # Defaulted read (e.g. the "EMPTY" bearer of a local OpenAI-compatible server): runs keyless.
                report.warn(f"{rel}:{lineno}: eval code reads {var} with a default; keyless, but drop it if unused")
                continue
            report.error(f"{rel}:{lineno}: eval code reads {var}; the eval must run with no API key")
        if path.suffix == ".py":
            for module in KEYED_CLIENT_MODULES:
                if re.match(rf"\s*(import|from)\s+{module}\b", code):
                    report.error(f"{rel}:{lineno}: eval code imports keyed client '{module}'")


def _repo_files(repo: Path) -> list[Path]:
    """Check participant changes only. Halo ships symlinks and dummy credential fixtures."""
    if (repo / ".git").exists() and not _git_output(repo, ["cat-file", "-e", BASE_COMMIT]).returncode:
        names = set()
        for cmd in (["diff", "--name-only", "--diff-filter=ACMRT", "-z", BASE_COMMIT, "--"],
                    ["ls-files", "--others", "--exclude-standard", "-z"]):
            result = _git_output(repo, cmd)
            if result.returncode:
                raise RuntimeError(result.stderr)
            names.update(result.stdout.split("\0"))
        return [repo / p for p in sorted(names) if p]
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "ls-files", "-co", "--exclude-standard", "-z"],
            capture_output=True, check=True, text=True,
        ).stdout
        if out:
            return [repo / p for p in out.split("\0") if p]
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    # Not a git work tree yet: honour plain names listed in .gitignore (e.g. `.env`, `checkpoints/`).
    gitignore = repo / ".gitignore"
    ignored = {
        line.strip().strip("/") for line in (gitignore.read_text().splitlines() if gitignore.is_file() else [])
        if line.strip() and not line.startswith("#") and not any(c in line for c in "*?[!")
    }
    files = []
    for root, dirs, names in os.walk(repo):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and d not in ignored]
        files.extend(Path(root) / n for n in names if n not in ignored)
    return files


def _check_introduced_history(repo: Path, report: Report, base_commit: str = BASE_COMMIT) -> None:
    """Measure blobs introduced after base_commit, including files later deleted from the work tree."""
    if not (repo / ".git").exists():
        report.verified["history"] = "skipped (not a git work tree)"
        return
    if _git_output(repo, ["cat-file", "-e", f"{base_commit}^{{commit}}"]).returncode != 0:
        report.verified["history"] = "skipped (base commit object unavailable)"
        return
    listing = _git_output(repo, ["rev-list", f"{base_commit}..HEAD", "--objects"])
    if listing.returncode != 0:
        report.error(f"cannot list introduced git objects: {listing.stderr.strip()}")
        return
    objects: dict[str, str] = {}
    for line in listing.stdout.splitlines():
        if not line.strip():
            continue
        object_id, _, name = line.partition(" ")
        objects.setdefault(object_id, name)
    if not objects:
        report.verified["history"] = {"introduced_blobs": 0, "total_mb": 0.0}
        return
    checked = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "--batch-check"],
        input="\n".join(objects) + "\n", capture_output=True, text=True, check=False,
    )
    if checked.returncode != 0:
        report.error(f"cannot measure introduced git objects: {checked.stderr.strip()}")
        return
    total = 0
    blobs = 0
    large: list[str] = []
    for line in checked.stdout.splitlines():
        parts = line.split()
        if len(parts) < 3 or parts[1] != "blob":
            continue
        object_id, size = parts[0], int(parts[2])
        blobs += 1
        total += size
        if size > MAX_FILE_BYTES:
            large.append(objects.get(object_id) or object_id)
    for name in sorted(set(large)):
        report.error(f"git history: introduced blob {name!r} is over the 10 MB per-file limit")
    if total > MAX_TOTAL_BYTES:
        report.error(f"git history: introduced blobs total {total / 1e6:.1f} MB, over the 100 MB limit")
    report.verified["history"] = {"introduced_blobs": blobs, "total_mb": round(total / 1e6, 3)}


def check_repo(repo: Path, report: Report) -> None:
    files = _repo_files(repo)
    total = 0
    for path in files:
        rel = path.relative_to(repo)
        if path.is_symlink():
            report.error(f"{rel}: symlinks are not allowed")
            continue
        if not path.is_file():
            continue
        size = path.stat().st_size
        total += size
        if size > MAX_FILE_BYTES:
            report.error(f"{rel}: {size / 1e6:.1f} MB is over the 10 MB per-file limit; link it from HF instead")
        if rel.name == ".gitmodules":
            report.error(f"{rel}: git submodules are not allowed")
        if rel.name == ".env":
            report.error(f"{rel}: a .env file would be committed; keep secrets out of the repo (.gitignore it)")
            continue
        if size <= MAX_FILE_BYTES:
            _scan_secrets(path, rel, report)
    for root, dirs, _ in os.walk(repo):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS - {".git"}]
        if ".git" in dirs and Path(root) != repo:
            report.error(f"{Path(root).relative_to(repo)}: nested .git (vendored repository) is not allowed")
        dirs[:] = [d for d in dirs if d != ".git"]
    if total > MAX_TOTAL_BYTES:
        report.error(f"repository files total {total / 1e6:.1f} MB, over the 100 MB limit")
    _check_introduced_history(repo, report)
    report.verified["repo"] = {"files": len(files), "total_mb": round(total / 1e6, 3)}


def _scan_secrets(path: Path, rel: Path, report: Report) -> None:
    raw = path.read_bytes()
    if b"\0" in raw[:4096]:
        return
    text = raw.decode("utf-8", errors="replace")
    scan_public_urls(text, rel, report)
    for label, pattern in SECRET_PATTERNS.items():
        for match in pattern.finditer(text):
            lineno = text.count("\n", 0, match.start()) + 1
            report.error(f"{rel}:{lineno}: possible {label} committed ({match.group(0)[:8]}...); revoke it if real")


def _split_from_dataset_filename(path: Path) -> str | None:
    stem = path.stem
    if stem == "train":
        return "train"
    if stem in ("val", "validation"):
        return "val"
    if stem in ("eval", "test", "fresh_eval"):
        return "eval"
    return None


def _scene_payload(row: dict) -> dict | None:
    """The ComicScene carried by a raw scene row, a GRPO wrapper, or an SFT chat wrapper."""
    raw_scene = row.get("scene")
    if isinstance(raw_scene, dict):
        return raw_scene
    if isinstance(raw_scene, str):
        try:
            payload = json.loads(raw_scene)
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None
    if isinstance(row.get("messages"), list):
        text = "\n".join(
            str(message.get("content", "")) for message in row["messages"] if isinstance(message, dict)
        )
        match = re.search(r"<scene>\s*(\{.*?\})\s*</scene>", text, flags=re.DOTALL)
        if match:
            try:
                payload = json.loads(match.group(1))
            except json.JSONDecodeError:
                return None
            return payload if isinstance(payload, dict) else None
        return None
    return row if "scene_id" in row else None


def check_datasets(repo: Path, report: Report) -> None:
    files = [
        p for p in _repo_files(repo)
        if p.suffix == ".jsonl" and p.is_file() and not p.is_symlink() and "tests" not in p.relative_to(repo).parts
    ]
    episode_splits: dict[str, set[str]] = {}
    rows = 0
    for path in files:
        rel = path.relative_to(repo)
        inferred_split = _split_from_dataset_filename(path)
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                report.error(f"{rel}:{lineno}: not valid JSON")
                continue
            if not isinstance(row, dict) or "scene_id" not in row:
                continue  # not a ComicLoc dataset row; its card is checked below
            scene = _scene_payload(row)
            if scene is None:
                report.error(f"{rel}:{lineno}: ComicLoc row carries no parseable scene payload")
                continue
            scene = dict(scene)
            for key in ("source", "license", "attribution", "generator_model", "generation_prompt_version"):
                if key not in scene and key in row:
                    scene[key] = row[key]
            if inferred_split and "split" not in scene:
                scene["split"] = inferred_split
            rows += 1
            _check_scene_row(scene, f"{rel}:{lineno}", report)
            if scene.get("episode_id") and scene.get("split"):
                episode_splits.setdefault(str(scene["episode_id"]), set()).add(str(scene["split"]))
    for episode, splits in sorted(episode_splits.items()):
        if len(splits) > 1:
            report.error(f"episode {episode} appears in several splits {sorted(splits)}: split by whole episode")
    cards = [p for p in _repo_files(repo) if p.is_file() and _is_dataset_card(p, repo)]
    for card in cards:
        body = card.read_text(encoding="utf-8")
        if not re.search(r"CC[ -]BY[ -]4\.0", body):
            report.error(f"{card.relative_to(repo)}: dataset card must state the CC BY 4.0 license")
        if "Revoy" not in body or "peppercarrot" not in body.lower():
            report.error(f"{card.relative_to(repo)}: dataset card must credit David Revoy / Pepper&Carrot")
        if "White Circle Halo Competition" not in body:
            report.error(f"{card.relative_to(repo)}: dataset card must say it is for the White Circle Halo Competition")
    report.verified["datasets"] = {"jsonl_files": len(files), "scene_rows": rows, "cards": len(cards)}


def _is_dataset_card(path: Path, repo: Path) -> bool:
    rel = path.relative_to(repo)
    if path.name.lower().startswith("dataset_card") and path.suffix == ".md":
        return True
    return path.name == "README.md" and len(rel.parts) > 1 and rel.parts[0] == "data"


def _check_scene_row(row: dict, where: str, report: Report) -> None:
    missing = [k for k in SCENE_REQUIRED if k not in row]
    if missing:
        report.error(f"{where}: missing ComicScene fields {missing}")
        return
    if row["split"] not in SPLITS:
        report.error(f"{where}: split {row['split']!r} not in {SPLITS}")
    if row["source"] == "peppercarrot":
        if row["license"] != "CC-BY-4.0":
            report.error(f"{where}: Pepper&Carrot rows must carry license CC-BY-4.0")
        attribution = str(row["attribution"])
        if "Revoy" not in attribution or "peppercarrot.com" not in attribution:
            report.error(f"{where}: attribution must credit David Revoy and https://www.peppercarrot.com")
    elif row["source"] in SYNTHETIC_SOURCES:
        for key in ("generator_model", "generation_prompt_version"):
            if not row.get(key):
                report.error(f"{where}: synthetic row needs {key}")
    if not str(row["attribution"]).strip():
        report.error(f"{where}: attribution is empty")


def run_checks(
    repo: Path,
    halo_root: Path | None,
    final: bool = False,
    manifest_path: Path | None = None,
) -> Report:
    report = Report()
    check_configs(repo, halo_root, report)
    check_manifest(repo, halo_root, final, report, manifest_path=manifest_path)
    check_repo(repo, report)
    check_datasets(repo, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", type=Path, default=REPO_ROOT)
    parser.add_argument("--halo-root", type=Path, default=Path(os.environ.get("HALO_CHECKOUT", DEFAULT_HALO_ROOT)))
    parser.add_argument("--manifest", type=Path, default=None,
                        help="manifest to check (default: competition/submission.yaml when present, else the draft)")
    parser.add_argument("--final", action="store_true",
                        help="require final_review: true, no TODOs and measured results")
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = parser.parse_args(argv)

    report = run_checks(args.repo.resolve(), args.halo_root.resolve(), final=args.final, manifest_path=args.manifest)
    if args.json:
        print(json.dumps({"errors": report.errors, "warnings": report.warnings, "verified": report.verified}, indent=2))
    else:
        for name, keys in report.verified.get("config_keys", {}).items():
            by_src: dict[str, int] = {}
            for src in keys.values():
                by_src[src] = by_src.get(src, 0) + 1
            print(f"ok   configs/{name}: {len(keys)} keys verified {by_src}")
        for msg in report.warnings:
            print(f"warn {msg}")
        for msg in report.errors:
            print(f"FAIL {msg}")
        print(f"\n{len(report.errors)} error(s), {len(report.warnings)} warning(s)")
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
