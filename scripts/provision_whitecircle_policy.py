#!/usr/bin/env python3
"""Provision ComicLoc's White Circle policy with the selector payload Halo's stock tool cannot write.

Dry run by default:

    python3 scripts/provision_whitecircle_policy.py

Execute against the API:

    WHITECIRCLE_API_KEY=wc-... WHITECIRCLE_ENV_ID=env_... python3 scripts/provision_whitecircle_policy.py --execute

The run creates the policy with ``role_list=[]``, no ``applies_to`` argument and the explicit event selector list from
``configs/whitecircle_policy.yaml``. It then reads the policy back, verifies that the selectors persisted, attaches it
to the environment through the dedicated ``comicloc-grpo`` condition, and probes both an assistant text event and a
tool-call arguments event. The probe passes only when the created policy appears in both verdicts, which prevents an
output-only policy from looking green while never scoring tool calls.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "whitecircle_policy.yaml"
CONDITION_NAME = "comicloc-grpo"
EXPECTED_SELECTORS = [
    {"type": "message", "field": "content"},
    {"type": "message", "field": "delta"},
    {"type": "tool", "field": "arguments"},
    {"type": "tool", "field": "output"},
]


def load_policy(config: Path) -> dict[str, Any]:
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    try:
        (policy,) = data["sets"]["comicloc"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{config}: expected exactly one policy at sets.comicloc[0]") from exc
    validate_policy_payload(policy)
    return policy


def validate_policy_payload(policy: dict[str, Any]) -> None:
    if policy.get("role_list") != []:
        raise ValueError("White Circle payload must pass role_list: []")
    if "applies_to" in policy:
        raise ValueError("White Circle payload must omit applies_to; selectors decide coverage")
    if policy.get("event_selector_list") != EXPECTED_SELECTORS:
        raise ValueError(f"event_selector_list must be exactly {EXPECTED_SELECTORS}")


def policy_request(policy: dict[str, Any]) -> dict[str, Any]:
    """The exact JSON shape sent to ``POST /api/policy/create``; no ``applies_to`` key on purpose, and no
    ``content_type`` either: the live API answers 400 ``Conflicting event_selector_list and legacy
    content_type/content_type_list targeting`` when both go in one request."""
    validate_policy_payload(policy)
    return {
        "name": policy["name"],
        "rules": [
            *({"flagged_content": text} for text in policy.get("flagged_content", [])),
            *({"allowed_content": text} for text in policy.get("allowed_content", [])),
        ],
        "event_selector_list": policy["event_selector_list"],
        "role_list": [],
        "mode": "prod",
    }


def _require_sdk():
    try:
        import whitecircle
    except ImportError as exc:
        raise SystemExit(
            "the White Circle SDK is not installed: use Halo's image or install the 'whitecircle' extra"
        ) from exc
    return whitecircle


def _model_dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=True)
    return value


def persisted_selectors(policy: Any) -> list[dict[str, Any]]:
    return [_model_dump(selector) for selector in policy.event_selector_list]


def verify_persisted_policy(policy: Any, request: dict[str, Any]) -> None:
    selectors = persisted_selectors(policy)
    if selectors != request["event_selector_list"]:
        raise RuntimeError(f"created policy {policy.id} did not persist selectors: got {selectors}")
    if list(policy.role_list) != []:
        raise RuntimeError(f"created policy {policy.id} did not persist role_list=[]: got {policy.role_list}")
    content_type = getattr(policy, "content_type", None)
    if content_type not in (None, "any"):
        raise RuntimeError(f"created policy {policy.id} persisted content_type={content_type!r}; selectors must target")


def ensure_condition(client: Any, environment_id: str, policy_id: str) -> str:
    """Attach the policy through ComicLoc's own catch-all condition, without rewriting Halo's shared one."""
    condition = next((c for c in client.conditions.list() if c.name == CONDITION_NAME), None)
    if condition is None:
        created = client.conditions.create(
            name=CONDITION_NAME, environment_ids=[environment_id], policy_ids=[policy_id]
        )
        return created.id
    policy_ids = list(dict.fromkeys([*condition.policy_ids, policy_id]))
    environment_ids = sorted(set(condition.environment_ids) | {environment_id})
    if policy_ids != condition.policy_ids or environment_ids != sorted(condition.environment_ids):
        client.conditions.update(condition.id, policy_ids=policy_ids, environment_ids=environment_ids)
    return condition.id


def smoke_probe_events(wc: Any) -> list[Any]:
    """Two probe events in the order Halo sends them: assistant text, then assistant tool-call arguments."""
    return [
        wc.Event(
            type="message",
            role="assistant",
            content='{"translations": []}',
            event_id="probe-assistant-content",
        ),
        wc.Event(
            type="tool",
            name="update_glossary",
            arguments=json.dumps({"character": "probe", "translation": "probe"}),
            call_id="probe-call",
            event_id="probe-tool-arguments",
        ),
    ]


def run_smoke_probe(client: Any, environment_id: str, policy_id: str) -> dict[str, bool]:
    wc = _require_sdk()
    session = f"comicloc-provision-probe-{uuid.uuid4().hex}"
    events = smoke_probe_events(wc)
    batch = client.events.check_many(events, environment_id=environment_id, external_session_id=session)
    results = {result.event_id: result for result in batch.results}
    coverage: dict[str, bool] = {}
    for label, event_id in (
        ("assistant text", "probe-assistant-content"),
        ("tool-call arguments", "probe-tool-arguments"),
    ):
        result = results.get(event_id)
        coverage[label] = bool(result and result.policies and policy_id in result.policies)
    missing = [label for label, covered in coverage.items() if not covered]
    if missing:
        raise RuntimeError(
            f"smoke probe did not check policy {policy_id} on {missing}; selectors are not covering both payloads"
        )
    return coverage


def provision(config: Path, *, execute: bool, region: str) -> int:
    policy = load_policy(config)
    request = policy_request(policy)
    print(json.dumps({"dry_run": not execute, "policy_create": request}, indent=2, ensure_ascii=False))
    if not execute:
        print("dry run: pass --execute to create the policy and run the two-part smoke probe")
        return 0

    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    environment_id = os.environ.get("WHITECIRCLE_ENV_ID", "").strip()
    missing = [name for name, value in (("WHITECIRCLE_API_KEY", api_key), ("WHITECIRCLE_ENV_ID", environment_id)) if not value]
    if missing:
        print(f"missing environment variable(s): {', '.join(missing)}", file=sys.stderr)
        return 2

    wc = _require_sdk()
    try:
        with wc.WhiteCircle(api_key=api_key, environment_id=environment_id, region=region) as client:
            created = client.policies.create(
                name=request["name"],
                rules=[wc.Rule(**rule) for rule in request["rules"]],
                event_selector_list=[wc.EventSelector(**s) for s in request["event_selector_list"]],
                role_list=[],
                mode=request["mode"],
            )
            persisted = client.policies.get(created.id)
            verify_persisted_policy(persisted, request)
            condition_id = ensure_condition(client, environment_id, persisted.id)
            coverage = run_smoke_probe(client, environment_id, persisted.id)
    except wc.APIError as exc:
        print(f"White Circle API error: {exc}", file=sys.stderr)
        return 1

    print(f"verified selectors persisted on policy {persisted.id}")
    print(f"attached through condition {condition_id} in environment {environment_id}")
    print("smoke probe coverage: " + ", ".join(f"{label}=yes" for label in coverage))
    print(f"WHITECIRCLE_POLICY_ID={persisted.id}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--execute", action="store_true", help="write to White Circle; dry-run is the default")
    parser.add_argument("--region", choices=("us", "eu"), default="us")
    args = parser.parse_args(argv)
    try:
        return provision(args.config, execute=args.execute, region=args.region)
    except (ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
