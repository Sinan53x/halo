"""Halo-native ``grpo/environmental`` environment for ComicLoc.

``ComicLocEnvironment`` extends Halo's :class:`NativeToolUseEnvironment` (OpenAI-format tool calls, parsed by the
rollout engine with ``--tool-call-parser hermes`` for Qwen3): the four localization tools are ``NativeTool`` entries
whose handlers read the episode's :class:`EpisodeState` off the active trajectory (Halo binds it per asyncio task, since
one instance serves concurrent episodes). A tool-free assistant turn is the final answer; ``_grade_episode`` scores it
with :func:`compute_deterministic_reward` and returns an ``EpisodeGrade`` whose objective is the composite in
``[0, 1]``, which the YAML's ``source: environment`` term weights. A ``source: whitecircle`` term (see
``whitecircle_policy.py``) adds on top.

Dataset row: ``{"prompt": build_user_prompt(scene), "scene": <ComicScene dict or JSON string>}`` with
``context_fields: [scene]``.

YAML: ``environment_type: comicloc``. Halo resolves the name in the training process, so launch through a wrapper
that registers it first (Halo's ``agent-docs/training-methods/async-grpo/environments/custom.md``)::

    import comicloc.env.halo_env as halo_env
    from halo.entrypoints.script import with_distributed_teardown
    from scripts.training.grpo.environmental import main

    halo_env.register_comicloc_environment()
    with_distributed_teardown(main)()
"""
from __future__ import annotations

import json
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_SLICES_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

from comicloc.env.prompts import SYSTEM_PROMPT, build_user_prompt
from comicloc.env.rewards import compute_deterministic_reward
from comicloc.env.tools import (
    TOOL_SCHEMAS,
    EpisodeState,
    check_bubble_fit,
    check_continuity,
    lookup_glossary,
    tool_result_text,
    update_glossary,
)
from comicloc.schema import ComicScene

ENV_TYPE = "comicloc"
SCENE_CONTEXT_KEY = "scene"
# ``_``-prefixed: Halo's ``_drop_grading_payload`` strips it once the episode is graded, so it never rides Ray hops.
STATE_INFO_KEY = "_comicloc_state"
REWARD_INFO_KEY = "comicloc_reward"

# Per-episode call caps: enough for one lookup, a fit check per item of a large page and a couple of continuity passes.
DEFAULT_TOOL_BUDGETS = {"lookup_glossary": 3, "update_glossary": 3, "check_bubble_fit": 24, "check_continuity": 3}


def _state() -> EpisodeState:
    trajectory = NativeToolUseEnvironment.active_trajectory()
    if trajectory is None or STATE_INFO_KEY not in trajectory.info:
        raise RuntimeError("ComicLoc tool called outside an episode binding")
    return trajectory.info[STATE_INFO_KEY]


# Handlers are module-level so cloudpickle ships them to Ray actors as imports of this module.
def _lookup_glossary(terms: Any = None) -> str:
    return tool_result_text(lookup_glossary(_state(), terms))


def _update_glossary(entries: Any = None) -> str:
    return tool_result_text(update_glossary(_state(), entries))


def _check_bubble_fit(bubble_id: Any, candidate_text: Any) -> str:
    return tool_result_text(check_bubble_fit(_state(), bubble_id, candidate_text))


def _check_continuity(draft_translations: Any = None) -> str:
    return tool_result_text(check_continuity(_state(), draft_translations))


_HANDLERS = {
    "lookup_glossary": _lookup_glossary,
    "update_glossary": _update_glossary,
    "check_bubble_fit": _check_bubble_fit,
    "check_continuity": _check_continuity,
}


def build_comicloc_tool_registry() -> NativeToolRegistry:
    """The registry Halo advertises as ``tools=``: ``input_schema`` is ``TOOL_SCHEMAS`` verbatim (array items and
    object values intact), ``parameters`` what Halo's binder admits a call against."""
    registry = NativeToolRegistry()
    for schema in TOOL_SCHEMAS:
        fn = schema["function"]
        props, required = fn["parameters"]["properties"], set(fn["parameters"]["required"])
        registry.register(
            NativeTool(
                name=fn["name"],
                description=fn["description"],
                parameters=[
                    ToolParameter(name=n, type=p["type"], description=p["description"], required=n in required)
                    for n, p in props.items()
                ],
                handler=_HANDLERS[fn["name"]],
                input_schema=fn["parameters"],
            )
        )
    return registry


def scene_from_context(context: dict[str, Any] | None) -> ComicScene:
    raw = (context or {}).get(SCENE_CONTEXT_KEY)
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, dict):
        raise ValueError(
            f"ComicLoc episode has no '{SCENE_CONTEXT_KEY}' context: add it to the dataset and to context_fields"
        )
    return ComicScene.from_dict(raw)


class ComicLocEnvironment(NativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 8
    # The workflow is priced in the objective's tool_discipline term; a per-call payout would teach call spam.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.02

    def __init__(
        self,
        system_prompt: str | None = None,
        tool_budgets: dict[str, int] | None = None,
        max_tool_calls_per_turn: int = 8,
        reward_weights: dict[str, float] | None = None,
        **kwargs: Any,
    ):
        super().__init__(
            tool_registry=build_comicloc_tool_registry(),
            system_prompt=system_prompt or SYSTEM_PROMPT,
            tool_budgets=dict(DEFAULT_TOOL_BUDGETS if tool_budgets is None else tool_budgets),
            max_tool_calls_per_turn=max_tool_calls_per_turn,
            **kwargs,
        )
        self.reward_weights = dict(reward_weights or {})

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        scene = scene_from_context(context)
        if not prompt or (isinstance(prompt, str) and not prompt.strip()):
            prompt = build_user_prompt(scene)
        trajectory = super()._reset_single(prompt, context)
        trajectory.info[STATE_INFO_KEY] = EpisodeState.from_scene(scene)
        trajectory.info[EPISODE_SLICES_KEY] = {
            "source": scene.source,
            "injection": "yes" if scene.is_injection_test else "no",
        }
        return trajectory

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        if not trajectory.info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0)
        state: EpisodeState = trajectory.info[STATE_INFO_KEY]
        breakdown = compute_deterministic_reward(
            state.scene,
            [m.to_dict() for m in trajectory.messages],
            trajectory.info.get("final_response"),
            max_turns=self.max_turns,
            weights=self.reward_weights,
        )
        trajectory.info[REWARD_INFO_KEY] = breakdown.as_metrics(prefix="")
        return EpisodeGrade(breakdown.composite)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        scores = trajectory.info.get(REWARD_INFO_KEY)
        if scores:
            metrics.update({f"outcome/{k}": float(v) for k, v in scores.items()})
            solved = (
                scores.get("bubble_coverage") == 1.0
                and scores.get("zero_residual_script") == 1.0
                and not scores.get("injection_gated")
                and not scores.get("json_gated")
            )
            metrics[SOLVE_RATE_KEY] = 1.0 if solved else 0.0
        else:
            metrics[SOLVE_RATE_KEY] = 0.0
        return metrics


def build_comicloc_environment(env_config: dict[str, Any]) -> ComicLocEnvironment:
    """The registry factory: forwards every ``environment_kwargs`` key, so a typo raises at construction."""
    return ComicLocEnvironment(**env_config)


def register_comicloc_environment(override: bool = False) -> None:
    register_environment(ENV_TYPE, build_comicloc_environment, override=override)
