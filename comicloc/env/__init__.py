"""ComicLoc environment: deterministic tools, rewards, SFT builder and the Halo environment.

``halo_env`` imports Halo and is loaded on demand (``import comicloc.env.halo_env``); everything else is stdlib-only.
"""
from __future__ import annotations

from comicloc.env.prompts import SYSTEM_PROMPT, build_user_prompt
from comicloc.env.rewards import RewardBreakdown, SubScore, compute_deterministic_reward
from comicloc.env.tools import TOOL_NAMES, TOOL_SCHEMAS, EpisodeState, dispatch_tool

__all__ = [
    "SYSTEM_PROMPT",
    "TOOL_NAMES",
    "TOOL_SCHEMAS",
    "EpisodeState",
    "RewardBreakdown",
    "SubScore",
    "build_user_prompt",
    "compute_deterministic_reward",
    "dispatch_tool",
]
