"""Unit tests for Round 6 Tight-Bubble Fit & Self-Repair DPO builder."""
from __future__ import annotations

from comicloc.pipeline.distill_r4 import Rollout
from comicloc.pipeline.dpo_r6 import fit_priority_rank_key


def _make_rollout(**kw):
    base = dict(
        scene_id="pc_ep01_p01_kr",
        seed=1,
        messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "{}"}],
        comicloc_score=0.75,
        json_valid=True,
        adequacy=True,
        zero_residual=True,
        bubble_coverage=1.0,
        sfx_coverage=0.5,
        glossary_consistency=1.0,
        bubble_fit=0.90,
        chrf_pp=35.0,
        turns=4,
        tool_calls=5,
        tool_errors=0,
    )
    base.update(kw)
    return Rollout(**base)


def test_fit_priority_rank_prefers_tight_bubble_fit():
    tight = _make_rollout(comicloc_score=0.76, bubble_fit=0.95, chrf_pp=35.0)
    wordy = _make_rollout(comicloc_score=0.78, bubble_fit=0.60, chrf_pp=36.0)
    invalid = _make_rollout(comicloc_score=0.90, bubble_fit=1.0, json_valid=False)
    assert fit_priority_rank_key(tight) > fit_priority_rank_key(wordy)
    assert fit_priority_rank_key(wordy) > fit_priority_rank_key(invalid)
