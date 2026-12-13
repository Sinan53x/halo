"""Keyless, self-contained evaluation suite for ComicLoc-Agent.

Modules:
- ``metrics``        deterministic metric suite + pure-Python chrF++ + seed aggregation
- ``harness``        the frozen multi-turn tool loop shared by Base and Trained runs
- ``backends``       ``hf`` (transformers / vLLM), ``openai_compat`` and ``mock`` inference
- ``run_eval``       single-command CLI (``python -m comicloc.eval.run_eval``)
- ``fresh_eval_gen`` seedable fresh-unseen eval generator for organizer reruns
- ``general_cap``    general-capability retention smoke benchmark
- ``render_comic``   frozen gfx-only re-lettering renderer + Lovable demo bundle

Nothing in this package needs an API key or a network connection at eval time.
Heavy optional packages (torch, transformers, vllm, Pillow, sacrebleu, comet)
are imported lazily, only when the feature that needs them is requested.
"""
from __future__ import annotations

HARNESS_VERSION = "comicloc-eval-v1"

__all__ = ["HARNESS_VERSION"]
