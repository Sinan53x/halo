"""ComicLoc-Agent pipeline glue.

- ``build_all``: one reproducible command that turns the frozen scene JSONL into the three Halo-ready datasets
  (``comicloc-sft``, ``comicloc-grpo``, ``comicloc-scenes``) after a hard whole-episode / near-duplicate audit.
- ``local_manhwa``: post-hackathon local runner that localizes a multi-page chapter against a local
  OpenAI-compatible server (ollama, llama.cpp ``llama-server`` or ``mlx_lm.server``) with a chapter-wide glossary.
"""
from __future__ import annotations
