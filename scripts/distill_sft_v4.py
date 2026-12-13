#!/usr/bin/env python3
"""Round 4 frontier gpt-4.1 best-of-N trajectory distillation -> private ``Sinanxv/comicloc-sft-v4`` (train only).

    python scripts/distill_sft_v4.py --dry-run --limit 4          # mock teacher: no API spend, no push
    python scripts/distill_sft_v4.py --limit 3                     # live pilot (cached, $ guard)
    python scripts/distill_sft_v4.py --push-to-hub                 # full run, max $35 lifetime spend

Keys come from ``.env`` inside Python only. Caches and JSONL outputs go to ``~/.cache/comicloc/distill_r4/``.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from comicloc.pipeline.distill_r4 import main

if __name__ == "__main__":
    raise SystemExit(main())
