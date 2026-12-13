"""ComicLoc-Agent data pipeline.

Modules:
- ``peppercarrot``: Pepper&Carrot (CC BY 4.0) fetcher, Inkscape SVG bubble/SFX
  extractor and whole-episode splitter.
- ``synthetic_manhwa``: Nebius Token Factory synthetic manhwa generator with an
  OpenRouter multi-model critic, plus a deterministic offline dry-run mode.
- ``contamination``: exact / near-duplicate leakage checks and metadata audit.
- ``firecrawl_provenance``: license-first provenance collector.
- ``hf_dataset``: Hugging Face dataset packer and dataset-card generator.
"""
from __future__ import annotations

PEPPERCARROT_ATTRIBUTION = (
    "David Revoy & Pepper&Carrot contributors (https://www.peppercarrot.com, CC BY 4.0)"
)
PEPPERCARROT_LICENSE = "CC-BY-4.0"
SYNTHETIC_LICENSE = "Apache-2.0"
SPLITS = ("train", "val", "eval")

__all__ = ["PEPPERCARROT_ATTRIBUTION", "PEPPERCARROT_LICENSE", "SYNTHETIC_LICENSE", "SPLITS"]
