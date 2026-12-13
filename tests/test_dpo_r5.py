"""Unit tests for Round 5 Sonnet+SFX-Lexicon+WC DPO dataset builder."""
from __future__ import annotations

import json
from pathlib import Path

from comicloc.pipeline.dpo_r5 import LEXICON_PATH, _pick_clean_sfx_en, build_lexicon_sfx_drills
from comicloc.pipeline.rest_em import verify_frozen_benchmarks
from comicloc.pipeline.distill_r4 import contamination_gate


def test_pick_clean_sfx_en_filters_glosses():
    assert _pick_clean_sfx_en({"en_variants": ["Sound of a frog", "ribbit"]}) == "RIBBIT"
    assert _pick_clean_sfx_en({"en_variants": ["Yawning sound"]}) is None
    assert _pick_clean_sfx_en({"en_variants": ["chirp chirp"]}) == "CHIRP CHIRP"


def test_lexicon_sfx_drills_valid_and_zero_contamination():
    drills = build_lexicon_sfx_drills(LEXICON_PATH, per_lang=20, seed=505)
    assert len(drills) >= 45
    langs = {sc.source_lang for sc, _, _ in drills}
    assert langs == {"ko", "zh", "ja"}
    for sc, chosen, rejected in drills:
        assert chosen[0]["role"] == "system" and chosen[1]["role"] == "user"
        assert chosen[-1]["role"] == "assistant" and rejected[-1]["role"] == "assistant"
        c_obj = json.loads(chosen[-1]["content"])
        r_obj = json.loads(rejected[-1]["content"])
        assert c_obj["scene_id"] == sc.scene_id
        assert len(c_obj["sfx_translations"]) == 4
        # Rejected replaces all 4 SFX with one constant filler word
        rej_sfx = {item["text_en"] for item in r_obj["sfx_translations"]}
        chosen_sfx = {item["text_en"] for item in c_obj["sfx_translations"]}
        assert len(rej_sfx) == 1
        assert chosen_sfx != rej_sfx

    protected = verify_frozen_benchmarks()
    contam = contamination_gate([sc for sc, _, _ in drills], [], protected)
    assert contam["clean"] is True and contam["leaks"] == 0
