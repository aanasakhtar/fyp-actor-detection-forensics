"""
CPU-only unit tests for Skyra MLLM prompt construction, output parsing, and logit scoring.
"""

import numpy as np

from pipeline.forensics.skyra_detector import (
    SKYRA_SYSTEM_PROMPT,
    build_skyra_user_prompt,
    build_skyra_messages,
    parse_skyra_answer,
    extract_skyra_artifacts,
    compute_verdict_prob_from_logits,
)


def test_skyra_user_prompt_and_messages():
    frames = ["/tmp/1.png", "/tmp/2.png"]
    timestamps = [0.0, 1.25]
    prompt = build_skyra_user_prompt(frames, timestamps)
    assert "[T=0.00s] <image>" in prompt
    assert "[T=1.25s] <image>" in prompt

    msgs = build_skyra_messages(frames, timestamps)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"] == SKYRA_SYSTEM_PROMPT
    img_items = [c for c in msgs[1]["content"] if c["type"] == "image"]
    assert len(img_items) == 2
    assert img_items[0]["image"] == "/tmp/1.png"
    assert img_items[1]["image"] == "/tmp/2.png"


def test_skyra_answer_parsing():
    assert parse_skyra_answer("<think>blur found</think>\n<answer>Fake</answer>") == "Fake"
    assert parse_skyra_answer("<think>natural clip</think>\n<answer>  real </answer>") == "Real"
    assert parse_skyra_answer("Based on physical flaws, the clip is Fake.") == "Fake"
    assert parse_skyra_answer("Unclear gibberish output without verdict") == "Error"


def test_skyra_artifact_extraction():
    resp = (
        "<think>Found <type>Texture Jittering</type> in <t>[0.00, 1.20]</t> at <bbox>[10, 20, 100, 200]</bbox> "
        "and <type>Person Identity Inconsistency</type> in <t>[2.00, 3.00]</t> at <bbox>[30, 40, 120, 220]</bbox>.</think>"
        "<answer>Fake</answer>"
    )
    arts = extract_skyra_artifacts(resp)
    assert len(arts) == 2
    assert arts[0] == {"type": "Texture Jittering", "time": "[0.00, 1.20]", "bbox": "[10, 20, 100, 200]"}
    assert arts[1]["type"] == "Person Identity Inconsistency"


def test_skyra_verdict_logit_probability():
    logits = np.zeros(100, dtype=np.float32)
    fake_ids = [10, 11]
    real_ids = [20, 21]

    # Strong Fake logit
    logits[10] = 6.0
    logits[20] = 1.0
    assert compute_verdict_prob_from_logits(logits, fake_ids, real_ids) > 0.99

    # Strong Real logit
    logits[10] = 1.0
    logits[20] = 6.0
    assert compute_verdict_prob_from_logits(logits, fake_ids, real_ids) < 0.01

    # Equal logits -> ~0.5
    logits[10] = 3.0
    logits[20] = 3.0
    assert abs(compute_verdict_prob_from_logits(logits, fake_ids, real_ids) - 0.50) < 1e-5
