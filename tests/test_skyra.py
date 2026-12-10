"""
CPU-only unit tests for Skyra MLLM prompt construction, output parsing, and logit scoring.
"""

import os
import sys
import subprocess
import numpy as np

from pipeline.forensics.skyra_detector import (
    SKYRA_SYSTEM_PROMPT,
    build_skyra_user_prompt,
    build_skyra_messages,
    parse_skyra_answer,
    extract_skyra_artifacts,
    compute_verdict_prob_from_logits,
    compute_laplacian_sharpness,
    select_sharpest_frame,
    fuse_log_odds_probabilities,
    compute_expanded_portrait_crop_box,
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

    # Temperature scaling keeps Fake > Real ordering and avoids GRPO saturation
    logits[10] = 6.0
    logits[20] = 1.0
    p_mod = compute_verdict_prob_from_logits(logits, fake_ids, real_ids)
    assert p_mod > 0.75

    logits[10] = 16.0
    logits[20] = 1.0
    p_strong = compute_verdict_prob_from_logits(logits, fake_ids, real_ids)
    assert p_strong > p_mod and p_strong < 1.0

    # Strong Real logit
    logits[10] = 1.0
    logits[20] = 6.0
    assert compute_verdict_prob_from_logits(logits, fake_ids, real_ids) < 0.25

    # Equal logits -> ~0.5
    logits[10] = 3.0
    logits[20] = 3.0
    assert abs(compute_verdict_prob_from_logits(logits, fake_ids, real_ids) - 0.50) < 1e-5


def test_laplacian_sharpness_and_frame_selection():
    flat = np.full((64, 64, 3), 128, dtype=np.uint8)
    rng = np.random.RandomState(42)
    sharp = rng.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    assert compute_laplacian_sharpness(sharp) > compute_laplacian_sharpness(flat)

    best_idx, best_frm = select_sharpest_frame([(10, flat), (12, sharp), (14, flat)])
    assert best_idx == 12
    assert best_frm is sharp


def test_log_odds_probability_fusion():
    # Symmetry at 0.50
    assert abs(fuse_log_odds_probabilities([0.80, 0.20]) - 0.50) < 1e-5
    # Confident Real (0.02) suppresses weak borderline false alarm (0.55)
    assert fuse_log_odds_probabilities([0.55, 0.02]) < 0.20
    # Confident Fake (0.98) rescues borderline global view (0.45)
    assert fuse_log_odds_probabilities([0.45, 0.98]) > 0.80


def test_expanded_portrait_crop_box():
    assert compute_expanded_portrait_crop_box([], 640, 480) is None
    bboxes = [(260.0, 140.0, 380.0, 260.0), (262.0, 142.0, 382.0, 262.0)]
    box = compute_expanded_portrait_crop_box(bboxes, frame_w=640, frame_h=480, expand_factor=2.5)
    assert box is not None
    x1, y1, x2, y2 = box
    assert 0 <= x1 < 260 and 382 < x2 <= 640
    assert 0 <= y1 < 140 and 262 < y2 <= 480


def test_local_benchmark_runner_dry_run():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    script = os.path.join(repo_root, "scripts", "run_local_benchmarks.py")
    proc = subprocess.run(
        [sys.executable, script, "--suite", "smoke", "--celebdf-v2-dir", "/tmp/dummy", "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--tta-quality-gate" in proc.stdout
    assert "--skyra-enhanced" in proc.stdout
    assert "--test-only" in proc.stdout

    proc_wild = subprocess.run(
        [sys.executable, script, "--suite", "wild_youtube", "--wild-dir", "/tmp/wild", "--only-skyra", "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_wild.returncode == 0, proc_wild.stderr
    assert "--eval-all" in proc_wild.stdout
