"""
CPU-only unit tests for Skyra MLLM prompt construction, output parsing, and logit scoring.
"""

import os
import sys
import subprocess
import numpy as np

from pipeline.forensics.skyra_detector import (
    SkyraVideoDetector,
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


def test_skyra_artifact_extraction_any_order():
    # Real Skyra-RL output (4-bit, RTX 4070 Ti SUPER): the time and box come first and the <type>
    # several sentences later. The old fixed-order regex returned no artifacts for this text.
    resp = (
        "<think>The video shows a wide shot of an indoor event space. Towards the end of the clip, a person "
        "in a white outfit walks from top to bottom. I'll examine this person more closely. In the area "
        "corresponding to <t>[4.19, 5.04]</t> at <bbox>[0.4, 0.5, 0.5, 0.7]</bbox>, the person's form seems "
        "to unnaturally blend with the background. The outline of their body is not distinct, and they appear "
        "to merge into the space around them, lacking the expected volume and separation of a real person. "
        "This is a clear case of <type>Abnormal Human Body Structure</type>. This artifact confirms the video "
        "is not authentic.</think>\n<answer>Fake</answer>"
    )
    assert extract_skyra_artifacts(resp) == [
        {"type": "Abnormal Human Body Structure", "time": "[4.19, 5.04]", "bbox": "[0.4, 0.5, 0.5, 0.7]"},
    ]

    # Short reversed form, then a finding in the prompt's own order.
    resp = (
        "<think>At <t>[4.19, 5.04]</t> at <bbox>[0.4, 0.5, 0.5, 0.7]</bbox>, <type>Abnormal Human Body "
        "Structure</type>. Later <type>Lighting Inconsistency</type> in <t>[0.0, 1.49]</t> at "
        "<bbox>[0, 0, 1, 0.5]</bbox>.</think><answer>Fake</answer>"
    )
    assert extract_skyra_artifacts(resp) == [
        {"type": "Abnormal Human Body Structure", "time": "[4.19, 5.04]", "bbox": "[0.4, 0.5, 0.5, 0.7]"},
        {"type": "Lighting Inconsistency", "time": "[0.0, 1.49]", "bbox": "[0, 0, 1, 0.5]"},
    ]


def test_skyra_artifact_extraction_prompt_order_with_prose_between_findings():
    # Shape of a real multi-scene answer: each finding in prompt order, long prose in between.
    resp = (
        "<think>The lights are not stable. This is a clear case of <type>Lighting Inconsistency</type> in "
        "<t>[0.0, 1.49]</t> at <bbox>[0.0, 0.0, 0.9, 0.4]</bbox>. As I continue watching, I notice a logo in "
        "the bottom right corner of the frame that remains fixed in place throughout the entire clip. This is "
        "an <type>Abnormal General Object Structure</type> in <t>[0.0, 145.29]</t> at <bbox>[0.7, 0.8, 1.0, "
        "1.0]</bbox>, as it's an illogical addition to the scene. In the scene with the woman in a yellow saree, "
        "her hand holding a glass looks strange. This is a <type>Structure Anomaly</type> in <t>[20.88, "
        "27.2]</t> at <bbox>[0.5, 0.7, 0.7, 1.0]</bbox>.</think>\n<answer>Fake</answer>"
    )
    arts = extract_skyra_artifacts(resp)
    assert [a["type"] for a in arts] == [
        "Lighting Inconsistency", "Abnormal General Object Structure", "Structure Anomaly",
    ]
    assert arts[1]["time"] == "[0.0, 145.29]"
    assert arts[2]["bbox"] == "[0.5, 0.7, 0.7, 1.0]"


def test_skyra_artifact_extraction_keeps_findings_apart():
    # A region the model clears without a <type> must not lend its time or box to a later finding.
    resp = (
        "<think>The face at <t>[0.0, 2.0]</t> at <bbox>[1, 1, 2, 2]</bbox> looks natural and consistent across "
        "the whole opening shot, so I move on to the hands. "
        "<type>Structure Anomaly</type> in <t>[20.9, 27.2]</t> at <bbox>[3, 3, 4, 4]</bbox>. "
        "There is also <type>Unnatural Blur</type> somewhere in the background.</think>"
    )
    arts = extract_skyra_artifacts(resp)
    assert arts == [
        {"type": "Structure Anomaly", "time": "[20.9, 27.2]", "bbox": "[3, 3, 4, 4]"},
        {"type": "Unnatural Blur", "time": "", "bbox": ""},
    ]
    assert extract_skyra_artifacts("") == []
    assert extract_skyra_artifacts("<think>no tags here</think><answer>Real</answer>") == []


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


class _FakeQwenTokenizer:
    """Mimics Qwen2.5's BPE for the verdict: '>Fake' is split into '>F' + 'ake'."""

    vocab = {"Fake": 1, " Fake": 2, "fake": 3, " fake": 4, "Real": 5, " Real": 6, "real": 7, " real": 8,
             ">F": 9, ">f": 10, ">R": 11, ">r": 12, "ake": 13, "eal": 14, "<": 15, "answer": 16,
             "</": 17, ">": 18, "think": 19, ".": 20}

    def __init__(self):
        self.inv = {v: k for k, v in self.vocab.items()}

    def encode(self, text, add_special_tokens=False):
        if text in self.vocab:
            return [self.vocab[text]]
        if text[:2] in self.vocab and text[2:] in ("ake", "eal"):
            return [self.vocab[text[:2]], self.vocab[text[2:]]]
        return [self.vocab[ch] for ch in text if ch in self.vocab]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.inv[int(i)] for i in ids)


class _Logits:
    def __init__(self, arr):
        self.arr = arr

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.arr


def test_skyra_score_reads_merged_answer_token():
    # On a real run the 0.95 shown for "Fake" was the hard-coded fallback: the generated verdict token
    # was '>F', which was not a known verdict id, so no probability was ever computed.
    tok = _FakeQwenTokenizer()
    det = SkyraVideoDetector.__new__(SkyraVideoDetector)
    det.processor = type("P", (), {"tokenizer": tok})()
    det._collect_verdict_token_ids()
    assert tok.vocab[">F"] in det.fake_token_ids and tok.vocab[">R"] in det.real_token_ids

    gen = [tok.vocab[t] for t in [".", "</", "think", ">", "<", "answer", ">F", "ake", "</", "answer", ">"]]
    verdict_idx = 6
    logits = np.full(len(tok.vocab) + 1, -50.0, dtype=np.float32)
    logits[tok.vocab[">F"]] = 37.19   # logits measured at this step on the real run
    logits[tok.vocab[">R"]] = 18.01
    logits[tok.vocab["Fake"]] = 18.99
    logits[tok.vocab["Real"]] = 7.73
    scores = [(_Logits(np.zeros_like(logits)),) for _ in gen]
    scores[verdict_idx] = (_Logits(logits),)

    p = det._extract_score_from_transformers_output(gen, tuple(scores), "Fake")
    assert p != 0.95
    assert 0.98 < p < 1.0


class _FakeQwenTokenizerRealSplit(_FakeQwenTokenizer):
    """As on the real Qwen2.5 tokenizer: '>Real' encodes as '>' + 'Real', though '>R' is a vocab token."""

    def encode(self, text, add_special_tokens=False):
        if text in (">Real", ">real"):
            return [self.vocab[">"], self.vocab[text[1:]]]
        return super().encode(text, add_special_tokens)


def test_skyra_score_weighs_merged_real_piece():
    # On the real run ">R" (18.01) was the model's Real alternative to ">F" (37.19). Without it the
    # score compared ">F" only with whole-word "Real" and came out 0.9992 instead of about 0.992.
    tok = _FakeQwenTokenizerRealSplit()
    det = SkyraVideoDetector.__new__(SkyraVideoDetector)
    det.processor = type("P", (), {"tokenizer": tok})()
    det._collect_verdict_token_ids()
    assert tok.vocab[">R"] in det.real_token_ids and tok.vocab[">r"] in det.real_token_ids
    assert tok.vocab[">F"] in det.fake_token_ids
    assert tok.vocab[">"] not in det.real_token_ids + det.fake_token_ids

    gen = [tok.vocab[t] for t in [".", "</", "think", ">", "<", "answer", ">F", "ake", "</", "answer", ">"]]
    logits = np.full(len(tok.vocab) + 1, -50.0, dtype=np.float32)
    logits[tok.vocab[">F"]] = 37.19
    logits[tok.vocab[">R"]] = 18.01
    logits[tok.vocab["Fake"]] = 18.99
    logits[tok.vocab["Real"]] = 7.73
    scores = [(_Logits(np.zeros_like(logits)),) for _ in gen]
    scores[6] = (_Logits(logits),)
    p = det._extract_score_from_transformers_output(gen, tuple(scores), "Fake")
    assert 0.990 < p < 0.994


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
