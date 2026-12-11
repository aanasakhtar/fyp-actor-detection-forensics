"""
CPU-only unit tests for 2-Stage Hybrid Cascade, 3x Master Dataset Builder,
and Kaggle Notebook validation (strictly BalAcc, RawAcc, AUROC; zero MCC).
"""

import os
import sys
import csv
import json
import subprocess
from pathlib import Path

from pipeline.forensics.hybrid_cascade import (
    HybridCascadeConfig,
    calibrate_to_half,
    compute_stage1_score,
    should_escalate_to_stage2,
    combine_cascade_prediction,
    evaluate_cascade_variants,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from build_master_dataset import filter_zip_video_members  # noqa: E402
from benchmark_hybrid_cascade import _merge_worker_shards, _import_resume_checkpoints, load_jsonl_checkpoint  # noqa: E402


def test_calibrate_to_half_properties():
    t = 0.885
    assert calibrate_to_half(0.0, t) == 0.0
    assert abs(calibrate_to_half(1.0, t) - 1.0) < 1e-6
    assert abs(calibrate_to_half(t, t) - 0.50) < 1e-6
    assert calibrate_to_half(t - 0.001, t) < 0.50
    assert calibrate_to_half(t + 0.001, t) > 0.50

    # Strict monotonicity
    xs = [0.0, 0.2, 0.5, 0.884, 0.885, 0.886, 0.95, 1.0]
    ys = [calibrate_to_half(x, t) for x in xs]
    assert all(ys[i] < ys[i + 1] for i in range(len(ys) - 1))


def test_should_escalate_all_routing_modes():
    cfg_ens = HybridCascadeConfig(routing_mode="ensemble")
    assert should_escalate_to_stage2(0.95, 0.95, has_face=False, config=cfg_ens) == (True, "no_face_detected")
    assert should_escalate_to_stage2(0.92, 0.90, has_face=True, config=cfg_ens) == (False, "stage1_high_conf_fake")
    assert should_escalate_to_stage2(0.95, 0.10, has_face=True, config=cfg_ens) == (True, "stage1_negative_or_uncertain")

    cfg_clip = HybridCascadeConfig(routing_mode="clip")
    assert should_escalate_to_stage2(0.10, 0.87, has_face=True, config=cfg_clip) == (False, "stage1_high_conf_fake")
    assert should_escalate_to_stage2(0.99, 0.86, has_face=True, config=cfg_clip) == (True, "stage1_negative_or_uncertain")

    cfg_pe = HybridCascadeConfig(routing_mode="pe")
    assert should_escalate_to_stage2(0.91, 0.10, has_face=True, config=cfg_pe) == (False, "stage1_high_conf_fake")
    assert should_escalate_to_stage2(0.89, 0.99, has_face=True, config=cfg_pe) == (True, "stage1_negative_or_uncertain")

    cfg_or = HybridCascadeConfig(routing_mode="or")
    assert should_escalate_to_stage2(0.91, 0.10, has_face=True, config=cfg_or) == (False, "stage1_high_conf_fake")
    assert should_escalate_to_stage2(0.10, 0.87, has_face=True, config=cfg_or) == (False, "stage1_high_conf_fake")
    assert should_escalate_to_stage2(0.80, 0.80, has_face=True, config=cfg_or) == (True, "stage1_negative_or_uncertain")

    cfg_and = HybridCascadeConfig(routing_mode="and")
    assert should_escalate_to_stage2(0.91, 0.87, has_face=True, config=cfg_and) == (False, "stage1_high_conf_fake")
    assert should_escalate_to_stage2(0.91, 0.80, has_face=True, config=cfg_and) == (True, "stage1_negative_or_uncertain")


def test_combine_cascade_prediction():
    # Stage-1 exit skips Skyra and outputs fake >= 0.50
    s1_exit = combine_cascade_prediction(
        p_stage1=0.93, t_stage1=0.885, has_face=True, escalated=False, p_skyra=None
    )
    assert s1_exit["cascade_pred"] == 1
    assert s1_exit["cascade_score"] >= 0.50
    assert s1_exit["decided_by"] == "Stage1_GenD"

    # Stage-2 Skyra rescues full-scene T2V with no face or low GenD score
    s2_rescue = combine_cascade_prediction(
        p_stage1=0.10, t_stage1=0.885, has_face=False, escalated=True, p_skyra=0.88, skyra_verdict="Fake"
    )
    assert s2_rescue["cascade_pred"] == 1
    assert s2_rescue["cascade_score"] >= 0.50
    assert s2_rescue["decided_by"] == "Stage2_Skyra_Rescue"

    # Stage-2 confirms Real
    s2_real = combine_cascade_prediction(
        p_stage1=0.25, t_stage1=0.885, has_face=True, escalated=True, p_skyra=0.12, skyra_verdict="Real"
    )
    assert s2_real["cascade_pred"] == 0
    assert s2_real["cascade_score"] < 0.50
    assert s2_real["decided_by"] == "Stage2_Skyra_Confirmed_Real"


def test_evaluate_cascade_variants_rescues_t2v_and_no_mcc():
    records = [
        # Tier 1 Face-swaps (caught by GenD Stage 1, no Skyra needed)
        {"sample_id": "t1_f1", "tier": "Tier1_CelebDFv2", "method": "Celeb-synthesis", "super_category": "FS", "is_fake": True, "has_face": True, "scores": {"GenD (PE-L)": 0.96, "GenD (CLIP-L)": 0.95}},
        {"sample_id": "t1_f2", "tier": "Tier1_CelebDFv2", "method": "Celeb-synthesis", "super_category": "FS", "is_fake": True, "has_face": True, "scores": {"GenD (PE-L)": 0.94, "GenD (CLIP-L)": 0.93}},
        {"sample_id": "t1_r1", "tier": "Tier1_CelebDFv2", "method": "Celeb-real", "super_category": "Real", "is_fake": False, "has_face": True, "scores": {"GenD (PE-L)": 0.12, "GenD (CLIP-L)": 0.15}, "p_skyra": 0.08, "skyra_verdict": "Real"},
        {"sample_id": "t1_r2", "tier": "Tier1_CelebDFv2", "method": "YouTube-real", "super_category": "Real", "is_fake": False, "has_face": True, "scores": {"GenD (PE-L)": 0.18, "GenD (CLIP-L)": 0.14}, "p_skyra": 0.10, "skyra_verdict": "Real"},
        # Tier 3A CivicBench (Open T2V missed by Stage 1, rescued by Stage 2 Skyra)
        {"sample_id": "t3a_f1", "tier": "Tier3A_CivicBench", "method": "CivicBench_Wan2.2-5B", "super_category": "T2V_Open", "is_fake": True, "has_face": True, "scores": {"GenD (PE-L)": 0.25, "GenD (CLIP-L)": 0.20}, "p_skyra": 0.91, "skyra_verdict": "Fake"},
        {"sample_id": "t3a_r1", "tier": "Tier3A_CivicBench", "method": "CivicBench-Real", "super_category": "Real", "is_fake": False, "has_face": True, "scores": {"GenD (PE-L)": 0.20, "GenD (CLIP-L)": 0.18}, "p_skyra": 0.09, "skyra_verdict": "Real"},
        # Tier 3B AIGVDBench Commercial (Fakes only, no face detected -> escalated & rescued)
        {"sample_id": "t3b_f1", "tier": "Tier3B_AIGVDBench", "method": "AIGVDBench_Sora", "super_category": "T2V_Commercial", "is_fake": True, "has_face": False, "scores": {"GenD (PE-L)": 0.0, "GenD (CLIP-L)": 0.0}, "p_skyra": 0.89, "skyra_verdict": "Fake"},
        # Tier 4 Wild YT Shorts (Real control for Tier 3B + Tier 4)
        {"sample_id": "t4_r1", "tier": "Tier4_WildYT", "method": "WildYT_Real", "super_category": "Real", "is_fake": False, "has_face": True, "scores": {"GenD (PE-L)": 0.22, "GenD (CLIP-L)": 0.19}, "p_skyra": 0.11, "skyra_verdict": "Real"},
    ]

    res = evaluate_cascade_variants(records, HybridCascadeConfig(routing_mode="ensemble"))
    ens_m = res["overall"]["GenD (Ensemble) @ 0.885"]
    cas_m = res["overall"]["2-Stage Cascade (Ensemble -> Skyra)"]

    assert cas_m["bal_acc"] > ens_m["bal_acc"]
    assert cas_m["roc_auc"] > ens_m["roc_auc"]
    assert res["escalation_stats"]["stage1_exited_count"] == 2
    assert res["escalation_stats"]["skyra_rescued_fakes_count"] == 2
    assert res["escalation_stats"]["no_face_escalated_count"] == 1
    # Tier 3B pairs with Tier3A+Tier4 Real Pool and achieves AUROC = 1.0
    t3b = res["per_tier"]["Tier3B_AIGVDBench"]
    assert t3b["real_control"] == "Tier3A+Tier4 Real Pool"
    assert t3b["models"]["2-Stage Cascade (Ensemble)"]["roc_auc"] == 1.0

    serialized = json.dumps(res).lower()
    assert "mcc" not in serialized


def test_filter_zip_video_members_and_mock_dataset_builder(tmp_path: Path):
    members = [
        "__MACOSX/._a.mp4",
        "Sora/._hidden.mp4",
        "Sora/dir_only/",
        "Sora/clip_b.mp4",
        "Sora/clip_a.MP4",
        "Sora/readme.txt",
    ]
    assert filter_zip_video_members(members) == ["Sora/clip_a.MP4", "Sora/clip_b.mp4"]

    # Create tiny mock Celeb-DF v2, Celeb-DF++, and Wild YT directories
    v2_dir = tmp_path / "celebdf_v2"
    for sub, names in [
        ("Celeb-real", [f"id{i}_0000.mp4" for i in range(10)]),
        ("YouTube-real", [f"yt_{i}.mp4" for i in range(10)]),
        ("Celeb-synthesis", [f"id{i}_id{i+1}_0000.mp4" for i in range(10)]),
    ]:
        (v2_dir / sub).mkdir(parents=True)
        for nm in names:
            (v2_dir / sub / nm).write_bytes(b"0" * 2048)

    pp_dir = tmp_path / "celebdf_pp"
    for sub, names in [
        ("FS/SimSwap", ["a1.mp4", "a2.mp4", "a3.mp4"]),
        ("FR/LivePortrait", ["b1.mp4", "b2.mp4"]),
        ("Celeb-real", [f"id{i}_0000.mp4" for i in range(10)]),  # overlaps with v2 reals
    ]:
        (pp_dir / sub).mkdir(parents=True)
        for nm in names:
            (pp_dir / sub / nm).write_bytes(b"0" * 2048)

    wild_dir = tmp_path / "samplevids_fyp"
    for sub, names in [("real", ["r1.mp4", "r2.mp4"]), ("ai", ["f1.mp4", "f2.mp4"])]:
        (wild_dir / sub).mkdir(parents=True)
        for nm in names:
            (wild_dir / sub / nm).write_bytes(b"0" * 2048)

    out_dir = tmp_path / "manifest_out"
    proc = subprocess.run(
        [
            sys.executable,
            os.path.join(SCRIPTS_DIR, "build_master_dataset.py"),
            "--preset", "smoke",
            "--celebdf-v2-dir", str(v2_dir),
            "--celebdf-pp-dir", str(pp_dir),
            "--wild-dir", str(wild_dir),
            "--output-dir", str(out_dir),
            "--skip-tiers", "tier3a", "tier3b",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    manifest_file = out_dir / "master_manifest.json"
    assert manifest_file.exists()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["preset"] == "smoke"
    assert manifest["total_samples"] > 0
    tiers_present = {s["tier"] for s in manifest["samples"]}
    assert tiers_present == {"Tier1_CelebDFv2", "Tier2_CelebDFpp", "Tier4_WildYT"}
    # Ensure Celeb-DF++ did not duplicate Celeb-DF v2 reals
    assert all(not (s["tier"] == "Tier2_CelebDFpp" and not s["is_fake"]) for s in manifest["samples"])


def test_benchmark_hybrid_cascade_eval_stage(tmp_path: Path):
    manifest_path = tmp_path / "master_manifest.json"
    out_dir = tmp_path / "cascade_out"
    out_dir.mkdir(parents=True)

    samples = [
        {"sample_id": "s1", "tier": "Tier1_CelebDFv2", "source_dataset": "Celeb-DF v2", "method": "Celeb-synthesis", "super_category": "FS", "is_fake": True, "path": "a.mp4", "media_type": "video"},
        {"sample_id": "s2", "tier": "Tier1_CelebDFv2", "source_dataset": "Celeb-DF v2", "method": "Celeb-real", "super_category": "Real", "is_fake": False, "path": "b.mp4", "media_type": "video"},
        {"sample_id": "s3", "tier": "Tier3A_CivicBench", "source_dataset": "CivicBench", "method": "CivicBench_Wan2.2-5B", "super_category": "T2V_Open", "is_fake": True, "path": "c.mp4", "media_type": "video"},
        {"sample_id": "s4", "tier": "Tier3A_CivicBench", "source_dataset": "CivicBench", "method": "CivicBench-Real", "super_category": "Real", "is_fake": False, "path": "d.mp4", "media_type": "video"},
    ]
    manifest_path.write_text(json.dumps({"samples": samples}), encoding="utf-8")

    s1_rows = [
        {"sample_id": "s1", "tier": "Tier1_CelebDFv2", "method": "Celeb-synthesis", "super_category": "FS", "is_fake": True, "has_face": True, "faces_detected": 4, "scores": {"GenD (PE-L)": 0.95, "GenD (CLIP-L)": 0.93, "GenD (Ensemble)": 0.94}},
        {"sample_id": "s2", "tier": "Tier1_CelebDFv2", "method": "Celeb-real", "super_category": "Real", "is_fake": False, "has_face": True, "faces_detected": 4, "scores": {"GenD (PE-L)": 0.15, "GenD (CLIP-L)": 0.12, "GenD (Ensemble)": 0.135}},
        {"sample_id": "s3", "tier": "Tier3A_CivicBench", "method": "CivicBench_Wan2.2-5B", "super_category": "T2V_Open", "is_fake": True, "has_face": False, "faces_detected": 0, "scores": {"GenD (PE-L)": 0.0, "GenD (CLIP-L)": 0.0, "GenD (Ensemble)": 0.0}},
        {"sample_id": "s4", "tier": "Tier3A_CivicBench", "method": "CivicBench-Real", "super_category": "Real", "is_fake": False, "has_face": True, "scores": {"GenD (PE-L)": 0.22, "GenD (CLIP-L)": 0.18, "GenD (Ensemble)": 0.20}},
    ]
    (out_dir / "stage1_checkpoint.jsonl").write_text("\n".join(json.dumps(r) for r in s1_rows) + "\n", encoding="utf-8")

    s2_rows = [
        {"sample_id": "s2", "p_skyra": 0.08, "skyra_verdict": "Real", "artifacts": []},
        {"sample_id": "s3", "p_skyra": 0.92, "skyra_verdict": "Fake", "artifacts": [{"type": "Shape Distortion", "time": "[0.0, 1.0]", "bbox": "[0, 0, 10, 10]"}]},
        {"sample_id": "s4", "p_skyra": 0.11, "skyra_verdict": "Real", "artifacts": []},
    ]
    (out_dir / "stage2_checkpoint.jsonl").write_text("\n".join(json.dumps(r) for r in s2_rows) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            os.path.join(SCRIPTS_DIR, "benchmark_hybrid_cascade.py"),
            "--manifest", str(manifest_path),
            "--output-dir", str(out_dir),
            "--stage", "eval",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "mcc" not in proc.stdout.lower()

    json_file = out_dir / "cascade_results.json"
    csv_file = out_dir / "per_method_cascade_metrics.csv"
    png_file = out_dir / "cascade_dashboard.png"
    assert json_file.exists()
    assert csv_file.exists()
    assert png_file.exists() and png_file.stat().st_size > 1000

    with open(csv_file, "r", encoding="utf-8") as cf:
        header = next(csv.reader(cf))
    assert not any("mcc" in h.lower() for h in header)


def test_combine_cascade_error_handling():
    # Truncated Error with ZERO grounded artifact tags must abstain (norm_skyra=0.0, pred=0) instead of FP
    no_art_err = combine_cascade_prediction(
        p_stage1=0.20, t_stage1=0.885, has_face=True, escalated=True,
        p_skyra=0.50, skyra_verdict="Error", skyra_artifacts=[],
    )
    assert no_art_err["cascade_pred"] == 0
    assert no_art_err["norm_skyra"] == 0.0

    # Truncated Error WITH grounded <type> artifact tags resolves cleanly as Fake >= 0.70
    with_art_err = combine_cascade_prediction(
        p_stage1=0.20, t_stage1=0.885, has_face=True, escalated=True,
        p_skyra=0.50, skyra_verdict="Error", skyra_artifacts=[{"type": "Shape Distortion"}],
    )
    assert with_art_err["cascade_pred"] == 1
    assert with_art_err["cascade_score"] >= 0.70
    assert with_art_err["decided_by"] == "Stage2_Skyra_Rescue"


def test_retry_errors_selection_and_shard_merge(tmp_path: Path):
    resume_dir = tmp_path / "resume_src"
    out_dir = tmp_path / "run_out"
    resume_dir.mkdir()
    out_dir.mkdir()

    # Resume dir contains initial checkpoint with one Real and one truncated Error
    (resume_dir / "stage2_checkpoint.jsonl").write_text(
        json.dumps({"sample_id": "v1", "p_skyra": 0.002, "skyra_verdict": "Real", "artifacts": []}) + "\n"
        + json.dumps({"sample_id": "v2", "p_skyra": 0.5, "skyra_verdict": "Error", "artifacts": []}) + "\n",
        encoding="utf-8",
    )
    _import_resume_checkpoints(str(out_dir), str(resume_dir))

    # Worker 0 re-evaluates only v2 and resolves Error -> Fake (0.95)
    (out_dir / "stage2_worker_0.jsonl").write_text(
        json.dumps({"sample_id": "v2", "p_skyra": 0.95, "skyra_verdict": "Fake", "artifacts": [{"type": "Texture Jittering"}]}) + "\n",
        encoding="utf-8",
    )
    _merge_worker_shards(str(out_dir))

    final_map = load_jsonl_checkpoint(str(out_dir / "stage2_checkpoint.jsonl"))
    assert final_map["v1"]["skyra_verdict"] == "Real"
    assert final_map["v2"]["skyra_verdict"] == "Fake"
    assert final_map["v2"]["p_skyra"] == 0.95


def test_kaggle_master_notebook_valid_nbformat():
    nb_path = os.path.join(REPO_ROOT, "notebooks", "kaggle_master_cascade_3x.ipynb")
    assert os.path.exists(nb_path)
    nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 6
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 5
    joined = "\n".join("".join(c["source"]) for c in code_cells)
    assert "build_master_dataset.py" in joined
    assert "benchmark_hybrid_cascade.py" in joined
    assert "--preset 3x" in joined
    assert "--skyra-4bit" in joined
    assert "--skyra-max-tokens 512" in joined
    assert "--retry-errors" in joined
    assert "--no-progress-meter" in joined
