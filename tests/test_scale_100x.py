"""
Unit & integration tests for the `scale-100x` branch:
  - `100_per_tech` preset & `select_superset_items` cache-preserving top-up
  - `build_phase_b_escalation_queue` & `evaluate_source_of_truth_cascade` (zero MCC)
  - `--pe-only` (`d_clip == 0`) PyTorch training + `stage1_predictions_p3_pe.jsonl` export
  - Phase A & Phase B Kaggle notebook JSON & branch (`scale-100x`) checks
"""

import os
import sys
import csv
import json
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from build_master_dataset import PRESETS, select_superset_items
from run_phase_b_skyra_cascade import (
    build_phase_b_escalation_queue,
    evaluate_source_of_truth_cascade,
    load_stage1_predictions,
)


def _assert_no_mcc(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert "mcc" not in str(k).lower(), f"Forbidden MCC key found: {k}"
            _assert_no_mcc(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_mcc(item)


def test_preset_100_per_tech_and_superset_selection():
    cfg = PRESETS["100_per_tech"]
    assert cfg["tier2_per_method"] == 100
    assert cfg["tier3a_per_model"] == 100
    assert cfg["tier3a_reals"] == 500
    assert cfg["tier3b_per_model"] == 100

    all_items = [f"vid_{i:03d}.mp4" for i in range(250)]
    prior = {"vid_010.mp4", "vid_125.mp4", "vid_240.mp4"}
    picked = select_superset_items(
        all_items, key_fn=lambda x: x, prior_keys=prior, target_count=100, seed=42
    )
    assert len(picked) == 100
    assert len(set(picked)) == 100
    assert prior.issubset(set(picked))

    # Deterministic repeat
    picked2 = select_superset_items(
        all_items, key_fn=lambda x: x, prior_keys=prior, target_count=100, seed=42
    )
    assert picked == picked2


def test_phase_b_escalation_queue_and_evaluation(tmp_path):
    samples = [
        {"sample_id": "t1_f1", "tier": "Tier1_CelebDFv2", "method": "Celeb-synthesis", "super_category": "FS", "is_fake": True, "path": "/tmp/a.mp4"},
        {"sample_id": "t2_f1", "tier": "Tier2_CelebDFpp", "method": "SadTalker", "super_category": "TF", "is_fake": True, "path": "/tmp/b.mp4"},
        {"sample_id": "t3a_r1", "tier": "Tier3A_CivicBench", "method": "CivicBench-Real", "super_category": "Real", "is_fake": False, "path": "/tmp/c.mp4"},
        {"sample_id": "t3b_f1", "tier": "Tier3B_AIGVDBench", "method": "AIGVDBench_Sora", "super_category": "T2V_Commercial", "is_fake": True, "path": "/tmp/d.mp4"},
        {"sample_id": "t1_r1", "tier": "Tier1_CelebDFv2", "method": "Celeb-real", "super_category": "Real", "is_fake": False, "path": "/tmp/e.mp4"},
    ]
    s1_preds = {
        "t1_f1": {"sample_id": "t1_f1", "has_face": True, "p_stage1": 0.96, "t_stage1": 0.88, "escalate_to_stage2": False, "p_base_pe": 0.95},
        "t2_f1": {"sample_id": "t2_f1", "has_face": True, "p_stage1": 0.60, "t_stage1": 0.88, "escalate_to_stage2": True, "p_base_pe": 0.40},
        "t3a_r1": {"sample_id": "t3a_r1", "has_face": True, "p_stage1": 0.12, "t_stage1": 0.88, "escalate_to_stage2": True, "p_base_pe": 0.30},
        "t3b_f1": {"sample_id": "t3b_f1", "has_face": False, "p_stage1": 0.0, "t_stage1": 0.88, "escalate_to_stage2": True, "p_base_pe": 0.0},
        "t1_r1": {"sample_id": "t1_r1", "has_face": True, "p_stage1": 0.05, "t_stage1": 0.88, "escalate_to_stage2": True, "p_base_pe": 0.10},
    }
    cached_s2 = {
        "t3a_r1": {"sample_id": "t3a_r1", "p_skyra": 0.05, "skyra_verdict": "Real", "artifacts": []},
        "t2_f1": {"sample_id": "t2_f1", "p_skyra": 0.50, "skyra_verdict": "Error", "artifacts": []},
        "t1_r1": {"sample_id": "t1_r1", "p_skyra": 0.08, "skyra_verdict": "Real", "artifacts": []},
    }

    esc, pending, stats = build_phase_b_escalation_queue(samples, s1_preds, cached_s2, retry_errors=False)
    assert stats["stage1_exited"] == 1
    assert len(esc) == 4
    assert [p["sample_id"] for p in pending] == ["t3b_f1"]

    esc2, pending2, stats2 = build_phase_b_escalation_queue(samples, s1_preds, cached_s2, retry_errors=True)
    assert stats2["error_retries"] == 1
    assert {p["sample_id"] for p in pending2} == {"t2_f1", "t3b_f1"}

    # Simulate Phase B completing pending items cleanly
    cached_full = {
        **cached_s2,
        "t2_f1": {"sample_id": "t2_f1", "p_skyra": 0.85, "skyra_verdict": "Fake", "artifacts": ["lip sync mismatch"]},
        "t3b_f1": {"sample_id": "t3b_f1", "p_skyra": 0.92, "skyra_verdict": "Fake", "artifacts": ["temporal warp"]},
    }
    out_dir = tmp_path / "sot_out"
    res = evaluate_source_of_truth_cascade(samples, s1_preds, cached_full, output_dir=str(out_dir))
    assert res["overall"]["Cascade :: P3_Temporal_PE -> Skyra"]["bal_acc"] == 1.0
    assert res["overall"]["Cascade :: P3_Temporal_PE -> Skyra"]["roc_auc"] == 1.0
    assert "ci95_bal_acc" in res["overall"]["Cascade :: P3_Temporal_PE -> Skyra"]
    assert res["escalation_stats"]["stage1_exited"] == 1
    assert res["escalation_stats"]["missing_stage2_predictions"] == 0
    assert (out_dir / "source_of_truth_100_results.json").exists()
    assert (out_dir / "source_of_truth_100_per_method.csv").exists()
    _assert_no_mcc(res)
    with open(out_dir / "source_of_truth_100_per_method.csv", "r", encoding="utf-8") as cf:
        headers = next(csv.reader(cf))
        assert all("mcc" not in h.lower() for h in headers)


def test_pe_only_pipeline_and_predictions_export(tmp_path):
    torch = pytest.importorskip("torch")
    from train_and_eval_adapted_stage1 import train_stage1_heads, evaluate_adapted_models

    torch.manual_seed(7)
    def _make_pe_only_feats(n_samples, with_splits, with_deg):
        d_pe, seq = 16, 6
        is_f = torch.tensor([i % 2 == 1 for i in range(n_samples)], dtype=torch.bool)
        pe_e = torch.randn(n_samples, seq, d_pe)
        for i in range(n_samples):
            pe_e[i, :, 0] += 2.2 if is_f[i] else -2.2
        pe_p = torch.sigmoid(pe_e[:, :, 0] * 0.8)
        has_f = torch.ones(n_samples, dtype=torch.bool)
        has_f[-1] = False
        vm = torch.ones(n_samples, seq, dtype=torch.bool)
        vm[-1] = False
        tiers = ["Tier2_CelebDFpp" if is_f[i] else "Tier1_CelebDFv2" for i in range(n_samples)]
        methods = ["SadTalker" if is_f[i] else "Celeb-real" for i in range(n_samples)]
        cats = ["TF" if is_f[i] else "Real" for i in range(n_samples)]
        splits = [("val" if i % 5 == 0 else "train") if with_splits else "test" for i in range(n_samples)]
        out = {
            "seq_len": seq, "d_pe": d_pe, "d_clip": 0, "with_degraded_view": with_deg,
            "sample_id": [f"S_{i}" for i in range(n_samples)],
            "tier": tiers, "source_dataset": ["Synthetic"] * n_samples,
            "method": methods, "super_category": cats, "split": splits,
            "is_fake": is_f, "has_face": has_f,
            "pe_embs": pe_e.half(), "clip_embs": torch.zeros(n_samples, seq, 0, dtype=torch.float16),
            "pe_probs": pe_p.float(), "clip_probs": torch.zeros(n_samples, seq, dtype=torch.float32),
            "bboxes": torch.zeros(n_samples, seq, 4),
            "timestamps": torch.arange(seq, dtype=torch.float32).unsqueeze(0).repeat(n_samples, 1),
            "quality_weights": torch.ones(n_samples, seq), "valid_mask": vm,
        }
        if with_deg:
            out["deg_pe_embs"] = (pe_e + 0.1 * torch.randn_like(pe_e)).half()
            out["deg_clip_embs"] = torch.zeros(n_samples, seq, 0, dtype=torch.float16)
            out["deg_pe_probs"] = torch.clamp(pe_p + 0.05, 0.01, 0.99)
            out["deg_clip_probs"] = torch.zeros(n_samples, seq, dtype=torch.float32)
        return out

    tr = _make_pe_only_feats(24, True, True)
    te = _make_pe_only_feats(12, False, False)
    out_dir = tmp_path / "pe_only_out"
    trained = train_stage1_heads(tr, output_dir=str(out_dir), epochs=3, batch_size=8, device="cpu")
    assert set(trained.keys()) == {"P2_Probe_PE", "P3_Temporal_PE"}

    res = evaluate_adapted_models(te, trained, stage2_cache={}, output_dir=str(out_dir), batch_size=8, device="cpu")
    assert "Cascade :: P3_Temporal_PE -> Skyra" in res["overall"]
    preds_p = out_dir / "stage1_predictions_p3_pe.jsonl"
    assert preds_p.exists()
    loaded = load_stage1_predictions(str(preds_p))
    assert len(loaded) == 12
    _assert_no_mcc(res)


def test_100x_kaggle_notebooks_valid_and_on_scale_100x_branch():
    for nb_name, required in [
        ("kaggle_100x_phase_a_stage1.ipynb", ["scale-100x", "100_per_tech", "--extend-manifest", "--skip-tiers tier4", "--pe-only", "phase_a_100x_outputs"]),
        ("kaggle_100x_phase_b_skyra.ipynb", ["scale-100x", "run_phase_b_skyra_cascade.py", "stage1_predictions_p3_pe.jsonl", "source_of_truth_100x_results"]),
    ]:
        nb_p = os.path.join(REPO_ROOT, "notebooks", nb_name)
        assert os.path.exists(nb_p)
        with open(nb_p, "r", encoding="utf-8") as f:
            nb = json.load(f)
        src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        code_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code")
        for marker in required:
            assert marker in src, f"Missing {marker!r} in {nb_name}"
        assert "samplevids" not in code_src.lower(), f"WildYT code reference found in {nb_name}"


def test_celebdf_pp_cross_method_disjoint_and_reuse_non_pp(tmp_path):
    from build_adapted_train_manifest import build_disjoint_train_val_records

    v2_root = tmp_path / "celeb-df-v2"
    (v2_root / "Celeb-real").mkdir(parents=True, exist_ok=True)
    (v2_root / "Celeb-synthesis").mkdir(parents=True, exist_ok=True)

    pp_root = tmp_path / "celebdf_pp" / "Celeb-synthesis"
    shared_names = [f"vid_{i}.mp4" for i in range(6)]
    for meth in ("SadTalker", "EchoMimic"):
        d = pp_root / meth
        d.mkdir(parents=True, exist_ok=True)
        for fn in shared_names:
            (d / fn).write_bytes(b"fake_mp4")

    # Globally all 6 basenames appear in Test, but disjoint per (method, basename)!
    test_samples = [
        {
            "sample_id": f"T2::SadTalker/vid_{i}",
            "tier": "Tier2_CelebDFpp",
            "method": "SadTalker",
            "super_category": "TF",
            "is_fake": True,
            "path": str(pp_root / "SadTalker" / f"vid_{i}.mp4"),
        }
        for i in (0, 1, 2)
    ] + [
        {
            "sample_id": f"T2::EchoMimic/vid_{i}",
            "tier": "Tier2_CelebDFpp",
            "method": "EchoMimic",
            "super_category": "TF",
            "is_fake": True,
            "path": str(pp_root / "EchoMimic" / f"vid_{i}.mp4"),
        }
        for i in (3, 4, 5)
    ]
    tm_path = tmp_path / "master_manifest.json"
    tm_path.write_text(json.dumps({"samples": test_samples}), encoding="utf-8")

    prior_tr = tmp_path / "prior_train_manifest.json"
    prior_tr.write_text(json.dumps({
        "samples": [
            {
                "sample_id": "TR_T1::Celeb-real/id99_0000",
                "tier": "Train_CelebDFv2",
                "source_dataset": "Celeb-DF v2",
                "method": "Celeb-real",
                "super_category": "Real",
                "is_fake": False,
                "path": str(v2_root / "Celeb-real" / "id99_0000.mp4"),
                "media_type": "video",
            },
            {
                "sample_id": "TR_T3A::CivicBench-Real::cb_1.mp4",
                "tier": "Train_CivicBench",
                "source_dataset": "CivicBench",
                "method": "CivicBench-Real",
                "super_category": "Real",
                "is_fake": False,
                "path": "/tmp/cb_1.mp4",
                "media_type": "video",
            },
            {
                "sample_id": "TR_T2::OLD_ONLY_12",
                "tier": "Train_CelebDFpp",
                "source_dataset": "Celeb-DF++",
                "method": "EDTalk",
                "super_category": "TF",
                "is_fake": True,
                "path": "/tmp/old_edtalk.mp4",
                "media_type": "video",
            },
        ]
    }), encoding="utf-8")

    records, stats = build_disjoint_train_val_records(
        test_manifest_path=str(tm_path),
        celebdf_v2_dir=str(v2_root),
        celebdf_pp_dir=str(tmp_path / "celebdf_pp"),
        celeb_pp_per_method=3,
        skip_civicbench=True,
        reuse_non_pp_manifest=str(prior_tr),
        val_ratio=0.15,
        seed=42,
    )
    pp_recs = [r for r in records if r["tier"] == "Train_CelebDFpp"]
    non_pp_recs = [r for r in records if r["tier"] != "Train_CelebDFpp"]
    assert len(pp_recs) == 6
    assert {os.path.basename(r["path"]) for r in pp_recs if r["method"] == "SadTalker"} == {"vid_3.mp4", "vid_4.mp4", "vid_5.mp4"}
    assert {os.path.basename(r["path"]) for r in pp_recs if r["method"] == "EchoMimic"} == {"vid_0.mp4", "vid_1.mp4", "vid_2.mp4"}
    assert {r["sample_id"] for r in non_pp_recs} == {
        "TR_T1::Celeb-real/id99_0000",
        "TR_T3A::CivicBench-Real::cb_1.mp4",
    }
    assert stats["total"] == 8


def test_seed_shards_from_features_torch(tmp_path):
    torch = pytest.importorskip("torch")
    from extract_stage1_features import seed_shards_from_features, _merge_shard_records

    n_seed, seq, d_pe = 4, 6, 8
    torch.manual_seed(11)
    seed_payload = {
        "seq_len": seq,
        "d_pe": d_pe,
        "d_clip": 0,
        "with_degraded_view": True,
        "sample_id": [f"S_{i}" for i in range(n_seed)],
        "tier": ["Train_CelebDFv2"] * n_seed,
        "source_dataset": ["Synthetic"] * n_seed,
        "method": ["Celeb-real"] * n_seed,
        "super_category": ["Real"] * n_seed,
        "split": ["train"] * n_seed,
        "is_fake": torch.zeros(n_seed, dtype=torch.bool),
        "has_face": torch.tensor([True, True, False, True], dtype=torch.bool),
        "pe_embs": torch.randn(n_seed, seq, d_pe).half(),
        "clip_embs": torch.zeros(n_seed, seq, 0, dtype=torch.float16),
        "pe_probs": torch.rand(n_seed, seq),
        "clip_probs": torch.zeros(n_seed, seq, dtype=torch.float32),
        "bboxes": torch.rand(n_seed, seq, 4),
        "timestamps": torch.arange(seq, dtype=torch.float32).unsqueeze(0).repeat(n_seed, 1),
        "quality_weights": torch.ones(n_seed, seq),
        "valid_mask": torch.ones(n_seed, seq, dtype=torch.bool),
        "deg_pe_embs": torch.randn(n_seed, seq, d_pe).half(),
        "deg_clip_embs": torch.zeros(n_seed, seq, 0, dtype=torch.float16),
        "deg_pe_probs": torch.rand(n_seed, seq),
        "deg_clip_probs": torch.zeros(n_seed, seq, dtype=torch.float32),
    }
    seed_path = tmp_path / "prior_train.pt"
    torch.save(seed_payload, seed_path)

    samples = [
        {"sample_id": f"S_{i}", "tier": "Train_CelebDFv2", "method": "Celeb-real", "super_category": "Real", "is_fake": False, "split": "train"}
        for i in range(6)
    ]
    out_dir = tmp_path / "shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    seeded = seed_shards_from_features(
        seed_features_path=str(seed_path),
        samples=samples,
        output_dir=str(out_dir),
        num_workers=2,
        seq_len=seq,
        pe_only=True,
        with_degraded=True,
    )
    assert seeded == 4
    sh0 = torch.load(out_dir / "shard_0.pt", map_location="cpu", weights_only=False)
    sh1 = torch.load(out_dir / "shard_1.pt", map_location="cpu", weights_only=False)
    assert set(sh0["records"].keys()) == {"S_0", "S_2"}
    assert set(sh1["records"].keys()) == {"S_1", "S_3"}
    merged_records = {**sh0["records"], **sh1["records"]}
    stacked = _merge_shard_records(samples[:4], merged_records, seq_len=seq, d_pe=d_pe, d_clip=0, with_degraded=True)
    assert torch.allclose(stacked["pe_embs"].float(), seed_payload["pe_embs"].float())
    assert torch.allclose(stacked["deg_pe_embs"].float(), seed_payload["deg_pe_embs"].float())
    assert torch.equal(stacked["has_face"], seed_payload["has_face"])
