"""
Unit tests for Priority 2 (Compression-Robust Residual Probe) & Priority 3
(Temporal Consistency GRU Head), social-media degradation, leak-free training
manifest assembly, and strict BalAcc/RawAcc/AUROC evaluation (zero MCC).
"""

import os
import sys
import csv
import json
import numpy as np
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from pipeline.forensics.social_degradation import (
    sample_degradation_params,
    apply_social_media_degradation,
    apply_video_consistent_degradation,
)
from pipeline.forensics.stage1_heads import (
    NUM_TEMPORAL_CUES,
    prob_to_logit,
    compute_temporal_cues,
    find_optimal_youden_threshold,
    find_domain_balanced_youden_threshold,
)
from build_adapted_train_manifest import build_disjoint_train_val_records


def _assert_no_mcc(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert "mcc" not in str(k).lower(), f"Forbidden MCC key found: {k}"
            _assert_no_mcc(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_mcc(item)


def test_social_media_degradation_determinism_and_shape():
    rng = np.random.default_rng(7)
    crop = rng.integers(0, 255, size=(112, 112, 3), dtype=np.uint8)
    params = sample_degradation_params(np.random.default_rng(123), strength="medium")

    out1 = apply_social_media_degradation(crop, params=params)
    out2 = apply_social_media_degradation(crop, params=params)
    assert out1.shape == crop.shape
    assert out1.dtype == np.uint8
    assert np.array_equal(out1, out2)

    crops = [crop, crop.copy(), np.roll(crop, 3, axis=1)]
    deg_a = apply_video_consistent_degradation(crops, seed=999, strength="medium")
    deg_b = apply_video_consistent_degradation(crops, seed=999, strength="medium")
    assert len(deg_a) == 3
    for a, b in zip(deg_a, deg_b):
        assert a.shape == crop.shape and a.dtype == np.uint8
        assert np.array_equal(a, b)


def test_compute_temporal_cues_and_all_invalid_mask():
    rng = np.random.default_rng(11)
    T, D = 6, 16
    pe = rng.normal(size=(T, D)).astype(np.float32)
    cl = rng.normal(size=(T, D)).astype(np.float32)
    pe_p = np.array([0.1, 0.2, 0.8, 0.3, 0.7, 0.9], dtype=np.float32)
    cl_p = np.array([0.2, 0.3, 0.6, 0.4, 0.5, 0.8], dtype=np.float32)
    bboxes = np.tile(np.array([[0.5, 0.5, 0.3, 0.4]], dtype=np.float32), (T, 1))
    ts = np.arange(T, dtype=np.float32) * 0.5
    qw = np.ones((T,), dtype=np.float32) * 0.8
    mask = np.array([True, False, True, True, False, True], dtype=bool)

    cues, d_pe, d_cl = compute_temporal_cues(pe, cl, pe_p, cl_p, bboxes, ts, qw, mask)
    assert cues.shape == (T, NUM_TEMPORAL_CUES)
    assert d_pe.shape == (T, D)
    assert d_cl.shape == (T, D)
    # Invalid slots must be strictly zero
    assert np.all(cues[1] == 0.0)
    assert np.all(cues[4] == 0.0)
    assert np.all(d_pe[1] == 0.0)
    # First valid frame (idx=0) has zero delta, non-zero logit & quality
    assert cues[0, 0] == 0.0
    assert cues[0, 10] == pytest.approx(0.8)
    # Frame idx=2 compares against prev valid frame idx=0 (dt = 1.0 -> 1.0/2.0 = 0.5)
    assert cues[2, 9] == pytest.approx(0.5)
    assert cues[2, 0] > 0.0

    # All-invalid mask yields finite all-zero outputs
    cues0, d_pe0, d_cl0 = compute_temporal_cues(pe, cl, pe_p, cl_p, bboxes, ts, qw, np.zeros((T,), dtype=bool))
    assert np.all(cues0 == 0.0) and np.all(d_pe0 == 0.0) and np.all(d_cl0 == 0.0)


def test_build_disjoint_train_val_manifest_zero_leakage(tmp_path):
    # Create synthetic Celeb-DF v2 structure
    v2_root = tmp_path / "celeb-df-v2"
    for sub, names in [
        ("Celeb-real", ["id0_0000.mp4", "id0_0001.mp4", "id1_0000.mp4", "id2_0000.mp4", "id3_0000.mp4", "id4_0000.mp4", "id10_0000.mp4"]),
        ("YouTube-real", ["00001.mp4", "00002.mp4", "00003.mp4", "00004.mp4", "00005.mp4"]),
        ("Celeb-synthesis", ["id0_id1_0000.mp4", "id1_id0_0000.mp4", "id2_id3_0000.mp4", "id3_id4_0000.mp4", "id10_id0_0000.mp4"]),
    ]:
        d = v2_root / sub
        d.mkdir(parents=True, exist_ok=True)
        for fn in names:
            (d / fn).write_bytes(b"fake_mp4")

    # Create synthetic Celeb-DF++ structure (with one fake filename matching test manifest)
    pp_root = tmp_path / "celebdf_pp"
    for meth, names in [
        ("SadTalker", ["sadtalk_test.mp4", "sadtalk_tr1.mp4", "sadtalk_tr2.mp4", "sadtalk_tr3.mp4", "sadtalk_tr4.mp4"]),
        ("LivePortrait", ["lp_test.mp4", "lp_tr1.mp4", "lp_tr2.mp4", "lp_tr3.mp4", "lp_tr4.mp4"]),
    ]:
        d = pp_root / "Celeb-synthesis" / meth
        d.mkdir(parents=True, exist_ok=True)
        for fn in names:
            (d / fn).write_bytes(b"fake_mp4")

    test_manifest = {
        "samples": [
            {"sample_id": "T1::Celeb-real/id10_0000", "tier": "Tier1_CelebDFv2", "method": "Celeb-real", "super_category": "Real", "is_fake": False, "path": str(v2_root / "Celeb-real" / "id10_0000.mp4")},
            {"sample_id": "T2::SadTalker/sadtalk_test", "tier": "Tier2_CelebDFpp", "method": "SadTalker", "super_category": "TF", "is_fake": True, "path": str(pp_root / "Celeb-synthesis" / "SadTalker" / "sadtalk_test.mp4")},
            {"sample_id": "T4::WildYT_AI::yt1.mp4", "tier": "Tier4_WildYT", "method": "WildYT_AI", "super_category": "Wild_YT", "is_fake": True, "path": "/tmp/yt1.mp4"},
        ]
    }
    tm_path = tmp_path / "master_manifest.json"
    tm_path.write_text(json.dumps(test_manifest), encoding="utf-8")

    records, stats = build_disjoint_train_val_records(
        test_manifest_path=str(tm_path),
        celebdf_v2_dir=str(v2_root),
        celebdf_pp_dir=str(pp_root),
        celeb_pp_per_method=4,
        skip_civicbench=True,
        val_ratio=0.25,
        seed=42,
    )
    assert stats["total"] > 0
    basenames = {os.path.basename(r["path"]).lower() for r in records}
    assert "id10_0000.mp4" not in basenames
    assert "id10_id0_0000.mp4" not in basenames
    assert "sadtalk_test.mp4" not in basenames
    assert all(r["tier"] not in {"Tier4_WildYT", "Tier3B_AIGVDBench"} for r in records)
    assert all(r["split"] in {"train", "val"} for r in records)


def test_youden_threshold_no_mcc():
    y_true = [0, 0, 0, 0, 1, 1, 1, 1]
    y_probs = [0.1, 0.2, 0.25, 0.4, 0.65, 0.75, 0.85, 0.95]
    t, summary = find_optimal_youden_threshold(y_true, y_probs)
    assert 0.40 <= t <= 0.65
    assert summary["bal_acc"] == 1.0
    assert summary["roc_auc"] == 1.0
    _assert_no_mcc(summary)


def test_domain_balanced_youden_protects_smaller_real_domain():
    # 10 low-score CivicBench-Real + 2 higher-score Celeb-real vs 6 Fakes:
    # macro-domain Youden protects Celeb-real specificity equally against CivicBench-Real
    y_true = [0] * 10 + [0] * 2 + [1] * 6
    y_probs = [0.05] * 10 + [0.42, 0.44] + [0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    groups = ["CivicBench-Real"] * 10 + ["Celeb-real"] * 2 + ["FR"] * 6
    t, summary = find_domain_balanced_youden_threshold(y_true, y_probs, groups)
    assert 0.44 < t < 0.60
    assert summary["macro_tpr"] == 1.0
    assert summary["macro_tnr"] == 1.0
    _assert_no_mcc(summary)


def test_p2_p3_heads_torch_and_end_to_end_eval(tmp_path):
    torch = pytest.importorskip("torch")
    from pipeline.forensics.stage1_heads import (
        CompressionRobustProbe,
        TemporalConsistencyHead,
        compute_masked_emb_deltas_torch,
        twin_view_consistency_loss,
        save_head_checkpoint,
        load_head_checkpoint,
    )
    from train_and_eval_adapted_stage1 import train_stage1_heads, evaluate_adapted_models

    torch.manual_seed(42)
    B, T, D = 4, 8, 32
    embs = torch.randn(B, T, D)
    priors = torch.randn(B, T, 2)
    qw = torch.rand(B, T).clamp(min=0.1)
    vm = torch.ones(B, T, dtype=torch.bool)
    # Last row has 0 valid faces (no-face safety test)
    vm[-1, :] = False

    # Verify PyTorch delta helper matches compute_temporal_cues exactly
    deltas_t = compute_masked_emb_deltas_torch(embs, vm).numpy()
    _, d_pe_np, _ = compute_temporal_cues(
        embs[0].numpy(), embs[0].numpy(),
        np.full((T,), 0.5), np.full((T,), 0.5),
        np.zeros((T, 4)), np.arange(T, dtype=np.float32),
        qw[0].numpy(), vm[0].numpy(),
    )
    assert np.allclose(deltas_t[0], d_pe_np, atol=1e-5)

    p2 = CompressionRobustProbe(input_dim=D, num_prior_logits=2, hidden_dim=16)
    out_p2 = p2(embs, priors, qw, vm)
    assert out_p2.shape == (B,)
    assert float(out_p2[-1].item()) == pytest.approx(-10.0)
    assert not torch.isnan(out_p2).any()

    cues = torch.randn(B, T, NUM_TEMPORAL_CUES)
    p3 = TemporalConsistencyHead(emb_dim=D, cue_dim=NUM_TEMPORAL_CUES, num_prior_logits=2, d_model=32)
    out_p3 = p3(embs, torch.from_numpy(deltas_t), cues, priors, qw, vm)
    assert out_p3.shape == (B,)
    assert float(out_p3[-1].item()) == pytest.approx(-10.0)

    loss = twin_view_consistency_loss(out_p3[:3], out_p3[:3] * 0.95, torch.tensor([0.0, 1.0, 1.0]))
    loss.backward()
    assert loss.item() > 0.0

    ckpt = tmp_path / "p3.pt"
    p3.eval()
    with torch.no_grad():
        out_p3_eval = p3(embs, torch.from_numpy(deltas_t), cues, priors, qw, vm)
    save_head_checkpoint(str(ckpt), p3, {"arch": "TemporalConsistencyHead", "emb_dim": D, "cue_dim": NUM_TEMPORAL_CUES, "num_prior_logits": 2, "d_model": 32, "dropout": 0.25})
    reloaded, meta = load_head_checkpoint(str(ckpt), device="cpu")
    assert meta["arch"] == "TemporalConsistencyHead"
    with torch.no_grad():
        assert torch.allclose(reloaded(embs, torch.from_numpy(deltas_t), cues, priors, qw, vm), out_p3_eval, atol=1e-5)

    # Synthetic end-to-end training & 2-stage cascade eval
    def _make_feats(n_samples: int, with_splits: bool, with_deg: bool):
        rng = np.random.default_rng(42 if with_splits else 99)
        d_half = 16
        seq = 6
        is_f = torch.tensor([i % 2 == 1 for i in range(n_samples)], dtype=torch.bool)
        pe_e = torch.randn(n_samples, seq, d_half)
        cl_e = torch.randn(n_samples, seq, d_half)
        # Inject separable forensic signal
        for i in range(n_samples):
            if is_f[i]:
                pe_e[i, :, 0] += 2.0
                cl_e[i, :, 0] += 1.5
            else:
                pe_e[i, :, 0] -= 2.0
                cl_e[i, :, 0] -= 1.5

        pe_p = torch.sigmoid(pe_e[:, :, 0] * 0.8)
        cl_p = torch.sigmoid(cl_e[:, :, 0] * 0.8)
        has_f = torch.ones(n_samples, dtype=torch.bool)
        has_f[-1] = False  # Test no-face escalation handling in Tier 3B
        vm_f = torch.ones(n_samples, seq, dtype=torch.bool)
        vm_f[-1] = False

        tiers = []
        methods = []
        cats = []
        splits = []
        sids = []
        for i in range(n_samples):
            sids.append(f"S_{i}")
            if not with_splits and i == n_samples - 1:
                tiers.append("Tier3B_AIGVDBench")
                methods.append("AIGVDBench_Sora")
                cats.append("T2V_Commercial")
            elif not with_splits and i % 4 == 0:
                tiers.append("Tier4_WildYT")
                methods.append("WildYT_AI" if is_f[i] else "WildYT_Real")
                cats.append("Wild_YT" if is_f[i] else "Real")
            else:
                tiers.append("Tier1_CelebDFv2" if not is_f[i] else "Tier2_CelebDFpp")
                methods.append("Celeb-real" if not is_f[i] else "SadTalker")
                cats.append("Real" if not is_f[i] else "TF")
            splits.append(("val" if i % 5 == 0 else "train") if with_splits else "test")

        out = {
            "seq_len": seq,
            "d_pe": d_half,
            "d_clip": d_half,
            "with_degraded_view": with_deg,
            "sample_id": sids,
            "tier": tiers,
            "source_dataset": ["Synthetic"] * n_samples,
            "method": methods,
            "super_category": cats,
            "split": splits,
            "is_fake": is_f,
            "has_face": has_f,
            "pe_embs": pe_e.half(),
            "clip_embs": cl_e.half(),
            "pe_probs": pe_p.float(),
            "clip_probs": cl_p.float(),
            "bboxes": torch.zeros(n_samples, seq, 4),
            "timestamps": torch.arange(seq, dtype=torch.float32).unsqueeze(0).repeat(n_samples, 1),
            "quality_weights": torch.ones(n_samples, seq),
            "valid_mask": vm_f,
        }
        if with_deg:
            out["deg_pe_embs"] = (pe_e + 0.1 * torch.randn_like(pe_e)).half()
            out["deg_clip_embs"] = (cl_e + 0.1 * torch.randn_like(cl_e)).half()
            out["deg_pe_probs"] = torch.clamp(pe_p + 0.05, 0.01, 0.99)
            out["deg_clip_probs"] = torch.clamp(cl_p + 0.05, 0.01, 0.99)
        return out

    tr_f = _make_feats(24, with_splits=True, with_deg=True)
    te_f = _make_feats(16, with_splits=False, with_deg=False)
    s2_cache = {
        "S_15": {"sample_id": "S_15", "p_skyra": 0.95, "skyra_verdict": "Fake", "artifacts": []},
        "S_0": {"sample_id": "S_0", "p_skyra": 0.05, "skyra_verdict": "Real", "artifacts": []},
    }
    out_dir = tmp_path / "eval_out"
    trained = train_stage1_heads(tr_f, output_dir=str(out_dir), epochs=3, batch_size=8, device="cpu")
    res = evaluate_adapted_models(te_f, trained, s2_cache, output_dir=str(out_dir), batch_size=8, device="cpu")

    assert "Cascade :: P3_Temporal_PE -> Skyra" in res["overall"]
    assert "Cascade :: P3_Temporal_Dual -> Skyra" in res["overall"]
    assert res["overall"]["Cascade :: P3_Temporal_PE -> Skyra"]["bal_acc"] >= 0.70
    assert res["overall"]["Cascade :: P3_Temporal_Dual -> Skyra"]["bal_acc"] >= 0.70
    assert (out_dir / "p3_temporal_pe.pt").exists()
    assert (out_dir / "adapted_cascade_results.json").exists()
    assert (out_dir / "adapted_per_method_metrics.csv").exists()
    _assert_no_mcc(res)
    with open(out_dir / "adapted_per_method_metrics.csv", "r", encoding="utf-8") as cf:
        headers = next(csv.reader(cf))
        assert all("mcc" not in h.lower() for h in headers)


def test_adapted_kaggle_notebook_valid_json():
    nb_path = os.path.join(REPO_ROOT, "notebooks", "kaggle_adapted_stage1_p2_p3.ipynb")
    assert os.path.exists(nb_path)
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    assert len(nb["cells"]) >= 6
    full_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "build_adapted_train_manifest.py" in full_src
    assert "extract_stage1_features.py" in full_src
    assert "train_and_eval_adapted_stage1.py" in full_src
    assert "--with-degraded-view" in full_src
    assert "stage1_features_cache.zip" in full_src
