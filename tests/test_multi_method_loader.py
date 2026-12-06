"""
Unit tests for MultiMethodDatasetLoader (Celeb-DF++ and DF40 discovery, filtering,
deterministic sampling, and leakage-free splitting).
"""

import os
import pytest
from pipeline.data.multi_method_loader import MultiMethodDatasetLoader


def _touch(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"0")


def test_celebdf_pp_skips_legacy_and_samples_per_method(tmp_path):
    root = tmp_path / "Celeb-DF-PP"

    # Real subsets (kept in full)
    for i in range(6):
        _touch(str(root / "Celeb-real" / f"id{i}_0000.mp4"))
    for i in range(4):
        _touch(str(root / "YouTube-real" / f"{i:05d}.mp4"))

    # Legacy Celeb-DF v2 synthesis (must be skipped)
    for i in range(10):
        _touch(str(root / "Celeb-synthesis" / f"id{i % 6}_id{(i + 1) % 6}_{i:04d}.mp4"))
    for i in range(10):
        _touch(str(root / "FS" / "Celeb-DF" / f"id{i % 6}_id{(i + 2) % 6}_{i:04d}.mp4"))

    # New methods across FS, FR, TF
    methods = [
        ("FS", "SimSwap"),
        ("FR", "FaceVid2Vid"),
        ("TF", "SadTalker"),
    ]
    for sc, meth in methods:
        for i in range(12):
            _touch(str(root / sc / meth / f"id{i % 6}_id{(i + 1) % 6}_{i:04d}.mp4"))

    loader = MultiMethodDatasetLoader(str(root), dataset_type="celebdf_pp")

    # 10 reals + 3 * 12 = 36 fakes; legacy 20 skipped
    assert sum(1 for s in loader.samples if not s.is_fake) == 10
    assert sum(1 for s in loader.samples if s.is_fake) == 36
    assert sum(loader.skipped_counts.values()) == 20

    fake_methods = {s.method for s in loader.samples if s.is_fake}
    assert fake_methods == {"SimSwap", "FaceVid2Vid", "SadTalker"}

    # Sample 5 per method, keep all 10 reals
    sampled = loader.sample_dataset(fakes_per_method=5, max_reals=0, seed=42)
    assert sum(1 for s in sampled if not s.is_fake) == 10
    for _, meth in methods:
        assert sum(1 for s in sampled if s.method == meth) == 5

    # Verify deterministic identity-disjoint split for Celeb-DF IDs
    train_s, test_s = MultiMethodDatasetLoader.get_train_test_splits(sampled, train_ratio=0.70, seed=42)
    tr_shared = {s.target_id for s in train_s if s.has_shared_identity}
    te_shared = {s.target_id for s in test_s if s.has_shared_identity}
    assert tr_shared.isdisjoint(te_shared)
    assert len(train_s) + len(test_s) == len(sampled)


def test_df40_mixed_media_and_external_reals(tmp_path):
    df40_root = tmp_path / "DF40"
    real_ext = tmp_path / "CelebDFv2"

    # External real dir (contains both real and fake; only real should be imported)
    for i in range(5):
        _touch(str(real_ext / "Celeb-real" / f"id{i}_0000.mp4"))
    for i in range(5):
        _touch(str(real_ext / "Celeb-synthesis" / f"id{i}_id9_0000.mp4"))

    # DF40 FS: DeepfakeBench frame directories (cdf & ff domains)
    for vid_idx in range(6):
        for frame_idx in range(3):
            _touch(str(df40_root / "fsgan" / "cdf" / "frames" / f"id{vid_idx}_id0_0000" / f"{frame_idx:03d}.png"))

    # DF40 FR: raw .mp4 videos
    for vid_idx in range(6):
        _touch(str(df40_root / "FR" / "heygen" / "ff" / f"00{vid_idx}_099.mp4"))

    # DF40 EFS: flat independent AI images (each image must be a separate sample!)
    for img_idx in range(6):
        _touch(str(df40_root / "EFS" / "Midjourney" / f"mj_{img_idx:04d}.png"))

    loader = MultiMethodDatasetLoader(str(df40_root), dataset_type="df40", real_dirs=[str(real_ext)])

    # Check reals imported strictly without fake leakage from real_ext
    reals = [s for s in loader.samples if not s.is_fake]
    assert len(reals) == 5
    assert all(s.method == "Celeb-real" for s in reals)

    # Check FS frame-folders collapsed to 6 'frames' samples
    fsgan_samples = [s for s in loader.samples if s.method == "fsgan"]
    assert len(fsgan_samples) == 6
    assert all(s.media_type == "frames" and s.super_category == "FS" and len(s.frame_paths) == 3 for s in fsgan_samples)

    # Check FR videos
    heygen_samples = [s for s in loader.samples if s.method == "heygen"]
    assert len(heygen_samples) == 6
    assert all(s.media_type == "video" and s.super_category == "FR" for s in heygen_samples)

    # Check EFS flat images did NOT collapse into 1 video
    mj_samples = [s for s in loader.samples if s.method == "Midjourney"]
    assert len(mj_samples) == 6
    assert all(s.media_type == "image" and s.super_category == "EFS" for s in mj_samples)

    # Sample 4 fakes per method
    sampled = loader.sample_dataset(fakes_per_method=4, max_reals=0, sample_by="method", seed=123)
    assert len(sampled) == 5 + 4 * 3  # 5 reals + 4 * 3 methods
    assert len({s.sample_id for s in sampled}) == len(sampled)  # Zero ID collisions

    # Ensure Midjourney standalone images appear in both train and test splits
    tr, te = MultiMethodDatasetLoader.get_train_test_splits(sampled, train_ratio=0.70, seed=123)
    assert any(s.method == "Midjourney" for s in tr)
    assert any(s.method == "Midjourney" for s in te)


def test_samplevids_ai_and_real_folders(tmp_path):
    root = tmp_path / "samplevids_fyp"
    for i in range(4):
        _touch(str(root / "ai" / f"yt_ai_{i}.mp4"))
    for i in range(3):
        _touch(str(root / "real" / f"yt_real_{i}.mp4"))

    loader = MultiMethodDatasetLoader(str(root), dataset_type="auto")
    assert sum(1 for s in loader.samples if s.is_fake and s.method == "ai") == 4
    assert sum(1 for s in loader.samples if not s.is_fake and s.method == "real") == 3
