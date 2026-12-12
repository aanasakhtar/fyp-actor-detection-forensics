"""
Controlled 4-Tier Master Benchmark Dataset Assembler.

Assembles a leak-free, deterministic, multi-tier dataset manifest combining:
  - Tier 1 (Classic Face-Swap): Celeb-DF v2 (strictly Held-Out 30% identity split)
  - Tier 2 (21 Facial Manipulation Methods): Celeb-DF++ (FS / FR / TF, skipping legacy Celeb-DF v2)
  - Tier 3A (2025-2026 Frontier Open Human T2V + Real YouTube/Broadcast): CivicBench (8 models + Real)
  - Tier 3B (Commercial Closed-Source T2V): AIGVDBench (Sora, Kling, Gen3, Luma, Vidu via remotezip)
  - Tier 4 (In-the-Wild Social Media Shorts): samplevids_fyp (Real + AI YouTube Shorts)
"""

import os
import sys
import json
import glob
import time
import random
import shutil
import argparse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Set, Tuple

src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from pipeline.data.multi_method_loader import (
    MultiMethodDatasetLoader,
    MultiMethodSample,
    VIDEO_EXTS,
)
from pipeline.utils.logging import get_logger

logger = get_logger("build_master_dataset")

PRESETS: Dict[str, Dict[str, int]] = {
    "smoke": {
        "tier1_fakes": 10,
        "tier1_celeb_real": 10,
        "tier1_yt_real": 10,
        "tier2_per_method": 2,
        "tier3a_per_model": 2,
        "tier3a_reals": 10,
        "tier3b_per_model": 2,
        "tier4_max": 20,
    },
    "1x": {
        "tier1_fakes": 50,
        "tier1_celeb_real": 50,
        "tier1_yt_real": 50,
        "tier2_per_method": 10,
        "tier3a_per_model": 15,
        "tier3a_reals": 120,
        "tier3b_per_model": 15,
        "tier4_max": 0,  # 0 = all 83
    },
    "3x": {
        "tier1_fakes": 150,
        "tier1_celeb_real": 180,
        "tier1_yt_real": 120,
        "tier2_per_method": 30,
        "tier3a_per_model": 45,
        "tier3a_reals": 360,
        "tier3b_per_model": 45,
        "tier4_max": 0,  # 0 = all 83
    },
    "100_per_tech": {
        "tier1_fakes": 150,
        "tier1_celeb_real": 180,
        "tier1_yt_real": 90,
        "tier2_per_method": 100,
        "tier3a_per_model": 100,
        "tier3a_reals": 500,
        "tier3b_per_model": 100,
        "tier4_max": 0,
    },
}

CIVICBENCH_MODELS: List[Tuple[str, str]] = [
    ("wan22_5b", "CivicBench_Wan2.2-5B"),
    ("wan21_1b", "CivicBench_Wan2.1-1.3B"),
    ("hunyuan15", "CivicBench_HunyuanVideo-1.5"),
    ("cogx15", "CivicBench_CogVideoX1.5"),
    ("ltx", "CivicBench_LTX-Video"),
    ("mochi43", "CivicBench_Mochi1"),
    ("sana_video", "CivicBench_SANA-Video"),
    ("kandinsky5", "CivicBench_Kandinsky5"),
]

AIGVDBENCH_COMMERCIAL_ARCHIVES: Dict[str, Tuple[str, str]] = {
    "AIGVDBench_Sora": (
        "https://huggingface.co/datasets/AIGVDBench/AIGVDBench/resolve/main/AIGVDBench/ClosedSource/Sora.zip",
        "Sora",
    ),
    "AIGVDBench_Kling": (
        "https://huggingface.co/datasets/AIGVDBench/AIGVDBench/resolve/main/AIGVDBench/ClosedSource/kling.zip",
        "Kling",
    ),
    "AIGVDBench_Gen3": (
        "https://huggingface.co/datasets/AIGVDBench/AIGVDBench/resolve/main/AIGVDBench/ClosedSource/Gen3.zip",
        "Gen3",
    ),
    "AIGVDBench_Luma": (
        "https://huggingface.co/datasets/AIGVDBench/AIGVDBench/resolve/main/AIGVDBench/ClosedSource/Luma.zip",
        "Luma",
    ),
    "AIGVDBench_Vidu": (
        "https://huggingface.co/datasets/AIGVDBench/AIGVDBench/resolve/main/AIGVDBench/ClosedSource/vidu.zip",
        "Vidu",
    ),
}

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36"


def filter_zip_video_members(namelist: List[str]) -> List[str]:
    """Filter zip archive entries to valid non-hidden video files, sorted deterministically."""
    valid: List[str] = []
    for name in namelist:
        if not name or name.endswith("/"):
            continue
        norm = name.replace("\\", "/")
        parts = [p for p in norm.split("/") if p]
        if any(p == "__MACOSX" or p.startswith(".") for p in parts):
            continue
        base = parts[-1] if parts else ""
        if base.startswith("._"):
            continue
        ext = os.path.splitext(base)[1].lower()
        if ext in VIDEO_EXTS:
            valid.append(name)
    return sorted(valid)


def _auto_discover_path(path_arg: str, keywords: List[str]) -> str:
    """Resolve explicit path or recursively scan /kaggle/input matching directory markers."""
    if path_arg and path_arg.lower() != "auto":
        return path_arg

    search_roots = ["/kaggle/input", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))]
    for root in search_roots:
        if not os.path.exists(root):
            continue
        # Walk up to depth 4 for matching folders
        for cur_root, dirs, _ in os.walk(root):
            rel = os.path.relpath(cur_root, root)
            depth = 0 if rel == "." else rel.count(os.sep) + 1
            if depth > 4:
                dirs[:] = []
                continue
            base = os.path.basename(cur_root).lower()
            dir_lows = {d.lower() for d in dirs}
            if any(k in base for k in keywords) and (
                "celeb-real" in dir_lows or "real" in dir_lows or "celeb-synthesis" in dir_lows
            ):
                logger.info(f"Auto-discovered directory: {cur_root}")
                return cur_root
            if any(k == base for k in keywords) and len(dirs) >= 2:
                logger.info(f"Auto-discovered directory: {cur_root}")
                return cur_root
    return "" if path_arg.lower() == "auto" else path_arg


def _fetch_json_with_retry(url: str, retries: int = 4, timeout: int = 30) -> Any:
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch HF API URL '{url}': {last_err}")


def _download_file_atomic(url: str, dst_path: str, retries: int = 4, timeout: int = 60) -> str:
    """Download URL to dst_path atomically, skipping if already valid (>1 KB)."""
    if os.path.exists(dst_path) and os.path.getsize(dst_path) > 1024:
        return dst_path

    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    part_path = dst_path + ".part"
    last_err: Optional[Exception] = None

    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(part_path, "wb") as out_f:
                shutil.copyfileobj(resp, out_f, length=128 * 1024)
            if os.path.exists(part_path) and os.path.getsize(part_path) > 1024:
                os.replace(part_path, dst_path)
                return dst_path
        except Exception as e:
            last_err = e
            if os.path.exists(part_path):
                try:
                    os.remove(part_path)
                except OSError:
                    pass
            time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"Failed downloading '{url}' -> '{dst_path}': {last_err}")


def _sample_deterministic(items: List[Any], count: int, seed: int) -> List[Any]:
    if count <= 0 or len(items) <= count:
        return list(items)
    rng = random.Random(seed)
    chosen_idx = sorted(rng.sample(range(len(items)), count))
    return [items[i] for i in chosen_idx]


def select_superset_items(
    all_items: List[Any],
    key_fn,
    prior_keys: Optional[Set[str]],
    target_count: int,
    seed: int,
) -> List[Any]:
    """
    Preserve all items whose key is in `prior_keys` first (to enable 100% cache reuse
    from a smaller benchmark manifest), then top up deterministically to `target_count`.
    """
    if target_count <= 0 or len(all_items) <= target_count:
        return list(all_items)
    if not prior_keys:
        return _sample_deterministic(all_items, target_count, seed)

    kept = sorted([it for it in all_items if key_fn(it) in prior_keys], key=key_fn)
    if len(kept) >= target_count:
        return kept[:target_count]

    kept_set = {key_fn(it) for it in kept}
    remaining = [it for it in all_items if key_fn(it) not in kept_set]
    need = target_count - len(kept)
    extra = _sample_deterministic(remaining, need, seed + 1000)
    return kept + extra


def _load_prior_basenames_by_method(extend_manifest_path: str) -> Dict[str, Set[str]]:
    """Load lowercased basenames per method (and '__all__' per tier) from a prior manifest."""
    mapping: Dict[str, Set[str]] = {}
    if not extend_manifest_path or not os.path.exists(extend_manifest_path):
        return mapping
    with open(extend_manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples = data.get("samples", data) if isinstance(data, dict) else data
    for s in samples:
        meth = str(s.get("method", ""))
        bn = os.path.basename(str(s.get("path", "")).replace("\\", "/")).lower()
        if meth and bn:
            mapping.setdefault(meth, set()).add(bn)
    return mapping


def collect_tier1_celebdf_v2(
    celebdf_v2_dir: str,
    n_fakes: int,
    n_celeb_real: int,
    n_yt_real: int,
    seed: int = 42,
    prior_by_method: Optional[Dict[str, Set[str]]] = None,
) -> Tuple[List[Dict[str, Any]], Set[str], Set[str]]:
    """
    Sample Tier 1 (Celeb-DF v2) strictly from the 30% Held-Out Identity Split
    so frozen Train calibration thresholds (PE 0.903 / CLIP 0.866) remain leak-free.
    """
    if not celebdf_v2_dir or not os.path.exists(celebdf_v2_dir):
        logger.warning(f"[Tier 1] Celeb-DF v2 dir not found: '{celebdf_v2_dir}'. Skipping Tier 1.")
        return [], set(), set()

    loader = MultiMethodDatasetLoader(celebdf_v2_dir, dataset_type="auto")
    all_samples = loader.samples
    train_s, test_s = loader.get_train_test_splits(all_samples, train_ratio=0.70, seed=42)
    train_basenames = {os.path.basename(s.path).lower() for s in train_s}

    test_celeb_real = sorted([s for s in test_s if (not s.is_fake) and "celeb" in s.method.lower()], key=lambda x: x.path)
    test_yt_real = sorted([s for s in test_s if (not s.is_fake) and "youtube" in s.method.lower()], key=lambda x: x.path)
    test_fakes = sorted([s for s in test_s if s.is_fake], key=lambda x: x.path)

    p_map = prior_by_method or {}
    picked_celeb_real = select_superset_items(
        test_celeb_real,
        key_fn=lambda s: os.path.basename(s.path).lower(),
        prior_keys=p_map.get("Celeb-real"),
        target_count=n_celeb_real,
        seed=seed + 101,
    )
    picked_yt_real = select_superset_items(
        test_yt_real,
        key_fn=lambda s: os.path.basename(s.path).lower(),
        prior_keys=p_map.get("YouTube-real"),
        target_count=n_yt_real,
        seed=seed + 102,
    )
    picked_fakes = select_superset_items(
        test_fakes,
        key_fn=lambda s: os.path.basename(s.path).lower(),
        prior_keys=p_map.get("Celeb-synthesis"),
        target_count=n_fakes,
        seed=seed + 103,
    )

    out: List[Dict[str, Any]] = []
    used_real_basenames: Set[str] = set()
    for s in picked_celeb_real + picked_yt_real + picked_fakes:
        if not s.is_fake:
            used_real_basenames.add(os.path.basename(s.path).lower())
        out.append({
            "sample_id": f"T1::{s.sample_id}",
            "tier": "Tier1_CelebDFv2",
            "source_dataset": "Celeb-DF v2",
            "method": s.method,
            "super_category": s.super_category,
            "is_fake": bool(s.is_fake),
            "path": s.path,
            "media_type": s.media_type,
        })

    logger.info(
        f"[Tier 1] Selected {len(picked_fakes)} Celeb-synthesis + "
        f"{len(picked_celeb_real)} Celeb-real + {len(picked_yt_real)} YouTube-real (Held-Out Test)."
    )
    return out, train_basenames, used_real_basenames


def collect_tier2_celebdf_pp(
    celebdf_pp_dir: str,
    fakes_per_method: int,
    exclude_real_basenames: Set[str],
    seed: int = 42,
    prior_by_method: Optional[Dict[str, Set[str]]] = None,
) -> List[Dict[str, Any]]:
    """Collect controlled samples across all 21 Celeb-DF++ manipulation methods."""
    if not celebdf_pp_dir or not os.path.exists(celebdf_pp_dir):
        logger.warning(f"[Tier 2] Celeb-DF++ dir not found: '{celebdf_pp_dir}'. Skipping Tier 2.")
        return []

    loader = MultiMethodDatasetLoader(celebdf_pp_dir, dataset_type="celebdf_pp")
    by_method: Dict[str, List[MultiMethodSample]] = {}
    extra_reals: List[MultiMethodSample] = []

    for s in loader.samples:
        if s.is_fake:
            by_method.setdefault(s.method, []).append(s)
        else:
            bname = os.path.basename(s.path).lower()
            if bname not in exclude_real_basenames:
                extra_reals.append(s)

    p_map = prior_by_method or {}
    out: List[Dict[str, Any]] = []
    for m_idx, (method, items) in enumerate(sorted(by_method.items())):
        items_sorted = sorted(items, key=lambda x: x.path)
        picked = select_superset_items(
            items_sorted,
            key_fn=lambda s: os.path.basename(s.path).lower(),
            prior_keys=p_map.get(method),
            target_count=fakes_per_method,
            seed=seed + 200 + m_idx,
        )
        for s in picked:
            out.append({
                "sample_id": f"T2::{s.sample_id}",
                "tier": "Tier2_CelebDFpp",
                "source_dataset": "Celeb-DF++",
                "method": s.method,
                "super_category": s.super_category,
                "is_fake": True,
                "path": s.path,
                "media_type": s.media_type,
            })

    # Include deduplicated reals only if Tier 1 had none
    if not exclude_real_basenames and extra_reals:
        picked_reals = _sample_deterministic(sorted(extra_reals, key=lambda x: x.path), 120, seed + 299)
        for s in picked_reals:
            out.append({
                "sample_id": f"T2::{s.sample_id}",
                "tier": "Tier2_CelebDFpp",
                "source_dataset": "Celeb-DF++",
                "method": s.method,
                "super_category": "Real",
                "is_fake": False,
                "path": s.path,
                "media_type": s.media_type,
            })

    logger.info(
        f"[Tier 2] Selected {sum(1 for r in out if r['is_fake'])} fakes across {len(by_method)} methods "
        f"+ {sum(1 for r in out if not r['is_fake'])} unique reals."
    )
    return out


def download_civicbench_subset(
    download_dir: str,
    fakes_per_model: int,
    n_reals: int,
    seed: int = 42,
    max_workers: int = 8,
    prior_by_method: Optional[Dict[str, Set[str]]] = None,
) -> List[Dict[str, Any]]:
    """
    Download balanced controlled subset from kurbanintelligencelab/CivicBench (public/ungated)
    containing human-centric Real YouTube/broadcast footage and 8 2025/2026 T2V generators.
    """
    api_base = "https://huggingface.co/api/datasets/kurbanintelligencelab/CivicBench/tree/main"
    raw_base = "https://huggingface.co/datasets/kurbanintelligencelab/CivicBench/resolve/main"
    cb_root = os.path.join(download_dir, "civicbench")
    os.makedirs(cb_root, exist_ok=True)

    download_tasks: List[Tuple[str, str, Dict[str, Any]]] = []

    p_map = prior_by_method or {}
    # 1. Real public-figure speech/YouTube clips
    if n_reals > 0:
        real_tree = _fetch_json_with_retry(f"{api_base}/videos/real?limit=1000")
        real_files = sorted([x["path"] for x in real_tree if x.get("type") == "file" and x["path"].lower().endswith(".mp4")])
        yt_first = [p for p in real_files if "/ia_yt_" in p]
        non_yt = [p for p in real_files if "/ia_yt_" not in p]
        prior_real = p_map.get("CivicBench-Real", set())
        pool_real = yt_first if len(yt_first) >= n_reals else (yt_first + non_yt)
        picked_reals = select_superset_items(
            pool_real,
            key_fn=lambda p: os.path.basename(p).lower(),
            prior_keys=prior_real,
            target_count=n_reals,
            seed=seed + 300,
        )
        for rel_p in picked_reals:
            local_p = os.path.join(cb_root, "real", os.path.basename(rel_p))
            download_tasks.append((
                f"{raw_base}/{rel_p}",
                local_p,
                {
                    "sample_id": f"T3A::CivicBench-Real::{os.path.basename(rel_p)}",
                    "tier": "Tier3A_CivicBench",
                    "source_dataset": "CivicBench",
                    "method": "CivicBench-Real",
                    "super_category": "Real",
                    "is_fake": False,
                    "path": local_p,
                    "media_type": "video",
                },
            ))

    # 2. 8 Frontier Open T2V/TI2V Models
    for m_idx, (folder, display_name) in enumerate(CIVICBENCH_MODELS):
        if fakes_per_model <= 0:
            continue
        gen_tree = _fetch_json_with_retry(f"{api_base}/videos/generated/{folder}?limit=1000")
        gen_files = sorted([x["path"] for x in gen_tree if x.get("type") == "file" and x["path"].lower().endswith(".mp4")])
        picked_gen = select_superset_items(
            gen_files,
            key_fn=lambda p: os.path.basename(p).lower(),
            prior_keys=p_map.get(display_name),
            target_count=fakes_per_model,
            seed=seed + 310 + m_idx,
        )
        for rel_p in picked_gen:
            local_p = os.path.join(cb_root, "generated", folder, os.path.basename(rel_p))
            download_tasks.append((
                f"{raw_base}/{rel_p}",
                local_p,
                {
                    "sample_id": f"T3A::{display_name}::{os.path.basename(rel_p)}",
                    "tier": "Tier3A_CivicBench",
                    "source_dataset": "CivicBench",
                    "method": display_name,
                    "super_category": "T2V_Open",
                    "is_fake": True,
                    "path": local_p,
                    "media_type": "video",
                },
            ))

    logger.info(f"[Tier 3A] Downloading/verifying {len(download_tasks)} CivicBench clips (workers={max_workers})...")
    completed: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        fut_map = {pool.submit(_download_file_atomic, url, dst): meta for url, dst, meta in download_tasks}
        for i, fut in enumerate(as_completed(fut_map), start=1):
            meta = fut_map[fut]
            try:
                fut.result()
                completed.append(meta)
            except Exception as e:
                logger.warning(f"[Tier 3A] Skipped failed clip {meta['sample_id']}: {e}")
            if i % 100 == 0 or i == len(download_tasks):
                logger.info(f"[Tier 3A] Progress: {i}/{len(download_tasks)} clips ready.")

    completed.sort(key=lambda r: r["sample_id"])
    return completed


def download_aigvdbench_subset(
    download_dir: str,
    fakes_per_model: int,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Selectively extract controlled commercial T2V videos (Sora, Kling, Gen-3, Luma, Vidu)
    from AIGVDBench/ClosedSource using HTTP Range requests via remotezip (~no bulk zip download).
    """
    if fakes_per_model <= 0:
        return []

    import requests
    from remotezip import RemoteZip

    ag_root = os.path.join(download_dir, "aigvdbench")
    os.makedirs(ag_root, exist_ok=True)
    results: List[Dict[str, Any]] = []

    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})

    for m_idx, (display_name, (zip_url, sub_dir)) in enumerate(AIGVDBENCH_COMMERCIAL_ARCHIVES.items()):
        out_sub = os.path.join(ag_root, sub_dir)
        os.makedirs(out_sub, exist_ok=True)

        # Reuse cached extracts if target already satisfied locally
        existing = sorted([
            os.path.join(out_sub, fn)
            for fn in os.listdir(out_sub)
            if os.path.splitext(fn)[1].lower() in VIDEO_EXTS and os.path.getsize(os.path.join(out_sub, fn)) > 1024
        ])
        if len(existing) >= fakes_per_model:
            for p in existing[:fakes_per_model]:
                results.append({
                    "sample_id": f"T3B::{display_name}::{os.path.basename(p)}",
                    "tier": "Tier3B_AIGVDBench",
                    "source_dataset": "AIGVDBench",
                    "method": display_name,
                    "super_category": "T2V_Commercial",
                    "is_fake": True,
                    "path": p,
                    "media_type": "video",
                })
            logger.info(f"[Tier 3B] Cached {fakes_per_model} {display_name} videos in {out_sub}.")
            continue

        logger.info(f"[Tier 3B] Streaming index for {display_name} via remotezip...")
        try:
            with RemoteZip(zip_url, session=sess) as rz:
                candidates = filter_zip_video_members(rz.namelist())
                rng = random.Random(seed + 400 + m_idx)
                rng.shuffle(candidates)

                extracted = 0
                for cand in candidates:
                    if extracted >= fakes_per_model:
                        break
                    base = os.path.basename(cand.replace("\\", "/"))
                    dst_p = os.path.join(out_sub, f"{extracted:03d}_{base}")
                    part_p = dst_p + ".part"
                    if os.path.exists(dst_p) and os.path.getsize(dst_p) > 1024:
                        results.append({
                            "sample_id": f"T3B::{display_name}::{os.path.basename(dst_p)}",
                            "tier": "Tier3B_AIGVDBench",
                            "source_dataset": "AIGVDBench",
                            "method": display_name,
                            "super_category": "T2V_Commercial",
                            "is_fake": True,
                            "path": dst_p,
                            "media_type": "video",
                        })
                        extracted += 1
                        continue

                    ok = False
                    for attempt in range(3):
                        try:
                            with rz.open(cand) as src_f, open(part_p, "wb") as dst_f:
                                shutil.copyfileobj(src_f, dst_f, length=128 * 1024)
                            if os.path.exists(part_p) and os.path.getsize(part_p) > 1024:
                                os.replace(part_p, dst_p)
                                ok = True
                                break
                        except Exception:
                            if os.path.exists(part_p):
                                try:
                                    os.remove(part_p)
                                except OSError:
                                    pass
                            time.sleep(1.0 * (attempt + 1))

                    if ok:
                        results.append({
                            "sample_id": f"T3B::{display_name}::{os.path.basename(dst_p)}",
                            "tier": "Tier3B_AIGVDBench",
                            "source_dataset": "AIGVDBench",
                            "method": display_name,
                            "super_category": "T2V_Commercial",
                            "is_fake": True,
                            "path": dst_p,
                            "media_type": "video",
                        })
                        extracted += 1
                logger.info(f"[Tier 3B] Extracted {extracted}/{fakes_per_model} {display_name} videos.")
        except Exception as e:
            logger.warning(f"[Tier 3B] Failed remotezip extraction for {display_name}: {e}")

    return results


def collect_tier4_wild_yt(wild_dir: str, max_total: int = 0, seed: int = 42) -> List[Dict[str, Any]]:
    """Collect curated in-the-wild YouTube Shorts from real/ and ai/ subfolders."""
    if not wild_dir or not os.path.exists(wild_dir):
        logger.warning(f"[Tier 4] Wild YT dir not found: '{wild_dir}'. Skipping Tier 4.")
        return []

    reals: List[Dict[str, Any]] = []
    fakes: List[Dict[str, Any]] = []

    for sub, is_fake, meth, sc in [
        ("real", False, "WildYT_Real", "Real"),
        ("ai", True, "WildYT_AI", "Wild_YT"),
    ]:
        sub_dir = os.path.join(wild_dir, sub)
        if not os.path.isdir(sub_dir):
            continue
        for fn in sorted(os.listdir(sub_dir)):
            fp = os.path.join(sub_dir, fn)
            if os.path.isfile(fp) and os.path.splitext(fn)[1].lower() in VIDEO_EXTS:
                rec = {
                    "sample_id": f"T4::{meth}::{fn}",
                    "tier": "Tier4_WildYT",
                    "source_dataset": "WildYT_83",
                    "method": meth,
                    "super_category": sc,
                    "is_fake": is_fake,
                    "path": fp,
                    "media_type": "video",
                }
                (fakes if is_fake else reals).append(rec)

    if max_total > 0 and (len(reals) + len(fakes)) > max_total:
        half = max(1, max_total // 2)
        reals = _sample_deterministic(reals, half, seed + 501)
        fakes = _sample_deterministic(fakes, max_total - len(reals), seed + 502)

    combined = reals + fakes
    logger.info(f"[Tier 4] Selected {len(fakes)} WildYT_AI + {len(reals)} WildYT_Real.")
    return combined


def print_master_inventory(samples: List[Dict[str, Any]]) -> None:
    """Print structured ASCII summary table of the assembled 4-tier master benchmark."""
    grouped: Dict[Tuple[str, str, str, bool], int] = {}
    for s in samples:
        key = (s["tier"], s["super_category"], s["method"], bool(s["is_fake"]))
        grouped[key] = grouped.get(key, 0) + 1

    print("\n" + "=" * 98)
    print("   CONTROLLED 4-TIER MASTER BENCHMARK DATASET INVENTORY")
    print("=" * 98)
    print(f"{'Tier':20s} | {'Category':15s} | {'Method / Subset':32s} | {'Class':6s} | {'Count':6s}")
    print("-" * 98)
    for (tier, sc, meth, is_f), cnt in sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][3], kv[0][1], kv[0][2])):
        cls = "FAKE" if is_f else "REAL"
        print(f"{tier[:20]:20s} | {sc[:15]:15s} | {meth[:32]:32s} | {cls:6s} | {cnt:6d}")

    n_real = sum(1 for s in samples if not s["is_fake"])
    n_fake = sum(1 for s in samples if s["is_fake"])
    n_methods = len({s["method"] for s in samples if s["is_fake"]})
    print("-" * 98)
    print(f"TOTAL MASTER VIDEOS: {len(samples)} ({n_real} Real, {n_fake} Fake across {n_methods} distinct Fake methods)")
    print("=" * 98 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Build 4-tier controlled master deepfake benchmark manifest.")
    parser.add_argument("--preset", type=str, default="3x", choices=["smoke", "1x", "3x", "100_per_tech"],
                        help="Sample size preset ('100_per_tech' = ~4,320 videos, '3x' = ~2,100, '1x' = ~800, 'smoke' = ~118).")
    parser.add_argument("--celebdf-v2-dir", type=str, default="auto", help="Celeb-DF v2 directory or 'auto'.")
    parser.add_argument("--celebdf-pp-dir", type=str, default="/tmp/celebdf_pp", help="Celeb-DF++ extracted directory.")
    parser.add_argument("--wild-dir", type=str, default="auto", help="Curated samplevids_fyp directory or 'auto'.")
    parser.add_argument("--download-dir", type=str, default="", help="Cache dir for HF Tier 3A/3B videos (defaults to <output-dir>/hf_downloads).")
    parser.add_argument("--output-dir", type=str, default="/tmp/master_benchmark", help="Output directory for master_manifest.json.")
    parser.add_argument("--extend-manifest", type=str, default="", help="Optional prior master_manifest.json to preserve as a strict subset.")
    parser.add_argument("--skip-tiers", nargs="*", default=[], choices=["tier1", "tier2", "tier3a", "tier3b", "tier4"],
                        help="Optional tiers to skip.")
    parser.add_argument("--tier1-fakes", type=int, default=-1)
    parser.add_argument("--tier2-per-method", type=int, default=-1)
    parser.add_argument("--tier3a-per-model", type=int, default=-1)
    parser.add_argument("--tier3a-reals", type=int, default=-1)
    parser.add_argument("--tier3b-per-model", type=int, default=-1)
    parser.add_argument("--download-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = dict(PRESETS[args.preset])
    if args.tier1_fakes >= 0:
        cfg["tier1_fakes"] = args.tier1_fakes
    if args.tier2_per_method >= 0:
        cfg["tier2_per_method"] = args.tier2_per_method
    if args.tier3a_per_model >= 0:
        cfg["tier3a_per_model"] = args.tier3a_per_model
    if args.tier3a_reals >= 0:
        cfg["tier3a_reals"] = args.tier3a_reals
    if args.tier3b_per_model >= 0:
        cfg["tier3b_per_model"] = args.tier3b_per_model

    skip = {t.lower() for t in args.skip_tiers}
    os.makedirs(args.output_dir, exist_ok=True)
    download_dir = args.download_dir or os.path.join(args.output_dir, "hf_downloads")

    v2_dir = _auto_discover_path(args.celebdf_v2_dir, ["celeb-df-v2", "celebdf-v2", "celeb_df_v2"])
    pp_dir = _auto_discover_path(args.celebdf_pp_dir, ["celebdf_pp", "celeb-df-pp", "celeb-df++"])
    wild_dir = _auto_discover_path(args.wild_dir, ["samplevids_fyp", "samplevids-fyp", "samplevids"])

    all_samples: List[Dict[str, Any]] = []
    excluded_reals: Set[str] = set()
    prior_by_method = _load_prior_basenames_by_method(args.extend_manifest)
    if prior_by_method:
        logger.info(f"Extending prior manifest '{args.extend_manifest}' across {len(prior_by_method)} methods (strict superset).")

    if "tier1" not in skip:
        t1_samples, train_names, used_names = collect_tier1_celebdf_v2(
            v2_dir,
            n_fakes=cfg["tier1_fakes"],
            n_celeb_real=cfg["tier1_celeb_real"],
            n_yt_real=cfg["tier1_yt_real"],
            seed=args.seed,
            prior_by_method=prior_by_method,
        )
        all_samples.extend(t1_samples)
        excluded_reals |= train_names | used_names

    if "tier2" not in skip:
        all_samples.extend(
            collect_tier2_celebdf_pp(
                pp_dir,
                fakes_per_method=cfg["tier2_per_method"],
                exclude_real_basenames=excluded_reals,
                seed=args.seed,
                prior_by_method=prior_by_method,
            )
        )

    if "tier3a" not in skip:
        all_samples.extend(
            download_civicbench_subset(
                download_dir=download_dir,
                fakes_per_model=cfg["tier3a_per_model"],
                n_reals=cfg["tier3a_reals"],
                seed=args.seed,
                max_workers=args.download_workers,
                prior_by_method=prior_by_method,
            )
        )

    if "tier3b" not in skip:
        all_samples.extend(
            download_aigvdbench_subset(
                download_dir=download_dir,
                fakes_per_model=cfg["tier3b_per_model"],
                seed=args.seed,
            )
        )

    if "tier4" not in skip:
        all_samples.extend(
            collect_tier4_wild_yt(wild_dir, max_total=cfg["tier4_max"], seed=args.seed)
        )

    print_master_inventory(all_samples)

    manifest = {
        "preset": args.preset,
        "seed": args.seed,
        "total_samples": len(all_samples),
        "real_count": sum(1 for s in all_samples if not s["is_fake"]),
        "fake_count": sum(1 for s in all_samples if s["is_fake"]),
        "fake_methods_count": len({s["method"] for s in all_samples if s["is_fake"]}),
        "samples": all_samples,
    }
    manifest_path = os.path.join(args.output_dir, "master_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    print(f"[+] Saved master manifest: {manifest_path}")


if __name__ == "__main__":
    main()
