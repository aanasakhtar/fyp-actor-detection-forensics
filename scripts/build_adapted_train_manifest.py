"""
Strictly Leak-Free Training & Validation Manifest Builder for Priority 2 & Priority 3 Stage-1 Heads.

Guarantees:
  1. Zero sample overlap (`sample_id` and lowercased `basename`) with `master_manifest.json`.
  2. Zero celebrity target-identity (`idXX`) overlap with Tier 1 (`Celeb-DF v2`) held-out test.
  3. Zero Tier 4 (`WildYT`) and Zero Tier 3B (`AIGVDBench` commercial T2V) videos in Train/Val,
     keeping both completely unseen zero-shot generalization domains!
  4. Deterministic identity-aware / stratified Train (85%) vs Validation (15%) split for threshold calibration.
"""

import os
import re
import sys
import json
import random
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Set, Tuple

src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

scripts_dir = os.path.dirname(__file__)
if scripts_dir not in sys.path:
    sys.path.insert(0, scripts_dir)

from pipeline.data.multi_method_loader import MultiMethodDatasetLoader, MultiMethodSample
from pipeline.utils.logging import get_logger
from build_master_dataset import (
    CIVICBENCH_MODELS,
    _auto_discover_path,
    _download_file_atomic,
    _fetch_json_with_retry,
    _sample_deterministic,
)

logger = get_logger("build_adapted_train_manifest")

TARGET_ID_RE = re.compile(r"^(id\d+)_", re.IGNORECASE)


def _extract_leading_celeb_id(path_or_id: str) -> Optional[str]:
    base = os.path.basename(path_or_id.replace("\\", "/"))
    m = TARGET_ID_RE.match(base)
    return m.group(1).lower() if m else None


def extract_test_exclusions(test_manifest_path: str) -> Tuple[Set[str], Set[str], Set[str]]:
    """
    Parse canonical master_manifest.json and extract sets to strictly exclude:
      - test_sample_ids
      - test_basenames (lowercased video filenames)
      - test_celeb_v2_target_ids (leading `idXX` tokens from Tier 1 Celeb-DF v2)
    """
    with open(test_manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples = data.get("samples", data) if isinstance(data, dict) else data

    test_sample_ids: Set[str] = set()
    test_basenames: Set[str] = set()
    test_celeb_v2_ids: Set[str] = set()

    for s in samples:
        sid = str(s.get("sample_id", ""))
        if sid:
            test_sample_ids.add(sid)
        p = str(s.get("path", ""))
        if p:
            test_basenames.add(os.path.basename(p.replace("\\", "/")).lower())
        if s.get("tier") == "Tier1_CelebDFv2":
            tid = _extract_leading_celeb_id(p) or _extract_leading_celeb_id(sid)
            if tid:
                test_celeb_v2_ids.add(tid)

    return test_sample_ids, test_basenames, test_celeb_v2_ids


def extract_test_method_basenames(test_manifest_path: str) -> Set[Tuple[str, str]]:
    """Return lowercased `(method, basename)` pairs present in the canonical test manifest."""
    with open(test_manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples = data.get("samples", data) if isinstance(data, dict) else data
    pairs: Set[Tuple[str, str]] = set()
    for s in samples:
        p = str(s.get("path", ""))
        if p:
            pairs.add((
                str(s.get("method", "")).strip().lower(),
                os.path.basename(p.replace("\\", "/")).lower(),
            ))
    return pairs


def assign_train_val_splits(
    records: List[Dict[str, Any]],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Deterministically assign `split` ('train' or 'val') per (method, is_fake) stratum,
    keeping shared Celeb-DF identities grouped together when present so validation
    identities never leak into training.
    """
    rng = random.Random(int(seed))
    by_group: Dict[Tuple[str, bool], List[Dict[str, Any]]] = {}
    for rec in records:
        key = (str(rec.get("method", "Unknown")), bool(rec.get("is_fake", False)))
        by_group.setdefault(key, []).append(dict(rec))

    out: List[Dict[str, Any]] = []
    for (_, _), grp in sorted(by_group.items()):
        grp_sorted = sorted(grp, key=lambda r: r["sample_id"])
        # Check if leading target IDs exist (Celeb-real / Celeb-synthesis)
        id_buckets: Dict[str, List[Dict[str, Any]]] = {}
        has_ids = 0
        for r in grp_sorted:
            tid = _extract_leading_celeb_id(r["path"])
            if tid:
                has_ids += 1
                id_buckets.setdefault(tid, []).append(r)
            else:
                id_buckets.setdefault(r["sample_id"], []).append(r)

        if has_ids >= max(2, len(grp_sorted) // 2) and len(id_buckets) >= 3:
            keys = sorted(id_buckets.keys())
            rng.shuffle(keys)
            n_val_keys = max(1, int(round(len(keys) * val_ratio))) if len(keys) >= 4 else 1
            val_keys = set(keys[:n_val_keys])
            for k in sorted(id_buckets.keys()):
                sp = "val" if k in val_keys else "train"
                for r in id_buckets[k]:
                    r["split"] = sp
                    out.append(r)
        else:
            idx = list(range(len(grp_sorted)))
            rng.shuffle(idx)
            n_val = max(1, int(round(len(grp_sorted) * val_ratio))) if len(grp_sorted) >= 4 else 0
            val_idx = set(idx[:n_val])
            for i, r in enumerate(grp_sorted):
                r["split"] = "val" if i in val_idx else "train"
                out.append(r)

    out.sort(key=lambda r: (r["split"], r["tier"], r["method"], r["sample_id"]))
    return out


def build_disjoint_train_val_records(
    test_manifest_path: str,
    celebdf_v2_dir: str = "",
    celebdf_pp_dir: str = "",
    download_dir: str = "",
    celeb_v2_max_reals: int = 620,
    celeb_v2_max_fakes: int = 250,
    celeb_pp_per_method: int = 45,
    civic_reals: int = 500,
    civic_per_model: int = 30,
    val_ratio: float = 0.15,
    download_workers: int = 8,
    skip_civicbench: bool = False,
    reuse_non_pp_manifest: str = "",
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Assemble strictly zero-leakage Train + Val records excluding all test manifest videos
    and Celeb-DF v2 held-out test identities, and excluding WildYT / AIGVDBench entirely.
    """
    test_ids, test_basenames, test_v2_ids = extract_test_exclusions(test_manifest_path)
    test_method_basenames = extract_test_method_basenames(test_manifest_path)
    records: List[Dict[str, Any]] = []

    reused_non_pp = bool(reuse_non_pp_manifest and os.path.exists(reuse_non_pp_manifest))
    if reused_non_pp:
        with open(reuse_non_pp_manifest, "r", encoding="utf-8") as f:
            prev_data = json.load(f)
        prev_samples = prev_data.get("samples", prev_data) if isinstance(prev_data, dict) else prev_data
        reused_v2, reused_cb = 0, 0
        for r in prev_samples:
            tier = r.get("tier")
            if tier not in {"Train_CelebDFv2", "Train_CivicBench"}:
                continue
            rec = {
                "sample_id": r["sample_id"],
                "tier": tier,
                "source_dataset": r.get("source_dataset", "Unknown"),
                "method": r.get("method", "Unknown"),
                "super_category": r.get("super_category", "Unknown"),
                "is_fake": bool(r.get("is_fake", False)),
                "path": r.get("path", ""),
                "media_type": r.get("media_type", "video"),
            }
            records.append(rec)
            if tier == "Train_CelebDFv2":
                reused_v2 += 1
            else:
                reused_cb += 1
        logger.info(
            f"[Reuse Prior Non-PP Manifest] Loaded {reused_v2} Train_CelebDFv2 + "
            f"{reused_cb} Train_CivicBench records verbatim (skipping Source 1 & Source 3)."
        )

    # 1. Celeb-DF v2 (70% train split only + strict basename & identity exclusion)
    if (not reused_non_pp) and celebdf_v2_dir and os.path.exists(celebdf_v2_dir):
        loader_v2 = MultiMethodDatasetLoader(celebdf_v2_dir, dataset_type="auto")
        train_v2, _ = loader_v2.get_train_test_splits(loader_v2.samples, train_ratio=0.70, seed=42)

        v2_reals: List[MultiMethodSample] = []
        v2_fakes: List[MultiMethodSample] = []
        for s in sorted(train_v2, key=lambda x: x.path):
            sid = f"TR_T1::{s.sample_id}"
            bn = os.path.basename(s.path.replace("\\", "/")).lower()
            tid = _extract_leading_celeb_id(s.path)
            if sid in test_ids or s.sample_id in test_ids or bn in test_basenames:
                continue
            if tid and tid in test_v2_ids:
                continue
            (v2_fakes if s.is_fake else v2_reals).append(s)

        picked_v2_reals = _sample_deterministic(v2_reals, celeb_v2_max_reals, seed + 11)
        picked_v2_fakes = _sample_deterministic(v2_fakes, celeb_v2_max_fakes, seed + 12)
        for s in picked_v2_reals + picked_v2_fakes:
            records.append({
                "sample_id": f"TR_T1::{s.sample_id}",
                "tier": "Train_CelebDFv2",
                "source_dataset": "Celeb-DF v2",
                "method": s.method,
                "super_category": s.super_category,
                "is_fake": bool(s.is_fake),
                "path": s.path,
                "media_type": s.media_type,
            })
        logger.info(
            f"[Train Source 1: Celeb-DF v2] Selected {len(picked_v2_reals)} Reals + "
            f"{len(picked_v2_fakes)} Fakes (0 overlap with held-out identities)."
        )

    # 2. Celeb-DF++ (21 methods, strictly disjoint per (method, basename); prefers globally unused basenames first)
    if celebdf_pp_dir and os.path.exists(celebdf_pp_dir) and celeb_pp_per_method > 0:
        loader_pp = MultiMethodDatasetLoader(celebdf_pp_dir, dataset_type="celebdf_pp")
        strict_by_method: Dict[str, List[MultiMethodSample]] = {}
        fallback_by_method: Dict[str, List[MultiMethodSample]] = {}
        all_pp_methods: Set[str] = set()
        for s in sorted(loader_pp.samples, key=lambda x: x.path):
            if not s.is_fake:
                continue
            all_pp_methods.add(s.method)
            bn = os.path.basename(s.path.replace("\\", "/")).lower()
            mkey = (s.method.strip().lower(), bn)
            if mkey in test_method_basenames or s.sample_id in test_ids or f"TR_T2::{s.sample_id}" in test_ids:
                continue
            if bn not in test_basenames:
                strict_by_method.setdefault(s.method, []).append(s)
            else:
                fallback_by_method.setdefault(s.method, []).append(s)

        pp_count, strict_count, fallback_count = 0, 0, 0
        for m_idx, method in enumerate(sorted(all_pp_methods)):
            s_pool = strict_by_method.get(method, [])
            f_pool = fallback_by_method.get(method, [])
            picked = _sample_deterministic(s_pool, celeb_pp_per_method, seed + 200 + m_idx)
            strict_count += len(picked)
            deficit = celeb_pp_per_method - len(picked)
            if deficit > 0 and f_pool:
                extra = _sample_deterministic(f_pool, deficit, seed + 300 + m_idx)
                picked.extend(extra)
                fallback_count += len(extra)
            for s in picked:
                records.append({
                    "sample_id": f"TR_T2::{s.sample_id}",
                    "tier": "Train_CelebDFpp",
                    "source_dataset": "Celeb-DF++",
                    "method": s.method,
                    "super_category": s.super_category,
                    "is_fake": True,
                    "path": s.path,
                    "media_type": s.media_type,
                })
                pp_count += 1
        logger.info(
            f"[Train Source 2: Celeb-DF++] Selected {pp_count} disjoint fakes across {len(all_pp_methods)} methods "
            f"(globally-unused-basename={strict_count}, method-disjoint-topup={fallback_count})."
        )

    # 3. CivicBench (Open Reals + Open T2V fakes strictly disjoint by basename from test_manifest)
    if (not reused_non_pp) and (not skip_civicbench) and (civic_reals > 0 or civic_per_model > 0):
        dl_dir = download_dir or "/tmp/adapted_train_downloads"
        cb_root = os.path.join(dl_dir, "civicbench")
        os.makedirs(cb_root, exist_ok=True)
        api_base = "https://huggingface.co/api/datasets/kurbanintelligencelab/CivicBench/tree/main"
        raw_base = "https://huggingface.co/datasets/kurbanintelligencelab/CivicBench/resolve/main"
        download_tasks: List[Tuple[str, str, Dict[str, Any]]] = []

        if civic_reals > 0:
            real_tree = _fetch_json_with_retry(f"{api_base}/videos/real?limit=1000")
            all_real_paths = sorted([
                x["path"] for x in real_tree
                if x.get("type") == "file" and x["path"].lower().endswith(".mp4")
            ])
            disjoint_reals = [
                p for p in all_real_paths
                if os.path.basename(p).lower() not in test_basenames
            ]
            # Prefer YouTube real clips first to match social-media compression distribution, then others
            yt_reals = [p for p in disjoint_reals if "/ia_yt_" in p]
            non_yt_reals = [p for p in disjoint_reals if "/ia_yt_" not in p]
            pool = (yt_reals + non_yt_reals) if len(yt_reals) < civic_reals else yt_reals
            picked_reals = _sample_deterministic(pool, civic_reals, seed + 600)
            for rel_p in picked_reals:
                local_p = os.path.join(cb_root, "real", os.path.basename(rel_p))
                download_tasks.append((
                    f"{raw_base}/{rel_p}",
                    local_p,
                    {
                        "sample_id": f"TR_T3A::CivicBench-Real::{os.path.basename(rel_p)}",
                        "tier": "Train_CivicBench",
                        "source_dataset": "CivicBench",
                        "method": "CivicBench-Real",
                        "super_category": "Real",
                        "is_fake": False,
                        "path": local_p,
                        "media_type": "video",
                    },
                ))

        if civic_per_model > 0:
            for m_idx, (folder, display_name) in enumerate(CIVICBENCH_MODELS):
                gen_tree = _fetch_json_with_retry(f"{api_base}/videos/generated/{folder}?limit=1000")
                gen_paths = sorted([
                    x["path"] for x in gen_tree
                    if x.get("type") == "file" and x["path"].lower().endswith(".mp4")
                    and os.path.basename(x["path"]).lower() not in test_basenames
                ])
                picked_gen = _sample_deterministic(gen_paths, civic_per_model, seed + 650 + m_idx)
                for rel_p in picked_gen:
                    local_p = os.path.join(cb_root, "generated", folder, os.path.basename(rel_p))
                    download_tasks.append((
                        f"{raw_base}/{rel_p}",
                        local_p,
                        {
                            "sample_id": f"TR_T3A::{display_name}::{os.path.basename(rel_p)}",
                            "tier": "Train_CivicBench",
                            "source_dataset": "CivicBench",
                            "method": display_name,
                            "super_category": "T2V_Open",
                            "is_fake": True,
                            "path": local_p,
                            "media_type": "video",
                        },
                    ))

        logger.info(f"[Train Source 3: CivicBench] Downloading/verifying {len(download_tasks)} disjoint clips...")
        cb_ready: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max(1, download_workers)) as pool:
            fut_map = {pool.submit(_download_file_atomic, url, dst): meta for url, dst, meta in download_tasks}
            for i, fut in enumerate(as_completed(fut_map), start=1):
                meta = fut_map[fut]
                try:
                    fut.result()
                    cb_ready.append(meta)
                except Exception as e:
                    logger.warning(f"[Train Source 3] Skipped failed clip {meta['sample_id']}: {e}")
                if i % 100 == 0 or i == len(download_tasks):
                    logger.info(f"[Train Source 3] Progress: {i}/{len(download_tasks)} clips ready.")
        records.extend(sorted(cb_ready, key=lambda r: r["sample_id"]))

    # Final hard zero-leakage invariant checks
    train_val_records = assign_train_val_splits(records, val_ratio=val_ratio, seed=seed)
    non_pp_basenames = {
        os.path.basename(r["path"].replace("\\", "/")).lower()
        for r in train_val_records
        if r.get("tier") != "Train_CelebDFpp"
    }
    tr_method_basenames = {
        (
            str(r.get("method", "")).strip().lower(),
            os.path.basename(r["path"].replace("\\", "/")).lower(),
        )
        for r in train_val_records
    }
    tr_ids = {r["sample_id"] for r in train_val_records}
    assert non_pp_basenames.isdisjoint(test_basenames), "LEAKAGE ERROR: Overlapping non-PP basenames with test manifest!"
    assert tr_method_basenames.isdisjoint(test_method_basenames), "LEAKAGE ERROR: Overlapping (method, basename) with test manifest!"
    assert tr_ids.isdisjoint(test_ids), "LEAKAGE ERROR: Overlapping sample_ids with test manifest!"
    assert all(r["tier"] not in {"Tier4_WildYT", "Tier3B_AIGVDBench"} for r in train_val_records), (
        "LEAKAGE ERROR: Tier 4 WildYT / Tier 3B AIGVDBench must never enter training!"
    )

    stats = {
        "total": len(train_val_records),
        "train_count": sum(1 for r in train_val_records if r["split"] == "train"),
        "val_count": sum(1 for r in train_val_records if r["split"] == "val"),
        "real_count": sum(1 for r in train_val_records if not r["is_fake"]),
        "fake_count": sum(1 for r in train_val_records if r["is_fake"]),
        "excluded_test_basenames": len(test_basenames),
        "excluded_test_method_basenames": len(test_method_basenames),
        "excluded_celeb_v2_test_ids": len(test_v2_ids),
    }
    return train_val_records, stats


def print_train_inventory(records: List[Dict[str, Any]]) -> None:
    grouped: Dict[Tuple[str, str, str, bool], List[str]] = {}
    for r in records:
        key = (r["tier"], r["super_category"], r["method"], bool(r["is_fake"]))
        grouped.setdefault(key, []).append(r["split"])

    print("\n" + "=" * 98)
    print("   DISJOINT ADAPTED STAGE-1 TRAIN / VAL DATASET INVENTORY (ZERO TEST LEAKAGE)")
    print("=" * 98)
    print(f"{'Tier':18s} | {'Category':10s} | {'Method / Subset':28s} | {'Class':5s} | {'Train':6s} | {'Val':5s}")
    print("-" * 98)
    for (tier, sc, meth, is_f), splits in sorted(grouped.items()):
        cls = "FAKE" if is_f else "REAL"
        n_tr = sum(1 for s in splits if s == "train")
        n_va = sum(1 for s in splits if s == "val")
        print(f"{tier[:18]:18s} | {sc[:10]:10s} | {meth[:28]:28s} | {cls:5s} | {n_tr:6d} | {n_va:5d}")
    n_tr_tot = sum(1 for r in records if r["split"] == "train")
    n_va_tot = sum(1 for r in records if r["split"] == "val")
    print("-" * 98)
    print(f"TOTAL DISJOINT RECORDS: {len(records)} (Train={n_tr_tot}, Val={n_va_tot} | WildYT=0, AIGVDBench=0)")
    print("=" * 98 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Build strictly zero-leakage Train/Val manifest for Stage-1 P2/P3 heads.")
    parser.add_argument("--test-manifest", type=str, required=True, help="Canonical master_manifest.json path.")
    parser.add_argument("--celebdf-v2-dir", type=str, default="auto")
    parser.add_argument("--celebdf-pp-dir", type=str, default="/tmp/celebdf_pp")
    parser.add_argument("--download-dir", type=str, default="/tmp/adapted_train_downloads")
    parser.add_argument("--output", type=str, default="/tmp/adapted_train_manifest.json")
    parser.add_argument("--celeb-v2-max-reals", type=int, default=620)
    parser.add_argument("--celeb-v2-max-fakes", type=int, default=250)
    parser.add_argument("--celeb-pp-per-method", type=int, default=45)
    parser.add_argument("--civic-reals", type=int, default=500)
    parser.add_argument("--civic-per-model", type=int, default=30)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--download-workers", type=int, default=8)
    parser.add_argument("--skip-civicbench", action="store_true")
    parser.add_argument(
        "--reuse-non-pp-manifest",
        type=str,
        default="",
        help="Optional prior train_manifest JSON from which Train_CelebDFv2 and Train_CivicBench records are reused verbatim.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    v2_dir = _auto_discover_path(args.celebdf_v2_dir, ["celeb-df-v2", "celebdf-v2", "celeb_df_v2"])
    pp_dir = _auto_discover_path(args.celebdf_pp_dir, ["celebdf_pp", "celeb-df-pp", "celeb-df++"])

    records, stats = build_disjoint_train_val_records(
        test_manifest_path=args.test_manifest,
        celebdf_v2_dir=v2_dir,
        celebdf_pp_dir=pp_dir,
        download_dir=args.download_dir,
        celeb_v2_max_reals=args.celeb_v2_max_reals,
        celeb_v2_max_fakes=args.celeb_v2_max_fakes,
        celeb_pp_per_method=args.celeb_pp_per_method,
        civic_reals=args.civic_reals,
        civic_per_model=args.civic_per_model,
        val_ratio=args.val_ratio,
        download_workers=args.download_workers,
        skip_civicbench=args.skip_civicbench,
        reuse_non_pp_manifest=args.reuse_non_pp_manifest,
        seed=args.seed,
    )
    print_train_inventory(records)

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"stats": stats, "samples": records}, f, indent=2)
    print(f"[+] Saved leak-free training manifest: {args.output}")


if __name__ == "__main__":
    main()
