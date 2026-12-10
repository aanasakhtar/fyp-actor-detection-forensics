"""
Turnkey Local GPU Benchmark Runner for GenD (Baseline & Enhanced) + Skyra (Vanilla & Enhanced).

Automatically inspects local NVIDIA GPU VRAM / compute capability, selects optimal precision
or 4-bit quantization (if total GPU VRAM < 18 GB), runs exact Seed=42 toy/smoke benchmarks
via scripts/benchmark_multi_method.py, and summarizes BalAcc, RawAcc, and AUROC side by side.
"""

import os
import sys
import json
import shlex
import argparse
import subprocess
from typing import List, Dict, Any, Tuple


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
BENCHMARK_SCRIPT = os.path.join(SCRIPT_DIR, "benchmark_multi_method.py")


def detect_gpu_hardware() -> Dict[str, Any]:
    """Inspect local CUDA GPUs safely (returns CPU-only info if torch/CUDA unavailable)."""
    info: Dict[str, Any] = {
        "cuda_available": False,
        "device_count": 0,
        "gpus": [],
        "total_vram_gb": 0.0,
        "cc_major": 0,
        "precision_mode": "CPU",
        "auto_4bit_recommended": False,
    }
    try:
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
            return info

        count = torch.cuda.device_count()
        gpus = []
        total_gb = 0.0
        for i in range(count):
            props = torch.cuda.get_device_properties(i)
            vram_gb = round(props.total_memory / (1024 ** 3), 2)
            total_gb += vram_gb
            gpus.append({
                "index": i,
                "name": props.name,
                "vram_gb": vram_gb,
                "cc": f"{props.major}.{props.minor}",
            })
        cc_major = torch.cuda.get_device_properties(0).major
        info.update({
            "cuda_available": True,
            "device_count": count,
            "gpus": gpus,
            "total_vram_gb": round(total_gb, 2),
            "cc_major": cc_major,
            "precision_mode": "BF16 (Native Ampere/Ada+)" if cc_major >= 8 else "FP16 (Turing/Pascal)",
            "auto_4bit_recommended": total_gb < 18.0,
        })
    except Exception as e:
        info["error"] = str(e)
    return info


def build_benchmark_plan(
    suite: str,
    celebdf_v2_dir: str,
    celebdf_pp_dir: str,
    output_root: str,
    use_4bit: bool,
    skyra_frames: int,
    skyra_max_tokens: int,
    skyra_backend: str = "transformers",
    gend_max_frames: int = 8,
    batch_videos: int = 16,
    only_skyra: bool = False,
    skip_enhanced_skyra: bool = False,
    wild_dir: str = "",
) -> List[Dict[str, Any]]:
    """Build deterministic list of benchmark commands for the requested suite."""
    jobs: List[Dict[str, Any]] = []

    def add_skyra_common(cmd: List[str], eval_all: bool = False) -> List[str]:
        cmd.extend([
            "--eval-all" if eval_all else "--test-only",
            "--skyra-backend", skyra_backend,
            "--skyra-frames", str(skyra_frames),
            "--skyra-max-tokens", str(skyra_max_tokens),
        ])
        if use_4bit:
            cmd.append("--skyra-4bit")
        return cmd

    def append_dataset_jobs(
        tag: str,
        dataset_type: str,
        data_dir: str,
        fakes_per_method: int,
        max_reals: int,
        include_gend_baseline: bool,
        eval_all: bool = False,
    ) -> None:
        base_args = [
            sys.executable, "-u", BENCHMARK_SCRIPT,
            "--dataset", dataset_type,
            "--data-dir", data_dir,
            "--fakes-per-method", str(fakes_per_method),
            "--max-reals", str(max_reals),
            "--strategy", "youden",
        ]
        if not only_skyra:
            if include_gend_baseline:
                jobs.append({
                    "name": f"{tag}_gend_baseline",
                    "dataset": dataset_type,
                    "output_dir": os.path.join(output_root, f"{tag}_gend_baseline"),
                    "cmd": base_args + [
                        "--models", "pe", "clip",
                        "--max-frames", str(gend_max_frames),
                        "--batch-videos", str(batch_videos),
                        "--output-dir", os.path.join(output_root, f"{tag}_gend_baseline"),
                    ],
                })
            jobs.append({
                "name": f"{tag}_gend_enhanced",
                "dataset": dataset_type,
                "output_dir": os.path.join(output_root, f"{tag}_gend_enhanced"),
                "cmd": base_args + [
                    "--models", "pe", "clip",
                    "--tta-quality-gate",
                    "--max-frames", str(gend_max_frames),
                    "--batch-videos", str(batch_videos),
                    "--output-dir", os.path.join(output_root, f"{tag}_gend_enhanced"),
                ],
            })

        skyra_vanilla_cmd = add_skyra_common(
            base_args + [
                "--models", "skyra",
                "--output-dir", os.path.join(output_root, f"{tag}_skyra_vanilla"),
            ],
            eval_all=eval_all,
        )
        jobs.append({
            "name": f"{tag}_skyra_vanilla",
            "dataset": dataset_type,
            "output_dir": os.path.join(output_root, f"{tag}_skyra_vanilla"),
            "cmd": skyra_vanilla_cmd,
        })

        if not skip_enhanced_skyra:
            skyra_enh_cmd = add_skyra_common(
                base_args + [
                    "--models", "skyra",
                    "--skyra-enhanced",
                    "--output-dir", os.path.join(output_root, f"{tag}_skyra_enhanced"),
                ],
                eval_all=eval_all,
            )
            jobs.append({
                "name": f"{tag}_skyra_enhanced",
                "dataset": dataset_type,
                "output_dir": os.path.join(output_root, f"{tag}_skyra_enhanced"),
                "cmd": skyra_enh_cmd,
            })

    if suite == "smoke":
        if not celebdf_v2_dir:
            raise ValueError("--celebdf-v2-dir is required for suite 'smoke'.")
        append_dataset_jobs(
            tag="smoke_v2",
            dataset_type="auto",
            data_dir=celebdf_v2_dir,
            fakes_per_method=35,
            max_reals=35,
            include_gend_baseline=False,
        )
    elif suite == "wild_youtube":
        if not wild_dir:
            raise ValueError("--wild-dir is required for suite 'wild_youtube'.")
        append_dataset_jobs(
            tag="wild_yt_83",
            dataset_type="auto",
            data_dir=wild_dir,
            fakes_per_method=0,
            max_reals=0,
            include_gend_baseline=False,
            eval_all=True,
        )
    elif suite in {"toy_celebdf_v2", "all"}:
        if not celebdf_v2_dir:
            raise ValueError(f"--celebdf-v2-dir is required for suite '{suite}'.")
        append_dataset_jobs(
            tag="toy_celebdf_v2",
            dataset_type="auto",
            data_dir=celebdf_v2_dir,
            fakes_per_method=200,
            max_reals=300,
            include_gend_baseline=True,
        )

    if suite in {"toy_celebdf_pp", "all"}:
        if not celebdf_pp_dir:
            raise ValueError(f"--celebdf-pp-dir is required for suite '{suite}'.")
        append_dataset_jobs(
            tag="toy_celebdf_pp",
            dataset_type="celebdf_pp",
            data_dir=celebdf_pp_dir,
            fakes_per_method=50,
            max_reals=300,
            include_gend_baseline=True,
        )

    return jobs


def summarize_results(jobs: List[Dict[str, Any]], output_root: str) -> List[Dict[str, Any]]:
    """Aggregate benchmark_results.json files across all completed runs."""
    rows: List[Dict[str, Any]] = []
    for job in jobs:
        res_path = os.path.join(job["output_dir"], "benchmark_results.json")
        if not os.path.exists(res_path):
            continue
        try:
            with open(res_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            cal = data.get("test_metrics_train_calibrated", {})
            for model_name, m in cal.items():
                rows.append({
                    "run": job["name"],
                    "dataset": job["dataset"],
                    "model": model_name,
                    "test_samples": data.get("test_samples", 0),
                    "threshold": m.get("threshold", 0.50),
                    "bal_acc": m.get("balanced_accuracy", 0.0),
                    "raw_acc": m.get("accuracy", 0.0),
                    "auroc": m.get("roc_auc", 0.0),
                })
        except Exception as e:
            print(f"[WARN] Could not parse '{res_path}': {e}")

    if rows:
        print("\n" + "=" * 98)
        print("   LOCAL BENCHMARK SUMMARY COMPARISON (BalAcc, RawAcc & AUROC)")
        print("=" * 98)
        print(f"{'Run':26s} | {'Model':24s} | {'N':5s} | {'T*':6s} | {'BalAcc':8s} | {'RawAcc':8s} | {'AUROC':7s}")
        print("-" * 98)
        for r in rows:
            print(
                f"{r['run'][:26]:26s} | "
                f"{r['model'][:24]:24s} | "
                f"{int(r['test_samples']):5d} | "
                f"{float(r['threshold']):6.3f} | "
                f"{float(r['bal_acc'])*100:7.2f}% | "
                f"{float(r['raw_acc'])*100:7.2f}% | "
                f"{float(r['auroc']):7.4f}"
            )
        print("=" * 98 + "\n")

        os.makedirs(output_root, exist_ok=True)
        out_json = os.path.join(output_root, "combined_summary.json")
        with open(out_json, "w", encoding="utf-8") as jf:
            json.dump(rows, jf, indent=2)
        print(f"[+] Saved combined summary JSON: {out_json}")

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run local GPU benchmarks for GenD + Skyra (Vanilla & Enhanced)."
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="smoke",
        choices=["smoke", "wild_youtube", "toy_celebdf_v2", "toy_celebdf_pp", "all"],
        help="Benchmark suite preset (default: smoke).",
    )
    parser.add_argument("--celebdf-v2-dir", type=str, default="", help="Path to Celeb-DF v2 root folder.")
    parser.add_argument("--celebdf-pp-dir", type=str, default="", help="Path to Celeb-DF++ root folder.")
    parser.add_argument("--wild-dir", type=str, default="", help="Path to curated wild folder with real/ and ai/ subfolders.")
    parser.add_argument(
        "--output-root",
        type=str,
        default=os.path.join(REPO_ROOT, "results", "local_benchmarks"),
        help="Root directory for outputs and checkpoints.",
    )
    parser.add_argument("--skyra-frames", type=int, default=16, help="Frames per video for Skyra (default: 16).")
    parser.add_argument("--skyra-max-tokens", type=int, default=512, help="Max new tokens for Skyra (default: 512).")
    parser.add_argument(
        "--skyra-backend",
        type=str,
        default="transformers",
        choices=["transformers", "vllm"],
        help="Skyra backend (default: transformers).",
    )
    parser.add_argument("--gend-max-frames", type=int, default=8, help="Frames per video for GenD (default: 8).")
    parser.add_argument("--batch-videos", type=int, default=16, help="GenD video batch size (default: 16).")
    parser.add_argument("--skyra-4bit", action="store_true", help="Force 4-bit NF4 quantization for Skyra.")
    parser.add_argument(
        "--no-auto-4bit",
        action="store_true",
        help="Disable automatic 4-bit fallback on GPUs with <18 GB VRAM.",
    )
    parser.add_argument("--only-skyra", action="store_true", help="Skip GenD runs and execute only Skyra runs.")
    parser.add_argument(
        "--skip-enhanced-skyra",
        action="store_true",
        help="Run only Vanilla Skyra (skip Enhanced Dual-Scale TTA pass).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without executing.")
    args = parser.parse_args()

    gpu_info = detect_gpu_hardware()
    print("\n" + "=" * 88)
    print("   LOCAL GPU ENVIRONMENT DETECTION")
    print("=" * 88)
    if gpu_info["cuda_available"]:
        for g in gpu_info["gpus"]:
            print(f"  GPU {g['index']}: {g['name']} | VRAM={g['vram_gb']:.2f} GB | CC={g['cc']}")
        print(f"  Total VRAM: {gpu_info['total_vram_gb']:.2f} GB | Precision: {gpu_info['precision_mode']}")
    else:
        print("  CUDA GPU not detected (CPU / Dry-Run mode).")

    use_4bit = bool(args.skyra_4bit or (gpu_info["auto_4bit_recommended"] and not args.no_auto_4bit))
    print(f"  Skyra 4-bit Mode: {'ENABLED' if use_4bit else 'DISABLED (Native FP16/BF16)'}")
    print("=" * 88 + "\n")

    jobs = build_benchmark_plan(
        suite=args.suite,
        celebdf_v2_dir=args.celebdf_v2_dir,
        celebdf_pp_dir=args.celebdf_pp_dir,
        output_root=args.output_root,
        use_4bit=use_4bit,
        skyra_frames=args.skyra_frames,
        skyra_max_tokens=args.skyra_max_tokens,
        skyra_backend=args.skyra_backend,
        gend_max_frames=args.gend_max_frames,
        batch_videos=args.batch_videos,
        only_skyra=args.only_skyra,
        skip_enhanced_skyra=args.skip_enhanced_skyra,
        wild_dir=args.wild_dir,
    )

    print(f"Planned {len(jobs)} benchmark run(s) for suite '{args.suite}':")
    for idx, job in enumerate(jobs, start=1):
        cmd_str = " ".join(shlex.quote(c) for c in job["cmd"])
        print(f"  [{idx}/{len(jobs)}] {job['name']}\n      {cmd_str}")

    if args.dry_run:
        print("\n[+] Dry run complete; exiting without execution.")
        return

    for idx, job in enumerate(jobs, start=1):
        print(f"\n>>> Starting [{idx}/{len(jobs)}]: {job['name']} ...")
        rc = subprocess.call(job["cmd"], cwd=REPO_ROOT)
        if rc != 0:
            print(f"[!] Job '{job['name']}' exited with non-zero code {rc}.")
            sys.exit(rc)

    summarize_results(jobs, args.output_root)


if __name__ == "__main__":
    main()
