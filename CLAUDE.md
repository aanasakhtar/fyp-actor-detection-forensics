# CLAUDE.md

This file provides guidance to Claude Code when working with code in this repository.

## Project Overview

FYP Computer Vision & Manipulation Forensics pipeline (`src/pipeline/`) built for the **Talent Marketplace & AI Likeness Monitoring System** Final Year Project. It combines face detection, actor verification, and a two-stage hybrid deepfake & AI-video forensic cascade engineered for Kaggle GPUs (`T4 x2` / `P100`) and lightweight local development.

### Core Architecture
1. **Face Detection & Tracking:** `SCRFD 10G KPS` (`det_10g.onnx`) + IoU multi-face tracking.
2. **Actor Verification:** `ArcFace` (`w600k_r50.onnx`, ResNet-50 on WebFace600K) extracting 512-d L2-normalized embeddings from `112x112` 5-point aligned crops.
3. **Two-Stage Hybrid Forensic Cascade (`src/pipeline/forensics/hybrid_cascade.py`):**
   - **Stage 1 (Fast Face & Temporal Forensics):** Frozen `GenD` (`PE-L` / `CLIP-L` / `DINOv3-L`) paired with the lightweight Priority-3 Temporal Consistency BiGRU adapter (`P3_Temporal_PE`, ~3.5 MB) trained over `16` paired-temporal frames (`8` anchors x `stride=2`), embedding frame-to-frame deltas, `11` geometric/logit temporal cues, and Twin-View social-media compression consistency.
   - **Stage 2 (Selective Vision-Language Reasoning):** `JoeLeelyf/Skyra-RL` (7B VLM, 4-bit NF4, `16` frames, `512` max tokens) invoked **only** when Stage 1 is uncertain (`p_stage1 < T*`) or when no face is detected (`has_face = False`).

### Canonical Benchmark Reference
See `docs/BENCHMARK_RESULTS_100X.md` for the current `100/tech` Source-of-Truth benchmark (`N = 4,320` held-out videos across 35 methods):
- **Final Cascade (`P3_Temporal_PE -> Skyra-RL`):** `91.17%` `BalAcc` (±0.85%), `92.50%` `RawAcc`, `0.9327` `AUROC`, with `67.94%` heavy VLM GPU compute saved.

## Repository Layout

- `src/pipeline/` — Core installable package (`data/`, `preprocessing/`, `detection/`, `recognition/`, `forensics/`, `tracking/`, `evaluation/`, `visualization/`, `utils/`).
- `scripts/` — CLI entrypoints for dataset building, feature extraction, adapter training, multi-method benchmarking, and Stage-2 cascades.
- `notebooks/` — Kaggle reproduction notebooks (`kaggle_100x_phase_a_stage1.ipynb`, `kaggle_100x_phase_b_skyra.ipynb`, `kaggle_adapted_stage1_p2_p3.ipynb`, `kaggle_master_cascade_3x.ipynb`, plus pilot `01_*`–`06_*` notebooks).
- `configs/` — YAML configuration files (`default.yaml`, `dataset.yaml`, `scrfd.yaml`, `arcface.yaml`, `gend.yaml`).
- `docs/` — Architecture, dataset, methodology, Kaggle/local GPU setup guides, and benchmark reports.
- `tests/` — Pytest unit test suite for `src/pipeline/`.
- `scraper/` — Separate social-media scraping subpackage with its own isolated tests.

## Development & Test Commands

```bash
# Install core package in editable mode
pip install -e .

# Run unit tests (ALWAYS target tests/ explicitly — see pitfalls below)
python -m pytest tests -q
```

### Key Pipeline Scripts
- `scripts/build_master_dataset.py` — Controlled multi-tier dataset manifest builder (`Celeb-DF v2`, `Celeb-DF++`, `CivicBench`, `AIGVDBench`).
- `scripts/extract_stage1_features.py` — Extract Stage-1 `GenD` + temporal/compression features.
- `scripts/train_and_eval_adapted_stage1.py` — Train & evaluate Stage-1 temporal/compression adapters (`P3_Temporal_PE`).
- `scripts/run_phase_b_skyra_cascade.py` — Run selective Stage-2 `Skyra-RL` cascade on Stage-1 outputs.
- `scripts/benchmark_hybrid_cascade.py` — End-to-end 2-stage cascade evaluation & reporting.
- `scripts/benchmark_multi_method.py` — Multi-method forensics benchmark runner.
- `scripts/run_local_benchmarks.py` — Local GPU benchmark orchestrator.

### Key Kaggle Reproduction Notebooks
- `notebooks/kaggle_100x_phase_a_stage1.ipynb` — Phase A: Stage-1 feature extraction & `P3_Temporal_PE` head training.
- `notebooks/kaggle_100x_phase_b_skyra.ipynb` — Phase B: Selective Stage-2 `Skyra-RL` inference & final evaluation.
- `notebooks/kaggle_adapted_stage1_p2_p3.ipynb` — Priority-2 / Priority-3 Stage-1 adaptation experiments.
- `notebooks/kaggle_master_cascade_3x.ipynb` — 3x controlled 4-tier cascade benchmark.

## Project Conventions & Pitfalls

- **Test Runner Isolation:** Always run `python -m pytest tests -q`, **never** bare `pytest`. Running bare `pytest` picks up `scraper/tests/test_pipeline.py`, whose imports collide with the root `pipeline` namespace.
- **Evaluation Metrics:** Strictly report **Balanced Accuracy (`BalAcc`, with 95% CI where applicable)**, **Raw Accuracy (`RawAcc`)**, and **AUROC**. Do **not** include `MCC`.
- **Zero-Leakage Protocol:** Keep `Celeb-DF v2` splits identity-disjoint, exclude held-out basenames globally across `Celeb-DF++`, and keep `AIGVDBench` commercial generators 100% zero-shot (never included in training).
- **Windows / Local Compatibility:** Keep `cv2` lazily imported inside functions where feasible so local Windows environments do not fail test collection on OpenCV DLL issues.
- **Kaggle GPU Setup:** Install `insightface` *before* uninstalling `onnxruntime` and installing `onnxruntime-gpu` last so `CUDAExecutionProvider` stays active; pass `--no-progress-meter` to `curl` to avoid flooding Kaggle notebook logs.
- **Git Hygiene:** Never commit model weights (`*.pt`, `*.pth`, `*.onnx`, `*.safetensors`, `*.pkl`), raw video datasets, or large generated outputs (`results/` is gitignored except `.gitkeep`).
