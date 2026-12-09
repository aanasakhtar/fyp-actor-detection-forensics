# Local GPU Benchmark Setup Guide (Windows / Linux)

Use this guide to run **GenD (PE-L / CLIP-L)** and **Skyra-RL (Vanilla & Enhanced)** on a local NVIDIA GPU workstation (RTX 3090 / 4090 / 4070 / 3060, etc.).

---

## 1. Environment Setup

```bash
git clone https://github.com/aanasakhtar/fyp-actor-detection-forensics.git
cd fyp-actor-detection-forensics

conda create -n fyp-forensics python=3.11 -y
conda activate fyp-forensics
```

Install **PyTorch with CUDA** matching your NVIDIA driver (`nvidia-smi`), then install dependencies:

```bash
# Example CUDA 12.1 PyTorch (adjust cu121/cu124 per https://pytorch.org/get-started/locally/)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
pip install onnxruntime-gpu
pip install -e .
```

*(Verify CUDA is visible: `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`)*.

---

## 2. Quick Smoke Test (~2–6 min, Recommended First Check)

Runs on `~21` held-out Celeb-DF v2 videos (`Seed=42`) across **GenD Enhanced**, **Skyra-RL Vanilla**, and **Skyra-RL Enhanced**:

```bash
python scripts/run_local_benchmarks.py \
  --suite smoke \
  --celebdf-v2-dir /path/to/celeb-df-v2
```

- GPUs with **< 18 GB VRAM** (e.g., 12–16 GB RTX 3060 / 4070 / T4) automatically enable `--skyra-4bit`.
- GPUs with **24+ GB VRAM** (e.g., RTX 3090 / 4090) automatically run native `BF16` at full precision.

---

## 3. Exact Toy Benchmarks (`Seed=42` Held-Out Splits)

### A. Toy Celeb-DF v2 (`N = 163` Held-Out Test Videos)

```bash
python scripts/run_local_benchmarks.py \
  --suite toy_celebdf_v2 \
  --celebdf-v2-dir /path/to/celeb-df-v2
```

### B. Toy Celeb-DF++ (`21` Generators + Reals, `~405` Held-Out Test Videos)

```bash
python scripts/run_local_benchmarks.py \
  --suite toy_celebdf_pp \
  --celebdf-pp-dir /path/to/celebdf_pp
```

### C. Run Both End-to-End

```bash
python scripts/run_local_benchmarks.py \
  --suite all \
  --celebdf-v2-dir /path/to/celeb-df-v2 \
  --celebdf-pp-dir /path/to/celebdf_pp
```

---

## 4. Useful Options & Resuming

- **Checkpointing:** Every completed video is appended immediately to `checkpoint.jsonl` and `skyra_reasoning.jsonl` inside `results/local_benchmarks/<run_name>/`. Re-running the same command resumes automatically without repeating completed videos.
- **Skyra-only runs (skip GenD):** Add `--only-skyra`.
- **Dry-run planned commands:** Add `--dry-run`.
- **Custom token/frame budget:** Pass `--skyra-frames 8 --skyra-max-tokens 384` for ~2x faster runs.
- **Combined Summary:** After completion, check `results/local_benchmarks/combined_summary.json` (or send back the `results/local_benchmarks/` folder).
