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

## 2. Download & Prepare Datasets Locally

The benchmark scripts read extracted `.mp4` folders directly from your local disk (they cannot stream directly from Google Drive or OneDrive).

### A. Celeb-DF v2 (~10–12 GB extracted)
- **Download Link:** https://drive.google.com/file/d/1iLx76wsbi9itnkxSqz9BVBl4ZvnbIazj/view?usp=sharing
- Or download via CLI:
  ```bash
  pip install gdown
  gdown --fuzzy "https://drive.google.com/file/d/1iLx76wsbi9itnkxSqz9BVBl4ZvnbIazj/view?usp=sharing" -O celeb-df-v2.zip
  ```
- **Extract** into a folder such as `D:\datasets\celeb-df-v2\` (or `/data/celeb-df-v2`) containing `Celeb-real/`, `YouTube-real/`, and `Celeb-synthesis/`, then delete `celeb-df-v2.zip`.

### B. Celeb-DF++ (`Celeb-DF++.zip`, 54 GB download -> ~8–10 GB after selective extract)
- **Download Link:** https://1drv.ms/u/c/ACF2592C7DBA2DCE/AYdzmNqAI05Fv7S6VWNCxO8?e=2OCDds
- **Selective Extraction (`Seed=42` — do NOT unzip all 50,000+ videos):** Run the script below once `Celeb-DF++.zip` finishes downloading. It skips legacy `Celeb-DF-v2` swaps, extracts all real videos + up to `300` fake videos per generator across the 21 new methods, and deletes the 54 GB zip afterward:

  ```python
  import os, zipfile, random

  ZIP_PATH = r"D:\datasets\Celeb-DF++.zip"   # update to your downloaded zip path
  OUT_DIR  = r"D:\datasets\celebdf_pp"
  os.makedirs(OUT_DIR, exist_ok=True)
  rng = random.Random(42)

  with zipfile.ZipFile(ZIP_PATH, "r") as zf:
      by_folder = {}
      for name in zf.namelist():
          if name.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm")):
              by_folder.setdefault(os.path.dirname(name), []).append(name)

      for folder, files in sorted(by_folder.items()):
          leaf = os.path.basename(folder.rstrip("/")).lower()
          if leaf == "celeb-df-v2":
              print(f"  [SKIP] {folder} ({len(files)} videos)")
              continue
          is_real = leaf in {"celeb-real", "youtube-real"}
          chosen = files if (is_real or len(files) <= 300) else rng.sample(files, 300)
          print(f"  [EXTRACT] {folder}: {len(chosen)}/{len(files)} videos")
          for f in chosen:
              dst = os.path.join(OUT_DIR, f)
              if not os.path.exists(dst):
                  zf.extract(f, OUT_DIR)

  os.remove(ZIP_PATH)
  print("Done! Deleted zip and extracted to:", OUT_DIR)
  ```

### C. Disk Space & Model Cache Summary
- **Automatic Model Downloads (`~/.cache/huggingface`):** `Skyra-RL` (~16.6 GB) + `GenD PE-L / CLIP-L / SCRFD` (~4.5 GB) ≈ **~21 GB**.
- **Total Free Disk Space Needed:**
  - **Celeb-DF v2 only:** **~35–40 GB** free.
  - **Both Celeb-DF v2 + Celeb-DF++:** **~90–100 GB** temporarily while `Celeb-DF++.zip` is downloaded (drops to **~42 GB** once both `.zip` files are deleted).

---

## 3. Quick Smoke Test (~2–6 min, Recommended First Check)

Runs on `~17` held-out Celeb-DF v2 test videos (`Seed=42`) across **GenD Enhanced**, **Skyra-RL Vanilla**, and **Skyra-RL Enhanced**:

```bash
python scripts/run_local_benchmarks.py \
  --suite smoke \
  --celebdf-v2-dir /path/to/celeb-df-v2 \
  --skyra-max-tokens 1024
```

- Always use `--skyra-max-tokens 1024` for Skyra so its `<think>...</think>` reasoning isn't truncated before `<answer>...</answer>`.
- GPUs with **< 18 GB VRAM** (e.g., 12–16 GB RTX 3060 / 4070 / T4) automatically enable `--skyra-4bit`.
- GPUs with **24+ GB VRAM** (e.g., RTX 3090 / 4090) automatically run native `BF16` at full precision.

---

## 4. Exact Toy Benchmarks (`Seed=42` Held-Out Splits)

### A. Toy Celeb-DF v2 (`N = 163` Held-Out Test Videos)

```bash
python scripts/run_local_benchmarks.py \
  --suite toy_celebdf_v2 \
  --celebdf-v2-dir /path/to/celeb-df-v2 \
  --skyra-max-tokens 1024
```

### B. Toy Celeb-DF++ (`21` Generators + Reals, `~405` Held-Out Test Videos)

```bash
python scripts/run_local_benchmarks.py \
  --suite toy_celebdf_pp \
  --celebdf-pp-dir /path/to/celebdf_pp \
  --skyra-max-tokens 1024
```

### C. Run Both End-to-End

```bash
python scripts/run_local_benchmarks.py \
  --suite all \
  --celebdf-v2-dir /path/to/celeb-df-v2 \
  --celebdf-pp-dir /path/to/celebdf_pp \
  --skyra-max-tokens 1024
```

---

## 5. Useful Options & Resuming

- **Checkpointing:** Every completed video is appended immediately to `checkpoint.jsonl` and `skyra_reasoning.jsonl` inside `results/local_benchmarks/<run_name>/`. Re-running the same command resumes automatically without repeating completed videos.
- **Skyra-only runs (skip GenD):** Add `--only-skyra`.
- **Dry-run planned commands:** Add `--dry-run`.
- **Custom token/frame budget:** Pass `--skyra-frames 8` (keeps `--skyra-max-tokens 1024`) to speed up prefill while letting CoT finish `<answer>...</answer>`.
- **Combined Summary:** After completion, check `results/local_benchmarks/combined_summary.json` (and share `results/local_benchmarks/` for analysis).
