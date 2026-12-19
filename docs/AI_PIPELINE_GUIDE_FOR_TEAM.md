# Team Guide: How Our AI Forensic Pipeline Works

Written so everyone on the team (**Prototype UI / Governance** and **YouTube Capture Crawler**) shares the exact same mental model of what happens inside our AI engine, why every threshold exists, and how our benchmark numbers fit together.

- **Visual Architecture & Slide Diagrams:** [`docs/AI_PIPELINE_ARCHITECTURE.md`](AI_PIPELINE_ARCHITECTURE.md)
- **Full Benchmark Numbers (`N = 4,320` across 35 generators):** [`docs/BENCHMARK_RESULTS_100X.md`](BENCHMARK_RESULTS_100X.md)

---

## 1. The 30-Second Big Picture

When a video arrives, our AI pipeline answers **two completely separate questions**:

1. **WHO is in this video?** *(Identity — does any face match one of our consenting enrolled actors?)*
2. **IS it AI-generated or manipulated?** *(Authenticity — evaluated by a **fast face/temporal specialist** first, escalating to a **full-scene 7B VLM** only when needed.)*

Keeping these two signals separate is a deliberate governance choice: an actor can match cleanly (`cos >= 0.45`) in an authentic interview, OR appear in a licensed AI advert, OR appear in an unauthorized deepfake — so the UI displays **Identity**, **Alteration**, and **Consent/Licence Terms** side by side for human sign-off.

---

## 2. Step-by-Step Walkthrough (Follow One Video)

### Step 1 — Deterministic Frame Sampling (`VideoReader`)
- **Offline / Benchmark Stage-1 Head (`sample_paired_temporal`):** Instead of picking random frames or only slow uniform frames, we deterministically pick **16 frames arranged as 8 evenly spaced pairs** using `np.linspace` (`8` anchors × `stride = 2` frames later).
  - *Why pairs?* A single still deepfake frame often looks clean, and plain uniform frames (~0.7s apart on a 10s clip) allow natural head motion that hides subtle flicker. Pairs ~67 ms apart expose synthetic frame-to-frame blending jitter across the entire clip.
- **Prototype Web App (`sample_uniform`):** Samples evenly across the clip for smooth UI timelines and tracks, and passes real inter-frame timestamps `dt` into our temporal head so it adapts seamlessly.

### Step 2 — Face Detection & Quality Scoring (`SCRFD-10G`)
- Scans sampled frames with InsightFace **`buffalo_l` (`SCRFD-10G`)**, outputting bounding boxes, detection confidence (`>= 0.50`), **5 facial keypoints** (eyes, nose, mouth corners), and a geometric quality weight `q_t` (combining confidence, inter-pupillary distance, and landmark validity).
- **Tight/Small-Frame Safety Net (`_detect_with_padding`):** If a frame has `min(H, W) <= 640` and SCRFD finds `0` faces (common on zoomed-in YouTube Shorts), it pads a **25% `cv2.BORDER_REPLICATE` border** around the frame, retries once, and maps coordinates back cleanly.
- **No-Face Shortcut:** If `0` faces exist across the entire video (e.g., AI-generated landscapes or objects), we bypass Steps 3 and 4 completely and route straight to **Stage 2 (`Skyra-RL`)**.

### Step 3 — Tracking & Actor Identity (`IoUFaceTracker` + `ArcFace w600k_r50`)
This runs as a 2-part relay inside `prototype/backend/analysis.py`:
1. **Fast Geometry Tracking (`IoUFaceTracker`):** Links face boxes across consecutive frames by bounding-box overlap (`IoU`), creating rough tracks (`Track 1`, `Track 2`, ...).
2. **Cross-Cut ReID Track Merge (`_merge_reid_tracks`):** Sharp camera cuts break box overlap and split one actor into multiple short tracks. We extract a `512-d` **ArcFace (`w600k_r50`)** embedding from a `112x112` aligned crop (`align_face_5point`), average embeddings per track, and merge tracks that **never appear in the same frame** (`frame_sets[ta].isdisjoint(frame_sets[tb])`) when **`cosine >= 0.55`**.
3. **Actor Gallery Match:** Compares each unified track's L2-normalized mean ArcFace vector against consenting enrolled actor prototypes:
   - `cosine >= 0.45` → **`possible_match`**
   - `0.35 <= cosine < 0.45` → **`uncertain`**
   - `cosine < 0.35` → **`no_match`**

> **Why `0.55` for merging vs. `0.45` for actor matching?**  
> The original ArcFace paper (Deng et al., CVPR 2019) defines angular-margin cosine embeddings rather than a single universal threshold — thresholds follow **TAR@FAR** operating requirements. Following InsightFace `w600k_r50` ranges and DeepSORT-style cosine gating (Wojke et al., 2017): gallery lookup (`0.45`) compares against older reference photos across lighting/cameras and goes to human review, whereas track merging (`0.55`) runs **automatically** on shots within the *same* video and must avoid falsely merging two different people (which would corrupt temporal features).

### Step 4 — Stage 1: Fast Face & Temporal Forensics (`GenD PE-L` + `P3_Temporal_PE`)
For candidate tracks, we extract a wider **`336x336` context crop** (`align_face_gend`) so jawline/hairline blending artifacts remain visible:
1. **Frozen Visual Backbone (`yermandy/GenD_PE_L`):** Outputs a `1024-d` penultimate embedding `e_t` and base frame probability `p_base` per frame. *(DINOv3 backbones `dinov3_vitl16` / `dinov3` are explicitly blocked in `prototype/backend/settings.py` and `models.py`.)*
2. **Trainable Temporal Head (`P3_Temporal_PE` — `TemporalConsistencyHead`, `3.5 MB`):** A 2-layer Bidirectional GRU reading three aligned streams across the sequence:
   - Frame embeddings `e_t`
   - Normalized frame-to-frame deltas `e_t - e_{t-1}` (detects flicker)
   - `11` scalar temporal cues (L2 delta norms, cosine drift, base logits & frame-to-frame probability jitter, bounding-box motion, normalized `dt`, SCRFD quality `q_t`)
   - Combined via **quality-masked attention pooling + max pooling** + a learned residual skip from base logits.
3. **Why it generalizes to social-media clips:** Trained with **Twin-View Consistency Loss** (clean + H.264/blur/resize degraded video twins) so normal compression does not trigger false alarms. Stage 1 alone jumps from **`68.77%` → `86.52%` BalAcc** (and **`91.42%`** across all 21 `Celeb-DF++` methods).

### Step 5 — Stage-1 Decision Gate (`T* = 0.9564`)
`P3_Temporal_PE` outputs clip probability `p_s1 ∈ [0, 1]`:
- **If `p_s1 >= 0.9564` → Early Exit (`possible_alteration` / FAKE):** Stage 1 is highly confident. We **skip Stage 2** completely, saving **`67.94%`** of heavy VLM GPU inference (`2,935 / 4,320` clips).
- **If `p_s1 < 0.9564` → Escalate to Stage 2 (`Skyra-RL`):**
  - *Why escalate low scores too?* A slick **full-scene AI video (e.g., Sora, Luma, Kling)** can have a clean-looking face crop (`p_s1 ~ 0.31`) while breaking physics in hands, lighting, or background. Escalating below `0.9564` lets Stage 2 check the full scene before marking it real.

### Step 6 — Stage 2: Selective Full-Scene VLM (`Skyra-RL`, 7B)
- Invoked **only** when Stage 1 is below `T* = 0.9564` or when `has_face = False` (`32.06%` of clips in our benchmark).
- Samples **16 uniform full-scene frames (`256p`)** into **4-bit NF4 `JoeLeelyf/Skyra-RL`** (`Qwen2.5-VL 7B`).
- Outputs continuous `p_s2` (`threshold = 0.50`) plus structured `<think>...</think>` Chain-of-Thought artifact tags (`<type>... in <t>... at <bbox>...`).
- **Impact:** Rescues **`436` hard fakes vs. only `23` added FPs (`19.0 : 1`)**, lifting 100% zero-shot commercial T2V (`AIGVDBench`) from `53.10%` → **`86.80%` BalAcc**.

### Step 7 — Governance Packaging (`prototype/`)
`combine_cascade_prediction()` fuses the decision cleanly and saves annotated keyframes, `112²` / `336²` face crops, timeline probabilities, and Skyra reasoning into `prototype/data/evidence/` alongside the actor's monitoring consent and commercial licences.

---

## 3. Source-of-Truth Benchmark Results (`N = 4,320` Held-Out Videos, 35 Generators)

Strict zero-leakage protocol: `3,678` Train / `642` Val (`0` AIGVDBench, `0` WildYT) tested on `4,320` disjoint held-out videos (`770` Real, `3,550` Fake):

| System / Stage | Operating Threshold | **BalAcc (95% CI)** | **RawAcc** | **AUROC** | TPR | TNR | Stage-2 GPU Saved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base Frozen `GenD (PE-L)` | `0.9030` | `68.77% (±1.38%)` | `57.36%` | `0.7122` | `51.0%` | `86.5%` | — |
| Stage 1 `P3_Temporal_PE` (Alone) | `0.9564` | `86.52% (±1.02%)` | `82.94%` | `0.8626` | `81.0%` | `92.1%` | — |
| **Final Cascade (`P3_Temporal_PE -> Skyra-RL`)** | `0.9564 -> 0.50` | **`91.17% (±0.85%)`** | **`92.50%`** | **`0.9327`** | **`93.2%`** | **`89.1%`** | **`67.94%`** |

**Per-Tier Cascade Breakdown (`BalAcc` / `AUROC`):**
- `Tier1_CelebDFv2` (`150` Fake / `270` Real): **`90.37%` / `0.9594`**
- `Tier2_CelebDFpp` (`2,100` Fake across 21 FR/FS/TF methods / `270` Real): **`91.42%` / `0.9666`** (all 21 methods `>= 86.7%`)
- `Tier3A_CivicBench` (`800` Open T2V / `500` Real): **`91.75%` / `0.9238`**
- `Tier3B_AIGVDBench` (`500` Commercial T2V — **100% Zero-Shot**): **`86.80%` / `0.8561`** (`Luma 93.5%`, `Sora 93.5%`, `Gen-3 89.0%`, `Kling 88.0%`, `Vidu 70.0%`)

---

## 4. How Each Teammate's Part Connects

### A. For Haris (`prototype/` Marketplace & Review UI)
- **Where the AI pipeline runs:** [`prototype/backend/analysis.py`](../prototype/backend/analysis.py), [`prototype/backend/models.py`](../prototype/backend/models.py), and [`prototype/backend/settings.py`](../prototype/backend/settings.py).
- **Important local weights file (`gitignored`):** Because `weights/` is excluded from git, copy **`weights/p3_temporal_pe.pt`** (`3.59 MB`) into `weights/` locally (automatically selected when `perception_encoder` is active; otherwise falls back with a documented limitation).
- **Useful Environment Flags:**
  - `FYP_DISABLE_GEND=1` — skips downloading `GenD_PE_L` (~2.5 GB) when doing fast UI/identity-only checks on low disk/CPU.
  - `FYP_ENABLE_SKYRA=1` — enables Stage-2 `Skyra-RL` on a `>=12 GB` CUDA GPU (off by default on CPU machines).
  - **DINOv3 block:** `dinov3_vitl16` and `dinov3` are intentionally rejected before download/load.
- **Known Integration Bug to Watch:** In `prototype/backend/models.py`, `_load_skyra()` currently imports `SkyraDetector` (`model_key=...`) instead of `SkyraVideoDetector` (`model_id="JoeLeelyf/Skyra-RL"`), and `analysis.py` does not yet treat `verdict == "Error"` as a failed stage. *(Note: this only affects `prototype/` when `FYP_ENABLE_SKYRA=1`; our `100/tech` Kaggle benchmark scripts import `SkyraVideoDetector` directly and are completely unaffected.)*

### B. For Arshi (`capture/` YouTube Crawler Branch)
- `capture/` already shares our repo's exact **`SCRFD` + `ArcFace` (`src/pipeline`)** modules in `capture/face_verify.py` for upstream actor confirmation and `split_screen` filtering.
- Two ready-made hand-off boundaries connect `capture/` → AI Pipeline → `prototype/`:
  1. **Via `prototype` UI queue:** Poll `capture`'s `GET /api/analysis/queue` and submit confirmed clips to `prototype`'s **`POST /api/ingest`** (documented in [`prototype/docs/SCRAPER_ADAPTER.md`](../prototype/docs/SCRAPER_ADAPTER.md)), then sync verdicts back via `POST /api/videos/{id}/analysis`.
  2. **Headless GPU Worker:** Run `python -m capture.ai_worker --api <capture_url>` with `AI_CLASSIFIER="module:fn"` wrapping Stage 1 (`P3_Temporal_PE`) → Stage 2 (`Skyra-RL`).

---

## 5. Hardware Profiles & Evaluator Q&A Cheat-Sheet

| Setup | What Runs | Typical Speed | Where to Use |
| :--- | :--- | :--- | :--- |
| **CPU Laptop (no CUDA)** | `SCRFD` + `ArcFace` + `GenD PE-L` + `P3_Temporal_PE` (**Stage 1**) | ~30–90 s / clip | Offline demo of actor face-swap / reenactment / talking-face monitoring |
| **CUDA GPU (`>= 12–16 GB` VRAM)** | **Full 2-Stage Cascade (`P3_Temporal_PE` + 4-bit `Skyra-RL`)** | ~2–4 s (Stage 1) / ~15–25 s (Stage 2) | Full demo incl. zero-shot Sora/Luma T2V, no-face scenes & CoT reasoning |

### Quick Answers for Common Evaluator Questions
1. **Why not just run `Skyra-RL` on every video?**  
   Running a 7B VLM on every clip is slow (~15–25s/video on T4) and unnecessary for face manipulations. Our lightweight Stage 1 (`P3_Temporal_PE`, `3.5 MB`) handles `91.42%` BalAcc on `Celeb-DF++` and exits early on **`67.94%`** of clips.
2. **Why escalate scores *below* `0.9564` instead of only a narrow uncertain band `[0.4, 0.6]`?**  
   On full-scene commercial AI clips (like Sora or Luma), face crops alone often score low (`~0.3`) because the artifact is in hands or background physics. Sending `< 0.9564` to Stage 2 is what boosts zero-shot `AIGVDBench` from `53.1%` to **`86.8%`**.
3. **Why train `P3_Temporal_PE` instead of fine-tuning `GenD PE-L`?**  
   Keeping `GenD PE-L` frozen preserves broad pretrained features, fits fast CPU/laptop extraction, avoids overfitting on smaller train splits, and lets a `3.5 MB` temporal BiGRU learn inter-frame flicker + Twin-View compression invariance cleanly.
4. **How do you guarantee no test leakage?**  
   `Celeb-DF v2` is identity-disjoint, `Celeb-DF++` enforces globally unused video basenames across Train/Val and Test, and **0 `AIGVDBench`** clips appear in Train/Val (100% zero-shot test).
5. **Why `Balanced Accuracy` instead of only `Raw Accuracy`?**  
   Our held-out test benchmark contains `3,550` fake videos vs. `770` real videos across 35 generators. `BalAcc` weights Fake detection (`TPR = 93.2%`) and Real preservation (`TNR = 89.1%`) equally so majority-class dominance cannot inflate scores.
