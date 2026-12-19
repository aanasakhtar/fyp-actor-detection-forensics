# AI Forensic Pipeline — Architectural Diagram & Slide Blueprint

> [!NOTE]
> Use the Mermaid blocks below directly in GitHub/VS Code, **Mermaid Live Editor** (export SVG/PNG for slides), or **draw.io** (`Arrange -> Insert -> Advanced -> Mermaid...`).

---

## 1. Main Presentation Architecture (End-to-End Hybrid Cascade)

```mermaid
flowchart LR
    IN["Input Video (MP4 / MOV / WebM)"] --> VR["VideoReader: Paired-Temporal Sampling (8 Anchors x Stride 2 = 16 Frames)"]
    VR --> SCRFD["SCRFD-10G: Face Detection + 5-pt Landmarks + Quality q_t (+ 25% Padded Retry <= 640px)"]
    SCRFD --> FCHK{"Face Detected?"}

    FCHK -- "Yes (Face Track Present)" --> ID_ALIGN["align_face_5point (112x112 Crop)"]
    ID_ALIGN --> ARCFACE["ArcFace w600k_r50 (512-d L2 Embedding)"]
    ARCFACE --> REID["Cross-Cut ReID Track Merge (Non-Overlapping Shots, cos >= 0.55)"]
    REID --> GALLERY["Enrolled Actor Gallery Match (Cosine >= 0.45 -> Possible Match)"]
    GALLERY --> GOV

    FCHK -- "Yes (Face Track Present)" --> GD_ALIGN["align_face_gend (336x336 Context Crop)"]
    GD_ALIGN --> PEL["Frozen GenD PE-L (1024-d Embeddings + Base Logits; DINOv3 Excluded)"]
    PEL --> P3["P3_Temporal_PE (3.5 MB BiGRU + Deltas + 11 Cues; Twin-View Trained)"]
    P3 --> GATE{"Stage-1 Gate: p_s1 >= 0.9564?"}

    GATE -- "Yes (67.94% Early Exit — GPU Saved)" --> GOV
    GATE -- "No (p_s1 < 0.9564 — Escalate Uncertain)" --> SKYRA

    FCHK -- "No (No-Face Scene — Direct Route)" --> SKYRA["Stage 2: Skyra-RL (Qwen2.5-VL 7B, 4-bit NF4, 16 Full-Scene Frames -> Verdict + CoT Artifacts)"]
    SKYRA --> GOV

    GOV["Governance & Human Review (Identity Match | Alteration Score & CoT | Consent & Licences | Evidence Crops)"]
```

---

## 2. Technical Deep-Dive: Inside Stage-1 `P3_Temporal_PE` (`3.5 MB` Head)

Trained with **Twin-View Consistency Loss** (clean + video-consistent social-media degraded twins) and **macro-domain balanced Youden threshold** (`T* = 0.9564`):

```mermaid
flowchart TD
    E_IN["Frame Embeddings e_t [1, 16, 1024] from Frozen GenD PE-L"] --> E_PROJ["Embedding Projection + LayerNorm"]
    D_IN["Frame Deltas e_t - e_prev [1, 16, 1024]"] --> D_PROJ["Delta Projection + LayerNorm"]
    C_IN["11 Temporal Cues [1, 16, 11] (L2 Delta, Cosine Drift, Base Logits & Jitter, BBox Motion, dt, Quality)"] --> C_PROJ["Cue Projection + LayerNorm"]

    E_PROJ --> CAT["Concatenate + LayerNorm [1, 16, D]"]
    D_PROJ --> CAT
    C_PROJ --> CAT

    CAT --> GRU["2-Layer Bidirectional GRU + Residual Temporal Skip"]
    GRU --> ATTN["Quality-Masked Attention Pool (weighted by SCRFD q_t)"]
    GRU --> MAXP["Masked Temporal Max Pool"]

    ATTN --> COMB["Concatenate [1, 2D] -> MLP Classifier"]
    MAXP --> COMB
    BASE["Base PE-L Logits (Attention-Weighted Prior Skip)"] --> SUM["Add Logits"]
    COMB --> SUM
    SUM --> SIG["Sigmoid -> Clip Score p_s1 in [0, 1]"]
```

---

## 3. Full Product System Context

```mermaid
flowchart LR
    CAP["YouTube Capture Service (capture/: RSS + Search Crawler, Metadata Weak Labels, Face Confirm)"] --> AI["2-Stage AI Forensic Engine (src/pipeline: SCRFD -> ArcFace ReID -> P3_Temporal_PE -> Selective Skyra-RL)"]
    AI --> UI["Talent Marketplace & Review UI (prototype/: Actor Consent, Licences, Evidence Crops & CoT, Review Log)"]
```

---

## 4. Presentation Slide Blueprint Table

| Slide Block          | Exact Component / Checkpoint                                      | Input -> Output Shapes                                  | Decision Rule / Threshold                                                         | Suggested Slide Color Role      |
| :------------------- | :---------------------------------------------------------------- | :------------------------------------------------------ | :-------------------------------------------------------------------------------- | :------------------------------ |
| **Frame Sampling**   | `VideoReader` (`sample_paired_temporal` / uniform)                | Video file -> `[16, H, W, 3]` RGB + timestamps          | `8` anchors × `stride = 2` (`16` frames)                                          | Neutral Slate / Gray            |
| **Face Detection**   | `SCRFD-10G` (`buffalo_l`) + `_detect_with_padding`                | `[H, W, 3]` BGR -> `bbox [4]`, `kps [5,2]`, `q_t`       | `conf >= 0.50`; 25% border retry if `min(H,W) <= 640`; `0` faces -> Stage 2       | Steel Blue                      |
| **Identity & ReID**  | `align_face_5point` + `ArcFace w600k_r50` + `_merge_reid_tracks`  | `[112, 112, 3]` -> `512-d` L2 vector                    | Merge non-overlapping cuts at `cos >= 0.55`; match actor gallery at `cos >= 0.45` | Teal / Cyan                     |
| **Stage-1 Visual**   | Frozen `yermandy/GenD_PE_L` (`DINOv3` excluded)                   | `[T, 3, 336, 336]` -> `e_t [T, 1024]` + `p_base [T]`    | Frozen backbone on eval; `336x336` preserves blending boundary                    | Indigo                          |
| **Stage-1 Temporal** | `TemporalConsistencyHead` (`weights/p3_temporal_pe.pt`, `3.5 MB`) | `e_t`, `Δe_t`, `cues [11]`, `q_t` -> `p_s1 ∈ [0, 1]`    | If `p_s1 >= 0.9564` -> **Early Exit FAKE** (`67.94%` GPU saved)                   | Amber / Gold Gate               |
| **Stage-2 VLM**      | Selective `JoeLeelyf/Skyra-RL` (`Qwen2.5-VL 7B`, 4-bit NF4)       | `16` full-scene `256p` frames -> `p_s2` + `<think>` CoT | Invoked iff `p_s1 < 0.9564` or `no_face`; decision cutoff `p_s2 >= 0.50`          | Purple / Violet                 |
| **Governance UI**    | `combine_cascade_prediction` + `prototype/` FastAPI UI            | Identity + `p_s1`/`p_s2` + CoT + Consent/Licences       | Separate Identity, Alteration & Consent cards for human reviewer sign-off         | Emerald (Real) / Crimson (Fake) |

---
