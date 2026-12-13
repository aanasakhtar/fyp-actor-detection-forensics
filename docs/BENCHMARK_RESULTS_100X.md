# Source-of-Truth Benchmark Results (`100 Samples / Technique`, `N = 4,320`)
## 1. Executive Summary & Architecture
This document records the canonical **100-samples-per-technique Source-of-Truth benchmark** for our two-stage hybrid deepfake & AI-video forensic cascade on branch `scale-100x` (merged into `main`):
- **Stage 1 (Fast Face & Temporal Forensics):** Frozen `GenD (PE-L)` visual backbone paired with a lightweight **Priority-3 Temporal Consistency BiGRU (`P3_Temporal_PE`, `3.5 MB`)** trained over `16` paired-temporal frames (`8` anchors × `stride=2`), embedding frame-to-frame deltas (`e_t - e_{t-1}`), `11` geometric/logit temporal cues, and Twin-View social-media compression consistency (`T* = 0.9564`, macro-domain balanced Youden threshold).
- **Stage 2 (Selective Vision-Language Reasoning):** `JoeLeelyf/Skyra-RL` (7B VLM, 4-bit NF4, `16` frames, `512` max reasoning tokens) invoked **only** when Stage 1 is uncertain (`p_stage1 < 0.9564`) or when no face is detected (`has_face = False`).
- **Evaluation Metrics:** Strictly **Balanced Accuracy (`BalAcc` with 95% CI)**, **Raw Accuracy (`RawAcc`)**, and **AUROC**.

## 2. Dataset & Zero-Leakage Protocol
| Split | Total Videos | Real Breakdown | Fake Breakdown | Leakage Safeguards |
| :--- | :---: | :--- | :--- | :--- |
| **Train / Val** | `4,320` (`3,678` Train / `642` Val) | `1,120` (`Celeb-real 410`, `YouTube-real 210`, `CivicBench-Real 500`) | `3,200` (`Celeb-DF v2 300`, `Celeb-DF++ 100×21 = 2,100`, `CivicBench 100×8 = 800`) | Identity-disjoint (`Celeb-DF v2`), globally unused filenames (`Celeb-DF++`), **0 `AIGVDBench`**, **0 `WildYT`** |
| **Held-Out Test** | **`4,320`** | `770` (`Celeb-real 180`, `YouTube-real 90`, `CivicBench-Real 500`) | **`3,550`** across **35 methods** (`Celeb-DF v2 150`, `Celeb-DF++ 100×21 = 2,100`, `CivicBench 100×8 = 800`, `AIGVDBench 100×5 = 500`) | All `Tier3B AIGVDBench` commercial generators are **100% Zero-Shot** |

## 3. Overall Headline Results (`N = 4,320` Held-Out Videos)
| System | Threshold `T*` | **BalAcc (95% CI)** | **RawAcc** | **AUROC** | TPR | TNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 1 :: Base `GenD (PE-L)` (Frozen) | `0.9030` | **68.77% (±1.38%)** | **57.36%** | **0.7122** | `51.0%` | `86.5%` |
| Stage 1 :: `P3_Temporal_PE` (Adapted) | `0.9564` | **86.52% (±1.02%)** | **82.94%** | **0.8626** | `81.0%` | `92.1%` |
| **Final Cascade (`P3_Temporal_PE -> Skyra-RL`)** | `0.5000` | **91.17% (±0.85%)** | **92.50%** | **0.9327** | `93.2%` | `89.1%` |

### Cascade Compute & Rescue Audit
- **Stage-1 Early Exit (Compute Saved):** `2935 / 4320` (**`67.94%` heavy VLM GPU compute saved**)
- **Escalated to Stage 2 (`Skyra-RL`):** `1385` videos (`376` no-face + `1,009` below threshold `0.9564`)
- **Stage-2 Rescue vs. False Positive Ratio:** **`436` fakes rescued** vs. **`23` added false positives** (**19.0 : 1**)
- **Missing Stage-2 Predictions:** `0` (`100%` Stage-2 completion across all escalated clips)

## 4. Evolution Across Project Milestones
| Milestone | Test Set | Stage-1 Head | **BalAcc** | **RawAcc** | **AUROC** | GPU Saved |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Baseline Cascade (Zip 2)** | `N = 2,078` | Frozen `GenD Ens` (`T*=0.885`) | `77.38%` | `72.33%` | `0.8519` | `30.60%` |
| **Adapted Cascade v2** | `N = 2,078` | `P3_Temporal_PE` (`T*=0.8797`) | `89.20%` | `88.02%` | `0.9343` | `49.60%` |
| **100/Tech Source-of-Truth (`scale-100x`)** | **`N = 4,320`** | **`P3_Temporal_PE` (`T*=0.9564`)** | **`91.17% (±0.85%)`** | **`92.50%`** | **`0.9327`** | **`67.94%`** |

## 5. Per-Tier & Per-Super-Category Breakdown
### By Benchmark Tier
| Tier | `N_Fake` / `N_Real` | Base `PE-L` (`BalAcc` / `AUROC`) | Stage-1 `P3_Temporal_PE` (`BalAcc` / `AUROC`) | **Final Cascade `BalAcc (95% CI)`** | **RawAcc** | **AUROC** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Tier1_CelebDFv2` | `150` / `270` | `86.44%` / `0.9571` | `90.37%` / `0.9594` | **90.37% (±2.82%)** | **89.52%** | **0.9594** |
| `Tier2_CelebDFpp` | `2100` / `270` | `76.85%` / `0.8658` | `91.42%` / `0.9666` | **91.42% (±1.13%)** | **94.51%** | **0.9666** |
| `Tier3A_CivicBench` | `800` / `500` | `65.61%` / `0.6905` | `89.30%` / `0.9140` | **91.75% (±1.50%)** | **92.15%** | **0.9238** |
| `Tier3B_AIGVDBench` | `500` / `500` | `48.60%` / `0.2413` | `53.10%` / `0.2849` | **86.80% (±2.10%)** | **86.80%** | **0.8561** |

### By Manipulation / Generation Super-Category
| Super-Category | `N_Fake` / `N_Real` | Base `PE-L` `BalAcc` | Stage-1 `P3_Temporal_PE` `BalAcc` | **Final Cascade `BalAcc (95% CI)`** | **RawAcc** | **AUROC** | TPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FR` | `700` / `270` | `69.21%` | `91.56%` | **91.56% (±1.75%)** | **93.40%** | **0.9680** | `95.7%` |
| `FS` | `850` / `270` | `84.78%` | `90.59%` | **90.59% (±1.71%)** | **92.23%** | **0.9589** | `93.8%` |
| `T2V_Commercial` | `500` / `500` | `48.60%` | `53.10%` | **86.80% (±2.10%)** | **86.80%** | **0.8561** | `83.6%` |
| `T2V_Open` | `800` / `500` | `65.61%` | `89.30%` | **91.75% (±1.50%)** | **92.15%** | **0.9238** | `93.5%` |
| `TF` | `700` / `270` | `76.92%` | `92.06%` | **92.06% (±1.70%)** | **94.12%** | **0.9728** | `96.7%` |

### Held-Out Real Subset Specificity (`TNR`)
| Real Subset | `N_Real` | Base `PE-L` | Stage-1 `P3_Temporal_PE` | **Final Cascade** |
| :--- | :---: | :---: | :---: | :---: |
| `Celeb-real` | `180` | `97.8%` | `87.2%` | **`87.2%`** |
| `CivicBench-Real` | `500` | `81.6%` | `94.6%` | **`90.0%`** |
| `YouTube-real` | `90` | `91.1%` | `87.8%` | **`87.8%`** |

## 6. Complete 35-Method Breakdown (`100` Samples/Method)
**34 / 35 generators exceed `86.7%` BalAcc**, with **`Vidu` (`70.0%`)** as the sole zero-shot outlier.

| Tier | Category | Method | `N_Fake` | Base `PE-L` `BalAcc` | Stage-1 `P3_PE` `BalAcc` | **Cascade `BalAcc (95% CI)`** | **RawAcc** | **AUROC** | TPR |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Tier1_CelebDFv2` | `FS` | `Celeb-synthesis` | `150` | `86.44%` | `90.37%` | **90.37% (±2.82%)** | **89.52%** | **0.9594** | `93.3%` |
| `Tier2_CelebDFpp` | `FR` | `FSRT` | `100` | `69.78%` | `93.20%` | **93.20% (±2.57%)** | **90.54%** | **0.9792** | `99.0%` |
| `Tier2_CelebDFpp` | `FR` | `MCNET` | `100` | `76.28%` | `93.20%` | **93.20% (±2.57%)** | **90.54%** | **0.9739** | `99.0%` |
| `Tier2_CelebDFpp` | `FR` | `DaGAN` | `100` | `62.28%` | `92.20%` | **92.20% (±2.73%)** | **90.00%** | **0.9674** | `97.0%` |
| `Tier2_CelebDFpp` | `FR` | `HyperReenact` | `100` | `68.78%` | `92.20%` | **92.20% (±2.73%)** | **90.00%** | **0.9754** | `97.0%` |
| `Tier2_CelebDFpp` | `FR` | `LIA` | `100` | `72.28%` | `92.20%` | **92.20% (±2.73%)** | **90.00%** | **0.9759** | `97.0%` |
| `Tier2_CelebDFpp` | `FR` | `TPSMM` | `100` | `74.78%` | `91.20%` | **91.20% (±2.89%)** | **89.46%** | **0.9691** | `95.0%` |
| `Tier2_CelebDFpp` | `FR` | `LivePortrait` | `100` | `60.28%` | `86.70%` | **86.70% (±3.46%)** | **87.03%** | **0.9354** | `86.0%` |
| `Tier2_CelebDFpp` | `FS` | `UniFace` | `100` | `96.78%` | `93.70%` | **93.70% (±2.48%)** | **90.81%** | **0.9847** | `100.0%` |
| `Tier2_CelebDFpp` | `FS` | `BlendFace` | `100` | `95.28%` | `93.20%` | **93.20% (±2.57%)** | **90.54%** | **0.9801** | `99.0%` |
| `Tier2_CelebDFpp` | `FS` | `HifiFace` | `100` | `88.28%` | `91.20%` | **91.20% (±2.89%)** | **89.46%** | **0.9656** | `95.0%` |
| `Tier2_CelebDFpp` | `FS` | `InSwapper` | `100` | `90.78%` | `91.20%` | **91.20% (±2.89%)** | **89.46%** | **0.9694** | `95.0%` |
| `Tier2_CelebDFpp` | `FS` | `SimSwap` | `100` | `65.28%` | `89.70%` | **89.70% (±3.10%)** | **88.65%** | **0.9384** | `92.0%` |
| `Tier2_CelebDFpp` | `FS` | `GHOST` | `100` | `80.28%` | `88.20%` | **88.20% (±3.29%)** | **87.84%** | **0.9447** | `89.0%` |
| `Tier2_CelebDFpp` | `FS` | `MobileFaceSwap` | `100` | `74.28%` | `87.20%` | **87.20% (±3.40%)** | **87.30%** | **0.9290** | `87.0%` |
| `Tier2_CelebDFpp` | `TF` | `EDTalk` | `100` | `90.78%` | `93.70%` | **93.70% (±2.48%)** | **90.81%** | **0.9893** | `100.0%` |
| `Tier2_CelebDFpp` | `TF` | `Real3DPortrait` | `100` | `87.28%` | `93.70%` | **93.70% (±2.48%)** | **90.81%** | **0.9890** | `100.0%` |
| `Tier2_CelebDFpp` | `TF` | `AniTalker` | `100` | `83.28%` | `92.70%` | **92.70% (±2.65%)** | **90.27%** | **0.9728** | `98.0%` |
| `Tier2_CelebDFpp` | `TF` | `EchoMimic` | `100` | `64.78%` | `92.70%` | **92.70% (±2.65%)** | **90.27%** | **0.9702** | `98.0%` |
| `Tier2_CelebDFpp` | `TF` | `FLOAT` | `100` | `77.28%` | `92.20%` | **92.20% (±2.73%)** | **90.00%** | **0.9764** | `97.0%` |
| `Tier2_CelebDFpp` | `TF` | `IP_LAP` | `100` | `76.78%` | `92.20%` | **92.20% (±2.73%)** | **90.00%** | **0.9690** | `97.0%` |
| `Tier2_CelebDFpp` | `TF` | `SadTalker` | `100` | `58.28%` | `87.20%` | **87.20% (±3.40%)** | **87.30%** | **0.9431** | `87.0%` |
| `Tier3A_CivicBench` | `T2V_Open` | `CivicBench_SANA-Video` | `100` | `71.30%` | `90.30%` | **95.00% (±1.74%)** | **91.67%** | **0.9515** | `100.0%` |
| `Tier3A_CivicBench` | `T2V_Open` | `CivicBench_Kandinsky5` | `100` | `51.30%` | `95.30%` | **94.00% (±1.90%)** | **91.33%** | **0.9396** | `98.0%` |
| `Tier3A_CivicBench` | `T2V_Open` | `CivicBench_LTX-Video` | `100` | `71.80%` | `78.80%` | **93.00% (±2.04%)** | **91.00%** | **0.9262** | `96.0%` |
| `Tier3A_CivicBench` | `T2V_Open` | `CivicBench_Wan2.1-1.3B` | `100` | `64.80%` | `92.80%` | **92.00% (±2.17%)** | **90.67%** | **0.9116** | `94.0%` |
| `Tier3A_CivicBench` | `T2V_Open` | `CivicBench_Mochi1` | `100` | `71.80%` | `93.80%` | **91.50% (±2.23%)** | **90.50%** | **0.9025** | `93.0%` |
| `Tier3A_CivicBench` | `T2V_Open` | `CivicBench_HunyuanVideo-1.5` | `100` | `71.30%` | `91.80%` | **90.50% (±2.35%)** | **90.17%** | **0.9214** | `91.0%` |
| `Tier3A_CivicBench` | `T2V_Open` | `CivicBench_CogVideoX1.5` | `100` | `62.80%` | `83.30%` | **89.00% (±2.50%)** | **89.67%** | **0.9103** | `88.0%` |
| `Tier3A_CivicBench` | `T2V_Open` | `CivicBench_Wan2.2-5B` | `100` | `59.80%` | `88.30%` | **89.00% (±2.50%)** | **89.67%** | **0.9274** | `88.0%` |
| `Tier3B_AIGVDBench` | `T2V_Commercial` | `AIGVDBench_Luma` | `100` | `50.30%` | `53.30%` | **93.50% (±1.97%)** | **91.17%** | **0.9687** | `97.0%` |
| `Tier3B_AIGVDBench` | `T2V_Commercial` | `AIGVDBench_Sora` | `100` | `48.30%` | `52.80%` | **93.50% (±1.97%)** | **91.17%** | **0.9613** | `97.0%` |
| `Tier3B_AIGVDBench` | `T2V_Commercial` | `AIGVDBench_Gen3` | `100` | `46.80%` | `49.30%` | **89.00% (±2.50%)** | **89.67%** | **0.9219** | `88.0%` |
| `Tier3B_AIGVDBench` | `T2V_Commercial` | `AIGVDBench_Kling` | `100` | `48.80%` | `55.30%` | **88.00% (±2.60%)** | **89.33%** | **0.8828** | `86.0%` |
| `Tier3B_AIGVDBench` | `T2V_Commercial` | `AIGVDBench_Vidu` | `100` | `48.80%` | `54.80%` | **70.00% (±3.67%)** | **83.33%** | **0.5456** | `50.0%` |

## 7. Benchmark Dashboard
![Source-of-Truth 100/Tech Dashboard](assets/source_of_truth_100_dashboard.png)

## 8. Key Takeaways & Reproducibility
1. **Stage-1 Temporal Modeling Solves Face Manipulation:** Adding `P3_Temporal_PE` (+`11` temporal cues, frame-to-frame deltas, Twin-View compression consistency) lifts Face-Reenactment (`FR`) from `69.21% -> 91.56%` and Talking-Face (`TF`) from `76.92% -> 92.06%`, putting all `21` `Celeb-DF++` methods between `86.70%` (`LivePortrait`) and `93.70%` (`UniFace`, `EDTalk`, `Real3DPortrait`).
2. **Stage-2 `Skyra-RL` Provides Zero-Shot Commercial T2V Coverage:** Frozen/adapted Stage-1 face detectors perform near chance on full-scene commercial generators (`Tier3B_AIGVDBench` = `48.60%`–`53.10%` BalAcc). Selective Stage-2 VLM reasoning lifts `AIGVDBench` to **`86.80%`** overall (`Sora 93.50%`, `Luma 93.50%`, `Gen-3 89.00%`, `Kling 88.00%`, `Vidu 70.00%`) while saving **`67.94%`** of Stage-2 GPU inference.
3. **Reproduction Notebooks:**
   - **Phase A (Stage-1 Feature Extraction & Head Training):** `notebooks/kaggle_100x_phase_a_stage1.ipynb`
   - **Phase B (Selective Stage-2 `Skyra-RL` & Final Evaluation):** `notebooks/kaggle_100x_phase_b_skyra.ipynb`
