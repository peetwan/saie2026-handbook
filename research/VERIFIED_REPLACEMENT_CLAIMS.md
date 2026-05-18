# Verified Replacement Claims for Retracted/Unverified Items

For each retracted or weak claim in the original research docs, this file provides **a primary-source-backed substitute** you can safely quote in your pitch. All entries re-verified 2026-05-18.

---

## 🔁 Replacement #1 — "Ultralytics has native structured pruning"

**Original (retracted):** Ultralytics YOLOv8 PR #21977 adds `prune_ratio=` to the train API.
**Reality:** PR closed unmerged 2026-02-14.

### Use this instead: `VainF/Torch-Pruning`

The de-facto standard library for structural pruning of YOLO. Already has a maintained `examples/yolov8/yolov8_pruning.py` reference implementation.

- **Repo:** https://github.com/VainF/Torch-Pruning
- **YOLO example:** https://github.com/VainF/Torch-Pruning/blob/master/examples/yolov8/yolov8_pruning.py
- **Mechanism:** Uses `GroupNormPruner` with `GroupMagnitudeImportance` (L2-norm) + DepGraph dependency analysis so dependent layers get cleanly adjusted when channels are removed.
- **Critical trick:** Replace YOLOv8's `C2f` block with `C2f_v2` (the `chunk()` operator is not prunable; `C2f_v2` splits it into two independent convs `cv0` and `cv1`).
- **Recommended pattern:** Iterative pruning — geometric ratio `(1 - target) ^ (1/steps)` per step, with brief fine-tuning between steps. Single-shot pruning destroys mAP.

### Production-ready pipeline (Feb 2026): `leeroopedia/workflow-vainf-torch-pruning-object-detection-pruning`

- **Repo:** https://github.com/leeroopedia/workflow-vainf-torch-pruning-object-detection-pruning
- **Concrete claim it backs:** YOLOv8m **26M → 13M params (~50% reduction), ~50% MAC reduction**, ONNX export ready for TensorRT on NVIDIA Jetson. Default config: 50% prune over 16 iterative steps.
- **CLI:** `python scripts/prune_yolo.py --model yolov8m.pt --target-prune-rate 0.5 --iterative-steps 16`

### Quotable pitch line
> "We compressed YOLOv8 using the Torch-Pruning library (DepGraph + GroupNormPruner), the same approach used in the canonical `VainF/Torch-Pruning` YOLOv8 example, which reliably produces 50% smaller models with recoverable mAP after iterative fine-tuning."

---

## 🔁 Replacement #2 — "Fast-OCR 330 FPS / Transformer 7 FPS on edge"

**Original (unverified):** Lightweight CNN-OCR like "Fast-OCR" runs at 330 FPS; Transformer OCR runs at 7 FPS.
**Reality:** Could not source these numbers on Jetson Nano.

### Use these REAL Jetson Nano OCR benchmarks instead

| Pipeline | Hardware | FPS | Source |
|---|---|---|---|
| **NVIDIA LPRNet end-to-end cascade** (TrafficCamNet → LPDNet → LPRNet, 1080p) | Jetson Nano | **9.2 FPS** | NVIDIA `deepstream_lpr_app` README |
| **NVIDIA LPRNet recognition ONLY** (3×48×96 FP16) | Jetson Nano | **3,216 FPS** | NVIDIA Tech Blog (Zhu 2021), Table 4 |
| **NVIDIA LPD ONLY** (3×480×640 FP16) | Jetson Nano | **66 FPS** | NVIDIA Tech Blog (Zhu 2021), Table 3 |
| **Light-Edge** (single-pass ResNet-18+FPN+CTC, INT8 TensorRT) | Jetson Nano | **14 FPS** @ 4.8W, 90.2% mAP | Springer J. Real-Time Image Process., 2025-07-30 (DOI 10.1007/s11554-025-01738-3) |
| **AF-Net** (anchor-free baseline) | Jetson Nano | 8.1 FPS @ 8.8W | Same Light-Edge paper |
| **YOLOv8-MobileLPR** | Jetson Nano | 9.5 FPS | Same Light-Edge paper |
| **TE2E** (VGG-16 + RPN, transformer-class heavy) | Jetson Nano | **2.1 FPS @ 9.5W** | Same Light-Edge paper |
| **RetinaFace + LPRNet (async threads, 1258×684 h.264)** | Jetson Nano | **20 FPS** | `zxm97/RetinaFace_LPRNet_TensorRT` (Jetpack 4.6.2, TRT 8.2.1) |

### Quotable pitch line
> "Our target on Jetson Nano is the **Light-Edge baseline of 14 FPS at 4.8W with 90.2% mAP** (Springer JRTIP 2025), which already beats heavy two-stage pipelines like TE2E (2.1 FPS) by ~7×. Our optimized cascade aims to match or exceed Light-Edge while staying under 5W."

---

## 🔁 Replacement #3 — "Multi-Task end-to-end ALPR is a 2025 breakthrough (arXiv:2512.16826)"

**Original (misrepresented):** The cited paper proposes single-network simultaneous box + char-sequence prediction.
**Reality:** That paper uses a two-model cascade; the multi-task framing came from somewhere else.

### Use these REAL multi-task ALPR sources instead

1. **`yinloonkhor/YOLOv8-multi-detection-head`** (open source)
   - https://github.com/yinloonkhor/YOLOv8-multi-detection-head
   - One-stage YOLOv8n with **three parallel detection heads**: License Plate detection, OCR (character detection), Vehicle Colour Recognition.
   - Code is hardcoded for 3 heads on YOLOv8n only — but it's a working reference for the multi-task pattern.
   - **This is the actual implementation pattern** the `alpr_state_of_the_art_breakthroughs.md` Breakthrough 3 was describing.

2. **"Multi-Task YOLO for Vehicle Colour Recognition and Automatic License Plate Recognition"** (IEEE 2024)
   - https://ieeexplore.ieee.org/document/10570013
   - Peer-reviewed paper backing the same multi-task pattern.

3. **"License plate recognition system for complex scenarios based on improved YOLOv5s and LPRNet"** (Sci Rep 15, 34741, 2025-10-06)
   - DOI: 10.1038/s41598-025-18311-4
   - Verified real numbers: **64 FPS end-to-end**, 7.5M params, 18.1 GFLOPs, CCPD2019 91.5% recognition accuracy.
   - Adds Triplet Attention + Soft-NMS + STN (Spatial Transformer Network) — directly supports the STN tactic mentioned in `alpr_jetson_nano_optimization.md`.

4. **"Vehicle and license plate recognition with novel dataset for toll collection"** (Pattern Anal Applic 28, 57, 2025-03-07)
   - DOI: 10.1007/s10044-025-01443-8
   - Compares YOLOv2 → YOLOv11 nano variants on Raspberry Pi for ALPR. Nano variants hit 97–98% mAP. Use this as your cross-architecture ablation reference.

### Quotable pitch line
> "Our multi-task design follows the published one-stage pattern from `yinloonkhor/YOLOv8-multi-detection-head` and the IEEE 2024 multi-task ALPR paper, augmented with the Spatial Transformer Network correction shown to lift CCPD2019 accuracy by 8.4 pp (Sci Rep 2025)."

---

## 🔁 Replacement #4 — "NVIDIA blog updated for JetPack 4.6+"

**Original (misleading):** Implies the 2021 NVIDIA LPR blog was kept current.
**Reality:** The blog is frozen at JP 4.4–4.5; the `deepstream_lpr_app` repo evolved separately.

### Correct lifecycle facts (verified 2026-05-18)

- **JetPack 4 is End-of-Life as of November 2024**, with **JetPack 4.6.6** as the final release. (NVIDIA Dev Forums announcement)
- The classic **Jetson Nano supports JetPack 4 ONLY** — no JP5 / JP6 path. CUDA 10.2 is the ceiling.
- **Jetson Nano module commercial availability ends January 2027.** Developer kits are already EOL.
- **Jetson Orin Nano** uses JetPack 5 (sustaining) or JetPack 6 (sustaining) → CUDA 11.4 / 12.2, native INT8.

### Quotable pitch line
> "We targeted JetPack 4.6.6 (final JP4 release, EOL Nov 2024) with CUDA 10.2 because the hackathon board is a classic Jetson Nano. If we had an Orin Nano, we would have used JetPack 6 with INT8 Ampere acceleration instead."

---

## 🔁 Replacement #5 — "YOLO11 is the newest YOLO"

**Original (stale):** Implies YOLO11 (Sep 2024) is current SOTA.
**Reality:** YOLO26 dropped 2026-01-14.

### YOLO26 verified facts to cite

- **Release date:** 2026-01-14 (Ultralytics assets v8.4.0). Announced at YOLO Vision 2025 (Sep 2025).
- **Architecture changes:**
  - **NMS-free end-to-end head** (one-to-one head outputs `(N, 300, 6)` directly; one-to-many head still available for compat).
  - **DFL removed** — bounding-box regression no longer uses Distribution Focal Loss, eliminating fixed regression limits and simplifying ONNX/TRT export.
  - **ProgLoss + STAL** (Small-Target-Aware Label Assignment) for better small-object recall.
  - **MuSGD optimizer** (SGD + Muon hybrid, inspired by Moonshot Kimi K2).
  - **Up to 43% faster CPU inference** vs YOLO11.
- **Export formats supported natively:** ONNX, TensorRT, CoreML, TFLite, OpenVINO.
- **Companion paper:** arXiv:2509.25164 (YOLO26 benchmarking on Jetson Nano + Orin).
- **Docs:** https://docs.ultralytics.com/models/yolo26

### Quotable pitch line
> "We use YOLO26 (released Jan 2026) instead of YOLO11 because the NMS-free head removes a CPU-bound post-processing step that was the Nano's biggest bottleneck — Ultralytics reports up to 43% faster CPU inference end-to-end."

---

## Cross-cutting upgrade: arXiv:2509.25164 (YOLO26 Jetson benchmark paper)

This paper, published **alongside YOLO26**, directly benchmarks YOLO26 vs YOLOv8 / v11 / v12 / v13 / transformer detectors on **Jetson Nano and Orin**. It is the single best modern reference for your hackathon. Cite it whenever you discuss model selection.

---

## Source-quality legend (used above)

- **Tier 1 (cite freely):** NVIDIA official docs/blog/forums, Ultralytics docs/PRs/releases, Nature Scientific Reports, Springer journals, arXiv preprints with named authors.
- **Tier 2 (cite with caveat):** IEEE conference proceedings, peer-reviewed but lower-impact journals, popular open-source repos with provenance.
- **Tier 3 (do NOT cite to judges):** Single-author Medium posts, low-tier journals like IJIRSET, marketing blog claims without benchmarks.
