# Research Folder Fact-Check Audit (2026-05-18)

Sources verified using Exa (web search/fetch) and Google (WebSearch). Each claim is marked:
- ✅ VERIFIED — claim matches a primary source
- ⚠️ PARTIAL / MISLEADING — core fact exists but the doc overstates, mis-dates, or distorts it
- ❌ UNVERIFIED / LIKELY HALLUCINATED — could not locate a primary source

---

## ✅ VERIFIED CLAIMS

### arXiv:2509.12918 — YOLOv8 compression pipeline
- Paper exists, submitted 2025-09-16 by Sabaghian, Keyvanrad, Moghadami.
- Abstract confirms YOLOv8m parameters drop **25.85M → 6.85M (73.51%)** and FPS jumps **45 → 68 FPS** after TensorRT export.
- ⚠️ Caveat: the "26 FPS PyTorch → 45 FPS pruned → 68 FPS TensorRT" chain in `jetson_edge_optimization_guide.md` only has the **45 → 68** segment in the abstract. The 26 FPS baseline figure is internal to the paper; treat as plausible but not abstract-level verified.
- Dataset is **VisDrone (aerial)**, not generic edge cases — this matters because results may not transfer 1:1 to ALPR / generic detection.

### arXiv:2512.16826 — Next-Generation LPR with YOLOv8
- Paper exists, submitted **2025-12-18** by Arslan Amin et al.
- BUT the paper is **a republication / preprint of a 2023 IEEE HONET conference paper** (Journal ref: HONET 2023). It is **not** a "Dec 2025 breakthrough."
- Content: YOLOv8 Nano for plate detection (mAP50 0.918), YOLOv8 Small for characters (mAP50 0.91). **No mention** of Multi-Task end-to-end ALPR or "Breakthrough 3" claims made in `alpr_state_of_the_art_breakthroughs.md`. The doc misrepresents what this paper proves.

### Jetson Nano hardware specs
- 128-core Maxwell GPU, Tegra X1 SoC, 4GB 64-bit LPDDR4, **25.6 GB/s** peak bandwidth, **472 GFLOPS FP16** (≈236 GFLOPS FP32) — all confirmed by NVIDIA datasheet.
- **No INT8 hardware support** on classic Jetson Nano — confirmed by NVIDIA dev forums & multiple sources. Jetson **Orin** Nano (Ampere) DOES support INT8.

### NVIDIA DeepStream LPR pipeline FPS
- **9.2 FPS on Jetson Nano** for full TrafficCamNet→LPDNet→LPRNet cascade — exactly matches the table in `NVIDIA-AI-IOT/deepstream_lpr_app` README and the NVIDIA Technical Blog (Feb 2021).
- All other docs cite this figure correctly.

### YOLO26 release + architecture
- Ultralytics YOLO26 announced at YOLO Vision 2025, models released **2026-01-14**.
- Confirmed: NMS-free end-to-end head, DFL removal, 43% faster CPU inference, MuSGD optimizer, ProgLoss + STAL.
- Companion paper: arXiv:2509.25164.

### Steel-defect / GhostNet paper (advanced_architectural_optimizations.md)
- Ma, S., Zhao, X., Wan, L. et al. — **Sci Rep 15, 8966 (2025-03-15)**. Verified.
- Confirmed numbers: **37% FLOPs reduction, 32% parameter reduction, +1.2% mAP** on YOLOv8n by adding GhostNet backbone + MPCA attention + SIoU loss. These match the doc claims exactly.

### Supporting GitHub repositories
- `marcoslucianops/DeepStream-Yolo` — exists, contains the custom YOLO parser the docs describe.
- `Qengineering/YoloV8-TensorRT-Jetson_Nano` — exists. FPS table: YOLOv8n at **19 FPS** on classic Nano, YOLOv8s at **9.25 FPS**, FP16 only. Repo explicitly notes "INT8 models don't give any FPS increase and mAP is significantly worse" — supports the FP16 recommendation in the docs.
- `danielsyahputra/yolo-distiller` — exists (Oct 2024, 87 stars). Confirmed CWD distillation API.
- `NVIDIA-AI-IOT/deepstream_lpr_app` — exists, table values match.

### TensorRT OOM on Jetson Nano (Ultralytics Issue #14751)
- Issue exists, users report the `Skipping tactic` OOM crash. Workspace-limit workaround is the official advice. ✅

### DeepStream frame-skipping (`interval=` in PGIE)
- Confirmed in NVIDIA NvMultiObjectTracker tuning guide. Real feature, recommended trick.

---

## ⚠️ PARTIAL / MISLEADING CLAIMS

### Ultralytics PR #21977 — "native structured pruning is merged"
- `fact_checked_references.md` claims this PR "was merged/evaluated."
- **Reality:** The PR was opened 2025-09-07 by `syedhamzamohiuddin`, **never merged**, marked Stale by the bot in Dec 2025, and **closed by github-actions on 2026-02-14** due to inactivity.
- Ultralytics YOLO **does NOT have native `prune_ratio=` in the released package** as of May 2026.
- Impact: If you plan to call `model.train(..., prune_ratio=0.5)` in the hackathon, **it will not work** out of the box. Use an external pruning library (e.g., `torch.nn.utils.prune`, `torch-pruning`, or the danielsyahputra/yolo-distiller-style fork) or apply pruning manually.

### "Late 2024" provenance of YOLO11
- `models_to_evaluate.md` says YOLO11 is "the newest (late 2024) architecture." Technically YOLO11 launched **September 30, 2024** — accurate. But by May 2026, **YOLO26 is the new SOTA**, not YOLO11. The doc was written before YOLO26 dropped (Jan 2026) and is now stale.

### `alpr_state_of_the_art_breakthroughs.md` Breakthrough 3 — Multi-Task ALPR
- The cited arXiv:2512.16826 paper does **not** propose end-to-end multi-task ALPR — it uses **two separate YOLOv8 models** (nano + small) in a cascade. The doc's "single YOLO predicts box + character sequence simultaneously" claim is not what the paper actually does.

### NVIDIA Blog cited as "Updated for JetPack 4.6+"
- The NVIDIA license-plate-recognition blog post (`developer.nvidia.com/blog/creating-a-real-time-license-plate-detection-and-recognition-app`) was published **2021-02-25** and uses CUDA 10.2 / JetPack 4.4–4.5 — not 4.6+ as the doc implies. Modern Jetson Nano deployments now use **JetPack 4.6.x** (final supported version for classic Nano), and the LPRNet sample has been ported, but the original blog reflects an older toolchain.

### JetPack 4.6 / CUDA 10.2 for Nano
- `hackathon_blind_spots.md` says "for Jetson Nano, usually CUDA 10.2 for JP4.6." This is correct for **classic** Nano on **JetPack 4.6.x**. If the hackathon hands out **Orin Nano** boards (JetPack 5/6), it's CUDA 11.4/12.2 instead. Verify your board generation Day 1.

---

## ❌ UNVERIFIED / LIKELY OVERSTATED CLAIMS

### "Fast-OCR runs at 330 FPS, Transformer OCR at 7 FPS on Jetson Nano"
- (`alpr_state_of_the_art_breakthroughs.md`, Breakthrough 2)
- Could not find a primary benchmark publishing these exact numbers on Jetson Nano. Closest match found: a 2025 paper "Light-Edge" on Jetson Nano hits **14 FPS** (not 330) for a single-pass ALPR. ViTSTR / PARSeq papers report latency on **RTX 2080Ti**, not Nano.
- Treat the 330 FPS figure as **likely confused with a desktop-GPU benchmark or hallucinated**. Do **not** quote it to judges. The directional claim ("avoid transformer OCR on Nano, use CNN-CTC like LPRNet") is correct — but the specific FPS numbers are not defensible.

### "RodoSol-ALPR comprehensive edge benchmark" as a 2024–25 reference
- RodoSol-ALPR is a **dataset** (Brazilian/Mercosur plates, 20k images), not a benchmark publication. The doc cites it as if it were a comprehensive comparison study. The actual published RodoSol-ALPR evaluations are dataset papers, not edge-device shootouts. Don't cite this as a source for the 330/7 FPS comparison.

### "GANs during training phase only" for nighttime / motion-blur augmentation (Breakthrough 4)
- General concept (GAN-based augmentation, domain randomization) is valid in literature, but the specific framing as a **2025 ALPR breakthrough** is unsupported by the references provided. The practical advice (aggressive HSV/blur augmentation) is fine; the "GAN-based" framing is editorial, not a cited result.

### "MPCA + SCSA" as paired SOTA attention modules
- MPCA is verified (steel-defect paper). **SCSA (Spatial Channel Self Attention)** has been proposed in multiple 2024 papers but is not as universally adopted as the doc implies. CBAM, Coordinate Attention, ECA are more battle-tested choices.

### "Native NvBufSurface zero-copy with `nvbuf-memory-type=0` is optimal on Nano"
- Memory-type-0 = NVBUF_MEM_DEFAULT, which **on dGPU** maps to CUDA device memory and **on Jetson** maps to surface array. The doc's directional advice is correct, but the specific recommendation "use 0 on Jetson Nano" should be checked against your actual JetPack/DeepStream version — defaults have shifted across DS 6.x → 7.x → 8.x.

---

## 🚦 BOTTOM-LINE DECISIONS

Trust these for your hackathon strategy:
1. **Use FP16 on classic Jetson Nano, INT8 only on Orin Nano** — rock solid.
2. **TensorRT export workspace limiting + GUI shutdown to avoid OOM** — well-documented.
3. **9.2 FPS LPRNet cascade baseline** — verified, use as your baseline number.
4. **DeepStream `interval=2` frame skipping + NvDCF tracker** — verified, real speedup.
5. **arXiv:2509.12918 pipeline (sparsity → structured prune → CWD)** — methodology is sound for VisDrone; expect similar but not identical gains on your dataset.
6. **GhostNet + MPCA + SIoU lightweight YOLO recipe** — verified for steel defects, transferable.
7. **YOLO26 for Jan 2026 deployment** — real, has NMS-free + DFL-free advantages on edge.

Do NOT trust without re-verifying:
1. **"Ultralytics native `prune_ratio` works out-of-the-box"** — PR closed unmerged. Use external pruning libs.
2. **"Fast-OCR at 330 FPS"** — uncited; don't quote to judges.
3. **"Multi-Task end-to-end ALPR is a 2025 breakthrough proven by arXiv:2512.16826"** — paper doesn't say that.
4. **"YOLO11 is newest"** — outdated; YOLO26 is current as of Jan 2026.

---

## SUGGESTED EDITS TO YOUR DOCS

| File | Edit |
|---|---|
| `fact_checked_references.md` | Change Section 2 status from "VERIFIED" to "PR CLOSED UNMERGED – use external pruning libs" |
| `jetson_edge_optimization_guide.md` | Remove "Recent Ultralytics Update (Sept 2025 – PR #21977): native structured pruning support" — it's not in the released package |
| `models_to_evaluate.md` | Add YOLO26n as the top candidate, demote YOLO11n to secondary |
| `alpr_state_of_the_art_breakthroughs.md` | Soften Breakthrough 2 (drop the 330 FPS / 7 FPS numbers); rewrite Breakthrough 3 to reflect what 2512.16826 actually proposes (cascading nano+small, not multi-task) |
| `zero_lag_jetson_nano_cheat_sheet.md` | Already accurate; only re-verify if hackathon provides Orin Nano (different rules apply) |
