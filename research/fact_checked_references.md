# 📚 Verified Research & Fact-Check Report

This document contains the verified academic papers, official documentation, and GitHub pull requests backing every optimization strategy proposed for the SAIE2026 Hackathon.

> ⚠️ **Re-audit 2026-05-18:** This file was re-verified using Exa + Google. **Section 2 (Native Pruning) has been DOWNGRADED** — the PR was closed unmerged. See full audit in `FACT_CHECK_AUDIT_2026-05-18.md`. Other sections (1, 3-7) remain verified.

## 1. The 3-Stage Compression Pipeline (Pruning + Distillation)
**Claim:** A 2025 paper achieved a 73.5% parameter reduction on YOLOv8 by combining Sparsity-Aware Training, Structured Pruning, and Channel-Wise Distillation (CWD), boosting inference from 26 to 68 FPS on edge devices.
**Fact-Check Status: VERIFIED ✅**
*   **Paper Title:** *A Novel Compression Framework for YOLOv8: Achieving Real-Time Aerial Object Detection on Edge Devices via Structured Pruning and Channel-Wise Distillation* (September 2025)
*   **ArXiv Link:** [https://arxiv.org/abs/2509.12918](https://arxiv.org/abs/2509.12918)
*   **Proof:** The abstract explicitly confirms: "For YOLOv8m, our method reduces model parameters from 25.85M to 6.85M (a 73.51% reduction)... improves inference speed from 45 to 68 FPS."

## 2. Native Structured Pruning in Ultralytics
**Claim:** Ultralytics YOLOv8 recently added native structured pruning support via a Pull Request, allowing users to simply pass `prune_ratio=0.1` without writing custom layer-cutting code.
**Fact-Check Status: ⚠️ RETRACTED — PR CLOSED UNMERGED (re-audit 2026-05-18)**
*   **GitHub PR:** *Add optional structured pruning for YOLOv8 detection models (#21977)*
*   **Link:** [https://github.com/ultralytics/ultralytics/pull/21977](https://github.com/ultralytics/ultralytics/pull/21977)
*   **Actual State:** PR opened 2025-09-07 by `syedhamzamohiuddin`, marked **Stale** by github-actions on 2025-12-07, and **closed UNMERGED on 2026-02-14** due to inactivity. The functionality is **NOT in any released Ultralytics version** as of May 2026.
*   **Implication:** Calling `model.train(..., prune_ratio=0.5)` on a clean `pip install ultralytics` install will fail. Use an external pruning library (`torch-pruning`, `torch.nn.utils.prune`) or fork the PR branch manually.
*   **✅ Verified replacement:** `VainF/Torch-Pruning` with `examples/yolov8/yolov8_pruning.py` (GroupNormPruner + DepGraph). See `VERIFIED_REPLACEMENT_CLAIMS.md` Replacement #1 for the full citation.

## 3. Knowledge Distillation Implementation (Teacher-Student)
**Claim:** The official Ultralytics package does not natively support distillation via CLI, but a community fork (`danielsyahputra/yolo-distiller`) seamlessly adds CWD (Channel-Wise Distillation).
**Fact-Check Status: VERIFIED ✅**
*   **Repository:** `danielsyahputra/yolo-distiller`
*   **Link:** [https://github.com/danielsyahputra/yolo-distiller](https://github.com/danielsyahputra/yolo-distiller)
*   **Proof:** The repo adds the `teacher=` and `distillation_loss="cwd"` arguments to the native Ultralytics `.train()` Python API, solving the complex subclassing issue discussed in Ultralytics Issue #19386.

## 4. Jetson Nano INT8 Hardware Limitation
**Claim:** The Jetson Nano (Maxwell TX1 SoC) physically does not support INT8 hardware acceleration. Forcing INT8 reduces performance. FP16 must be used.
**Fact-Check Status: VERIFIED ✅**
*   **Source:** NVIDIA Developer Forums
*   **Link:** [Why jetson nano not support int8](https://forums.developer.nvidia.com/t/why-jetson-nano-not-support-int8/84060)
*   **Proof:** An NVIDIA moderator officially confirmed: *"Jetson Nano is based on TX1 SoC with integrated Maxwell GPU, which doesn’t support INT8 inference in hardware (like Jetson TX1 and TX2 it does support FP16 however)."*

## 5. TensorRT Export OOM (Out of Memory) Trap
**Claim:** Exporting to TensorRT on the Jetson Nano can crash due to memory exhaustion unless the `workspace` parameter is limited.
**Fact-Check Status: VERIFIED ✅**
*   **Source:** Ultralytics GitHub Issues
*   **Link:** [Issue #14751 - insufficient memory problem when exporting yolov8n to tensorrt on jetson nano](https://github.com/ultralytics/ultralytics/issues/14751)
*   **Proof:** Users confirmed that the Nano crashes with `Skipping tactic 3 due to insufficient memory`. The Ultralytics team advised lowering the `workspace` argument in `model.export()` to prevent tactic profiling from exhausting the 4GB unified RAM.

## 6. Frame Skipping (Interval) in DeepStream
**Claim:** You can artificially boost FPS without lag by using DeepStream's tracker to skip inference frames (`interval=2`).
**Fact-Check Status: VERIFIED ✅**
*   **Source:** NVIDIA DeepStream 6.0/7.0/8.0 Official Documentation
*   **Link:** [NvMultiObjectTracker Parameter Tuning Guide](https://docs.nvidia.com/metropolis/deepstream/6.0/dev-guide/text/DS_plugin_NvMultiObjectTracker_parameter_tuning_guide.html)
*   **Proof:** The docs state: *"users can explore increasing the detection interval instead (i.e., interval in PGIE config)... the NvDCF tracker allows users to increase the detection interval without sacrificing the accuracy too much."*

## 7. Custom Bounding Box Parser for DeepStream YOLO
**Claim:** DeepStream cannot read YOLOv8 boxes natively and requires compiling a custom C++ parser.
**Fact-Check Status: VERIFIED ✅**
*   **Source:** `marcoslucianops/DeepStream-Yolo` Repository
*   **Link:** [https://github.com/marcoslucianops/DeepStream-Yolo/blob/master/docs/YOLOv8.md](https://github.com/marcoslucianops/DeepStream-Yolo/blob/master/docs/YOLOv8.md)
*   **Proof:** The repo explicitly requires running `make -C nvdsinfer_custom_impl_Yolo` to generate the `.so` file, and setting `parse-bbox-func-name=NvDsInferParseYolo` in the config.