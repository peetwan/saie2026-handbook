# State-of-the-Art Edge Deployment & Jetson Nano Optimization (2025-2026)

This document provides a highly actionable, up-to-date guide specifically tailored for optimizing YOLO models (YOLOv8 & YOLO11) for edge devices like the NVIDIA Jetson (Nano / Orin Nano), based on the latest 2025 academic papers and repository updates.

## 1. The Ultimate 3-Stage Compression Pipeline
Based on the groundbreaking September 2025 paper: *"A Novel Compression Framework for YOLOv8: Achieving Real-Time Aerial Object Detection on Edge Devices via Structured Pruning and Channel-Wise Distillation"*.

To get the absolute best performance on constrained edge devices without losing accuracy, implement this pipeline:
1. **Sparsity-Aware Training:** Train the baseline model with L1 regularization on the Batch Normalization (BN) layers. This pushes unimportant channel scaling factors ($\gamma$) to near-zero.
2. **Layer-Wise Structured Pruning:** Instead of a single global threshold, prune each layer independently. 
    *   ⚠️ **FACT-CHECK (2026-05-18):** An earlier draft of this guide claimed Ultralytics had **native** pruning via PR #21977. **That PR was CLOSED UNMERGED on 2026-02-14.** No release of `ultralytics` ships `prune_ratio=` as of May 2026.
    *   ✅ **USE INSTEAD:** `VainF/Torch-Pruning` (`examples/yolov8/yolov8_pruning.py`) — uses `GroupNormPruner` + DepGraph, requires swapping `C2f` → `C2f_v2`. See `VERIFIED_REPLACEMENT_CLAIMS.md` Replacement #1.
3. **Channel-Wise Knowledge Distillation (CWD):** Focus distillation on the intermediate `C2f` (Cross-Stage Partial Bottleneck with 2 convolutions) layers rather than just the final logits. Use the unpruned FP32 model to teach the pruned student.

**Expected Results:** The paper achieved a **73.5% reduction in parameters** (from 25.85M to 6.85M) on YOLOv8m with only a 2.7% drop in AP50. 

## 2. TensorRT & INT8 Deployment on Jetson
Running native PyTorch on a Jetson Nano is highly inefficient. You **must** compile to an NVIDIA TensorRT engine.

- **The TensorRT Boost:** In the study above, standard PyTorch inference ran at 26 FPS. After pruning, it jumped to 45 FPS. **Exporting that pruned model to TensorRT boosted the speed to 68 FPS.**
- **INT8 Calibration:** 
    - Exporting to FP16 is usually a free speedup (`half=True` in export).
    - Exporting to INT8 requires calibration data so TensorRT knows the dynamic range of activations.
    - *Command:* `model.export(format="engine", int8=True, data="data.yaml", imgsz=416, workspace=4)`
- **C++ APIs for Multi-Camera:** Python adds overhead. For true multi-camera scalability on a Jetson, use TensorRT C++ APIs. Look for repositories like `Qengineering/YoloV8-TensorRT-Jetson_Nano` which provide zero-dependency C++ TensorRT wrappers.

## 3. Multi-Camera Scalability Tactics
When processing multiple streams (e.g., 4 to 8 cameras) simultaneously:
- **Batching is Mandatory:** Never run `model.predict()` in a loop for each camera. Aggregate the frames from all cameras into a single batch (e.g., Batch Size = 4) and pass the batch to TensorRT. GPU utilization grows sub-linearly.
- **Asynchronous Capture:** Use `cv2.VideoCapture` in separate Python threads/processes to grab frames so the GPU isn't waiting on I/O.
- **DeepStream SDK:** If the hackathon allows it, bypass Python entirely and use NVIDIA DeepStream. It handles hardware-accelerated video decoding, batching, and TensorRT inference natively in a C++ pipeline.

## Sources & Recommended Reading
1. **Academic Paper (Sep 2025):** [A Novel Compression Framework for YOLOv8: Achieving Real-Time Aerial Object Detection on Edge Devices via Structured Pruning and Channel-Wise Distillation](https://arxiv.org/abs/2509.12918)
2. **Ultralytics PR #21977 (Sep 2025):** [Add optional structured pruning for YOLOv8 detection models](https://github.com/ultralytics/ultralytics/pull/21977) — ⚠️ **CLOSED UNMERGED 2026-02-14. Not in any released Ultralytics version. Use external pruning libs instead.**
3. **Jetson INT8 Conversion Discussions:** [NVIDIA Developer Forums (2025)](https://forums.developer.nvidia.com/t/unable-to-convert-yolov11-model-into-int8-in-jetson-orin-nano-using-trt-cpp-apis/335607)
4. **C++ Deployment:** [Qengineering YoloV8-TensorRT-Jetson_Nano](https://github.com/Qengineering/YoloV8-TensorRT-Jetson_Nano)