# Models to Evaluate for Jetson Nano (Hackathon Strategy)

> ⚠️ **FACT-CHECK (2026-05-18):** This doc was written before **YOLO26** dropped (released 2026-01-14). YOLO26 is now the edge-first SOTA — NMS-free, DFL-removed, ~43% faster CPU inference. **Consider YOLO26n as your primary candidate**, with YOLO11n and YOLOv8n as fallbacks. Ranking below is preserved for historical context only. Full YOLO26 verified facts: see `VERIFIED_REPLACEMENT_CLAIMS.md` Replacement #5.

Based on our research comparing various architectures (RT-DETR, EfficientDet, SSD, YOLO), YOLO remains the undisputed king for the Jetson Nano due to its perfect synergy with TensorRT and edge deployment tools.

Because the Jetson Nano (4GB/2GB) has severe memory and compute constraints (~236 GFLOPs FP32), you cannot run Medium (`m`), Large (`l`), or Extra-Large (`x`) models and expect real-time performance.

You must focus **exclusively on the Nano (`n`) and Small (`s`) variants**. Here is the definitive list of models you need to download and experiment with during the hackathon.

## 1. The Core Candidates (Deployable Students)
These are the models you will actually deploy to the Jetson Nano. Your goal is to optimize these down to 60+ FPS using FP16 TensorRT.

### A0. YOLO26n (YOLO26 Nano) - *NEW Top Recommendation*
*   **Why try it:** Released **2026-01-14** by Ultralytics. NMS-free end-to-end head removes a major post-processing bottleneck. DFL removed → cleaner ONNX/TensorRT export. Up to 43% faster CPU inference vs YOLO11. Purpose-built for edge devices.
*   **Role:** Your primary candidate. Try this first.
*   **Strategy:** Export directly to TensorRT (FP16). The lack of NMS post-processing is a real win on Jetson Nano because NMS was running on the ARM CPU.
*   **Caveat:** Newer = less battle-tested. If DeepStream integration is rough or custom parsers don't exist yet, fall back to YOLO11n / YOLOv8n.

### A. YOLO11n (YOLO11 Nano) - *Highly Recommended (Fallback #1)*
*   **Why try it:** It is the newest (late 2024) architecture from Ultralytics. It has fewer parameters than YOLOv8n but achieves a higher baseline mAP. It is highly optimized for deployment. ⚠️ *Note: "newest" was true at time of writing; YOLO26 is now newer (Jan 2026).*
*   **Role:** Your primary candidate for the final deployed model.
*   **Strategy:** Export directly to TensorRT (FP16). If it hits 30+ FPS natively, you might not even need heavy pruning.

### B. YOLOv8n (YOLOv8 Nano) - *The Safe Fallback*
*   **Why try it:** It is the most mature, battle-tested edge model in the world right now. Every bug has been found, and every deployment script (like DeepStream) supports it flawlessly.
*   **Role:** Fallback candidate. If YOLO11n throws weird errors during TensorRT conversion or DeepStream integration, immediately switch to YOLOv8n.

## 2. The "Aggressive Pruning" Candidates
Sometimes, taking a slightly larger model and pruning it heavily yields better results than using a tiny model out-of-the-box.

### C. YOLO11s (YOLO11 Small)
*   **Why try it:** It has significantly better feature extraction capabilities than the Nano models, meaning it detects small objects much better. 
*   **Role:** The "Pruning Test Subject". 
*   **Strategy:** Apply a 50% structured pruning ratio (`prune_ratio=0.5`). You will reduce its size to be almost as small as a Nano model, but it often retains a higher mAP than a native Nano model because it started with a richer feature space.

## 3. The "Knowledge Distillation" Teachers
These models will **NEVER** be deployed to the Jetson Nano. They are too heavy. You will run these on Google Colab / Cloud GPUs during the training phase.

### D. YOLO11m (Medium) or YOLOv8m (Medium)
*   **Why try it:** You need a highly accurate "Teacher" model to train your small "Student" models using Channel-Wise Knowledge Distillation (CWD).
*   **Role:** The Teacher. 
*   **Strategy:** Train YOLO11m on your dataset until it achieves maximum accuracy. Then, use its intermediate feature maps (C2f layers) to guide the training of your pruned YOLO11s or YOLO11n student model. This recovers the accuracy lost during pruning.

## Recommended Execution Order for the Hackathon:
1.  **Baseline Test (Hour 1-2):** Train `YOLO11n` and `YOLOv8n` on the dataset for 20 epochs. Export both to TensorRT FP16 and test FPS on the Jetson Nano. Pick the one that is faster/more stable.
2.  **Teacher Training (Hour 3-5):** Train a `YOLO11m` model on Colab to act as your high-accuracy teacher.
3.  **Optimization (Hour 5-8):** Take your chosen baseline (e.g., YOLO11n), apply Sparsity Training, and prune it. Then, distill it using the `YOLO11m` teacher.
4.  **Deployment (Hour 8+):** Wrap the final pruned/distilled model in DeepStream with NVMM (Zero-Copy) and `interval=2` tracking.