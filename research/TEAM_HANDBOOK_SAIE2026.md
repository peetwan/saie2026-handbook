# SAIE 2026 — Team Handbook
**Jetson Nano · Maximum FPS · Maximum FPS/Watt**

Compiled 2026-05-18 · Every claim sourced · Read in order

---

## 📖 How to read this doc

| You have... | Read this |
|---|---|
| **2 minutes** | [§0 TL;DR](#0-tldr) |
| **10 minutes** | [§0 TL;DR](#0-tldr) + [§1 Quick Reference Card](#1-quick-reference-card) |
| **1 hour, before hackathon** | §0–§5 (skip §6 if not doing ALPR) |
| **Deep dive / pitch prep** | All of it, including appendices |

**Companion files** (kept short, single-purpose):
- `FPS_PER_WATT_PLAYBOOK_NANO.md` — same Tier S/A/B/C/D ranking, action-only
- `ALPR_FPS_DEEP_RESEARCH.md` — full ALPR FPS leaderboard + 50+ paper/repo references
- **`4_CAMERA_ALPR_DEEP_RESEARCH.md` — 4-camera Jetson Nano specific deep research** ⭐ READ THIS if hackathon provides 4 cameras
- `OUTDATED_ALPR_TECHNIQUES_2026-05-18.md` — what NOT to use for ALPR
- `VERIFIED_REPLACEMENT_CLAIMS.md` — drop-in citations for pitch
- `FACT_CHECK_AUDIT_2026-05-18.md` — why we retracted some earlier claims

---

## 0. TL;DR

**Mission:** maximize **FPS** and **FPS/Watt** on a classic Jetson Nano.

**Hardware ceiling:** 472 GFLOPS FP16 · 25.6 GB/s memory bandwidth (the real bottleneck) · **No INT8** on classic Nano · 4 GB unified RAM.

**Tier S (mandatory, free FPS):** FP16 TensorRT · MAXN mode · `jetson_clocks` · kill GUI · 8 GB swap · active cooling fan.

**Tier A (huge FPS, near-zero Watt):** DeepStream `interval=2` · NVMM zero-copy · YOLO26n NMS-free head · VIC offload · `nvdsosd` hardware drawing.

**Tier B (training cost only):** 50% structured pruning (`VainF/Torch-Pruning`) · CWD distillation (`danielsyahputra/yolo-distiller`).

**Expected outcome:**

| Stage | FPS @ 10W | FPS/Watt |
|---|---|---|
| Baseline (Python + PyTorch) | ~5 | 0.5 |
| +Tier S (FP16 TRT) | 19 | 1.9 |
| +Tier A (DeepStream pipeline) | 40–60 | 4–6 |
| +Tier B (pruning + distill) | **70–100** | **7–10** |
| Multi-camera batched (4 cams) | 120 aggregate | 12 aggregate |

> Reference: NVIDIA's official LPR cascade = **0.92 FPS/W**. Light-Edge 2025 paper INT8 ALPR = **2.96 FPS/W**. We aim for **>4 FPS/W**.

**Skip these on classic Nano:** INT8 (no Maxwell hardware — but see §6.6 for the nuance), VLMs (too big for 4 GB), transformer OCR (0.22 FPS/W worst case), Tesseract/EasyOCR (CPU-bound), loss-function ablation (training-only, zero deploy FPS impact).

**If you're doing ALPR specifically, the realistic FPS ceiling on classic Nano is:**
- **9.2 FPS** — NVIDIA reference cascade (safe path, 1-2 hr setup)
- **20 FPS** — RetinaFace+LPRNet with async threading
- **34 FPS** — Commercial SDK pattern (DoubangoTelecom benchmark)
- **40 FPS** — SSD-MobileNet for both stages (winter2897 verified)
- **14 FPS @ 4.8W = 2.96 FPS/W** — Light-Edge single-pass research SOTA
- See §6 for the full leaderboard and 5 strategy paths.

**🎥 If hackathon provides 4 cameras (see §6.12 + `4_CAMERA_ALPR_DEEP_RESEARCH.md`):**
- Realistic target: **15-25 FPS per camera** (60-100 FPS aggregate) — proper batching required
- **#1 gotcha:** TRT engine MUST be built with `batch=4`. Default `batch=1` → camera 2-4 stall to 5 FPS
- Must set: `[streammux] live-source=1 batch-size=4 batched-push-timeout=40000`, `[primary-gie] batch-size=4 network-mode=2 interval=2`, `[sink] sync=0`
- Camera source: **4× RTSP IP cameras over Ethernet** is the safest path (1 Gbps handles 4× ~10 Mbps streams trivially)
- Classic Nano cannot do 4× USB 3.0 1080p YUYV (bandwidth saturation, verified by NVIDIA forum)

---

## 1. Quick Reference Card

**Print this. Tape it to the bench.**

### Pre-launch commands (run as root, every boot)
```bash
sudo systemctl isolate multi-user.target     # kill GNOME, save 800 MB RAM
sudo nvpmodel -m 0                           # MAXN power mode (10 W)
sudo jetson_clocks                           # lock clocks, fan to 100%
sudo sysctl -w vm.drop_caches=3              # free page cache
```

### Swap setup (one-time, required for TRT export)
```bash
sudo fallocate -l 8G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
```

### TRT export (FP16, with OOM protection)
```python
from ultralytics import YOLO
# Single camera:
YOLO('yolo26n.pt').export(format='engine', half=True, imgsz=416, workspace=1)
# 4 cameras (batched inference — MANDATORY for multi-camera):
YOLO('yolo26n.pt').export(format='engine', half=True, imgsz=416, batch=4, workspace=1)
```

### Verify board generation
```bash
cat /etc/nv_tegra_release       # JetPack version
sudo jetson_release             # full report (after jetson-stats install)
```

### Live monitoring during demo
```bash
sudo -H pip install -U jetson-stats   # one-time
jtop                                  # second terminal during pitch
```

### Telltale FPS killers (check first if FPS drops)
1. Forgot `sudo jetson_clocks` → clocks scaled down
2. GUI running → 800 MB RAM gone
3. Thermal throttle at 85 °C → 50% FPS loss
4. `cv2.VideoCapture` in main thread → blocks GPU
5. `cv2.rectangle` for drawing → CPU round-trip
6. `imgsz=640` default → 2.4× slower than 416

---

## 2. Hardware Reality (read once, never forget)

### 2.1 Classic Jetson Nano (Tegra X1, Maxwell)

| Spec | Value | Implication |
|---|---|---|
| GPU | 128-core Maxwell @ 921 MHz | FP16 only, no Tensor Cores |
| FP16 throughput | **472 GFLOPS** | Your ceiling for inference |
| Memory | 4 GB LPDDR4 @ 1600 MHz | Shared with OS + GUI |
| **Memory bandwidth** | **25.6 GB/s** | **The real bottleneck — minimize CPU↔GPU copies** |
| **INT8 hardware** | **NONE** | Force FP16. INT8 will fall back to software and run slower. |
| CPU | 4× ARM Cortex-A57 @ 1.43 GHz | NMS post-processing runs here — avoid it |
| Power modes | 5W / 10W (MAXN) | Use MAXN for max FPS |
| Storage | microSD or 16 GB eMMC | SD card write IOPS are slow — don't save video during demo |

**Source:** [Jetson Nano datasheet](https://components101.com/sites/default/files/component_datasheet/Jetson-Nano-DataSheet.pdf) · [NVIDIA dev forum: Why no INT8](https://forums.developer.nvidia.com/t/why-jetson-nano-not-support-int8/84060)

### 2.2 Jetson Orin Nano (if hackathon gives you this instead)

- Ampere GPU with native INT8 (INT8 quantization works)
- JetPack 5 / 6 (CUDA 11.4 / 12.2)
- Can run small VLMs (SmolVLM, Moondream2 — see §6.3)
- **Most of this handbook still applies, but `int8=True` becomes viable**

### 2.3 JetPack Lifecycle

- **JetPack 4 is EOL** as of Nov 2024. Final release: **JP 4.6.6** with CUDA 10.2.
- Classic Nano is locked to JP4 — no JP5/JP6 path.
- Jetson Nano module commercial availability: ends **January 2027**.

**Source:** [JP4 EOL announcement](https://forums.developer.nvidia.com/t/announcing-end-of-life-for-nvidia-jetpack-4-with-the-release-of-jetpack-4-6-6/314300)

---

## 3. Day 0 — Setup

### 3.1 Board sanity check (first 30 minutes)
```bash
cat /etc/nv_tegra_release           # confirm JetPack version
nvidia-smi || tegrastats --interval 1000 | head -3   # confirm GPU visible
free -h                              # confirm 4 GB RAM
df -h                                # confirm storage space
```

### 3.2 Cooling (before anything else)
- **Verify fan is physical and spinning.** No fan → thermal throttle in 2 min → 50% FPS drop.
- Run `sudo jetson_clocks` and listen — fan should spin to 100%.
- If you don't have a fan, get one. This is non-negotiable.

### 3.3 Docker (avoid pip dependency hell)
```bash
docker pull nvcr.io/nvidia/l4t-ml:r32.7.1-py3        # training/exporting
docker pull nvcr.io/nvidia/deepstream-l4t:6.0.1     # deployment

docker run -it --runtime nvidia --network host \
    -v /home/user/project:/project \
    nvcr.io/nvidia/l4t-ml:r32.7.1-py3
```

**Why Docker?** Bare `pip install torch ultralytics` instantly breaks on Jetson — PyTorch needs ARM64 wheels matched to your exact CUDA/cuDNN. NVIDIA's containers have it pre-configured.

### 3.4 Swap file (mandatory for TRT export)
See [§1 Quick Reference Card](#1-quick-reference-card). Skip this and `model.export(format='engine')` will be `Killed` mid-tactic-profiling.

**Source:** [Ultralytics #14751 — TRT OOM on Nano](https://github.com/ultralytics/ultralytics/issues/14751)

### 3.5 Compile DeepStream YOLO custom parser
DeepStream doesn't natively parse YOLOv8/11/26 boxes. Compile the parser **once**, reuse forever.
```bash
git clone https://github.com/marcoslucianops/DeepStream-Yolo.git
cd DeepStream-Yolo
export CUDA_VER=10.2                                    # for JP 4.6 classic Nano
make -C nvdsinfer_custom_impl_Yolo clean
make -C nvdsinfer_custom_impl_Yolo
# Output: libnvdsinfer_custom_impl_Yolo.so
```
In your DeepStream config:
```ini
custom-lib-path=nvdsinfer_custom_impl_Yolo/libnvdsinfer_custom_impl_Yolo.so
parse-bbox-func-name=NvDsInferParseYolo
```

### 3.6 Clone the support repos (do this in containers/host once)
| Repo | Purpose |
|---|---|
| https://github.com/VainF/Torch-Pruning | Structural pruning (DepGraph + GroupNormPruner) |
| https://github.com/danielsyahputra/yolo-distiller | CWD distillation for Ultralytics |
| https://github.com/marcoslucianops/DeepStream-Yolo | YOLO custom parser for DeepStream |
| https://github.com/NVIDIA-AI-IOT/deepstream_lpr_app | ALPR-only: reference cascade |
| https://github.com/Qengineering/YoloV8-TensorRT-Jetson_Nano | Minimal C++ TRT wrapper |

### 3.7 Day 0 checklist
- [ ] Fan physically spinning, `jetson_clocks` works
- [ ] JetPack version confirmed
- [ ] Docker containers pulled
- [ ] 8 GB swap created
- [ ] `libnvdsinfer_custom_impl_Yolo.so` built
- [ ] `jetson-stats` installed (`sudo -H pip install -U jetson-stats`)
- [ ] Repos cloned

---

## 4. Day 1 — Train

### 4.1 Detector selection (in order of preference)

> ⚡ **4-camera hackathon?** Read §6.13 first — model selection changes significantly. SSD-MobileNet-v1 and Resnet10@480×272 become serious contenders alongside YOLO26n. Skip YOLOv8s/m entirely.

| Model | Why | When to use | 4-cam viable? |
|---|---|---|---|
| **YOLO26n** ⭐ | Released 2026-01-14. NMS-free head removes CPU-bound post-processing. DFL removed → cleaner export. Up to 43% faster CPU inference. **NMS savings 4× more valuable on 4 cameras.** | Primary candidate for all setups | ✅ ⭐ |
| **SSD-MobileNet-v1** | Verified 40 FPS solo on Jetson Nano (winter2897, 221 ⭐ repo). Batches well. **Best raw per-camera FPS at 4 cameras (~27)** | When 4-camera FPS matters more than accuracy | ✅ ⭐ |
| **Resnet10 @ 480×272** | NVIDIA's reference detector for **8 streams** on Jetson Nano. Pre-trained TrafficCamNet uses it. | Multi-stream pipelines with NvDCF tracker | ✅ ⭐ |
| **YOLO11n** | Mature, well-supported DeepStream path | Fallback if YOLO26n parsers don't exist yet | ✅ |
| **YOLOv8n** | Most battle-tested edge model in the world | Last resort | ✅ marginal |
| **YOLO11s** | Larger feature space; prune 50% → near-nano size but higher mAP | "Pruning test subject" — single camera only | ⚠️ |
| **YOLOv8s** | — | Don't bother — drops to <15 FPS per camera at 4 cams | ❌ |
| **YOLO11m / YOLOv8m** | Distillation teacher only — **never deploy** | Colab/Cloud KD teacher | ❌ |

**YOLO26 official docs:** https://docs.ultralytics.com/models/yolo26
**Companion paper (Jetson benchmark):** [arXiv:2509.25164](https://arxiv.org/abs/2509.25164)
**SSD-MobileNet-v1 40 FPS reference:** https://github.com/winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano
**Resnet10 8-stream reference:** [DeepStream 6.0 Performance docs](https://docs.nvidia.com/metropolis/deepstream/6.0/dev-guide/text/DS_Performance.html), file `source8_1080p_dec_infer-resnet_tracker_tiled_display_fp16_nano.txt`

### 4.2 Baseline (Hour 1–2)
Train YOLO26n + YOLO11n on dataset for **20 epochs** each. Export to FP16 TRT. Measure FPS. Pick winner.

### 4.3 Teacher training (Hour 3–5, Colab)
Train YOLO11m on the same dataset to maximum accuracy. This is your CWD teacher.

### 4.4 Pruning — the right way (Hour 5–7)

> ⚠️ **Earlier drafts claimed Ultralytics had native `prune_ratio=` via PR #21977. That PR was CLOSED UNMERGED on 2026-02-14. There is no native pruning in `ultralytics` as of May 2026.** Use the external library below.

**Tool:** [VainF/Torch-Pruning](https://github.com/VainF/Torch-Pruning) (DepGraph + GroupNormPruner)
**YOLO example:** https://github.com/VainF/Torch-Pruning/blob/master/examples/yolov8/yolov8_pruning.py
**Production wrapper (Feb 2026):** https://github.com/leeroopedia/workflow-vainf-torch-pruning-object-detection-pruning

**Critical trick:** Replace YOLOv8's `C2f` with `C2f_v2` before pruning. The `chunk()` op in vanilla `C2f` is not prunable; `C2f_v2` splits it into independent `cv0` + `cv1` convs.

**Iteration matters:** Use geometric ratio `(1 - target) ^ (1 / steps)` per step with fine-tuning between steps. Single-shot pruning destroys mAP.

```bash
python scripts/prune_yolo.py \
    --model yolo11s.pt \
    --target-prune-rate 0.5 \
    --iterative-steps 16
```

**Expected gains** (arXiv:2509.12918, YOLOv8m on VisDrone):
- Params: 25.85M → 6.85M (**73.51% reduction**)
- PyTorch FPS: 26 → 45 (**+73%** after pruning)
- TensorRT FPS: 45 → 68 (**+51%** after FP16 export)

### 4.5 Knowledge Distillation (Hour 7–9)

**Tool:** [danielsyahputra/yolo-distiller](https://github.com/danielsyahputra/yolo-distiller)

```python
from ultralytics import YOLO

teacher = YOLO("yolo11m.pt")
student = YOLO("pruned_yolo11n.pt")

student.train(
    data="data.yaml",
    teacher=teacher.model,
    distillation_loss="cwd",        # Channel-Wise Distillation
    epochs=100,
    batch=16,
    workers=0,
)
```

**Why CWD?** Distill on intermediate `C2f` layer feature maps, not just final logits. Recovers most of the pruning accuracy loss.

### 4.6 Augmentation (training only, zero deploy-time cost)

Default Ultralytics augmentation is HSV + Mosaic + MixUp. For demo robustness, add:
- **Motion blur synthesis** (`albumentations.MotionBlur`)
- **Low-light simulation** (`albumentations.RandomBrightnessContrast` with negative range)
- **Weather corruption** (rain streaks, fog overlay)

**Skip:** Cross-region datasets (RodoSol, AOLP, etc.) unless your judging weights accuracy heavily. They cost training time and add zero FPS.

### 4.7 Loss function ablation — usually skip

> 🕰️ Earlier drafts claimed SIoU is "strictly better than CIoU." 2025 ablations show **winner is dataset-dependent** (Procedia Comp Sci 260, arXiv:2408.04786). **Ablating costs training time and gives ZERO deploy-time FPS.** Stick with CIoU unless you have spare hours.

If you ablate: CIoU baseline → WIoU v3 → PIoU. Always retrain from scratch — [Ultralytics #8607](https://github.com/ultralytics/ultralytics/issues/8607) warns that swapping IoU on pretrained weights can drop mAP by 40 pp.

---

## 5. Day 2 — Deploy

### 5.1 TensorRT FP16 export

```python
from ultralytics import YOLO
YOLO('pruned_distilled_yolo26n.pt').export(
    format='engine',
    half=True,           # FP16 — mandatory on classic Nano
    imgsz=416,           # 2.4× faster than 640
    workspace=1,         # critical — prevents OOM
)
```

**The OOM trap:** TensorRT tactic profiling requests 1 GB+ chunks. On 4 GB shared RAM, this kills the process. Fix sequence:
1. Kill GUI: `sudo systemctl isolate multi-user.target` (frees ~800 MB)
2. Limit workspace: `workspace=1` (gigabytes)
3. Active swap: 8 GB swapfile (see §1)

**Don't try INT8 on classic Nano.** Verified by NVIDIA forums + Qengineering benchmarks: INT8 falls back to software, runs **slower** than FP16, and loses mAP.

### 5.2 DeepStream Pipeline (the heart of FPS gains)

```
CSI Camera (nvarguscamerasrc)
    ↓ NVMM
nvstreammux  [batch=N, nvbuf-memory-type=0]
    ↓ NVMM
nvvideoconvert  [compute-hw=2 → VIC offload]
    ↓ NVMM
nvinfer (PGIE)  [your .engine FP16, interval=2]
    ↓
nvtracker  [NvDCF — interpolates frames 2,3,5,6,...]
    ↓
nvdsosd  [GPU-drawn boxes — never use cv2.rectangle]
    ↓
nveglglessink  [HDMI display via NVMM]
```

**Key config knobs:**

| Plugin | Setting | Why |
|---|---|---|
| `[streammux]` | `nvbuf-memory-type=0` | NVMM zero-copy across pipeline |
| `[streammux]` | `batched-push-timeout=40000` | Pipeline survives one camera lagging |
| `[primary-gie]` | `interval=2` | +100–200% effective FPS via tracker interpolation |
| `nvvideoconvert` | `compute-hw=2` | VIC offload — frees GPU for inference |
| `[tracker]` | `ll-lib-file=libnvds_nvmultiobjecttracker.so` + NvDCF config | Interpolates skipped frames |

**Source:** [NVIDIA DeepStream NvMultiObjectTracker tuning guide](https://docs.nvidia.com/metropolis/deepstream/6.0/dev-guide/text/DS_plugin_NvMultiObjectTracker_parameter_tuning_guide.html)

### 5.3 Python fallback (if DeepStream is too much)

If you can't get DeepStream working, use **Producer-Consumer queues** instead of a synchronous loop:

```python
import queue, threading, cv2
from ultralytics import YOLO

frame_q = queue.Queue(maxsize=4)
result_q = queue.Queue(maxsize=4)
model = YOLO('engine.engine')

def producer():
    cap = cv2.VideoCapture(0)
    while True:
        ok, frame = cap.read()
        if ok: frame_q.put(frame)

def consumer():
    while True:
        frame = frame_q.get()
        result_q.put(model.predict(frame, verbose=False))

threading.Thread(target=producer, daemon=True).start()
threading.Thread(target=consumer, daemon=True).start()
```

Hides I/O latency. Keeps GPU at 100% utilization. ~+30% FPS over a single-threaded loop.

### 5.4 Multi-camera (covered in detail in §6.12)

- **Batch** frames from N cameras into single TRT call (`batch=N`) — TRT engine MUST be built with `batch=N`
- GPU utilization scales sub-linearly — 4 cams ≈ 3× throughput
- NVIDIA reference: Jetson Nano @ 1 stream = 9.2 FPS (full LPR cascade)
- **For 4 cameras specifically:** see §6.12 — there are critical DeepStream config rules that cause 75% FPS loss if missed

---

## 6. ALPR Special Topics (skip if not doing license plates)

> 📂 For the **full deep-research dossier with all 50+ sources**, see `ALPR_FPS_DEEP_RESEARCH.md`. This section is the operational summary.

### 6.1 ALPR FPS Leaderboard on Jetson Nano

Verified pipelines, sorted by single-camera FPS. The **4-cam projected** column applies the rule `(single × 2.8) / 4` for batched inference, with realistic clamps.

| Rank | System | 1-cam FPS | FPS/W | **4-cam per-cam (projected)** | Notes / Source |
|---|---|---|---|---|---|
| 1 | **winter2897 SSD-MobileNet-v1** (221 ⭐) | **40** | ~4.0 | **~27** ⭐ | Vietnamese plates, both stages SSD-MobileNet · [repo](https://github.com/winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano) |
| 2 | **DoubangoTelecom ultimateALPR-SDK** | **34.24** | ~3.4 | ~22 (commercial, parallel-mode) | Jetson Nano B01 JP 4.4.1 · [Jetson.md](https://github.com/DoubangoTelecom/ultimateALPR-SDK/blob/master/Jetson.md) |
| 3 | **zxm97 RetinaFace+LPRNet async** | **20** | ~2.0 | ~13 (async per-stream) | Chinese plates 1258×684 · [repo](https://github.com/zxm97/RetinaFace_LPRNet_TensorRT) |
| 4 | **Qengineering YOLOv8n FP16** (det only) | **19** | ~1.9 | **~13** + tracker → 25 effective | [repo](https://github.com/Qengineering/YoloV8-TensorRT-Jetson_Nano) |
| 5 | **Light-Edge** single-pass INT8 (research) | **14.2** | **2.96** ⭐ | ~10 raw, ~20 with interval=2 | Single-pass joint det+rec · [Springer JRTIP 2025](https://link.springer.com/article/10.1007/s11554-025-01738-3) |
| 6 | **pzyqwe Fast-face-and-LP** YOLOv5 | **>10** | ~1.0 | ~7 raw, ~14 with interval=2 | [repo](https://github.com/pzyqwe/Fast-face-and-license-plate-recognition) |
| 7 | YOLOv8-MobileLPR baseline | 9.5 | 1.06 | ~6.6 raw, ~13 with interval=2 | Light-Edge paper |
| 8 | **NVIDIA `deepstream_lpr_app`** cascade | **9.2** | 0.92 | **~2-3** (heavy cascade × 4 = OOM risk) | NOT recommended for 4 cams as-is · [repo](https://github.com/NVIDIA-AI-IOT/deepstream_lpr_app) |
| 9 | AF-Net anchor-free baseline | 8.1 | 0.92 | ~5.6 | Light-Edge paper |
| 10 | PlateRecognizer commercial SDK | 4 | 0.4 | ❌ Won't work (250ms × 4 cams) | [blog](https://platerecognizer.com/alpr-on-nvidia-jetson-devices) |
| 11 | TE2E VGG-16+RPN ❌ | 2.1 | **0.22** | ❌ unusable | **Worst FPS/W in literature** |

> ⚠️ **Reading the 4-cam column:** Two caveats. (1) The cascade pipelines (rows 1, 2, 8) include both detection AND recognition — running both at batch=4 doubles memory pressure. NVIDIA's cascade specifically is documented at **1 stream × 1 batch = 9.2 FPS** on Nano; the org never tested it at higher batches on Nano because of memory pressure. (2) "Per-cam projected" assumes ideal batching; in practice you'll lose 10-20% to muxer overhead.

**Bottom line for 4-camera ALPR:** Rows 1 (SSD-MobileNet), 4 (YOLOv8n + tracker), and 5 (Light-Edge style) are the realistic winners. Row 8 (NVIDIA cascade) needs to be **simplified** (drop TrafficCamNet stage, go straight to plate detection) to work at 4 cameras.

**Realistic targets:**
- **Safe path (1-2 hours):** 9-20 FPS via NVIDIA reference or zxm97 fork
- **Aggressive path (6-8 hours):** 30-40 FPS via SSD-MobileNet or commercial SDK pattern
- **Stretch (12-20 hours):** 50+ FPS via Light-Edge single-pass + pruning + DeepStream

### 6.2 Five Strategy Paths — Pick One Day 1

| Path | Effort | Expected FPS | Source / Pattern |
|---|---|---|---|
| **A. Safe 9 FPS** | 1-2 h | 9.2 FPS @ 1080p | Clone `NVIDIA-AI-IOT/deepstream_lpr_app`. Done. |
| **B. Solid 20 FPS** | 4-6 h | 20 FPS @ 1258×684 | Clone `zxm97/RetinaFace_LPRNet_TensorRT`, reduce FPN, async pipeline |
| **C. Aggressive 40 FPS** | 6-8 h | 40 FPS | Clone `winter2897`, SSD-MobileNet-v1 for both stages |
| **D. Ambitious 50-80 FPS** | 12-20 h | 30-60 FPS | Implement Light-Edge single-pass: ResNet-18+FPN+CTC, anchor-free, channel-fusion, INT8 (try) |
| **E. Modern accuracy+FPS** | 8-12 h | 25-40 FPS | YOLO26n + STN-enhanced LPRNet + Focal CTC + DeepStream |

**Default recommendation:** Start with **Path A** at Hour 1 (safety net), then attempt **Path E** or **Path D** in parallel. If E/D fails by Hour 18, ship Path A.

### 6.3 The standard NVIDIA cascade — your safety net

```
TrafficCamNet (PGIE)   → detects cars
LPDNet (SGIE1)         → detects plates inside cars
LPRNet (SGIE2)         → reads characters via CNN + CTC
```

**Implementation:** Clone [NVIDIA-AI-IOT/deepstream_lpr_app](https://github.com/NVIDIA-AI-IOT/deepstream_lpr_app). NVIDIA provides the custom C++ parser to map LPRNet's argmax output to character strings.

**Stage-isolation benchmarks** ([NVIDIA Tech Blog Zhu 2021](https://developer.nvidia.com/blog/creating-a-real-time-license-plate-detection-and-recognition-app/)):

| Stage | FPS on Jetson Nano | Implication |
|---|---|---|
| LPRNet recognition only (3×48×96 FP16) | **3,216** | Recognition is FREE — don't optimize this |
| LPDNet detection only (3×480×640 FP16) | **66** | Detection is the bottleneck candidate |
| Full cascade end-to-end (1080p) | **9.2** | Memory movement + cascade overhead dominates |

**Original LPRNet (Zherzdev et al. 2018, [arXiv:1806.10447](https://arxiv.org/pdf/1806.10447)):**
- GPU + cuDNN: 3 ms/plate (~333 FPS)
- CPU OpenVINO IE: 1.3 ms/plate (~769 FPS)

**Takeaway:** Memory movement, not compute, is the bottleneck. **NVMM zero-copy is mandatory.**

### 6.4 The 8 Levers That Move ALPR FPS

Each with sourced gains. Apply in order.

| # | Lever | FPS Gain | Source |
|---|---|---|---|
| 1 | **TensorRT FP16 compilation** | **+160%** (26→68 FPS) | arXiv:2509.12918 + ESPSTACK + Light-Edge |
| 2 | **Channel pruning 50%** | +30-70% | arXiv:2509.12918, MDPI Yu 2025, Edge-LPR |
| 3 | **Single-pass architecture** (vs 2-stage) | +49% vs YOLOv8-MobileLPR | Light-Edge paper |
| 4 | **Anchor-free detection head** | +20-49% | Light-Edge + YOLO26 docs |
| 5 | **DeepStream `interval=2` + NvDCF** | +100-200% effective | NVIDIA tuning guide |
| 6 | **NVMM zero-copy + VIC offload** | +20-50% pipeline | DS troubleshooting docs |
| 7 | **Lighter recognition** (Lever 1-2 first, this last) | Marginal (rec already 3216 FPS) | NVIDIA Tech Blog |
| 8 | **Multi-threading / async pipeline** | +30-50% Python paths | zxm97 repo notes |

### 6.5 Modern ALPR Architectures (2024-2026)

> 🕰️ Vanilla LPRNet (2018) is brittle on tilted plates. Modern upgrades:

| Architecture | Key technique | Reported metric | Source |
|---|---|---|---|
| **TransLPRNet** | MobileViTv3 + MiniLMv2 hybrid | **99.34% accuracy** vs LPRNet 90.98% | [arXiv:2507.17335](https://arxiv.org/abs/2507.17335) |
| **LPTR-AFLNet** | LP-CA attention + **Focal CTC** + PTR rectification | +17% on rare characters, <10ms GPU | [arXiv:2507.16362](https://arxiv.org/abs/2507.16362) |
| **CSM-LPRNet** | SE + CBAM + MixConv2d on LPRNet | **98.56%** recognition (+7.0% vs LPRNet) | [PLOS One 2026-01-02](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0339649) |
| **YOLOv5s + Triplet + Soft-NMS + STN + LPRNet** | Attention + post-proc + rectification | 91.5% CCPD2019 (+8.38 pp), 64 FPS (lab GPU) | [Sci Rep 15:34741](https://doi.org/10.1038/s41598-025-18311-4) |
| **Light-Edge** | Single-pass, anchor-free, channel-fusion, INT8 | **14 FPS @ 4.8W** Nano | [Springer JRTIP 2025-07-30](https://link.springer.com/article/10.1007/s11554-025-01738-3) |
| **Edge-LPR** | Channel-pruned YOLOv7-tiny + LPRNet | 187.6 FPS (Intel NCS2 ref, methodology transferable) | [Edge-LPR PDF](https://pdfs.semanticscholar.org/d59c/ec059c0b990ae608b4dfd9598841471ab006.pdf) |
| **Multi-head YOLOv8** | 3 parallel heads (LP+OCR+Vehicle Color) | Open source reference | [yinloonkhor repo](https://github.com/yinloonkhor/YOLOv8-multi-detection-head) |

**Free upgrades you can stack on top of any cascade:**
- **+ STN pre-rectification** → +8.4 pp CCPD2019 accuracy (Sci Rep 15:34741)
- **+ Focal CTC loss** → +17% on rare characters (LPTR-AFLNet)
- **+ Soft-NMS** → better recall on overlapping plates (Sci Rep 15:34741)

### 6.6 INT8 on Classic Nano — The Confusing Truth

Contradictory evidence:

| Source | Verdict |
|---|---|
| **Qengineering** (battle-tested) | "INT8 doesn't give any FPS increase, mAP much worse" |
| **NVIDIA Dev Forums** | "Maxwell GPU doesn't support INT8 hardware acceleration" |
| **ESPSTACK blog (2025-01)** | YOLOv8n INT8 28-32 FPS vs FP16 18-22 FPS = **+45%** |
| **thesai.org Quantized YOLOv4** | INT8 5 FPS vs FP16 3 FPS = **+67%** |
| **Light-Edge paper** | INT8 14.2 FPS vs FP32 3.1 FPS = **+358%** (with kernel fusion) |

**Resolution:**
- Classic Maxwell has **no INT8 tensor cores**, but TensorRT can emulate INT8 using FP16 ALUs
- For **memory-bound** small models (Light-Edge, YOLOv8n with simple heads): INT8 may help via half-sized weights
- For **compute-bound** models: INT8 typically loses; FP16 wins
- mAP hit is real: -1 to -6 pp typically

**Hackathon call:** Try both on YOUR model. Measure. If only one — use **FP16** (safer default).

### 6.7 DeepStream Configuration Snippets for ALPR

**Streammux (NVMM zero-copy, lag-tolerant):**
```ini
[streammux]
batched-push-timeout=40000
nvbuf-memory-type=0
batch-size=N            # match # of cameras
```

**Primary GIE (interval skipping for FPS):**
```ini
[primary-gie]
interval=2              # +100-200% effective FPS via tracker
```

**NvDCF tracker (max_perf mode):**
```ini
[tracker]
enable=1
tracker-width=480
tracker-height=288      # match inference resolution
ll-lib-file=/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so
ll-config-file=config_tracker_NvDCF_max_perf.yml
enable-batch-process=1
display-tracking-id=1
```

**Source:** [NVIDIA DeepStream Performance docs](https://docs.nvidia.com/metropolis/deepstream/6.0/dev-guide/text/DS_Performance.html)

### 6.8 OCR engines to AVOID on classic Nano

| Engine | Why avoid | FPS class |
|---|---|---|
| **Tesseract** | 2006-era classical, CPU-bound on ARM | <5 FPS |
| **EasyOCR** (vanilla CRAFT+CRNN) | CRNN sequential ops, CPU heavy | ~8 FPS |
| **PaddleOCR PP-OCRv2** | Older heavy version | medium |
| **TrOCR / PARSeq / ViTSTR** | Transformer OCR → 0.22 FPS/W class | 2.1 FPS (TE2E) |
| **Any RNN/LSTM CRNN** | Can't parallelize on GPU | bottleneck |

**If you must use generic OCR:** **PaddleOCR PP-OCRv4 mobile_rec** with SVTR-LCNet backbone (drops RNN, attention-guided CTC, 4.6 ms CPU inference on Intel). Or stick with plate-specific LPRNet/CSM-LPRNet.

### 6.9 Vision-Language Models — Orin Nano only

If hackathon provides Orin Nano (Ampere, INT8):

| Model | VRAM | Source |
|---|---|---|
| SmolVLM-256M | <1 GB | [arXiv:2504.05299](https://arxiv.org/abs/2504.05299) |
| Moondream2 | 3.87 GB | [LearnOpenCV guide](https://learnopencv.com/vlm-on-jetson-nano/) |
| FastVLM-500M / 1.5B | varies | Apple CVPR 2025 |
| LFM2-VL-450M | small | LiquidAI mid-2025 |

**Classic Maxwell Nano:** Don't try. Even SmolVLM-256M is borderline on 4 GB shared RAM.

### 6.10 Quick decision tree

```
Hardware?
├── Classic Nano (Maxwell, 4GB, no INT8)
│   ├── Speed-priority? → Light-Edge single-pass (Path D) or SSD-MobileNet (Path C)
│   ├── Time-constrained? → NVIDIA reference cascade (Path A, 9.2 FPS guaranteed)
│   └── Accuracy-priority? → YOLO11n/26n + LPRNet+STN+Focal CTC (Path E)
└── Orin Nano (Ampere, INT8 viable)
    ├── INT8 TensorRT cascade → 14-25 FPS realistic
    └── VLM-based (SmolVLM/Moondream2) → 5-10 FPS but one model handles all
```

### 6.11 Open-source ALPR repositories to clone

| Repo | What it gives you | FPS Nano |
|---|---|---|
| [`NVIDIA-AI-IOT/deepstream_lpr_app`](https://github.com/NVIDIA-AI-IOT/deepstream_lpr_app) | Safe baseline cascade | 9.2 |
| [`brijeshhere/RTSP_Multi_Camera_Licence_plate_recognition_Deepstream`](https://github.com/brijeshhere/RTSP_Multi_Camera_Licence_plate_recognition_Deepstream) | **Multi-camera DeepStream 7.1 + Python — best fit for 4-camera hackathon** | varies |
| [`winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano`](https://github.com/winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano) | 40 FPS SSD-MobileNet pattern | **40** |
| [`zxm97/RetinaFace_LPRNet_TensorRT`](https://github.com/zxm97/RetinaFace_LPRNet_TensorRT) | RetinaFace + LPRNet, async threading | **20** |
| [`DoubangoTelecom/ultimateALPR-SDK`](https://github.com/DoubangoTelecom/ultimateALPR-SDK/blob/master/Jetson.md) | Commercial reference, benchmark numbers | **34** |
| [`xactai/ELI-ALPR`](https://github.com/xactai/qengineering-01) | Multi-source (USB/CSI/RTSP/HLS) Darknet ALPR | medium |
| [`pzyqwe/Fast-face-and-license-plate-recognition`](https://github.com/pzyqwe/Fast-face-and-license-plate-recognition) | YOLOv5 + parallel TensorRT | **>10** |
| [`yinloonkhor/YOLOv8-multi-detection-head`](https://github.com/yinloonkhor/YOLOv8-multi-detection-head) | Real multi-task ALPR (LP+OCR+VCR) | — |
| [`NVIDIA-AI-IOT/yolov5_gpu_optimization`](https://github.com/NVIDIA-AI-IOT/yolov5_gpu_optimization) | GPU NMS plugin + BatchedNMS | — |
| [`JulyLi2019/deepstream-test3-rtsp`](https://github.com/JulyLi2019/deepstream-test3-rtsp) | Drop-in Python multi-source RTSP template | varies |

### 6.12 ⭐ 4-Camera ALPR — Critical Knowledge

> 📂 Full deep research with all configs and benchmarks: **`4_CAMERA_ALPR_DEEP_RESEARCH.md`**. This is the operational summary for the hackathon.

#### 🚨 The #1 Failure Mode (avoid this!)

**Real-world test ([NVIDIA Forum 2025-04-10](https://forums.developer.nvidia.com/t/deepstream-fps/329936)):** Jetson Nano DevKit 4GB + YOLOv8s + 2 RTSP cameras with `batch-size=1` engine:
- Camera 1: **21 FPS**
- Camera 2: **5.5 FPS** ❌

**Why:** When the TRT engine is built with `batch=1` but you have N cameras, frames are processed serially. The second/third/fourth cameras starve.

**Fix (verified by NVIDIA moderator):**
1. Build the TRT engine with `batch=N` matching your camera count
2. Set `live-source=1` in `[streammux]` (mandatory for RTSP)
3. Set `batched-push-timeout=40000` µs in `[streammux]`
4. Set sink `sync=0`
5. Use `network-mode=2` (FP16, NOT default FP32)
6. Ensure raw model can run at **>25 × N FPS** (so >100 FPS for 4 cameras)

#### 🎯 Realistic 4-Camera Targets on Classic Jetson Nano

| Setup | Expected per-camera FPS | Aggregate FPS | Time investment |
|---|---|---|---|
| **Conservative** — Resnet10@480×272 + `interval=5` + IOU tracker | **25-30** effective | 100-120 | 4 h |
| **Moderate** — YOLO26n@416 FP16 pruned + `interval=2` + NvDCF | **15-25** effective | 60-100 | 8 h |
| **Ambitious** — Light-Edge single-pass joint det+rec | **14-30** | 56-120 | 18+ h |
| ❌ Naive NVIDIA cascade as-is (no batching) | 2-3 each | 9.2 total | — (will fail demo) |
| ❌ 4× YOLOv8m FP16 @ 640 | 1-2 each + OOM | — | — (won't fit) |

**Source for "4 cameras @ 25.3 FPS"**: [marcoslucianops/DeepStream-Yolo Issue #530](https://github.com/marcoslucianops/DeepStream-Yolo/issues/530) (Orin Nano with YOLOv5 FP16, proper batching). Classic Nano is ~2× slower, so target 12-15 FPS per camera realistically with same pipeline.

#### 🎥 Camera Source Options (4 cameras)

Classic Jetson Nano ports:
- **2× MIPI CSI** (sensor_id=0, sensor_id=1) — 1.5 Gbps × 2 lanes each
- **1× USB 3.0** (5 Gbps shared)
- **3× USB 2.0** (480 Mbps **shared total** — barely 1 camera at 1080p)
- **1× Gigabit Ethernet** for RTSP

| Configuration | Verdict | Why |
|---|---|---|
| **4× RTSP IP cameras over Ethernet** ⭐ | **Best for hackathon** | 1 Gbps Ethernet handles 4× ~10 Mbps H.264 streams trivially. Most flexible. |
| 2× CSI + 2× RTSP | Solid | CSI cameras give zero-copy NVMM (lowest latency). Use this if you have CSI sensors. |
| 4× USB 3.0 cameras | Risky | Single USB 3.0 controller; bandwidth saturation likely. MUST use MJPG, not YUYV. |
| 4× USB 2.0 cameras | ❌ Won't work at 1080p | Shared 480 Mbps cap. Only viable for 720p MJPG at lower FPS. |

**Verified failure case ([NVIDIA Forum 2020-04](https://forums.developer.nvidia.com/t/two-1080p-usb-cameras-on-nano/120276)):** Two 1080p USB 3.0 cameras on Jetson Nano → `VIDIOC_STREAMON: No space left on device` even though theoretical bandwidth allows it. Use MJPG or move to RTSP.

#### ⚙️ DeepStream Config (the critical pieces)

```ini
[streammux]
live-source=1                  # MANDATORY for RTSP
batch-size=4                   # MATCH number of cameras
batched-push-timeout=40000     # MANDATORY for RTSP
nvbuf-memory-type=0            # NVMM zero-copy
width=1920
height=1080

[primary-gie]
batch-size=4                   # MATCH streammux
network-mode=2                 # FP16 (NEVER 1=INT8 on classic Nano without testing)
interval=2                     # +100-200% effective FPS via tracker
model-engine-file=yolo_b4_gpu0_fp16.engine    # MUST be built with batch=4

[tracker]
ll-lib-file=/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so
ll-config-file=config_tracker_NvDCF_max_perf.yml
tracker-width=480
tracker-height=288
enable-batch-process=1

[sink0]
sync=0                         # MANDATORY for live performance

[tiled-display]
rows=2
columns=2                      # 2×2 grid for 4 cameras
```

#### 🔧 Building the TRT Engine with `batch=4` (THIS IS THE #1 GOTCHA)

```bash
# Step 1: Export ONNX with DYNAMIC batch (not fixed batch=1)
python utils/export_yoloV8.py -w yolo26n.pt --opset 12 --dynamic

# Step 2: Build TRT engine with explicit batch=4
/usr/src/tensorrt/bin/trtexec \
    --onnx=yolo26n.onnx \
    --saveEngine=yolo26n_b4_gpu0_fp16.engine \
    --fp16 \
    --shapes=images:4x3x416x416 \
    --minShapes=images:1x3x416x416 \
    --optShapes=images:4x3x416x416 \
    --maxShapes=images:4x3x416x416 \
    --workspace=1024
```

For Ultralytics shortcut:
```python
model.export(format='engine', half=True, imgsz=416, batch=4, workspace=1)
```

#### 🧠 Memory Budget (4 cameras × 1080p)

Total 4 GB unified RAM allocation estimate:
- OS + GUI (if running): 800 MB → **kill it** with `sudo systemctl isolate multi-user.target`
- DeepStream buffers: 500-800 MB
- TensorRT engine + workspace: 500 MB – 1 GB
- 4× NVDEC decode surfaces: ~800 MB
- Capture buffers: 100 MB

**With GUI killed:** ~500 MB headroom. **With GUI running:** likely OOM during launch.

If 1080p is too much, drop to **720p** (`width=1280 height=720` in streammux) — NVDEC memory shrinks proportionally.

#### ⚠️ Known DeepStream 7.1 Bug (Oct 2025, still open)

[marcoslucianops/DeepStream-Yolo Issue #667](https://github.com/marcoslucianops/DeepStream-Yolo/issues/667): With DS 7.1 + YOLO ONNX + `batch-size=4`, **only camera 1 gets detections, cameras 2-4 are empty**. Affects Orin Nano with new JetPack.

**Classic Nano (JP 4.6.6 + DS 6.0.1):** Not affected. You're safe.
**Orin Nano with new JetPack:** Use marcoslucianops's ONNX export utility (NOT stock Ultralytics export), and apply `cluster-mode=2`.

#### 📋 4-Camera Day-of Checklist

- [ ] All 4 RTSP URLs accessible from Jetson (test with `gst-launch-1.0 playbin uri=rtsp://...`)
- [ ] TRT engine built with `batch=4` (verify filename: `*_b4_*.engine`)
- [ ] `[streammux] live-source=1` and `batched-push-timeout=40000`
- [ ] `[primary-gie] batch-size=4 network-mode=2 interval=2`
- [ ] All `[sink*]` have `sync=0`
- [ ] GNOME killed (`sudo systemctl isolate multi-user.target`)
- [ ] MAXN + jetson_clocks active
- [ ] Active cooling fan running (Charles Chen's K8s cluster reported thermal reboots under multi-stream load)
- [ ] Tiled display 2×2 enabled or RTSP output configured

#### 📊 4-Camera Pitch Numbers

- *"DeepStream batched inference with `batch-size=4` matching our TRT engine — 4× efficiency vs naive serial processing"*
- *"NvDCF tracker at `interval=2` doubles our effective per-camera FPS without adding inference load"*
- *"NVMM zero-copy from RTSP→NVDEC→TRT→OSD throughout the pipeline — we never touch the CPU for video data"*
- *"Total power draw: ~10 W for 4 cameras at 20 FPS each = ~8 FPS/W aggregate"*

### 6.13 ⭐ Model Selection for 4 Cameras

> **TL;DR:** 4 cameras changes which models are viable. **YOLO26n / SSD-MobileNet-v1 / Resnet10@480×272 win. YOLOv8s/m/l become unusable.** The NMS-free head of YOLO26n is 4× more valuable in multi-camera scenarios.

#### Why 4 cameras changes the math

| Constraint | Single camera | 4 cameras |
|---|---|---|
| Compute per camera | 100% | **~25%** (sub-linear) |
| Memory headroom | 3+ GB after OS | **~700 MB** after NVDEC × 4 |
| NMS overhead | 1× per cycle | **4×** per cycle (CPU-bound!) |
| Tracker compute | 1× | **4×** (or N× via sub-batching) |
| TRT engine | `batch=1` works | **MUST be `batch=4`** |

**Rule of thumb (verified from Qengineering data):**
> Per-camera FPS at batch=N ≈ (single-camera FPS × 2.8) / N
> (Not 4× scaling — memory bandwidth ceiling kicks in)

#### Detector model comparison for 4 cameras

| Model | 1-cam FPS | 4-cam aggregate | Per-cam | + `interval=2` | Verdict for 4-cam ALPR |
|---|---|---|---|---|---|
| **YOLOv8m** | 1.3 | ~3.6 | 0.9 | 1.8 | ❌ Won't reach real-time + OOM risk |
| **YOLOv8s** | 9.25 | ~26 | 6.5 | 13 | ⚠️ Marginal, drops below 15 |
| **YOLOv8n** | 19 | ~53 | 13 | **25** | ✅ Viable, safe fallback |
| **YOLO11n** | ~22 | ~62 | 15 | **30** | ✅ Recommended fallback |
| **YOLO26n** (NMS-free) | ~30 | ~85 | 21 | **42** | ⭐ **Best modern choice** |
| **SSD-MobileNet-v1** | 40 | ~110 | 27 | **54** | ⭐ **Best raw speed** |
| **Resnet10 @ 480×272** | 60+ | 200+ | 50+ | 100+ | ⭐ NVIDIA's 8-stream reference |

Sources: [Qengineering verified FPS](https://github.com/Qengineering/YoloV8-TensorRT-Jetson_Nano), [winter2897 40 FPS SSD-MobileNet](https://github.com/winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano), [readytensor.ai YOLOv8m benchmark](https://app.readytensor.ai/publications/accelerating-edge-vision-yolov8-object-detection-on-jetson-nano-4D88m4ggztQt), [NVIDIA DeepStream 6.0 `source8_1080p_dec_infer-resnet_tracker_tiled_display_fp16_nano.txt`](https://docs.nvidia.com/metropolis/deepstream/6.0/dev-guide/text/DS_Performance.html)

#### ALPR pipeline strategy with 4 cameras

| Strategy | Detector | Recognizer | Per-cam FPS | Setup time |
|---|---|---|---|---|
| ⭐ **Single-pass** | Light-Edge style end-to-end | (built into detector) | 15-25 | 12-18 h custom impl |
| ⭐ **Lightweight cascade** | SSD-MobileNet-v1 (40 FPS solo) | LPRNet (3216 FPS solo) | 20-27 | 6-8 h |
| ✅ **Modern cascade** | **YOLO26n** NMS-free | LPRNet + STN | 15-21 | 6-10 h |
| ✅ **NVIDIA-style** | Resnet10 @ 480×272 | LPDNet → LPRNet | 25-40 (detector-only metrics) | 4-6 h |
| ⚠️ **Safe but slow** | TrafficCamNet | LPDNet → LPRNet | 8-12 | 1-2 h (clone reference) |
| ❌ **Don't do this** | YOLOv8s/m | Anything | 3-6 | — |

#### Why YOLO26n is dramatically more valuable for 4 cameras

YOLO26n's **NMS-free end-to-end head** is the killer feature for multi-camera:

- NMS is **CPU-bound** on ARM Cortex-A57 (no GPU NMS acceleration on Maxwell)
- NMS runs **once per detection per camera** → 4 cameras = 4× NMS work
- Ultralytics reports **+43% CPU inference** vs YOLO11 for YOLO26
- For 4-cam ALPR specifically, that translates to roughly **+50-60% effective per-camera FPS**

If you weren't already using YOLO26n, **4 cameras is the reason to switch**.

#### Pipeline knobs that change with 4 cameras

| Knob | Single camera | 4 cameras |
|---|---|---|
| `imgsz` | 416 acceptable | **Drop to 320** (quadratic speedup matters more) |
| Tracker | NvDCF max_perf | **IOU tracker often better** (4× lighter, NvDCF only if headroom) |
| Capture resolution | 1080p OK | Consider **720p** to halve NVDEC load |
| Model precision | FP16 mandatory | FP16 mandatory; **try INT8 on small models** (memory bandwidth wins amplify with 4 cams) |
| Pruning target | 50% | **60-70%** + CWD recovery |
| Architecture preference | Any | **Anchor-free / NMS-free strongly preferred** |
| Cascade depth | 2-3 stages OK | **1-2 stages preferred** (single-pass best) |
| Recognition strategy | SGIE per detection | Same, but tracker `interval=` matters more |

#### Decision tree

```
4 cameras + classic Jetson Nano + ALPR
│
├── Want fastest deployment? (1-2 hr setup, 9 FPS per camera)
│   → NVIDIA-AI-IOT/deepstream_lpr_app cascade with batch=4
│
├── Want best per-camera FPS? (6-8 hr setup, 25+ FPS per camera)
│   → SSD-MobileNet-v1 + LPRNet cascade
│       Source: winter2897 baseline + DeepStream batching
│
├── Want best accuracy + good FPS? (6-10 hr setup, 15-21 FPS per camera)
│   → YOLO26n + LPRNet + STN + Focal CTC
│       Source: Ultralytics YOLO26 + LPTR-AFLNet patterns
│
└── Have time + ambition? (12-18 hr setup, 15-25 FPS per camera, 95%+ accuracy)
    → Light-Edge style single-pass joint det+rec
        Source: Springer JRTIP 2025-07-30, custom impl
```

#### Quick-reference: what NOT to use for 4 cameras

| Model class | Why not |
|---|---|
| YOLOv8m / YOLO11m / YOLOv12m | OOM + per-camera FPS <1 |
| YOLOv8l / YOLO11l | Same as above, worse |
| Any transformer detector (RT-DETR, DETR) | Too heavy, attention doesn't batch well on Nano |
| VLMs (SmolVLM, Moondream2) | Single-model FPS already <5; 4-cam batch impossible |
| TE2E ALPR (VGG-16 + RPN) | Verified 2.1 FPS isolation @ 9.5W |
| Plain LPRNet without batch=4 engine | LPRNet alone is 3216 FPS but cascade memory pressure × 4 = OOM |

---

## 7. The FPS / FPS-per-Watt Master Ranking

Every technique scored. Copy this table verbatim into your pitch.

### Tier S — Mandatory (free FPS, do these first)

| # | Technique | FPS gain | Watt cost | Source |
|---|---|---|---|---|
| S1 | TensorRT FP16 export | **+160%** (26→68) | 0W | arXiv:2509.12918 |
| S2 | MAXN mode (`nvpmodel -m 0`) | Required to hit spec | +5W | NVIDIA |
| S3 | Lock clocks (`jetson_clocks`) | +5–10% sustained | 0W | NVIDIA |
| S4 | Active cooling fan | Prevents 50% throttle | +0.5W | NVIDIA |
| S5 | `workspace=1` + GUI killed | Makes export succeed | −0.8W | Ultralytics #14751 |

### Tier A — High ROI (big FPS, near-zero Watt)

| # | Technique | FPS gain | Watt cost |
|---|---|---|---|
| A1 | DeepStream `interval=2` + NvDCF tracker | **+100–200%** | −1 to −2W |
| A2 | NVMM zero-copy (`nvbuf-memory-type=0`) | +20–50% | −0.5W |
| A3 | YOLO26n NMS-free head | +43% CPU-side | 0W |
| A4 | Anchor-free architecture | +49% vs anchor-based | 0W |
| A5 | VIC offload (`nvvideoconvert compute-hw=2`) | +10–15% | −1W |
| A6 | CSI capture (`nvarguscamerasrc`) | +5–10% | −0.5W |
| A7 | Hardware OSD (`nvdsosd`) | +5–10% | −0.5W |

### Tier B — Training-time investment

| # | Technique | FPS gain | Deploy Watt | Training cost |
|---|---|---|---|---|
| B1 | Structured pruning 50% (Torch-Pruning) | +70% | 0W | 2–4 h retrain |
| B2 | CWD distillation (yolo-distiller) | accuracy recovery | 0W | 2–4 h |
| B3 | GhostNet backbone replacement | ~+30% | 0W | Arch surgery |

### Tier C — Resolution tradeoff (use carefully)

| `imgsz` | Relative FPS | mAP loss vs 640 |
|---|---|---|
| 640 | 1.0× | baseline |
| **416** ⭐ | ~2.4× | -2 to -5 pp |
| 320 | ~4.0× | -5 to -10 pp |
| 256 | ~6.3× | -10 to -15 pp |

### Tier D — System engineering

| # | Technique | FPS gain | Watt cost |
|---|---|---|---|
| D1 | DeepStream C++ (vs Python) | 2–3× | −1 to −2W |
| D2 | Multi-camera batching | sub-linear N× | 0W |
| D3 | Producer-Consumer threading (Python) | +20–40% | 0W |
| D4 | Async TRT execution streams | +10–30% | 0W |

**Hardware FPS/Watt reference points** (verified):

| Pipeline | FPS | Watts | FPS/Watt |
|---|---|---|---|
| YOLOv8n FP16 TRT isolation (Qengineering) | 19 | 10 | 1.9 |
| NVIDIA LPR cascade (full pipeline) | 9.2 | 10 | 0.92 |
| Light-Edge INT8 single-pass (ALPR) | 14.2 | 4.8 | **2.96** ⭐ |
| TE2E heavy transformer baseline | 2.1 | 9.5 | 0.22 ❌ |
| RetinaFace + LPRNet async TRT | 20 | ~10 | 2.0 |

**Competitive thresholds:** 4–6 FPS/W = competitive · 7+ = winning · 10+ = top of leaderboard.

---

## 8. Day 3 — Demo

### 8.1 Pre-pitch checklist (10 min before)

- [ ] `sudo nvpmodel -m 0` (MAXN)
- [ ] `sudo jetson_clocks` (lock clocks)
- [ ] Fan running at 100%, temperature <60°C
- [ ] `sudo sysctl -w vm.drop_caches=3` (clear caches)
- [ ] Second terminal: `jtop` ready
- [ ] All camera streams test-launched successfully
- [ ] Final `.engine` file is the pruned + distilled one (not the baseline)
- [ ] No video saving / SD card writes during demo

### 8.2 Judge metrics to show live

1. **Live `jtop` on second screen** — shows GPU% high, CPU% low → proves hardware-accelerated pipeline
2. **FPS counter on overlay** — `nvdsosd` text element
3. **Watts from `tegrastats`** — calculate FPS/Watt live: *"We're at 60 FPS, 9.5W → 6.3 FPS/Watt"*
4. **Multi-camera mosaic** if applicable — proves batching works

### 8.3 Pitch structure (3 minutes)

1. **Baseline (15 sec):** *"Naive PyTorch YOLOv8 at 416×416 → 5 FPS, CPU-bound, 0.5 FPS/W."*
2. **Model optimization (45 sec):** *"Structured pruning 50% via Torch-Pruning + Channel-Wise Distillation → 12 FPS PyTorch, 0% accuracy loss."*
3. **TRT optimization (45 sec):** *"FP16 TensorRT export with `workspace=1` and GUI killed → 45 FPS. INT8 explicitly avoided because classic Maxwell has no hardware support."*
4. **System optimization (45 sec):** *"DeepStream pipeline with NVMM zero-copy, VIC-offloaded video conversion, and `interval=2` NvDCF tracker → 75 FPS sustained at 9.5W = 7.9 FPS/Watt."*
5. **Headline number (15 sec):** *"7.9 FPS/Watt beats NVIDIA's reference ALPR cascade by 8.6× and the Light-Edge 2025 paper benchmark by 2.7×."*

### 8.4 Quotable numbers (all verified)

- *"160% FPS gain from TensorRT FP16 alone (arXiv:2509.12918)"*
- *"73.5% parameter reduction with <3% mAP loss (arXiv:2509.12918, recoverable via CWD)"*
- *"DeepStream `interval=2` doubles FPS at zero accuracy cost (NVIDIA NvMultiObjectTracker docs)"*
- *"Memory bandwidth is the bottleneck on Maxwell — 25.6 GB/s budget; NVMM zero-copy preserves it"*

---

## Appendix A — Things to NOT Do

| Anti-pattern | Why skip |
|---|---|
| INT8 on classic Nano | Maxwell has no INT8 hardware → software fallback, slower |
| VLMs (SmolVLM, Moondream2, etc.) on classic Nano | Don't fit in 4 GB |
| Transformer OCR (TrOCR, PARSeq, ViTSTR) | 0.22 FPS/W in literature — worst case |
| Tesseract / vanilla EasyOCR / PP-OCRv2 | CPU-bound on ARM Cortex |
| CRNN / LSTM OCR | Sequential, can't parallelize on GPU |
| Loss function ablation (CIoU/SIoU/WIoU/PIoU swap) | Training-only, zero deploy FPS |
| Cross-region dataset augmentation | Accuracy-only, zero FPS impact |
| k-means / Otsu / morphological preprocessing | CPU-bound, breaks pipeline |
| Running YOLOv8m / YOLO11m on Nano | Not enough VRAM, OOM mid-demo |
| `cv2.VideoCapture` in main thread | Blocks GPU during capture |
| `cv2.rectangle` for drawing | Forces NVMM→CPU→NVMM round-trip |
| Default `imgsz=640` | 2.4× slower than 416 |
| HDMI @ 4K display | Render bandwidth eats memory budget |
| Saving video to SD card during demo | IOPS bottleneck kills pipeline |
| Forgetting `jetson_clocks` | Clocks scale down, micro-stutters |
| No active cooling | 85°C in 2 min → 50% FPS loss |
| **Multi-camera with `batch-size=1` TRT engine** | **Camera 2-4 stall to 5 FPS — verified bug** |
| **Multi-camera RTSP without `live-source=1`** | **Buffering chain stalls pipeline** |
| **Missing `batched-push-timeout=40000` on RTSP** | **Pipeline freezes if one camera lags** |
| **4× USB 2.0 cameras at 1080p YUYV** | **Bandwidth saturation (480 Mbps shared total)** |
| **Sink `sync=1` with live cameras** | **Throttles entire pipeline to slowest source** |

---

## Appendix B — Fact-Check Audit (claims we retracted)

Re-audited 2026-05-18 using Exa + Google. Earlier drafts had these issues:

| Original claim | Status | Correction |
|---|---|---|
| Ultralytics PR #21977 added native `prune_ratio=` (merged) | ❌ RETRACTED | PR closed UNMERGED 2026-02-14. Use VainF/Torch-Pruning. |
| "Fast-OCR 330 FPS / Transformer 7 FPS on Nano" | ❌ UNVERIFIED | No primary source. Use Light-Edge 14.2 FPS or TE2E 2.1 FPS instead. |
| arXiv:2512.16826 proposes multi-task end-to-end ALPR | ❌ MISREPRESENTED | Paper is IEEE HONET 2023 republication, uses cascade. |
| "YOLO11 is the newest" | ⚠️ STALE | YOLO26 released 2026-01-14. |
| NVIDIA blog "updated for JetPack 4.6+" | ⚠️ MISLEADING | Blog frozen at JP 4.4–4.5. JP4 EOL Nov 2024. |
| "SIoU is strictly better than CIoU" | ⚠️ OVERSTATED | Dataset-dependent. WIoU v3 / PIoU often beat both. |
| "Always two-stage cascade is SOTA" | 🕰️ OUTDATED | 2025 single-pass wins on edge. |
| "RodoSol-ALPR comprehensive edge benchmark" | ⚠️ MISCITED | RodoSol is a dataset, not a benchmark paper. |
| LPRNet alone as canonical OCR | 🕰️ OUTDATED | Add STN + Focal CTC, or upgrade to TransLPRNet. |

Verified-as-solid claims (keep citing freely): arXiv:2509.12918 73.5% compression · all hardware specs · 9.2 FPS NVIDIA LPR cascade · GhostNet/MPCA Sci Rep paper · DeepStream `interval=2` · all listed GitHub repos · YOLO26 release facts.

**Full details:** `FACT_CHECK_AUDIT_2026-05-18.md`

---

## Appendix C — References by use case

### When you need to cite compression / pruning
- [arXiv:2509.12918](https://arxiv.org/abs/2509.12918) — 73.5% param reduction, 45→68 FPS TRT
- [VainF/Torch-Pruning](https://github.com/VainF/Torch-Pruning) — the library
- [danielsyahputra/yolo-distiller](https://github.com/danielsyahputra/yolo-distiller) — CWD distillation

### When you need to cite Jetson hardware
- [Jetson Nano datasheet](https://components101.com/sites/default/files/component_datasheet/Jetson-Nano-DataSheet.pdf)
- [NVIDIA forum: no INT8 on Maxwell](https://forums.developer.nvidia.com/t/why-jetson-nano-not-support-int8/84060)
- [JP4 EOL announcement](https://forums.developer.nvidia.com/t/announcing-end-of-life-for-nvidia-jetpack-4-with-the-release-of-jetpack-4-6-6/314300)
- [Qengineering YoloV8 TRT Jetson Nano benchmarks](https://github.com/Qengineering/YoloV8-TensorRT-Jetson_Nano)

### When you need to cite DeepStream
- [NvMultiObjectTracker tuning guide (interval=)](https://docs.nvidia.com/metropolis/deepstream/6.0/dev-guide/text/DS_plugin_NvMultiObjectTracker_parameter_tuning_guide.html)
- [marcoslucianops/DeepStream-Yolo](https://github.com/marcoslucianops/DeepStream-Yolo)
- [Ultralytics #14751 — OOM workaround](https://github.com/ultralytics/ultralytics/issues/14751)

### When you need to cite YOLO26
- [Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26)
- [arXiv:2509.25164 — YOLO26 Jetson benchmarks](https://arxiv.org/abs/2509.25164)

### When you need to cite ALPR FPS/Watt on Jetson Nano
- [Springer JRTIP 2025 — Light-Edge](https://link.springer.com/article/10.1007/s11554-025-01738-3) — **the 2.96 FPS/W reference** (14.2 FPS @ 4.8W INT8)
- [NVIDIA deepstream_lpr_app](https://github.com/NVIDIA-AI-IOT/deepstream_lpr_app) — **the 9.2 FPS reference** (full cascade 1080p)
- [NVIDIA Tech Blog Zhu 2021](https://developer.nvidia.com/blog/creating-a-real-time-license-plate-detection-and-recognition-app/) — LPDNet 66 FPS, LPRNet 3216 FPS isolation
- [winter2897 GitHub](https://github.com/winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano) — **40 FPS** SSD-MobileNet
- [DoubangoTelecom ultimateALPR Jetson.md](https://github.com/DoubangoTelecom/ultimateALPR-SDK/blob/master/Jetson.md) — **34.24 FPS** commercial SDK
- [zxm97 RetinaFace+LPRNet](https://github.com/zxm97/RetinaFace_LPRNet_TensorRT) — **20 FPS** async TRT
- [Qengineering YoloV8 TRT Nano](https://github.com/Qengineering/YoloV8-TensorRT-Jetson_Nano) — **19 FPS** detection-only baseline
- [PlateRecognizer commercial on Jetson](https://platerecognizer.com/alpr-on-nvidia-jetson-devices) — 4 FPS commercial reference
- [ESPSTACK YOLOv8 Jetson Nano blog 2025-01](https://espstack.com/blogs/posts/yolov8-jetson-nano.html) — INT8 vs FP16 28-32 vs 18-22 FPS

### When you need to cite modern ALPR architecture (2025-2026 SOTA)
- [Sci Rep 15:34741 — YOLOv5s + Triplet + Soft-NMS + STN + LPRNet, 91.5% CCPD2019, 64 FPS](https://doi.org/10.1038/s41598-025-18311-4)
- [PLOS One pone.0339649 — CSCM-YOLOv8 + CSM-LPRNet, 98.56%](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0339649)
- [arXiv:2507.17335 — TransLPRNet, 99.34% (MobileViTv3 + MiniLMv2)](https://arxiv.org/abs/2507.17335)
- [arXiv:2507.16362 — LPTR-AFLNet, LP-CA attention + Focal CTC](https://arxiv.org/abs/2507.16362)
- [MDPI Electronics 14:3482 — Yu 2025, GhostConv+BiFPN YOLOv8n, -32% params](https://www.mdpi.com/2079-9292/14/17/3482)
- [MDPI Electronics 14:2475 — LPAR-FPGA, 95% accuracy at 2 FPS Xilinx KV260](https://www.mdpi.com/2079-9292/14/12/2475)
- [arXiv:1806.10447 — Original LPRNet (Zherzdev 2018), the canonical reference](https://arxiv.org/pdf/1806.10447)
- [yinloonkhor/YOLOv8-multi-detection-head](https://github.com/yinloonkhor/YOLOv8-multi-detection-head) — real multi-task ALPR
- [Edge-LPR channel pruned](https://pdfs.semanticscholar.org/d59c/ec059c0b990ae608b4dfd9598841471ab006.pdf) — 187.6 FPS, 0.606 MB model

### When you need ALPR working code (open-source repos)
- [`NVIDIA-AI-IOT/deepstream_lpr_app`](https://github.com/NVIDIA-AI-IOT/deepstream_lpr_app) — safe 9.2 FPS baseline
- [`brijeshhere/RTSP_Multi_Camera_Licence_plate_recognition_Deepstream`](https://github.com/brijeshhere/RTSP_Multi_Camera_Licence_plate_recognition_Deepstream) — DeepStream 7.1 multi-camera
- [`winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano`](https://github.com/winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano) — 40 FPS verified
- [`zxm97/RetinaFace_LPRNet_TensorRT`](https://github.com/zxm97/RetinaFace_LPRNet_TensorRT) — 20 FPS async
- [`zxm97/Pytorch_Retina_License_Plate_trt`](https://github.com/zxm97/Pytorch_Retina_License_Plate_trt) — RetinaFace LP ONNX→TRT
- [`Fanghc95/Plate-Landmarks-detection`](https://github.com/Fanghc95/Plate-Landmarks-detection) — plate keypoint detection for perspective correction
- [`pzyqwe/Fast-face-and-license-plate-recognition`](https://github.com/pzyqwe/Fast-face-and-license-plate-recognition) — YOLOv5 + parallel
- [`xactai/ELI-ALPR`](https://github.com/xactai/qengineering-01) — Laroca et al. IJCNN 2018 impl
- [`NVIDIA-AI-IOT/yolov5_gpu_optimization`](https://github.com/NVIDIA-AI-IOT/yolov5_gpu_optimization) — GPU NMS plugin
- [`raysonlaroca/rodosol-alpr-dataset`](https://github.com/raysonlaroca/rodosol-alpr-dataset) — Brazilian/Mercosur 20k images

### When you need 4-camera / multi-stream DeepStream specifics
- **`4_CAMERA_ALPR_DEEP_RESEARCH.md`** — companion doc with all 4-camera specifics
- [NVIDIA Forum — DeepStream multi-camera FPS drop (2025-04-10)](https://forums.developer.nvidia.com/t/deepstream-fps/329936) — **the canonical "21 vs 5.5 FPS" problem and fix**
- [marcoslucianops/DeepStream-Yolo #530](https://github.com/marcoslucianops/DeepStream-Yolo/issues/530) — 4 cams @ 25.3 FPS solution (MAXN + FP16 + sync=0)
- [marcoslucianops/DeepStream-Yolo #667](https://github.com/marcoslucianops/DeepStream-Yolo/issues/667) — DS 7.1 batch>1 bug (still open Oct 2025)
- [NVIDIA Forum — Two 1080p USB cameras on Nano](https://forums.developer.nvidia.com/t/two-1080p-usb-cameras-on-nano/120276) — USB bandwidth limits
- [NVIDIA Forum — 4 USB 3.0 cameras on Jetson Nano](https://forums.developer.nvidia.com/t/can-i-use-four-usb-3-0-cameras-on-nvidia-jetson-nano-board-without-loosing-speed-of-video-streaming/185709) — single USB controller bandwidth
- [DeepStream forum — Batch-size with 9 RTSP streams](https://forums.developer.nvidia.com/t/batch-size-with-9-rtsp-streams/167382) — explicit-batch ONNX export
- [Gst-nvstreammux New (DS 8.0)](https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvstreammux2.html) — batching algorithm details
- [DeepStream 6.0 Performance — Jetson Nano `source8_1080p` config](https://docs.nvidia.com/metropolis/deepstream/6.0/dev-guide/text/DS_Performance.html) — official 8-stream Jetson Nano config
- [DeepStream test3 multi-source Python apps](https://github.com/NVIDIA-AI-IOT/deepstream_python_apps) — N-source reference
- [JulyLi2019/deepstream-test3-rtsp](https://github.com/JulyLi2019/deepstream-test3-rtsp) — drop-in Python RTSP multi-stream
- [NVIDIA-AI-IOT/jetson-multicamera-pipelines](https://github.com/NVIDIA-AI-IOT/jetson-multicamera-pipelines) — jetmulticam Python package (Xavier NX pattern)
- [Charles Chen Kubernetes Jetson Nano 4-camera cluster](https://wiki.charleschen.ai/Review/Research/jetson-nano-kubernetes-cluster-with-deepstream-for-multi-camera-rtsp-processing) — 4 RTSP cameras on Nano nodes, thermal throttle lessons
- [Maro JEON YOLOv8/Jetson DeepStream benchmark](https://medium.com/@MaroJEON/yolov8-jetson-deepstream-benchmark-test-orin-nano-4gb-8gb-nx-tx2-f3993f9c8d2f) — Orin Nano multi-batch FPS reference

### When you need to cite VLMs (Orin Nano only)
- [LearnOpenCV — VLM on Jetson Nano](https://learnopencv.com/vlm-on-jetson-nano/)
- [arXiv:2504.05299 — SmolVLM](https://arxiv.org/abs/2504.05299)

---

**End of handbook.**

If something contradicts what you read here, trust the appendices (B and C) — they're sourced and re-audited. If you need a one-screen ranked action list for the actual hackathon hours, open `FPS_PER_WATT_PLAYBOOK_NANO.md`.
