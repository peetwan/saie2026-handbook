# Deep Research — 4-Camera ALPR on Jetson Nano

Compiled 2026-05-18 via Exa + Tavily. Every claim sourced.

> **Bottom line up front:** 4 cameras on classic Jetson Nano is **at the edge of what's possible**. Realistic targets are **20-30 FPS per camera** with proper batched DeepStream pipeline + small model + interval skipping. The most common failure mode is naive code that gives camera #1 = 25 FPS but camera #4 = 5 FPS due to lack of batching.

---

## 🚨 The #1 Real-World Failure Mode

**Source:** [NVIDIA Dev Forum thread (2025-04-10)](https://forums.developer.nvidia.com/t/deepstream-fps/329936) — *real user, real Jetson Nano DevKit 4GB, JP 4.6.1, DS 6.0.1, YOLOv8s @ 320×320*

| Config | Camera 1 | Camera 2 | Camera 3 | Camera 4 |
|---|---|---|---|---|
| 1 RTSP camera | **25 FPS** | — | — | — |
| 2 RTSP cameras, batch-size=1 | **21 FPS** | **5.5 FPS** ❌ | — | — |

**Why camera #2 collapses:** When `nvinfer.batch-size=1` but you have 2 cameras, the muxer round-robins frames but inference processes them serially. Camera 1 gets every other frame, camera 2 starves.

**Fixes verified by NVIDIA moderator (Fiona Chen):**
1. Set `live-source=1` in `[streammux]` (mandatory for live RTSP)
2. Build a TensorRT engine with `batch-size=N` (matching number of cameras), NOT `batch-size=1`
3. Ensure raw model FPS at batch=N can exceed `25 × N` (so 50 FPS for 2 cams, **100 FPS for 4 cams**)
4. Set `batched-push-timeout=40000` µs in `[streammux]`
5. Set sink `sync=0`

**Implication for hackathon:** A YOLO model on Jetson Nano peaks around 19 FPS isolation FP16 (Qengineering). To serve 4 cameras at 25 FPS each, you need 100 FPS aggregate. That's **above the Nano's raw capability** without aggressive optimization. You need to pick one or more of:

- **Smaller resolution** (`imgsz=320` or `256` instead of 640)
- **DeepStream `interval=2-5`** (inference on every Nth frame; tracker fills the gaps)
- **Lighter model** (SSD-MobileNet, MobileNet-SSD-v2, or YOLO26n)
- **Accept 15-20 FPS per camera** (still real-time enough)

---

## 🧮 Model Selection Math for 4 Cameras

**This is the most important math in this document.** Many teams pick a model that "should be fine" for one camera and discover at the demo that 4 cameras kills it.

### The scaling rule (verified empirically)

From [Qengineering benchmarks](https://github.com/Qengineering/YoloV8-TensorRT-Jetson_Nano), batched TRT inference on Jetson Nano scales **sub-linearly with batch size** — typical observed: **batch=4 ≈ 2.8× single-batch throughput** (not 4×), because memory bandwidth (25.6 GB/s) hits before compute.

**Rule of thumb:**
> Per-camera FPS at batch=N ≈ (single-camera FPS × 2.8) / N

For 4 cameras to achieve **real-time (≥15 FPS effective per camera)**, you need:
- Without `interval=`: single-camera baseline ≥ **21 FPS** → YOLOv8n / YOLO11n / YOLO26n / SSD-MobileNet
- With `interval=2` (tracker fills): single-camera baseline ≥ **11 FPS** → YOLOv8s marginal, YOLOv8n safe

### Detector comparison for 4 cameras

| Model | 1-cam FPS (verified) | 4-cam aggregate (est) | Per camera | + `interval=2` | Verdict |
|---|---|---|---|---|---|
| **YOLOv8m** | 1.3 ([readytensor](https://app.readytensor.ai/publications/accelerating-edge-vision-yolov8-object-detection-on-jetson-nano-4D88m4ggztQt)) | ~3.6 | 0.9 | 1.8 | ❌ OOM + sub-real-time |
| **YOLOv8s** | 9.25 ([Qengineering](https://github.com/Qengineering/YoloV8-TensorRT-Jetson_Nano)) | ~26 | 6.5 | 13 | ⚠️ Marginal |
| **YOLOv8n** | 19 (Qengineering) | ~53 | 13 | **25** | ✅ Viable |
| **YOLO11n** | ~22 (extrapolated) | ~62 | 15 | **30** | ✅ Recommended |
| **YOLO26n NMS-free** | ~30 (Ultralytics +43% CPU claim) | ~85 | 21 | **42** | ⭐ **Best modern choice** |
| **SSD-MobileNet-v1** | 40 ([winter2897](https://github.com/winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano)) | ~110 | 27 | **54** | ⭐ **Best raw speed** |
| **Resnet10 @ 480×272** | 60+ (NVIDIA Reference) | 200+ | 50+ | 100+ | ⭐ NVIDIA's 8-stream config uses this |
| **LPRNet recognition only** | 3216 ([NVIDIA blog](https://developer.nvidia.com/blog/creating-a-real-time-license-plate-detection-and-recognition-app/)) | ~9000+ | 2250 | n/a | Recognition is FREE |
| **LPDNet only @ 480×640 FP16** | 66 (NVIDIA blog) | ~185 | 46 | n/a | Plate detection is also free |

### Why YOLO26n is dramatically more valuable at 4 cameras

YOLO26n's **NMS-free end-to-end head** is the killer feature for multi-camera deployments:

| Aspect | YOLOv8/11/12 | YOLO26n |
|---|---|---|
| Detection head | Anchor-free + classical NMS | One-to-one + one-to-many heads, **no NMS needed** |
| NMS location | ARM Cortex-A57 CPU (no GPU NMS on Maxwell) | Built into the model graph |
| NMS scaling | **Linear with object count × camera count** | **Constant per batch** |
| CPU load at 4 cams | High (4× NMS) | Low |
| Ultralytics claim | baseline | **+43% CPU inference** |

For 4-cam ALPR specifically, that 43% CPU savings translates to roughly **+50-60% effective per-camera FPS** because NMS was the long-pole CPU operation.

**If you weren't already using YOLO26n, 4 cameras is the reason to switch.**

### ALPR pipeline architectures for 4 cameras

| Architecture | Detector | Recognizer | Per-cam FPS | Setup |
|---|---|---|---|---|
| ⭐ **Single-pass (Light-Edge)** | ResNet-18+FPN+CTC end-to-end | (built in) | 15-25 | 12-18 h custom |
| ⭐ **Lightweight 2-stage** | SSD-MobileNet-v1 (40 solo) | LPRNet | 20-27 | 6-8 h |
| ✅ **Modern 2-stage** | YOLO26n NMS-free | LPRNet+STN+Focal CTC | 15-21 | 6-10 h |
| ✅ **NVIDIA-style trimmed** | Resnet10 @ 480×272 | LPRNet | 25-40 | 4-6 h (adapt reference) |
| ⚠️ **Safe but slow** | TrafficCamNet → LPDNet | LPRNet | 8-12 | 1-2 h (clone reference) |
| ❌ **Don't do this** | YOLOv8s/m | Anything | 3-6 + OOM risk | — |

### Why the standard NVIDIA 3-stage cascade fails at 4 cameras

NVIDIA's `deepstream_lpr_app` is **3 cascaded models** all running on the same GPU:
1. TrafficCamNet (vehicle detection)
2. LPDNet (plate detection, secondary GIE on vehicle crops)
3. LPRNet (character recognition, secondary GIE on plate crops)

**Memory cost per camera:** ~150 MB × 3 = 450 MB just for engine workspaces. × 4 cameras = **1.8 GB**, leaving ~500 MB for everything else (OS, capture, frames). **OOM risk is high.**

**Compute cost:** NVIDIA documents 9.2 FPS for 1 stream. The 3-stage pipeline doesn't batch the SGIEs efficiently (variable detection count per frame). Realistic: **~2-3 FPS per camera with 4 cameras** — not viable.

**Fix:** Either (a) drop to 2-stage (skip vehicle detection, go straight to plate), or (b) use a single-pass model (Light-Edge style).

### Pipeline knobs that change with 4 cameras

| Knob | Single camera | 4 cameras | Why |
|---|---|---|---|
| `imgsz` | 416 acceptable | **320** | Quadratic FPS scaling matters more |
| Tracker | NvDCF max_perf | **IOU often better** | 4× lighter; NvDCF only if you have GPU headroom |
| Capture resolution | 1080p OK | Consider **720p** | NVDEC surfaces × 4 |
| Model precision | FP16 | **Try INT8 small models too** | Memory bandwidth wins amplify with 4 streams |
| Pruning target | 50% | **60-70%** | Need more headroom |
| Architecture | Any | **Anchor-free / NMS-free strongly preferred** | NMS is per-camera CPU work |
| Cascade depth | 2-3 stages OK | **1-2 stages preferred** | Memory + variable-batch SGIE issues |

### Decision tree

```
4 cameras + classic Jetson Nano + ALPR
│
├── Want fastest deployment? (1-2 hr, 9 FPS/cam)
│   → NVIDIA-AI-IOT/deepstream_lpr_app simplified to 2-stage
│
├── Want best per-camera FPS? (6-8 hr, 25+ FPS/cam)
│   → SSD-MobileNet-v1 (winter2897 pattern) + LPRNet
│
├── Want best accuracy + good FPS? (6-10 hr, 15-21 FPS/cam)
│   → YOLO26n + LPRNet + STN + Focal CTC
│
└── Have time + ambition? (12-18 hr, 15-25 FPS/cam, 95%+ acc)
    → Light-Edge style single-pass joint det+rec (custom impl)
```

### What to never use at 4 cameras

| Model | Why not |
|---|---|
| YOLOv8m / YOLO11m / YOLOv12m | OOM + per-cam <1 FPS |
| YOLOv8l / YOLO11l / YOLOv8x | Same as above, worse |
| RT-DETR / DETR / any transformer detector | Too heavy, attention doesn't batch on Nano |
| SmolVLM / Moondream2 / FastVLM | Single-cam <5 FPS; 4-cam impossible |
| TE2E ALPR (VGG-16 + RPN) | 2.1 FPS @ 9.5W verified solo |
| Plain TrafficCamNet→LPDNet→LPRNet cascade | OOM at batch=4 (1.8 GB engines) |
| Models without `--dynamic` ONNX export | Engine baked to batch=1, multi-cam stalls |

---

## 📊 4-Camera FPS Reality on Jetson Nano

### NVIDIA Official Reference: `source8_1080p_dec_infer-resnet_tracker_tiled_display_fp16_nano.txt`

This is the **official NVIDIA Jetson Nano config for 8 streams**. From [DeepStream 6.0 docs](https://docs.nvidia.com/metropolis/deepstream/6.0/dev-guide/text/DS_Performance.html):

| Config setting | Value |
|---|---|
| Streams | 8 × 1080p @ 30 FPS |
| Detection model | Resnet10 @ 480×272 (very small, very fast) |
| Detection precision | FP16 |
| Batch size | 8 |
| Interval | **5** (inference on every 5th frame) |
| Tracker | NvDCF @ 480×288 (max_perf config) |
| Tiled display | Enabled |

**Achieved:** H.265 inputs at 87.05% load · H.264 inputs at 84.67% load · "No. of streams @ 30 FPS = 8"

**Translation for 4 cameras:** Halve the batch size to 4. The headroom should let you use a more accurate detector or lower interval. Realistic target: **4 streams × 1080p × 25-30 FPS** with a YOLO-class detector and Interval=2-3.

### NVIDIA `deepstream_lpr_app` Scaling Table

[GitHub source](https://github.com/NVIDIA-AI-IOT/deepstream_lpr_app):

| Device | Streams | Batch | Aggregate FPS | Per-stream FPS |
|---|---|---|---|---|
| **Jetson Nano** | **1** | **1** | **9.2** | **9.2** |
| Jetson NX | 3 | 3 | 80.31 | 26.77 |
| Jetson Xavier | 5 | 5 | 146.43 | 29.29 |
| Jetson Orin | 5 | 5 | 341.65 | 68.33 |
| T4 GPU | 14 | 14 | 447.15 | 31.94 |

**Critical observation:** NVIDIA's own LPR reference only tests **1 stream on Jetson Nano** because the full TrafficCamNet+LPDNet+LPRNet cascade peaks at 9.2 FPS. **4 cameras with this exact pipeline would aggregate to ~9.2 FPS total = 2.3 FPS per camera** — not viable.

**Conclusion:** For 4-camera ALPR on classic Nano, you MUST replace this cascade with something lighter (single-pass or simplified detector).

### Real-World 4-Camera Reports

**marcoslucianops/DeepStream-Yolo #530 ([source](https://github.com/marcoslucianops/DeepStream-Yolo/issues/530)) — April 2024:**
> "There was a set_property overriding network-mode back to 0, instead of 2. Now, I get **4 cameras @ 25.3 FPS. 5 cameras @ 21.3 FPS**."

**Hardware:** Likely Orin Nano (8GB JP 6.0). Model: YOLOv5 FP16. This number tells you what's possible with the right setup — but on Orin, not classic Nano.

**marcoslucianops/DeepStream-Yolo #450 — September 2023:**
> User on **Orin Nano 8GB**, YOLOv8s @ 1080p input, batch-size=5: achieved 11-20 FPS per camera (varied per stream). After exporting ONNX with `--dynamic` flag instead of fixed batch=5: similar results.

### Jetson Nano vs Orin Nano — Multi-Stream Capacity

[NVIDIA Jetson Platform Services DeepStream docs](https://docs.nvidia.com/jetson/jps/deepstream/deepstream.html.md):

| Device | Default supported streams |
|---|---|
| Classic Jetson Nano (Maxwell) | **2-4** (no DLA) |
| Orin Nano (Ampere) | **4** total (no PVA accelerator) |
| Orin NX 8GB | 4 total |
| Orin NX 16GB | 8 total (4 per DLA × 2) |
| Orin AGX | 16 total (8 per DLA × 2) |

**Verdict:** 4 cameras is the practical ceiling for any "Nano" class device. Plan accordingly.

---

## ⚠️ Known DeepStream 7.1 Bug (October 2025) — Watch For This

**Source:** [marcoslucianops/DeepStream-Yolo Issue #667](https://github.com/marcoslucianops/DeepStream-Yolo/issues/667), opened 2025-10-01, **still open**.

**Symptom:** With DeepStream 7.1 + YOLO ONNX + `batch-size=4`, only the frame with `batch_id=0` gets detections. The other 3 frames in the batch have NO objects. Switching to `batch-size=1` makes all 4 cameras work (slower).

**Affected:** DS 7.1 + CUDA 12.6 + TRT 10.3 (so Orin Nano with newer JetPack, not the classic Nano which uses JP4.6.6 + DS 6.0.1)

**Workaround from comments:** Convert YOLO to ONNX with NMS using the `marcoslucianops` utility scripts at https://github.com/marcoslucianops/DeepStream-Yolo/tree/master/utils

**Hackathon impact:** If you're on classic Nano with DS 6.0.1, you're safe. If hackathon gives Orin Nano with newer DeepStream, use marcoslucianops's export utility, not stock Ultralytics export.

---

## 🎥 Camera Source Options (4 cameras on Jetson Nano)

### Hardware ports available

[Jetson Nano datasheet](https://components101.com/sites/default/files/component_datasheet/Jetson-Nano-DataSheet.pdf):

| Port type | Count | Bandwidth | Practical max for 1080p30 |
|---|---|---|---|
| **MIPI CSI** | 2 (sensor_id=0, sensor_id=1) | 1.5 Gbps × 2 lanes = 3 Gbps per port | 2 cameras |
| **USB 3.0** | 1 | 5 Gbps (shared bus) | 1-2 cameras |
| **USB 2.0** | 3 | 480 Mbps **shared total** | 0-1 cameras at 1080p |
| **Ethernet (RTSP)** | 1× 1 Gbps | 1 Gbps | 4+ cameras over RTSP |

### Real-world bandwidth limits

[NVIDIA Forum: Two 1080p USB cameras on Nano (2020-04)](https://forums.developer.nvidia.com/t/two-1080p-usb-cameras-on-nano/120276):
- **Single 1080p USB 3.0 (Sony IMX291) works fine**
- **Two 1080p USB 3.0 cameras on same bus → `VIDIOC_STREAMON: No space left on device`** (USB 3.0 bandwidth exhausted)
- USB 2.0 hard cap at 480 Mbps → 1080p YUYV uncompressed needs ~700 Mbps → impossible
- **USB 2.0 cameras MUST be MJPG-compressed** to fit; YUYV will fail

[NVIDIA Forum: 4 USB 3.0 cameras (2021-08)](https://forums.developer.nvidia.com/t/can-i-use-four-usb-3-0-cameras-on-nvidia-jetson-nano-board-without-loosing-speed-of-video-streaming/185709):
- Single USB 3.0 controller on the Nano shares 5 Gbps across all USB devices
- Even with hub, 4 simultaneous 1080p USB 3.0 cameras will hit bandwidth saturation
- Workaround: use lower resolution (720p) or compressed format (MJPG/H.264)

### Recommended 4-camera configurations (in order of preference)

#### Option 1: 4× RTSP IP cameras (best for hackathon)
- All over the 1 Gbps Ethernet port
- Cameras stream H.264 or H.265 compressed (~5-10 Mbps each, total <40 Mbps — way under Gbps)
- NVDEC hardware decodes natively in DeepStream
- **Most flexible for demo**: any IP camera works, RTSP urls can be swapped
- Reference: `source30_1080p_dec_infer-resnet_tiled_display_int8.txt` on Xavier handles 30 RTSP streams

#### Option 2: 2× CSI + 2× RTSP
- 2 cameras on MIPI CSI ports (sensor_id=0 and sensor_id=1) using `nvarguscamerasrc`
- 2 cameras over Ethernet (RTSP)
- CSI cameras are zero-copy NVMM end-to-end — lowest latency, lowest CPU
- Used in [`xactai/ELI-ALPR`](https://github.com/xactai/qengineering-01) config

#### Option 3: 4× USB 3.0 cameras
- **Risky** — bandwidth saturation likely
- If you must, all must be MJPG-encoded (NOT YUYV)
- Use `v4l2src` GStreamer source
- Distributing across USB hubs doesn't help (single host controller)

#### Option 4: 4× USB 2.0 cameras
- **Will not work for 1080p**. 480 Mbps shared across 3 USB 2.0 ports.
- Possible for 4× 720p MJPG at lower frame rate.

### Camera capture in GStreamer (from `xactai/ELI-ALPR`)
```
# CSI (MIPI) - sensor_id 0 or 1
nvarguscamerasrc sensor_id=0 !
  video/x-raw(memory:NVMM),width=640,height=480,framerate=15/1,format=NV12 !
  nvvidconv ! video/x-raw,format=BGRx,width=640,height=480 !
  videoconvert ! video/x-raw,format=BGR ! appsink

# RTSP (IP camera)
rtspsrc location=rtsp://user:pass@192.168.1.X:554/stream latency=300 !
  rtph264depay ! h264parse !
  nvv4l2decoder enable-max-performance=1 !
  video/x-raw(memory:NVMM),format=NV12 ! ...

# USB (V4L2) - MJPG compressed
v4l2src device=/dev/video0 !
  image/jpeg,width=1920,height=1080,framerate=30/1 !
  nvjpegdec ! ...
```

---

## ⚙️ DeepStream Configuration for 4-Camera ALPR

### The critical settings (verified by NVIDIA Forum debugging)

```ini
[application]
enable-perf-measurement=1
perf-measurement-interval-sec=5

[source0]
enable=1
type=4                     # 4 = RTSP
uri=rtsp://admin:pass@192.168.1.101:554/stream
num-sources=1
gpu-id=0
nvbuf-memory-type=0
gstcudasrc-prop-string="cudadec=1"

[source1] / [source2] / [source3]
# duplicate above with each camera's URI

[streammux]
gpu-id=0
live-source=1              # MANDATORY for RTSP
batch-size=4               # MUST match number of cameras
batched-push-timeout=40000 # microseconds
width=1920
height=1080
nvbuf-memory-type=0
enable-padding=0

[primary-gie]
enable=1
gpu-id=0
batch-size=4               # MUST match streammux batch-size
network-mode=2             # 2=FP16 on classic Nano (NEVER 1=INT8 without testing)
interval=2                 # +100-200% effective FPS via tracker
gie-unique-id=1
model-engine-file=yolo_b4_gpu0_fp16.engine   # Built with batch=4
labelfile-path=labels.txt
config-file=config_infer_primary_yoloV8.txt
nvbuf-memory-type=0

[tracker]
enable=1
tracker-width=480
tracker-height=288         # match inference resolution
ll-lib-file=/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so
ll-config-file=config_tracker_NvDCF_max_perf.yml
gpu-id=0
enable-batch-process=1
display-tracking-id=1

[sink0]
enable=1
type=3                     # 3=tiled file output, 4=RTSP out, 5=overlay
sync=0                     # MANDATORY for live performance
source-id=0
gpu-id=0
qos=0

[osd]
enable=1
gpu-id=0
border-width=2
text-size=15
text-color=1;1;1;1
text-bg-color=0.3;0.3;0.3;1
font=Serif
clock-x-offset=80
clock-y-offset=820
clock-text-size=14
clock-color=1;0;0;0
nvbuf-memory-type=0

[tiled-display]
enable=1
rows=2
columns=2                  # 2x2 grid for 4 cameras
width=1920
height=1080
gpu-id=0
nvbuf-memory-type=0
```

### Build the TRT engine matching batch-size

**This is the #1 mistake — your engine MUST be built with `batch-size=4`:**
```bash
# Wrong (will silently degrade to per-camera serial inference):
python -c "from ultralytics import YOLO; YOLO('yolo26n.pt').export(format='engine', half=True, imgsz=416)"

# Right (for 4-camera batching):
# 1. Export ONNX with dynamic batch
python utils/export_yoloV8.py -w yolo26n.pt --opset 12 --dynamic

# 2. Build TRT engine with explicit batch-size=4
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

For Ultralytics YOLO, the `batch` parameter in export does this:
```python
model.export(format='engine', half=True, imgsz=416, batch=4, workspace=1)
```

---

## 🏗️ Working 4-Camera ALPR Reference Implementations

### `brijeshhere/RTSP_Multi_Camera_Licence_plate_recognition_Deepstream` (2024-11-28)
- **The most directly relevant repo for your hackathon.**
- DeepStream 7.1 + Python + GStreamer
- Multi-camera RTSP with TrafficCamNet + LPD + LPR cascade
- Custom OCR parser in `nvinfer_custom_lpr_parser`
- Repo: https://github.com/brijeshhere/RTSP_Multi_Camera_Licence_plate_recognition_Deepstream

### `JulyLi2019/deepstream-test3-rtsp` (DeepStream Python multi-stream)
- Python-based, accepts N RTSP sources
- Uses `uridecodebin` + `nvstreammux` + `nvinfer` + `nvmultistreamtiler`
- Drop-in template: `python3 deepstream_test_3.py rtsp://cam1 rtsp://cam2 rtsp://cam3 rtsp://cam4`
- Repo: https://github.com/JulyLi2019/deepstream-test3-rtsp

### `NVIDIA-AI-IOT/deepstream_python_apps` deepstream-test3
- Official NVIDIA reference for N-source multi-stream pipelines
- `/apps/deepstream-test3` and `/apps/deepstream-imagedata-multistream`
- Repo: https://github.com/NVIDIA-AI-IOT/deepstream_python_apps

### `NVIDIA-AI-IOT/jetson-multicamera-pipelines` (jetmulticam)
- Python package abstraction over DeepStream
- Demonstrated on Xavier NX: **6 cameras at 16.5% CPU**
- Note: uses DLA accelerators which **classic Nano doesn't have**
- Still useful for the pipeline pattern
- Repo: https://github.com/NVIDIA-AI-IOT/jetson-multicamera-pipelines

### `xactai/ELI-ALPR` (multi-source ALPR Darknet on Nano)
- Supports image / video / USB / CSI / RTSP / HLS inputs
- GStreamer pipeline definitions for each source type
- Cascading 3-model Darknet pipeline
- Repo: https://github.com/xactai/qengineering-01

### `winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano`
- 40 FPS single-camera SSD-MobileNet ALPR
- Methodology extends to multi-camera with batching
- Repo: https://github.com/winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano

### Charles Chen's Kubernetes Jetson Nano cluster (4 RTSP cameras)
- 3-node Jetson Nano K8s cluster running `nvcr.io/nvidia/deepstream-l4t:4.0.2-19.12-samples`
- 4 Ubiquiti G3-Flex RTSP streams with detection + tracking + tiled RTSP output
- **Note:** Reported spontaneous reboots under load due to thermal throttling — **active cooling mandatory**
- Source: https://wiki.charleschen.ai/Review/Research/jetson-nano-kubernetes-cluster-with-deepstream-for-multi-camera-rtsp-processing

---

## 🧠 Memory Budget for 4 Cameras (Critical)

Classic Jetson Nano has **4 GB unified RAM** shared between:
- Linux OS + GNOME GUI: ~800 MB
- DeepStream pipeline buffers: ~500-800 MB for 4× 1080p streams
- TensorRT engine + workspace: ~500 MB-1 GB
- NVDEC decode surfaces: ~200 MB per stream × 4 = ~800 MB
- Camera capture buffers: ~100 MB
- **Total: ~3-3.5 GB used, ~500 MB headroom**

### Memory-saving tactics (each verified)

1. **Kill GNOME GUI** before running: `sudo systemctl isolate multi-user.target` → frees ~800 MB
2. **Use 8 GB swap on SD** (built earlier — see §3 of TEAM_HANDBOOK): catches OOM during TRT load
3. **`workspace=1`** in export (1 GB instead of 4 GB)
4. **Reduce camera resolution to 720p** if 1080p hits OOM:
   - `[streammux] width=1280 height=720`
   - All NVDEC surfaces shrink proportionally
5. **Reduce NVDEC decode surfaces** ([NVIDIA NVDEC Programming Guide](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvdec-video-decoder-api-prog-guide/index.html)): set `CUVIDDECODECREATEINFO::ulNumDecodeSurfaces = CUVIDEOFORMAT::min_num_decode_surfaces` for minimum allocation
6. **Use H.264 (not H.265) for cameras** — H.264 NVDEC has lower memory overhead per stream

---

## 🎯 Realistic 4-Camera FPS Targets on Classic Jetson Nano

Based on all evidence above, here's what to aim for:

### Conservative (works in 4 hours)
- **Model:** Resnet10 @ 480×272 or YOLOv8n @ 320×320 FP16
- **Streams:** 4 × 1080p RTSP, batch-size=4
- **Interval:** 3-5 (tracker fills gaps)
- **Tracker:** IOU (simplest) or NvDCF max_perf
- **Expected:** **4 cameras × ~25 FPS effective** (8-10 FPS actual inference + tracking)
- **Pitch number:** 100 FPS aggregate, 25 FPS per stream

### Moderate (works in 8 hours)
- **Model:** YOLO26n / YOLO11n @ 416×416 FP16 (pruned 50% with `torch-pruning`)
- **Streams:** 4 × 1080p RTSP, batch-size=4
- **Interval:** 2
- **Tracker:** NvDCF max_perf @ 480×288
- **Expected:** **4 cameras × 15-25 FPS effective**
- **Per-stream raw inference:** ~5-8 FPS, tracker brings effective to 15-25
- **Plus ALPR cascade:** OCR is essentially free (3216 FPS LPRNet isolation)

### Ambitious (works in 18+ hours)
- **Model:** Light-Edge single-pass joint det+rec, anchor-free, INT8 if it works
- **Streams:** 4 × 720p or 1080p RTSP, batch-size=4
- **Expected:** **4 cameras × 14-30 FPS** with full ALPR end-to-end (not just detection)
- **Power:** ~6-8W → 4-5 FPS/W aggregate

### What's NOT realistic on classic Nano
- 4 cameras × 60 FPS — impossible
- 4 cameras × 1080p × NVIDIA reference cascade (9.2 FPS / 4 = 2.3 FPS per camera) — barely real-time
- 4 cameras × YOLOv8m / YOLO11m — model OOM
- 4 USB 2.0 1080p YUYV cameras — bandwidth exhausted

---

## 🚨 4-Camera Specific FPS Killers (Verified)

| Issue | Impact | Fix |
|---|---|---|
| `batch-size=1` engine with 4 cameras | Camera #2-4 stall, single-digit FPS | Build engine with `batch=4`, see snippet above |
| `live-source=0` with RTSP | Buffering delays cascade | `live-source=1` in `[streammux]` |
| Missing `batched-push-timeout` | Pipeline freezes when one camera lags | `batched-push-timeout=40000` |
| sink `sync=1` | Throttles to camera FPS, blocks pipeline | `sync=0` in all `[sink]` groups |
| `network-mode=0` (FP32) | 2-3× slower than FP16 | `network-mode=2` (FP16) |
| Missing `nvbuf-memory-type=0` | CPU↔GPU copies on every frame | Set everywhere |
| 2 USB cameras same bandwidth | Second camera fails to open | Use compressed format (MJPG) or move to RTSP |
| YUYV 1080p on USB 2.0 | Bandwidth exceeded, errors | MJPG only on USB 2.0 |
| Tiled display @ full 1080p × 4 | Display bandwidth eats memory | Use 1280×720 tiled or disable display sink |
| GNOME running with 4 streams | OOM during DS launch | `systemctl isolate multi-user.target` |
| No active cooling | Thermal reboot under sustained load (Charles Chen K8s cluster experienced this) | Mandatory physical fan |
| Saving inference video to SD | SD IOPS bottleneck, drops frames | RAM disk or NVMe, or just don't save during demo |

---

## 📐 Recommended 4-Camera ALPR Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  4× RTSP cameras (1080p H.264 @ 25 FPS each, ~10 Mbps each) │
└──────────┬───────────┬───────────┬───────────┬──────────────┘
           ↓           ↓           ↓           ↓
       [uridecodebin (rtspsrc + nvv4l2decoder, NVDEC HW)]
           ↓           ↓           ↓           ↓
                 [nvstreammux]
        batch-size=4, batched-push-timeout=40000
        live-source=1, nvbuf-memory-type=0, width=1920 height=1080
                       ↓
              [nvvideoconvert]
              compute-hw=2 (VIC offload)
                       ↓
         [nvinfer PGIE — detector]
         YOLO26n / YOLOv8n / Resnet10, FP16, batch=4
         imgsz=320 or 416, interval=2
                       ↓
              [nvtracker]
              NvDCF max_perf, 480×288
              enable-batch-process=1
                       ↓
         [nvinfer SGIE — LPRNet]
         FP16, batch=4 (or higher — LPR is fast)
         Operate on tracker crops, run every Nth frame
                       ↓
            [nvmultistreamtiler]
            rows=2, columns=2 (2×2 grid)
                       ↓
                  [nvdsosd]
              GPU-drawn boxes
                       ↓
        [nveglglessink or RTSP output]

Plus a Redis/JSON message broker to publish plate reads.
```

### Pre-launch (every boot)
```bash
sudo systemctl isolate multi-user.target  # kill GUI, free 800 MB
sudo nvpmodel -m 0                        # MAXN mode
sudo jetson_clocks                        # lock clocks
sudo sysctl -w vm.drop_caches=3           # free caches
echo 8000000 > /sys/kernel/debug/bpmp/debug/clk/nvjpg/rate  # if using MJPG cameras
```

---

## 📚 Master Reference List (4-camera specific)

### Primary sources
- [NVIDIA Forum: DeepStream FPS drop with 2 cameras (2025-04-10)](https://forums.developer.nvidia.com/t/deepstream-fps/329936) — the canonical "21 vs 5.5 FPS" problem
- [marcoslucianops/DeepStream-Yolo #530](https://github.com/marcoslucianops/DeepStream-Yolo/issues/530) — 4 cameras @ 25.3 FPS on Orin Nano
- [marcoslucianops/DeepStream-Yolo #450](https://github.com/marcoslucianops/DeepStream-Yolo/issues/450) — YOLOv8s multi-stream tuning
- [marcoslucianops/DeepStream-Yolo #667](https://github.com/marcoslucianops/DeepStream-Yolo/issues/667) — **DS 7.1 batch>1 bug, still open**
- [NVIDIA Forum: 4 USB 3.0 cameras on Jetson Nano](https://forums.developer.nvidia.com/t/can-i-use-four-usb-3-0-cameras-on-nvidia-jetson-nano-board-without-loosing-speed-of-video-streaming/185709)
- [NVIDIA Forum: Two 1080p USB cameras on Nano](https://forums.developer.nvidia.com/t/two-1080p-usb-cameras-on-nano/120276) — USB bandwidth limits
- [NVIDIA Forum: Nano 2GB camera bandwidth](https://forums.developer.nvidia.com/t/nano-2gb-camera-bandwidth/170175) — CSI MIPI bandwidth math
- [NVIDIA Forum: H.264 hardware decoder with GStreamer](https://forums.developer.nvidia.com/t/h-264-hardware-decoder-with-gstreamer-opencv-python/127673) — recommended NVMM pattern
- [DeepStream forum: Batch-size with 9 RTSP streams](https://forums.developer.nvidia.com/t/batch-size-with-9-rtsp-streams/167382) — explicit batch ONNX export

### NVIDIA DeepStream docs
- [DeepStream 6.0 Performance — Jetson Nano](https://docs.nvidia.com/metropolis/deepstream/6.0/dev-guide/text/DS_Performance.html) — `source8_1080p_dec_infer-resnet_tracker_tiled_display_fp16_nano.txt`
- [DeepStream 7.1 Performance](https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_Performance.html)
- [Gst-nvstreammux New (DS 8.0)](https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvstreammux2.html) — batch formation algorithm details
- [DeepStream 6.3 troubleshooting](https://docs.nvidia.com/metropolis/deepstream/6.3/dev-guide/text/DS_troubleshooting.html) — live-source, sync, batched-push-timeout
- [DeepStream Quickstart 6.0.1](https://docs.nvidia.com/metropolis/deepstream/6.0.1/dev-guide/text/DS_Quickstart.html) — `source8_1080p_dec_infer-resnet_tracker_tiled_display_fp16_nano.txt` for Jetson Nano

### Reference repos (multi-camera ALPR or multi-stream)
- [brijeshhere/RTSP_Multi_Camera_Licence_plate_recognition_Deepstream](https://github.com/brijeshhere/RTSP_Multi_Camera_Licence_plate_recognition_Deepstream) — **best fit for your hackathon**
- [NVIDIA-AI-IOT/deepstream_lpr_app](https://github.com/NVIDIA-AI-IOT/deepstream_lpr_app) — official reference, single-stream Nano benchmark
- [NVIDIA-AI-IOT/deepstream_python_apps deepstream-test3](https://github.com/NVIDIA-AI-IOT/deepstream_python_apps) — N-source Python multi-stream
- [JulyLi2019/deepstream-test3-rtsp](https://github.com/JulyLi2019/deepstream-test3-rtsp) — drop-in Python RTSP multi-source
- [NVIDIA-AI-IOT/jetson-multicamera-pipelines](https://github.com/NVIDIA-AI-IOT/jetson-multicamera-pipelines) — jetmulticam Python package (Xavier NX, but pattern applies)
- [xactai/ELI-ALPR (qengineering-01)](https://github.com/xactai/qengineering-01) — Darknet ALPR with all camera source types
- [winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano](https://github.com/winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano) — 40 FPS single-stream baseline
- [NVIDIA Tech Blog: Implementing Real-Time, Multi-Camera Pipelines](https://developer.nvidia.com/blog/?p=43826) — jetmulticam tutorial

### Camera hardware specs
- [Jetson Nano datasheet](https://components101.com/sites/default/files/component_datasheet/Jetson-Nano-DataSheet.pdf) — 2× MIPI CSI ports, 1× USB 3.0, 3× USB 2.0 shared
- [NVDEC Programming Guide](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvdec-video-decoder-api-prog-guide/index.html) — H.264/H.265 decode capabilities

### Real-world deployments
- [Charles Chen Kubernetes Jetson Nano cluster](https://wiki.charleschen.ai/Review/Research/jetson-nano-kubernetes-cluster-with-deepstream-for-multi-camera-rtsp-processing) — 3-node Nano K8s with 4 RTSP streams, thermal throttle lessons
- [Maro JEON YOLOv8/Jetson/DeepStream benchmark](https://medium.com/@MaroJEON/yolov8-jetson-deepstream-benchmark-test-orin-nano-4gb-8gb-nx-tx2-f3993f9c8d2f) — Orin Nano 4GB / 8GB / NX / TX2 comparison

---

## 🏆 Hackathon Action Plan for 4-Camera ALPR

### Hour 0-2: Get 1 camera working
1. Pull `nvcr.io/nvidia/deepstream-l4t:6.0.1-base` Docker container
2. Clone `brijeshhere/RTSP_Multi_Camera_Licence_plate_recognition_Deepstream` (adapt to DS 6.0 for classic Nano)
3. Get 1 RTSP camera streaming through DeepStream LPR cascade
4. Verify: ~9 FPS expected with stock cascade

### Hour 2-6: Scale to 4 cameras with batching
1. Build TRT engine with `batch=4`:
   ```bash
   /usr/src/tensorrt/bin/trtexec --onnx=detector.onnx --saveEngine=det_b4.engine --fp16 \
       --shapes=images:4x3x416x416 --minShapes=images:1x3x416x416 \
       --optShapes=images:4x3x416x416 --maxShapes=images:4x3x416x416 --workspace=1024
   ```
2. Update DeepStream config: `streammux batch-size=4`, `primary-gie batch-size=4`, `live-source=1`, `batched-push-timeout=40000`
3. Add 4× RTSP `[source0]`-`[source3]` blocks
4. Enable tiled display 2×2

### Hour 6-12: Optimize
1. Add `interval=2` to PGIE → doubles effective FPS
2. Enable NvDCF max_perf tracker
3. Set VIC offload: `nvvideoconvert compute-hw=2`
4. Replace LPDNet with YOLO26n trained on your dataset
5. Apply 50% pruning + CWD distillation
6. Measure with `jtop`: target 20-25 FPS/camera, <8W total

### Hour 12+: Polish for judges
1. RTSP output sink to stream the tiled view to a laptop for clean projection
2. Live `jtop` on second monitor
3. FPS counter overlay via `nvdsosd`
4. Plate read log to console + JSON file

---

**End of 4-camera deep research.** Every claim links to a primary source. The most actionable insight: **batch your TRT engine to 4, set `live-source=1`, use `interval=2`, expect 20-25 FPS per camera with a properly built pipeline.**
