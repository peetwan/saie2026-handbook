# Critical Blind Spots: The Jetson Hackathon Survival Guide

Many teams fail in the final hours of a hackathon not because their model is bad, but because they hit a wall with Jetson's specific ecosystem. 

Before you start writing code for the SAIE2026 Hackathon, make sure your team is prepared for these three notorious "Hackathon Killers".

## 🚨 Blind Spot 1: The Environment Trap (Dependency Hell)
**The Mistake:** Teams get their Jetson Nano, boot up Ubuntu, and type `pip install torch ultralytics`. This instantly breaks. PyTorch on Jetson requires specific ARM64 wheel files compiled against exact CUDA/cuDNN versions. 
**The Solution:** Do **NOT** install AI libraries natively on the host OS. You must use NVIDIA's official Docker containers.
*   **For Training / Exporting:** Use the `l4t-ml` container. It comes pre-installed with PyTorch, TensorRT, and OpenCV perfectly configured for the Nano's hardware.
    *   *Image:* `nvcr.io/nvidia/l4t-ml:<version>`
*   **For Deployment:** Use the `l4t-deepstream` container.
    *   *Image:* `nvcr.io/nvidia/deepstream-l4t:<version>`
*   *Tip:* Always map your volumes (`-v /home/user/project:/project`) and pass the GPU runtime (`--runtime nvidia`) when launching Docker.

## 🚨 Blind Spot 2: The DeepStream "Custom Parser" Compile
**The Mistake:** You successfully export your YOLOv8 model to an `.engine` (TensorRT) file. You put it into your DeepStream pipeline, and DeepStream crashes with `ParseBBoxFunc not found`.
**The Reality:** DeepStream natively understands classic models (ResNet, MobileNet), but it does **not** natively know how to parse the bounding box coordinates output by YOLOv8's unique detection head.
**The Solution:** You MUST compile a custom C++ parser specifically for YOLO.
1.  Clone the `marcoslucianops/DeepStream-Yolo` repository into your DeepStream container.
2.  Set your CUDA version (for Jetson Nano, usually CUDA 10.2 for JP4.6): 
    `export CUDA_VER=10.2`
3.  Compile the C++ library:
    `make -C nvdsinfer_custom_impl_Yolo clean && make -C nvdsinfer_custom_impl_Yolo`
4.  This generates a file called `libnvdsinfer_custom_impl_Yolo.so`.
5.  In your DeepStream config (`config_infer_primary.txt`), you MUST point to this file:
    ```text
    custom-lib-path=nvdsinfer_custom_impl_Yolo/libnvdsinfer_custom_impl_Yolo.so
    parse-bbox-func-name=NvDsInferParseYolo
    ```

## 🚨 Blind Spot 3: The "Camera Drop" Crash
**The Mistake:** The judges walk over, you start your multi-camera pipeline, and one of the USB/IP cameras gets bumped and disconnects. The entire Python/DeepStream program crashes, taking down the other 3 cameras with it.
**The Solution:** Write a robust pipeline that handles source timeouts gracefully.
*   In DeepStream, if an RTSP stream or USB camera drops, the `GStreamer` bus receives an Error message. 
*   Instead of letting the program exit, write an event listener on the GStreamer bus that attempts to **restart that specific source bin** while allowing the rest of the pipeline to continue running. 
*   *Fast Hack:* Set the `batched-push-timeout` property in `[streammux]` to a higher value (e.g., 40000 microseconds) so the pipeline doesn't freeze instantly if one camera is lagging.

## Summary Checklist for Day 1
[ ] Confirm JetPack version on the board (`cat /etc/nv_tegra_release`).
[ ] Pull the exact matching `l4t-ml` and `deepstream-l4t` Docker images.
[ ] Successfully compile `libnvdsinfer_custom_impl_Yolo.so` inside the container.
[ ] Verify cooling (fans working, `jetson_clocks` active).