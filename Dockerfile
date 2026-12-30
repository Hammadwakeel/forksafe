# ForkSafe for NVIDIA Jetson Orin Nano, JetPack 6.0 (L4T R36.3, CUDA 12.2, TensorRT 8.6.2).
#
# Base image: the digest below is l4t-jetpack r36.3.0 + torch 2.3.0 / torchvision 0.18 / TensorRT 8.6.2 /
# onnx 1.17 / onnxruntime-gpu 1.18 built for L4T R36.3 (published as ultralytics 8.3.49-jetson-jetpack6, the
# last tag on r36.3.0; newer tags are r36.4 and fail on an R36.3 host with "device kernel image is invalid").
# It is used because its layers are already on the lab Jetsons (no 10 GB pull over the shared Wi-Fi).
# The AGPL Ultralytics package itself is REMOVED below; ForkSafe does not use it.
# Alternative clean base: --build-arg BASE=nvcr.io/nvidia/l4t-jetpack:r36.3.0 plus the JetPack 6 torch 2.3
# wheel from the NVIDIA Jetson AI Lab index (same CUDA 12.2 / TensorRT 8.6.2 user space).
ARG BASE=ultralytics/ultralytics:8.3.49-jetson-jetpack6@sha256:bf0e85dc94d4a40471d5da384f4754a2fe2b0a3abba1153e6415ae785e4ee9da
FROM ${BASE}

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
# GStreamer Python bindings for the NVDEC (nvv4l2decoder) pipelines; nvv4l2decoder/nvvidconv come from the
# host BSP through the NVIDIA container runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-gi gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 gstreamer1.0-tools \
        gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad git \
 && rm -rf /var/lib/apt/lists/* \
 && pip uninstall -y ultralytics ultralytics-thop || true

# D-FINE (Apache-2.0) at a pinned commit, plus its runtime dependencies (pinned). faster-coco-eval 1.6.7:
# 1.8.x breaks D-FINE's evaluator (AttributeError: COCO has no getAnns) at the first validation.
ARG DFINE_COMMIT=c09540b2475cc6eff45b1e1322bbb28eea19bb26
RUN git clone https://github.com/Peterande/D-FINE.git /opt/D-FINE \
 && git -C /opt/D-FINE checkout ${DFINE_COMMIT} \
 && pip install faster-coco-eval==1.6.7 loguru==0.8.0 calflops==0.3.2 pyyaml==6.0.2 orjson==3.13.0 \
        pycocotools==2.0.11 onnxslim==0.1.101 onnx==1.17.0 transformers==4.46.3
# (transformers is imported by calflops, which D-FINE imports for its profiler)

WORKDIR /workspace/forksafe
COPY pyproject.toml README.md LICENSE ./
COPY forksafe ./forksafe
COPY scripts ./scripts
COPY configs ./configs
RUN pip install --no-deps -e .
ENV DFINE_ROOT=/opt/D-FINE
CMD ["bash"]
