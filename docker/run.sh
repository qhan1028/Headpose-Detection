#!/usr/bin/env bash
# Note: `nvidia-docker` is deprecated; add `--gpus all` if GPU access is needed.
docker run -it --rm \
    -v "$(pwd)":/app \
    -p 1028:1028 \
    --name headpose-detection-dev \
    qhan1028/headpose_detection "$@" \
    bash
