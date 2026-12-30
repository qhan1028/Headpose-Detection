#!/usr/bin/env bash
# Note: `nvidia-docker` is deprecated; pass extra docker flags such as `--gpus all` as arguments.
docker run -it --rm \
    -v "$(pwd)":/app \
    -p 1028:1028 \
    --name headpose-detection-dev \
    "$@" \
    qhan1028/headpose_detection \
    bash
