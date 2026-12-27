#!/usr/bin/env bash
if [ -z "${1:-}" ]; then
    docker build -t qhan1028/headpose_detection .
else
    docker build -t "qhan1028/headpose_detection:${1}" .
fi
