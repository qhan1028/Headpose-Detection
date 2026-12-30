#!/usr/bin/env bash
set -euo pipefail

# On macOS, install CMake/Boost if needed to build dlib from source.
# On Ubuntu/Debian: sudo apt-get install -y build-essential cmake libboost-all-dev
if [[ "$(uname)" == "Darwin" ]] && command -v brew >/dev/null 2>&1; then
    brew install cmake boost-python3
fi

python3 -m pip install -r requirements.txt

mkdir -vp model
curl -fL "https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2" -o model/shape_predictor_68_face_landmarks.dat.bz2
bzip2 -dfv model/shape_predictor_68_face_landmarks.dat.bz2