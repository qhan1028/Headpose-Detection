# Headpose Detection
---
### Referenced Code
* https://www.learnopencv.com/head-pose-estimation-using-opencv-and-dlib
* https://www.pyimagesearch.com/2017/04/03/facial-landmarks-dlib-opencv-python
* https://github.com/lincolnhard/head-pose-estimation

### Requirements
* Python 3 (originally tested on Python 3.6/3.7)
  * `dlib` (requires `cmake` and a C++ compiler if building from source)
  * `opencv-python`
  * `numpy` (`<1.24` unless replacing deprecated `np.int` in `headpose.py` with `int`)

> **Modern Python / OpenCV Note:** `docker/Dockerfile` is from 2019 and targets legacy Ubuntu packages; on modern systems, prefer creating a Python 3 virtual environment (`python3 -m venv .venv && source .venv/bin/activate`) and running `./setup.sh` (which installs `requirements.txt` and downloads `shape_predictor_68_face_landmarks.dat` over HTTPS).

### Setup
* `./setup.sh`

### Usage
* Headpose detection for images
  * `python3 headpose.py -i [input_dir] -o [output_dir]`
* Headpose detection for videos
  * `python3 headpose_video.py -i [input_video] -o [output_file]`
* Headpose detection for webcam
  * `python3 headpose_video.py`

### Known Limitations
* **Single-face detection only:** `HeadposeDetection.get_landmarks()` (`headpose.py:92`) currently evaluates only the first detected face (`rects[0]`). To support multiple faces per frame, iterate over all `rect` entries in `rects` (and disable or track per-face moving-average history `ma`).
* **Very small images:** In `utils.py`, line thickness is scaled from image dimensions (`round(self.fs * 2)`), which can round to `0` on images smaller than ~125 px average dimension and trigger an OpenCV `cv2.line` assertion; clamp with `max(1, round(self.fs * 2))` when processing small face crops.

### Demo
[![](https://i.imgur.com/sdOM88J.png)](https://youtu.be/MMCbQCBtch8)
