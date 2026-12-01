# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Oput
#
# Video Mocap is free software: you can redistribute it and/or modify it under the terms of
# the GNU General Public License as published by the Free Software Foundation, either
# version 3 of the License, or (at your option) any later version. See LICENSE.

"""
Video Mocap capture script: video -> pose JSON.

Reads a video file, runs MediaPipe Pose Landmarker on every frame and writes
a JSON file that the Blender add-on "Video Mocap" can import.

Usage:
    python mocap_extract.py video.mp4
    python mocap_extract.py video.mp4 --model heavy --preview
"""

import argparse
import json
import os
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}

# The 33 MediaPipe pose landmarks, in index order.
LANDMARK_NAMES = [
    "nose",
    "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear",
    "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_pinky", "right_pinky",
    "left_index", "right_index",
    "left_thumb", "right_thumb",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

# Bone-like connections, used only for the preview video.
CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (15, 17), (15, 19), (15, 21), (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
    (0, 7), (0, 8),
]

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def ensure_model(kind):
    """Download the model file next to this script the first time it is needed."""
    path = os.path.join(SCRIPT_DIR, f"pose_landmarker_{kind}.task")
    if not os.path.exists(path):
        print(f"Downloading model '{kind}' (first run only)...")
        urllib.request.urlretrieve(MODEL_URLS[kind], path)
    return path


def rotate_frame(frame, degrees):
    if degrees == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if degrees == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if degrees == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


class FaceBlur:
    """Pixelates the head in the preview video, so it can be shared without showing the face.

    Uses the face/ear landmarks of the pose. When a frame has no pose, the last head position is
    reused; before the first detection the whole frame is blurred, to stay on the safe side.
    """

    def __init__(self):
        self.last = None

    def apply(self, frame, image_landmarks):
        h, w = frame.shape[:2]
        if image_landmarks:
            pts = [(image_landmarks[i][0] * w, image_landmarks[i][1] * h) for i in range(11)]
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            r = max(((px - cx) ** 2 + (py - cy) ** 2) ** 0.5 for px, py in pts)
            self.last = (cx, cy, max(r * 2.2, 0.04 * max(w, h)))
        if self.last is None:
            return cv2.GaussianBlur(frame, (0, 0), 25)
        cx, cy, r = self.last
        x0, y0 = max(0, int(cx - r)), max(0, int(cy - r * 1.2))
        x1, y1 = min(w, int(cx + r)), min(h, int(cy + r))
        if x1 > x0 and y1 > y0:
            roi = frame[y0:y1, x0:x1]
            small = cv2.resize(roi, (6, 6), interpolation=cv2.INTER_AREA)
            frame[y0:y1, x0:x1] = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
        return frame


def draw_preview(frame, image_landmarks):
    h, w = frame.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _z, _v in image_landmarks]
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 255, 255), 2)
    for p in pts:
        cv2.circle(frame, p, 4, (0, 0, 255), -1)
    return frame


def main():
    ap = argparse.ArgumentParser(description="Video -> pose JSON for the Blender add-on Video Mocap")
    ap.add_argument("video", help="input video file (mp4, mov, ...)")
    ap.add_argument("-o", "--output", help="output .json (default: next to the video)")
    ap.add_argument("--model", choices=["lite", "full", "heavy"], default="heavy",
                    help="heavy = most accurate but slowest (default)")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0,
                    help="rotate frames if the video comes out sideways")
    ap.add_argument("--preview", action="store_true",
                    help="also write a video with the detected skeleton drawn on it")
    ap.add_argument("--blur-face", action="store_true",
                    help="pixelate the face in the preview video (for sharing)")
    args = ap.parse_args()

    if not os.path.exists(args.video):
        sys.exit(f"Video not found: {args.video}")

    base = os.path.splitext(args.video)[0]
    out_json = args.output or base + "_pose.json"

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    options = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=ensure_model(args.model)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    writer = None
    blur = FaceBlur() if args.blur_face else None
    frames = []
    width = height = 0
    detected = 0
    last_ts = -1
    t0 = time.time()

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = rotate_frame(frame, args.rotate)
            height, width = frame.shape[:2]

            # Timestamps must strictly increase for VIDEO mode.
            ts = int(round(index * 1000.0 / fps))
            if ts <= last_ts:
                ts = last_ts + 1
            last_ts = ts

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

            entry = {"i": index, "t": round(index / fps, 5), "world": None, "image": None}
            if result.pose_world_landmarks:
                detected += 1
                entry["world"] = [[round(l.x, 5), round(l.y, 5), round(l.z, 5), round(l.visibility, 3)]
                                  for l in result.pose_world_landmarks[0]]
                entry["image"] = [[round(l.x, 5), round(l.y, 5), round(l.z, 5), round(l.visibility, 3)]
                                  for l in result.pose_landmarks[0]]
            frames.append(entry)

            if args.preview:
                if writer is None:
                    writer = cv2.VideoWriter(base + "_preview.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (width, height))
                if blur:
                    frame = blur.apply(frame, entry["image"])
                if entry["image"]:
                    frame = draw_preview(frame, entry["image"])
                writer.write(frame)

            index += 1
            if index % 30 == 0:
                print(f"  frame {index}/{total or '?'}", end="\r")

    cap.release()
    if writer:
        writer.release()

    data = {
        "format": "video_mocap_pose",
        "version": 1,
        "source": os.path.basename(args.video),
        "model": args.model,
        "fps": fps,
        "width": width,
        "height": height,
        "frame_count": len(frames),
        "landmark_names": LANDMARK_NAMES,
        "frames": frames,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))

    print()
    print(f"Done in {time.time() - t0:.1f}s: {len(frames)} frames, pose found in {detected}.")
    print(f"Saved: {out_json}")
    if args.preview:
        print(f"Preview: {base}_preview.mp4")
    if frames and detected < len(frames) * 0.8:
        print("Warning: the body was not found in many frames. Check lighting and that the whole body is in frame.")


if __name__ == "__main__":
    main()
