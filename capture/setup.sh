#!/usr/bin/env bash
# Video Mocap - one-time setup (macOS / Linux)
set -e
cd "$(dirname "$0")"
python3 -m venv venv
venv/bin/python -m pip install --upgrade pip
venv/bin/python -m pip install -r requirements.txt
echo
echo "Setup finished. Run:  ./run.sh path/to/video.mp4"
