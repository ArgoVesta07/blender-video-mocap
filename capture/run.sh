#!/usr/bin/env bash
# Video Mocap - analyse a video (macOS / Linux)
# Usage: ./run.sh video.mp4 [extra options, e.g. --rotate 90]
set -e
cd "$(dirname "$0")"
if [ -z "$1" ]; then echo "Usage: ./run.sh video.mp4"; exit 1; fi
if [ ! -x venv/bin/python ]; then echo "Run ./setup.sh first."; exit 1; fi
video="$1"; shift
case "$video" in /*) ;; *) video="$OLDPWD/$video" ;; esac
venv/bin/python mocap_extract.py "$video" --preview "$@"
