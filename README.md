# Video Mocap

Markerless motion capture for Blender from an ordinary video. Record yourself with any phone or webcam, and Video Mocap turns the movement into keyframes on your character's rig.

![Demo: a Rigify mannequin driven by a phone video](docs/demo.gif)

*The demo mannequin (`tools/make_demo_mannequin.py`) animated from one phone video. Arms, legs, torso, head and travel across the floor all come from the capture.*

- Works with one camera. No suit, no markers, and no paid service.
- Everything runs locally on your computer.
- Body tracking by [MediaPipe Pose](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker). Retargeting is done inside Blender.
- Works with **Rigify** and **Auto-Rig Pro** rigs. Limbs adapt to the character's proportions.
- **Root motion**: the character walks across the floor like the person in the video.
- Can bake keys every 2 or 3 frames (stepped interpolation) for an anime look.

> **Status: early version (0.3).** Feedback and bug reports are welcome in [Issues](../../issues).

## How it works

```
video ──► capture/mocap_extract.py ──► pose.json ──► Blender add-on ──► keyframes on your rig
          (MediaPipe, outside Blender)              (Video Mocap panel)
```

The video analysis runs outside Blender, in its own Python environment, so the add-on doesn't need to install any packages into Blender's Python.

## Requirements

- Blender **4.2 or newer** (tested on 5.3)
- Python **3.10 to 3.13**, for the capture script
- A character rigged with **Rigify** (the generated rig, not the metarig) or **Auto-Rig Pro**, to apply the motion. Checking the capture works without a rig.

## Installation

### 1. Capture script (one time)

Download this repository (green **Code** button > **Download ZIP**) and extract it.

**Windows:** double-click `capture/setup.bat`.

**macOS / Linux:**
```bash
cd capture
chmod +x setup.sh run.sh   # needed once if the files lost their executable flag
./setup.sh
```

The first run of the capture script also downloads the MediaPipe model (~30 MB).

### 2. Blender add-on

1. Download `video_mocap_x.y.z.zip` from the [Releases](../../releases) page.
2. In Blender, go to **Edit > Preferences > Get Extensions**. Click the **▾** menu in the top right, then **Install from Disk...**, and pick the zip.
3. The panel appears in the 3D Viewport sidebar (**N**), in the **Mocap** tab.

## Usage

### 1. Record

- Use a tripod or a fixed phone. The camera must not move.
- Keep your whole body in frame, head to feet, the entire time.
- Use bright, even light. Fitted clothes that contrast with the background work best.
- 1080p at 30 or 60 fps is plenty.
- Stand still for a second at the start. Leave out walking to and from the camera, or trim it later.

### 2. Analyse the video

**Windows:** drag the video file onto `capture/run.bat`.

**macOS / Linux:**
```bash
./capture/run.sh my_take.mp4
```

This writes two files next to the video:
- `my_take_pose.json`: the motion data
- `my_take_preview.mp4`: the video with the detected skeleton drawn on top. Check it before you go further.

Options (add them after the file name):

| Option | Meaning |
|---|---|
| `--model lite / full / heavy` | Speed versus accuracy (default `heavy`) |
| `--rotate 90 / 180 / 270` | Rotate frames if the video comes out sideways |
| `--blur-face` | Pixelate the face in the preview video, so you can share it |

### 3. Apply in Blender

In the **Mocap** tab:

1. Pick the `_pose.json` file.
2. Set **Trim Start / Trim End** to skip unwanted frames, and **Start Frame** to where the motion should begin.
3. *(Optional)* Under **1. Check the capture**, click **Import Pose** to see the raw tracked points and a stick figure.
4. Under **2. Character**, pick your **Rig** (Rig Type is detected automatically) and click **Apply to Rig**. The rig now follows the capture live through constraints, so you can tweak settings and apply again.
5. Click **Bake to Keyframes** and choose a key every 1, 2 or 3 frames. The helpers are removed, and you're left with normal keyframes on the controls.

| Setting | What it does |
|---|---|
| Smoothing | Reduces jitter. Higher values give calmer but softer motion |
| Min Visibility | Points the tracker is unsure about are filled in from neighbouring frames |
| Feet on Ground | Places the lowest foot position at Z = 0 |
| Auto Straighten | Removes the lean caused by a low, high or tilted camera |
| Flat Feet | Keeps feet level and ignores the noisy toe up/down |
| Match Scene FPS | Sets the scene frame rate to the video's |
| Root Motion | Moves the character across the floor. Turn it off for in-place animation |
| Camera FOV | Field of view of the camera that filmed the video, along the long side. Phones are about 63 to 70° |
| Root Smoothing | Extra smoothing for the travel across the floor |
| Depth Travel | How much of the toward/away movement to keep (the noisiest direction for one camera) |

## No character yet? Try the demo mannequin

`tools/make_demo_mannequin.py` builds a simple Rigify mannequin (the one in the GIF above). In Blender, open the **Scripting** workspace, open the file and click **Run Script**. Then pick `rig` in the Video Mocap panel.

## Driven controls

| Video | Rigify | Auto-Rig Pro |
|---|---|---|
| Hips position and rotation | `torso` | `c_root_master.x` |
| Chest rotation | `chest` | `c_spine_03.x` |
| Head rotation | `head` | `c_head.x` |
| Wrists (with hand orientation from index/pinky) | `hand_ik.L/.R` | `c_hand_ik.l/.r` |
| Ankles (with foot direction from heel/toe) | `foot_ik.L/.R` | `c_foot_ik.l/.r` |
| Elbow / knee bend direction | `upper_arm_ik_target`, `thigh_ik_target` | `c_arms_pole`, `c_leg_pole` |

Apply to Rig switches the arms and legs to IK with pole targets.

Arms and legs are re-attached to the character's own shoulders and hips and scaled to its limb lengths, so stylized proportions still line up.

## Known limitations

- Rigify and Auto-Rig Pro rigs only, for now.
- Root motion is estimated from one camera, so feet can slide a little, and movement toward/away from the camera is less precise than sideways movement.
- No fingers or facial expressions yet.
- One person per video.
- Single-camera depth is estimated, so poses with limbs pointing straight at the camera are less accurate.

## Roadmap

- [x] Rigify support
- [x] Root motion (walking across the floor)
- [ ] Custom bone mapping for other rigs (Mixamo, CloudRig, ...)
- [ ] Foot locking (no sliding while a foot is planted)
- [ ] Fingers (MediaPipe Hand Landmarker)
- [ ] Better filtering (One Euro filter)
- [ ] Live webcam capture

## Credits

- Pose estimation: [MediaPipe](https://github.com/google-ai-edge/mediapipe) by Google, Apache License 2.0. The model is downloaded at runtime and not included in this repository.

## License

Copyright (C) 2026 Oput

This program is free software. You can redistribute it and/or modify it under the terms of the **GNU General Public License v3.0 or later**. See [LICENSE](LICENSE).
