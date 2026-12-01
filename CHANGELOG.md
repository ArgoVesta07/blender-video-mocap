# Changelog

## Unreleased
- `--blur-face` option for the capture preview video
- `tools/make_demo_mannequin.py`: builds a Rigify mannequin for testing
- New demo GIF with the smoother mannequin

## 0.3.0
- Rigify support (generated rigs), with automatic rig type detection
- Root motion: the character travels across the floor like the person in the video
  (estimated from the body's size and position in the frame; Camera FOV, Root Smoothing, Depth Travel)
- Bake now matches the live result exactly for controls with their own parent-switch constraints
  (Auto-Rig Pro pole targets were offset before)
- Rest foot direction measured from the toe bone, so rigs whose foot control points backward work

## 0.2.1
- Full hand orientation (direction and twist) from wrist, index and pinky
- Full foot orientation from heel and toe; optional flat feet

## 0.2.0
- Apply to Rig: retarget onto Auto-Rig Pro controls (IK hands/feet, poles, hips, chest, head)
- Arms and legs re-attached to the character's own joints and scaled to its limb lengths
- Auto Straighten, Trim Start/End
- Bake to Keyframes with optional 2s/3s stepped keys

## 0.1.0
- Capture script: video -> pose JSON with MediaPipe Pose Landmarker, preview video
- Import Pose: animated empties and stick figure for checking a capture
