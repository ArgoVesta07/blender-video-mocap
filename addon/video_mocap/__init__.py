# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Oput
#
# Video Mocap is free software: you can redistribute it and/or modify it under the terms of
# the GNU General Public License as published by the Free Software Foundation, either
# version 3 of the License, or (at your option) any later version. See LICENSE.

# Video Mocap (Blender add-on): import pose JSON and drive an Auto-Rig Pro or Rigify rig.
#
# v0.1  import the 33 MediaPipe landmarks as animated empties (+ stick figure)
# v0.2  trim, "Apply to Rig" (IK retarget onto Auto-Rig Pro controls), bake to keyframes
# v0.3  Rigify support, root motion, exact bake for controls with parent-switch constraints

import json
import math
import os

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup
from mathutils import Matrix, Quaternion, Vector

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
L = {name: i for i, name in enumerate(LANDMARK_NAMES)}

CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (15, 17), (15, 19), (15, 21), (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
    (0, 7), (0, 8), (7, 8),
]

FOOT_POINTS = (27, 28, 29, 30, 31, 32)

# Rig profiles: which controls the retarget drives, and which rest-pose bones measure the body.
# "{s}" is replaced by the side suffix of the profile.
PROFILES = {
    "ARP": {
        "label": "Auto-Rig Pro",
        "sides": ("l", "r"),
        "root": "c_root_master.x", "chest": "c_spine_03.x", "head": "c_head.x",
        "hand": "c_hand_ik.{s}", "foot": "c_foot_ik.{s}",
        "arm_pole": "c_arms_pole.{s}", "leg_pole": "c_leg_pole.{s}",
        "arm": ("c_arm_fk.{s}", "c_forearm_fk.{s}", "c_hand_fk.{s}"),
        "leg": ("c_thigh_fk.{s}", "c_leg_fk.{s}", "c_foot_fk.{s}"),
        "toe": "c_toes_fk.{s}",
        "index": "c_index1_base.{s}", "pinky": "c_pinky1_base.{s}",
        # (bone, custom property, value) set on Apply so arms and legs use IK with pole targets
        "ik_props": (("c_hand_ik.{s}", "ik_fk_switch", 0.0), ("c_foot_ik.{s}", "ik_fk_switch", 0.0)),
    },
    "RIGIFY": {
        "label": "Rigify",
        "sides": ("L", "R"),
        "root": "torso", "chest": "chest", "head": "head",
        "hand": "hand_ik.{s}", "foot": "foot_ik.{s}",
        "arm_pole": "upper_arm_ik_target.{s}", "leg_pole": "thigh_ik_target.{s}",
        "arm": ("ORG-upper_arm.{s}", "ORG-forearm.{s}", "ORG-hand.{s}"),
        "leg": ("ORG-thigh.{s}", "ORG-shin.{s}", "ORG-foot.{s}"),
        "toe": "ORG-toe.{s}",
        "index": "ORG-f_index.01.{s}", "pinky": "ORG-f_pinky.01.{s}",
        "ik_props": (("upper_arm_parent.{s}", "IK_FK", 0.0), ("thigh_parent.{s}", "IK_FK", 0.0),
                     ("upper_arm_parent.{s}", "pole_vector", True), ("thigh_parent.{s}", "pole_vector", True)),
    },
}
SIDES = ("l", "r")   # internal side keys


def side_name(profile, side, template):
    return template.format(s=profile["sides"][SIDES.index(side)])


def control_map(profile):
    """Internal key (root, hand_l, leg_pole_r, ...) -> bone name."""
    m = {k: profile[k] for k in ("root", "chest", "head")}
    for side in SIDES:
        for k in ("hand", "foot", "arm_pole", "leg_pole"):
            m[f"{k}_{side}"] = side_name(profile, side, profile[k])
    return m


def required_bones(profile):
    names = list(control_map(profile).values())
    for side in SIDES:
        names += [side_name(profile, side, t) for t in profile["arm"] + profile["leg"]]
    return names


def detect_profile(rig):
    for key, prof in PROFILES.items():
        if all(n in rig.data.bones for n in required_bones(prof)):
            return key
    return None


CON_PREFIX = "VM_"


# ---------------------------------------------------------------- data processing

def load_pose_json(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("format") != "video_mocap_pose":
        raise ValueError("This file was not made by mocap_extract.py")
    return data


def to_blender_tracks(frames, min_visibility):
    """tracks[landmark][frame] = (x, y, z) in Blender axes, or None if missing.

    MediaPipe world landmarks: meters, origin between the hips,
    x = image right, y = down, z = away from the camera.
    Blender: X = image right, Y = away from the camera, Z = up.
    """
    n = len(LANDMARK_NAMES)
    tracks = [[] for _ in range(n)]
    for fr in frames:
        world = fr.get("world")
        for i in range(n):
            if world is None:
                tracks[i].append(None)
                continue
            x, y, z, vis = world[i]
            tracks[i].append((x, z, -y) if vis >= min_visibility else None)
    return tracks


def fill_gaps(track):
    """Linear interpolation over missing frames; hold the first/last known value at the ends."""
    known = [i for i, v in enumerate(track) if v is not None]
    if not known:
        return None
    out = list(track)
    for i in range(known[0]):
        out[i] = track[known[0]]
    for i in range(known[-1] + 1, len(track)):
        out[i] = track[known[-1]]
    for a, b in zip(known, known[1:]):
        if b - a > 1:
            va, vb = track[a], track[b]
            for i in range(a + 1, b):
                t = (i - a) / (b - a)
                out[i] = tuple(va[k] + (vb[k] - va[k]) * t for k in range(3))
    return out


def smooth(track, radius):
    """Centered moving average with the given radius in frames (0 = off)."""
    if radius <= 0:
        return track
    n = len(track)
    out = []
    for i in range(n):
        a, b = max(0, i - radius), min(n, i + radius + 1)
        cnt = b - a
        out.append(tuple(sum(track[j][k] for j in range(a, b)) / cnt for k in range(3)))
    return out


def ground_offset(tracks):
    """Height to add so the feet stand on Z = 0 (uses a low percentile, robust to jumps)."""
    lows = []
    for f in range(len(tracks[0])):
        zs = [tracks[i][f][2] for i in FOOT_POINTS if tracks[i] is not None]
        if zs:
            lows.append(min(zs))
    if not lows:
        return 0.0
    lows.sort()
    return -lows[int(len(lows) * 0.05)]


def straighten(tracks):
    """Tilt the whole capture so the average body stands upright.

    Removes the forward/backward and sideways lean caused by a camera that is low, high or tilted.
    The turn (which way the person faces) is left alone, because people turn on purpose.
    """
    n = len(tracks[0])
    def v(name, f):
        return Vector(tracks[L[name]][f])
    ups = Vector()
    for f in range(n):
        ups += (v("left_shoulder", f) + v("right_shoulder", f) - v("left_hip", f) - v("right_hip", f))
    if ups.length < 1e-6:
        return tracks, Matrix.Identity(3)
    fix = ups.rotation_difference(Vector((0, 0, 1))).to_matrix()
    return [None if t is None else [tuple(fix @ Vector(p)) for p in t] for t in tracks], fix


# Segments used to compare the body's real size (world landmarks, meters) with its size on screen.
# Only up-down segments (torso and legs): shoulder/hip width shrinks on screen when the person turns.
SIZE_SEGMENTS = ((11, 23), (12, 24), (23, 25), (25, 27), (24, 26), (26, 28))


def root_track(frames, width, height, fov_deg):
    """Estimate where the hips are in camera space, per frame (Blender axes, meters), or None.

    MediaPipe's world landmarks are centered on the hips, so they never travel. The travel comes
    from the 2D image landmarks: distance to the camera from how big the body looks (pinhole camera
    with the given field of view along the long side of the frame), and sideways position from
    where the hips are in the picture.
    """
    if not width or not height:
        return None
    f_px = (max(width, height) * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
    out = []
    for fr in frames:
        world, image = fr.get("world"), fr.get("image")
        if not world or not image:
            out.append(None)
            continue
        l3d = l2d = 0.0
        for a, b in SIZE_SEGMENTS:
            wa, wb = Vector(world[a][:3]), Vector(world[b][:3])
            l3d += (wa - wb).length
            l2d += math.hypot((image[a][0] - image[b][0]) * width, (image[a][1] - image[b][1]) * height)
        if l2d < 1e-3:
            out.append(None)
            continue
        depth = f_px * l3d / l2d
        u = (image[23][0] + image[24][0]) * 0.5 * width - width * 0.5
        v = (image[23][1] + image[24][1]) * 0.5 * height - height * 0.5
        x, y_down = u * depth / f_px, v * depth / f_px
        out.append((x, depth, -y_down))
    return fill_gaps(out)


def process(data, trim_start, trim_end, min_visibility, smooth_radius, put_on_ground, auto_straighten=True,
            root_motion=False, fov=65.0, root_smooth=8, depth_amount=1.0):
    """Full pipeline: trim -> axes -> gap fill -> straighten -> smooth -> (root motion) -> ground.

    Returns (tracks, frames): tracks[landmark] = list of Vector per frame, or None if never seen.
    """
    frames = data["frames"]
    end = len(frames) - trim_end
    frames = frames[trim_start:end]
    if len(frames) < 2:
        raise ValueError("Trim removes almost every frame")
    tracks = [fill_gaps(t) for t in to_blender_tracks(frames, min_visibility)]
    if all(t is None for t in tracks):
        raise ValueError("No pose was detected in this part of the video")
    fix = Matrix.Identity(3)
    needed = ("left_hip", "right_hip", "left_shoulder", "right_shoulder")
    if auto_straighten and all(tracks[L[nm]] is not None for nm in needed):
        tracks, fix = straighten(tracks)
    tracks = [smooth(t, smooth_radius) if t else None for t in tracks]

    if root_motion:
        rt = root_track(frames, data.get("width"), data.get("height"), fov)
        if rt:
            rt = smooth([tuple(fix @ Vector(p)) for p in rt], root_smooth)
            x0, y0 = rt[0][0], rt[0][1]
            # Travel on the floor only (X sideways, Y toward/away from the camera). Height stays from
            # the body itself, because the camera's estimate of it is much noisier.
            moves = [((x - x0), (y - y0) * depth_amount, 0.0) for x, y, _z in rt]
            tracks = [None if t is None else [(p[0] + m[0], p[1] + m[1], p[2]) for p, m in zip(t, moves)]
                      for t in tracks]

    lift = ground_offset(tracks) if put_on_ground else 0.0
    out = []
    for t in tracks:
        out.append(None if t is None else [Vector((x, y, z + lift)) for x, y, z in t])
    return out, frames


# ---------------------------------------------------------------- animation helpers

def new_fcurves(obj, data_path, count, action_name):
    """Create (or reuse) an action on obj and return `count` F-curves for data_path.

    Works with the layered actions of Blender 4.4+ and with older versions.
    """
    ad = obj.animation_data_create()
    action = ad.action
    if action is None:
        action = bpy.data.actions.new(action_name)
        ad.action = action
    if hasattr(action, "slots"):
        slot = ad.action_slot
        if slot is None:
            slot = action.slots.new(id_type='OBJECT', name=obj.name)
            ad.action_slot = slot
        from bpy_extras import anim_utils
        bag = anim_utils.action_ensure_channelbag_for_slot(action, slot)
        return [bag.fcurves.new(data_path, index=k) for k in range(count)]
    return [action.fcurves.new(data_path, index=k) for k in range(count)]


def write_keys(fcurves, frames, values):
    """Fast bulk keyframe insertion. values[i] is a sequence with one entry per F-curve."""
    count = len(frames)
    for k, fc in enumerate(fcurves):
        fc.keyframe_points.add(count)
        co = []
        for f, v in zip(frames, values):
            co.extend((f, v[k]))
        fc.keyframe_points.foreach_set("co", co)
        fc.keyframe_points.foreach_set("interpolation", [2] * count)  # 2 = LINEAR
        fc.update()


def build_preview_mesh(name, empties, collection):
    """Stick-figure mesh whose vertices follow the empties through Hook modifiers."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(0, 0, 0)] * len(empties), CONNECTIONS, [])
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    for i, emp in enumerate(empties):
        vg = obj.vertex_groups.new(name=LANDMARK_NAMES[i])
        vg.add([i], 1.0, 'REPLACE')
        mod = obj.modifiers.new(LANDMARK_NAMES[i], 'HOOK')
        mod.object = emp
        mod.vertex_group = vg.name
    obj.show_wire = True
    obj.show_in_front = True
    return obj


def basis(x_dir, up_dir):
    """Orthonormal rotation whose X follows x_dir and whose Z is as close as possible to up_dir.

    For a person standing in the rest pose (left = +X, up = +Z, facing -Y) this is the identity.
    """
    x = x_dir.normalized()
    y = up_dir.cross(x)
    if y.length < 1e-6:
        return None
    y.normalize()
    z = x.cross(y)
    return Matrix((x, y, z)).transposed()


def frame_y(y_dir, hint, hint_axis):
    """Orthonormal rotation with Y along y_dir and the given hint axis ('X' or 'Z') as close to hint as possible."""
    y = y_dir.normalized() if y_dir.length > 1e-6 else None
    if y is None:
        return None
    h = hint - y * hint.dot(y)
    if h.length < 1e-6:
        return None
    h.normalize()
    if hint_axis == 'X':
        x = h
        z = x.cross(y)
    else:
        z = h
        x = y.cross(z)
    return Matrix((x, y, z)).transposed()


def continuous_quats(mats):
    """Matrices -> quaternions without sign flips between frames (no spinning on interpolation)."""
    out, prev = [], None
    for m in mats:
        q = m.to_quaternion()
        if prev is not None and q.dot(prev) < 0:
            q.negate()
        out.append(q)
        prev = q
    return out


def median(values):
    s = sorted(values)
    return s[len(s) // 2]


# ---------------------------------------------------------------- settings

def poll_armature(_self, obj):
    return obj.type == 'ARMATURE'


class VMOCAP_Settings(PropertyGroup):
    filepath: StringProperty(name="Pose JSON", subtype='FILE_PATH',
                             description="File made by mocap_extract.py")
    start_frame: IntProperty(name="Start Frame", default=1)
    trim_start: IntProperty(name="Trim Start", default=0, min=0,
                            description="Skip this many frames at the beginning of the video")
    trim_end: IntProperty(name="Trim End", default=0, min=0,
                          description="Skip this many frames at the end of the video")
    smooth_radius: IntProperty(name="Smoothing", default=2, min=0, max=15,
                               description="Moving-average radius in frames. Higher = calmer but softer motion")
    min_visibility: FloatProperty(name="Min Visibility", default=0.5, min=0.0, max=1.0,
                                  description="Points less visible than this are treated as missing and interpolated")
    scale: FloatProperty(name="Scale", default=1.0, min=0.01,
                         description="1.0 = real size of the person in the video")
    put_on_ground: BoolProperty(name="Feet on Ground", default=True)
    root_motion: BoolProperty(name="Root Motion", default=True,
                              description="Move the character across the floor like the person in the video. "
                                          "Off = animation stays in place")
    camera_fov: FloatProperty(name="Camera FOV", default=65.0, min=10.0, max=150.0,
                              description="Field of view of the camera that filmed the video, along the long "
                                          "side of the frame. Phone main cameras are about 63-70 degrees")
    root_smooth: IntProperty(name="Root Smoothing", default=8, min=0, max=30,
                             description="Extra smoothing for the travel across the floor")
    depth_amount: FloatProperty(name="Depth Travel", default=1.0, min=0.0, max=1.0, subtype='FACTOR',
                                description="How much of the movement toward/away from the camera to keep. "
                                            "It is the noisiest direction for a single camera")
    auto_straighten: BoolProperty(name="Auto Straighten", default=True,
                                  description="Fix the lean caused by a low, high or tilted camera")
    flat_feet: BoolProperty(name="Flat Feet", default=True,
                            description="Keep the feet level (ignore toe up/down from the video, which is noisy)")
    match_fps: BoolProperty(name="Match Scene FPS", default=True,
                            description="Set the scene frame rate to the video frame rate")
    preview_mesh: BoolProperty(name="Stick Figure", default=True)
    target_rig: PointerProperty(name="Rig", type=bpy.types.Object, poll=poll_armature,
                                description="Character armature to drive (Auto-Rig Pro or generated Rigify rig)")
    rig_type: EnumProperty(name="Rig Type", default='AUTO', items=(
        ('AUTO', "Auto Detect", "Recognize the rig from its bone names"),
        ('ARP', "Auto-Rig Pro", ""),
        ('RIGIFY', "Rigify", "A generated Rigify rig (not the metarig)"),
    ))


def read_clip(context, op):
    """Load and process the JSON with the current settings. Returns (tracks, frames, data) or None."""
    s = context.scene.video_mocap
    path = bpy.path.abspath(s.filepath)
    if not os.path.isfile(path):
        op.report({'ERROR'}, "Pick a pose JSON file first")
        return None
    try:
        data = load_pose_json(path)
        tracks, frames = process(data, s.trim_start, s.trim_end, s.min_visibility,
                                 s.smooth_radius, s.put_on_ground, s.auto_straighten,
                                 s.root_motion, s.camera_fov, s.root_smooth, s.depth_amount)
    except (ValueError, KeyError, json.JSONDecodeError) as e:
        op.report({'ERROR'}, f"Cannot use file: {e}")
        return None
    return tracks, frames, data


def setup_timeline(scene, s, data, n_frames):
    fps = float(data.get("fps") or 30.0)
    if s.match_fps:
        scene.render.fps = max(1, round(fps))
        scene.render.fps_base = scene.render.fps / fps
    scene.frame_start = s.start_frame
    scene.frame_end = s.start_frame + n_frames - 1
    return [s.start_frame + i for i in range(n_frames)]


# ---------------------------------------------------------------- import

class VMOCAP_OT_import(Operator):
    bl_idname = "video_mocap.import_pose"
    bl_label = "Import Pose"
    bl_description = "Import the pose JSON as animated empties to check the capture"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = context.scene.video_mocap
        clip = read_clip(context, self)
        if clip is None:
            return {'CANCELLED'}
        tracks, frames_data, data = clip
        scene = context.scene
        frames = setup_timeline(scene, s, data, len(frames_data))

        base_name = os.path.splitext(os.path.basename(bpy.path.abspath(s.filepath)))[0]
        coll = bpy.data.collections.new(f"Mocap_{base_name}")
        scene.collection.children.link(coll)
        root = bpy.data.objects.new(f"MocapRoot_{base_name}", None)
        root.empty_display_type = 'ARROWS'
        root.scale = (s.scale,) * 3
        root.location = scene.cursor.location
        coll.objects.link(root)

        empties = []
        for i, name in enumerate(LANDMARK_NAMES):
            emp = bpy.data.objects.new(f"mc_{name}", None)
            emp.empty_display_type = 'SPHERE'
            emp.empty_display_size = 0.025
            emp.parent = root
            coll.objects.link(emp)
            empties.append(emp)
            if tracks[i] is not None:
                write_keys(new_fcurves(emp, "location", 3, f"mc_{name}"), frames, tracks[i])

        if s.preview_mesh:
            build_preview_mesh(f"MocapStick_{base_name}", empties, coll).parent = root

        scene.frame_set(s.start_frame)
        detected = sum(1 for fr in frames_data if fr.get("world"))
        self.report({'INFO'}, f"Imported {len(frames)} frames ({detected} with a pose) into '{coll.name}'")
        return {'FINISHED'}


# ---------------------------------------------------------------- retarget onto Auto-Rig Pro

def build_targets(tracks, rig, profile, flat_feet=True):
    """Compute per-frame world matrices for every driven control. Returns (dict key -> list[Matrix], scale).

    The torso orientation comes from the video. Arms and legs are re-attached to the character's
    own shoulders and hips, and scaled to the character's limb length, so different body
    proportions (anime characters) still line up.
    """
    arm = rig.data
    mw = rig.matrix_world
    rig_rot = mw.to_3x3().normalized()

    def head(name):
        return arm.bones[name].head_local.copy()

    def rest_rot(name):
        return arm.bones[name].matrix_local.to_3x3().normalized()

    ctl = control_map(profile)
    sn = lambda side, t: side_name(profile, side, t)

    # Character measurements (armature space, rest pose).
    a = [head(sn("l", t)) for t in profile["arm"]]
    g = [head(sn("l", t)) for t in profile["leg"]]
    rig_arm = (a[1] - a[0]).length + (a[2] - a[1]).length
    rig_leg = (g[1] - g[0]).length + (g[2] - g[1]).length
    R_r = head(ctl["root"])
    C_r = head(ctl["chest"])
    S_r = {side: head(sn(side, profile["arm"][0])) for side in SIDES}
    H_r = {side: head(sn(side, profile["leg"][0])) for side in SIDES}
    H_mid = (H_r["l"] + H_r["r"]) * 0.5   # the root control usually sits above/behind the hip joints

    T = lambda name: tracks[L[name]]
    n = len(T("nose"))
    mc_leg = median([(T("left_knee")[f] - T("left_hip")[f]).length +
                     (T("left_ankle")[f] - T("left_knee")[f]).length for f in range(n)])
    mc_arm = median([(T("left_elbow")[f] - T("left_shoulder")[f]).length +
                     (T("left_wrist")[f] - T("left_elbow")[f]).length for f in range(n)])
    k_leg = rig_leg / mc_leg   # video meters -> armature units, for legs and body position
    k_arm = rig_arm / mc_arm   # same for arms (anime arms are often relatively shorter/longer)

    # Rest-pose hand and foot frames measured on the character, in the same convention used
    # for the video: hand Y = wrist -> knuckles, hand X = pinky -> index; foot Y = heel -> toe, Z = up.
    rest_hand, rest_foot = {}, {}
    for side in SIDES:
        hb = arm.bones[sn(side, profile["arm"][2])]
        y = hb.matrix_local.col[1].to_3d()
        idx, pky = arm.bones.get(sn(side, profile["index"])), arm.bones.get(sn(side, profile["pinky"]))
        xh = idx.head_local - pky.head_local if idx and pky else Vector((0, -1, 0))  # else assume palms down
        rest_hand[side] = frame_y(y, xh, 'X') or Matrix.Identity(3)
        foot_b, toe_b = arm.bones[sn(side, profile["leg"][2])], arm.bones.get(sn(side, profile["toe"]))
        fy = (toe_b.head_local - foot_b.head_local) if toe_b else Vector((0, -1, 0))
        fy.z = 0.0
        rest_foot[side] = frame_y(fy, Vector((0, 0, 1)), 'Z') or frame_y(Vector((0, -1, 0)), Vector((0, 0, 1)), 'Z')

    keys = ("root", "chest", "head", "hand_l", "hand_r", "foot_l", "foot_r",
            "arm_pole_l", "arm_pole_r", "leg_pole_l", "leg_pole_r")
    out = {key: [] for key in keys}
    rest = {key: rest_rot(ctl[key]) for key in ("root", "chest", "head", "hand_l", "hand_r", "foot_l", "foot_r")}
    last_rot, last_pole = {}, {}

    def place(key, loc_local, rot_local=None):
        m = (rig_rot @ (rot_local if rot_local is not None else Matrix.Identity(3))).to_4x4()
        m.translation = mw @ loc_local
        out[key].append(m)

    def rot(key, b):
        if b is None:
            b = last_rot.get(key, Matrix.Identity(3))
        last_rot[key] = b
        return b

    def aim(rest_m, base, direction):
        """base @ rest_m, then turned so its Y axis points along direction."""
        m = base @ rest_m
        if direction.length < 1e-6:
            return m
        return m.col[1].rotation_difference(direction).to_matrix() @ m

    def limb(root_rig, j0, j1, j2, rig_len):
        """Return (end, middle) for a limb starting at root_rig with the video's direction and bend."""
        full = (j1 - j0).length + (j2 - j1).length
        reach = j2 - j0
        if full < 1e-6 or reach.length < 1e-6:
            return root_rig + Vector((0, 0, -rig_len)), root_rig + Vector((0, 0, -rig_len * 0.5))
        ratio = min(reach.length / full, 1.0)
        end = root_rig + reach.normalized() * rig_len * ratio
        mid = root_rig + (j1 - j0) * (rig_len * 0.5 / max((j1 - j0).length, 1e-6))
        return end, mid

    for f in range(n):
        p = {name: tracks[i][f] for name, i in L.items() if tracks[i] is not None}
        hips = (p["left_hip"] + p["right_hip"]) * 0.5
        shoulders = (p["left_shoulder"] + p["right_shoulder"]) * 0.5
        ears = (p["left_ear"] + p["right_ear"]) * 0.5
        up = shoulders - hips

        d_hips = rot("hips", basis(p["left_hip"] - p["right_hip"], up))
        d_chest = rot("chest", basis(p["left_shoulder"] - p["right_shoulder"], up))
        # Head: X = ear to ear, Y = backward (nose -> ears).
        hx = (p["left_ear"] - p["right_ear"]).normalized()
        hy = ears - p["nose"]
        hy = hy - hx * hy.dot(hx)
        d_head = rot("head", Matrix((hx, hy.normalized(), hx.cross(hy.normalized()))).transposed()
                     if hy.length > 1e-6 else None)

        # Body position: video hips -> character root.
        root = hips * k_leg + d_hips @ (R_r - H_mid)
        place("root", root, d_hips @ rest["root"])
        chest = root + d_hips @ (C_r - R_r)
        place("chest", chest, d_chest @ rest["chest"])
        place("head", chest, d_head @ rest["head"])

        for side, sname in (("l", "left"), ("r", "right")):
            sh, el, wr = p[f"{sname}_shoulder"], p[f"{sname}_elbow"], p[f"{sname}_wrist"]
            hp, kn, an = p[f"{sname}_hip"], p[f"{sname}_knee"], p[f"{sname}_ankle"]
            knuckles = (p[f"{sname}_index"] + p[f"{sname}_pinky"]) * 0.5
            heel, toe = p[f"{sname}_heel"], p[f"{sname}_foot_index"]

            # Character's own shoulder/hip joints, following the torso.
            sh_rig = chest + d_chest @ (S_r[side] - C_r)
            hp_rig = root + d_hips @ (H_r[side] - R_r)
            # Per frame, keep only the limb's direction and how bent it is (reach / full length).
            # The video's own limb lengths jump around a lot, so they are not used directly.
            hand, elbow = limb(sh_rig, sh, el, wr, rig_arm)
            ankle, knee = limb(hp_rig, hp, kn, an, rig_leg)

            # Full hand orientation from wrist, index and pinky (direction AND twist).
            mh = frame_y(knuckles - wr, p[f"{sname}_index"] - p[f"{sname}_pinky"], 'X')
            mh = rot(f"hand_{side}", mh)
            place(f"hand_{side}", hand, mh @ rest_hand[side].transposed() @ rest[f"hand_{side}"])

            # Full foot orientation: Y along heel -> toe, Z up (flat) or following the foot.
            fdir = toe - heel
            if flat_feet:
                fdir.z = 0.0
            up_hint = Vector((0, 0, 1))
            mf = rot(f"foot_{side}", frame_y(fdir, up_hint, 'Z'))
            place(f"foot_{side}", ankle, mf @ rest_foot[side].transposed() @ rest[f"foot_{side}"])

            for key, j0, mid, j1, length, fallback in (
                    (f"arm_pole_{side}", sh_rig, elbow, hand, rig_arm, d_chest @ Vector((0, 1, 0))),
                    (f"leg_pole_{side}", hp_rig, knee, ankle, rig_leg, d_hips @ Vector((0, -1, 0)))):
                bend = mid - (j0 + j1) * 0.5
                if bend.length < 0.03 * length:
                    bend = last_pole.get(key, fallback)
                else:
                    bend = bend.normalized()
                last_pole[key] = bend
                place(key, mid + bend * length * 0.6)
    return out, k_leg


def target_collection(scene, rig):
    name = f"VM_Targets_{rig.name}"
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
        scene.collection.children.link(coll)
    return coll


def remove_retarget(rig):
    """Delete VM_ constraints and the target empties of this rig."""
    if rig.pose:
        for pb in rig.pose.bones:
            for c in [c for c in pb.constraints if c.name.startswith(CON_PREFIX)]:
                pb.constraints.remove(c)
    coll = bpy.data.collections.get(f"VM_Targets_{rig.name}")
    if coll:
        for obj in list(coll.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(coll)


class VMOCAP_OT_apply(Operator):
    bl_idname = "video_mocap.apply_rig"
    bl_label = "Apply to Rig"
    bl_description = ("Drive the rig's controls (IK hands/feet, poles, hips, chest, head) "
                      "with the capture, using constraints. Nothing is baked yet")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = context.scene.video_mocap
        rig = s.target_rig
        if rig is None:
            self.report({'ERROR'}, "Pick the character's rig first")
            return {'CANCELLED'}
        key = detect_profile(rig) if s.rig_type == 'AUTO' else s.rig_type
        if key is None:
            self.report({'ERROR'}, "Rig type not recognized. Supported: Auto-Rig Pro, Rigify (generated rig)")
            return {'CANCELLED'}
        profile = PROFILES[key]
        missing = [b for b in required_bones(profile) if b not in rig.data.bones]
        if missing:
            self.report({'ERROR'}, f"Not a {profile['label']} rig, missing bones: " + ", ".join(missing[:5]))
            return {'CANCELLED'}
        clip = read_clip(context, self)
        if clip is None:
            return {'CANCELLED'}
        tracks, frames_data, data = clip
        needed = ["nose", "left_ear", "right_ear"] + [f"{s_}_{p}" for s_ in ("left", "right") for p in
                  ("shoulder", "elbow", "wrist", "index", "pinky", "hip", "knee", "ankle", "heel", "foot_index")]
        if any(tracks[L[nm]] is None for nm in needed):
            self.report({'ERROR'}, "Some body parts were never visible in the video")
            return {'CANCELLED'}

        scene = context.scene
        frames = setup_timeline(scene, s, data, len(frames_data))
        remove_retarget(rig)
        # IK mode with pole targets, before measuring anything.
        for side in SIDES:
            for bone_t, prop, value in profile["ik_props"]:
                pb = rig.pose.bones.get(side_name(profile, side, bone_t))
                if pb is not None and prop in pb.keys():
                    pb[prop] = value
        rig["vm_profile"] = key
        mats, k = build_targets(tracks, rig, profile, s.flat_feet)
        coll = target_collection(scene, rig)

        targets = {}
        for key, ms in mats.items():
            emp = bpy.data.objects.new(f"VM_{key}", None)
            emp.empty_display_type = 'PLAIN_AXES' if "pole" in key else 'ARROWS'
            emp.empty_display_size = 0.15 * max(rig.dimensions) / 4
            emp.rotation_mode = 'QUATERNION'
            coll.objects.link(emp)
            write_keys(new_fcurves(emp, "location", 3, f"VM_{key}_{rig.name}"), frames,
                       [m.translation for m in ms])
            write_keys(new_fcurves(emp, "rotation_quaternion", 4, f"VM_{key}_{rig.name}"), frames,
                       continuous_quats([m.to_3x3() for m in ms]))
            targets[key] = emp
        coll.hide_viewport = False

        for key, bone in control_map(profile).items():
            pb = rig.pose.bones[bone]
            if key in ("root", "hand_l", "hand_r", "foot_l", "foot_r") or "pole" in key:
                c = pb.constraints.new('COPY_LOCATION')
                c.name = CON_PREFIX + "loc"
                c.target = targets[key]
            if "pole" not in key:
                c = pb.constraints.new('COPY_ROTATION')
                c.name = CON_PREFIX + "rot"
                c.target = targets[key]
                c.mix_mode = 'REPLACE'

        rig.update_tag()
        scene.frame_set(s.start_frame)
        self.report({'INFO'}, f"{profile['label']} rig '{rig.name}' now follows the capture ({len(frames)} frames). "
                              f"Use Bake to turn it into keyframes")
        return {'FINISHED'}


class VMOCAP_OT_bake(Operator):
    bl_idname = "video_mocap.bake_rig"
    bl_label = "Bake to Keyframes"
    bl_description = "Turn the live retarget into normal keyframes on the controls and remove the helpers"
    bl_options = {'REGISTER', 'UNDO'}

    step: IntProperty(name="Key every N frames", default=1, min=1, max=4,
                      description="1 = every frame. 2 or 3 = anime-style 2s/3s (stepped keys)")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        s = context.scene.video_mocap
        rig = s.target_rig
        if rig is None or bpy.data.collections.get(f"VM_Targets_{rig.name}") is None:
            self.report({'ERROR'}, "Run Apply to Rig first")
            return {'CANCELLED'}
        scene = context.scene
        profile = PROFILES.get(rig.get("vm_profile", ""), None) or PROFILES[detect_profile(rig) or "ARP"]
        bones = [rig.pose.bones[b] for b in control_map(profile).values()]
        f0, f1 = scene.frame_start, scene.frame_end

        # Sample the final (constrained) pose in armature space for every frame first.
        samples = []
        for f in range(f0, f1 + 1, self.step):
            scene.frame_set(f)
            samples.append((f, [pb.matrix.copy() for pb in bones]))

        remove_retarget(rig)
        ad = rig.animation_data_create()
        if ad.action is None:
            ad.action = bpy.data.actions.new(f"{rig.name}_mocap")

        # Controls that still have the rig's own constraints (e.g. Auto-Rig Pro pole parent switches)
        # need a correction, because pb.matrix ignores constraints when it is assigned.
        constrained = {pb.name for pb in bones
                       if any(not c.mute and c.influence > 0 for c in pb.constraints)}

        def key(pb, f):
            pb.keyframe_insert("location", frame=f)
            if pb.rotation_mode == 'QUATERNION':
                pb.keyframe_insert("rotation_quaternion", frame=f)
            else:
                pb.keyframe_insert("rotation_euler", frame=f)

        # Write keys bone by bone, parents first, re-evaluating so pb.matrix assignment is correct.
        for f, mats in samples:
            scene.frame_set(f)
            for pb, m in zip(bones, mats):
                pb.matrix = m
                context.view_layer.update()
                if pb.name in constrained:
                    x = m.copy()                        # matrix we assigned
                    for _ in range(4):
                        got = pb.matrix.copy()          # evaluated, after the rig's constraints
                        if (got.translation - m.translation).length < 1e-5:
                            break
                        # The constraints act as  got = C @ x,  so  C = got @ x^-1  and we need  C @ x' = m.
                        x = x @ got.inverted_safe() @ m
                        pb.matrix = x
                        context.view_layer.update()
                key(pb, f)

        if self.step > 1:
            for fc in iter_rig_fcurves(rig):
                for kp in fc.keyframe_points:
                    kp.interpolation = 'CONSTANT'
        scene.frame_set(f0)
        self.report({'INFO'}, f"Baked {len(samples)} keys per control")
        return {'FINISHED'}


def iter_rig_fcurves(rig):
    ad = rig.animation_data
    if not ad or not ad.action:
        return []
    action = ad.action
    if hasattr(action, "slots") and ad.action_slot is not None:
        from bpy_extras import anim_utils
        bag = anim_utils.action_get_channelbag_for_slot(action, ad.action_slot)
        return list(bag.fcurves) if bag else []
    return list(getattr(action, "fcurves", []))


class VMOCAP_OT_remove(Operator):
    bl_idname = "video_mocap.remove_rig"
    bl_label = "Remove from Rig"
    bl_description = "Remove the live retarget (constraints and helper empties) from the rig"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        rig = context.scene.video_mocap.target_rig
        if rig:
            remove_retarget(rig)
        return {'FINISHED'}


# ---------------------------------------------------------------- UI

class VMOCAP_PT_panel(Panel):
    bl_label = "Video Mocap"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Mocap"

    def draw(self, context):
        s = context.scene.video_mocap
        layout = self.layout
        col = layout.column()
        col.prop(s, "filepath", text="")
        col.separator()
        col.prop(s, "start_frame")
        row = col.row(align=True)
        row.prop(s, "trim_start")
        row.prop(s, "trim_end")
        col.prop(s, "smooth_radius")
        col.prop(s, "min_visibility")
        col.prop(s, "put_on_ground")
        col.prop(s, "auto_straighten")
        col.prop(s, "match_fps")
        col.separator()
        col.prop(s, "root_motion")
        sub = col.column()
        sub.active = s.root_motion
        sub.prop(s, "camera_fov")
        sub.prop(s, "root_smooth")
        sub.prop(s, "depth_amount")

        box = layout.box()
        box.label(text="1. Check the capture", icon='HIDE_OFF')
        box.prop(s, "scale")
        box.prop(s, "preview_mesh")
        box.operator(VMOCAP_OT_import.bl_idname, icon='IMPORT')

        box = layout.box()
        box.label(text="2. Character", icon='ARMATURE_DATA')
        box.prop(s, "target_rig")
        box.prop(s, "rig_type")
        box.prop(s, "flat_feet")
        box.operator(VMOCAP_OT_apply.bl_idname, icon='CON_ARMATURE')
        row = box.row(align=True)
        row.operator(VMOCAP_OT_bake.bl_idname, icon='KEYFRAME')
        row.operator(VMOCAP_OT_remove.bl_idname, icon='X', text="")


classes = (VMOCAP_Settings, VMOCAP_OT_import, VMOCAP_OT_apply, VMOCAP_OT_bake,
           VMOCAP_OT_remove, VMOCAP_PT_panel)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.video_mocap = PointerProperty(type=VMOCAP_Settings)


def unregister():
    del bpy.types.Scene.video_mocap
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
