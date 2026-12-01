# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Oput
#
# Video Mocap is free software: you can redistribute it and/or modify it under the terms of
# the GNU General Public License as published by the Free Software Foundation, either
# version 3 of the License, or (at your option) any later version. See LICENSE.

# Video Mocap (Blender add-on): import pose JSON and drive an Auto-Rig Pro rig.
#
# v0.1  import the 33 MediaPipe landmarks as animated empties (+ stick figure)
# v0.2  trim, "Apply to Rig" (IK retarget onto Auto-Rig Pro controls), bake to keyframes

import json
import os

import bpy
from bpy.props import BoolProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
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

# Auto-Rig Pro control bones driven by the retarget.
ARP = {
    "root": "c_root_master.x",
    "chest": "c_spine_03.x",
    "head": "c_head.x",
    "hand_l": "c_hand_ik.l", "hand_r": "c_hand_ik.r",
    "foot_l": "c_foot_ik.l", "foot_r": "c_foot_ik.r",
    "arm_pole_l": "c_arms_pole.l", "arm_pole_r": "c_arms_pole.r",
    "leg_pole_l": "c_leg_pole.l", "leg_pole_r": "c_leg_pole.r",
}
# Rest-pose bones used to measure the character's limbs.
ARP_MEASURE = {
    "arm": ("c_arm_fk.l", "c_forearm_fk.l", "c_hand_fk.l"),
    "leg": ("c_thigh_fk.l", "c_leg_fk.l", "c_foot_fk.l"),
}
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
        return tracks
    fix = ups.rotation_difference(Vector((0, 0, 1))).to_matrix()
    return [None if t is None else [tuple(fix @ Vector(p)) for p in t] for t in tracks]


def process(data, trim_start, trim_end, min_visibility, smooth_radius, put_on_ground, auto_straighten=True):
    """Full pipeline: trim -> axes -> gap fill -> straighten -> smooth -> ground. Returns Vector tracks or raises."""
    frames = data["frames"]
    end = len(frames) - trim_end
    frames = frames[trim_start:end]
    if len(frames) < 2:
        raise ValueError("Trim removes almost every frame")
    tracks = [fill_gaps(t) for t in to_blender_tracks(frames, min_visibility)]
    if all(t is None for t in tracks):
        raise ValueError("No pose was detected in this part of the video")
    needed = ("left_hip", "right_hip", "left_shoulder", "right_shoulder")
    if auto_straighten and all(tracks[L[nm]] is not None for nm in needed):
        tracks = straighten(tracks)
    tracks = [smooth(t, smooth_radius) if t else None for t in tracks]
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
    auto_straighten: BoolProperty(name="Auto Straighten", default=True,
                                  description="Fix the lean caused by a low, high or tilted camera")
    flat_feet: BoolProperty(name="Flat Feet", default=True,
                            description="Keep the feet level (ignore toe up/down from the video, which is noisy)")
    match_fps: BoolProperty(name="Match Scene FPS", default=True,
                            description="Set the scene frame rate to the video frame rate")
    preview_mesh: BoolProperty(name="Stick Figure", default=True)
    target_rig: PointerProperty(name="Rig", type=bpy.types.Object, poll=poll_armature,
                                description="Auto-Rig Pro armature to drive")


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
                                 s.smooth_radius, s.put_on_ground, s.auto_straighten)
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

def build_targets(tracks, rig, flat_feet=True):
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

    # Character measurements (armature space, rest pose).
    a = [head(n) for n in ARP_MEASURE["arm"]]
    g = [head(n) for n in ARP_MEASURE["leg"]]
    rig_arm = (a[1] - a[0]).length + (a[2] - a[1]).length
    rig_leg = (g[1] - g[0]).length + (g[2] - g[1]).length
    R_r = head(ARP["root"])
    C_r = head(ARP["chest"])
    S_r = {"l": head("c_arm_fk.l"), "r": head("c_arm_fk.r")}
    H_r = {"l": head("c_thigh_fk.l"), "r": head("c_thigh_fk.r")}
    hip_drop = R_r.z - (H_r["l"].z + H_r["r"].z) * 0.5   # rig root sits above the hip joints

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
    for side in ("l", "r"):
        hb = arm.bones[ARP[f"hand_{side}"]]
        y = hb.matrix_local.col[1].to_3d()
        idx, pky = arm.bones.get(f"c_index1_base.{side}"), arm.bones.get(f"c_pinky1_base.{side}")
        if idx and pky:
            xh = idx.head_local - pky.head_local
        else:   # assume palms down in the rest pose
            xh = Vector((0, -1, 0))
        rest_hand[side] = frame_y(y, xh, 'X') or Matrix.Identity(3)
        fy = arm.bones[ARP[f"foot_{side}"]].matrix_local.col[1].to_3d()
        fy.z = 0.0
        rest_foot[side] = frame_y(fy, Vector((0, 0, 1)), 'Z') or Matrix.Identity(3)

    keys = ("root", "chest", "head", "hand_l", "hand_r", "foot_l", "foot_r",
            "arm_pole_l", "arm_pole_r", "leg_pole_l", "leg_pole_r")
    out = {key: [] for key in keys}
    rest = {key: rest_rot(ARP[key]) for key in ("root", "chest", "head", "hand_l", "hand_r", "foot_l", "foot_r")}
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
        root = hips * k_leg + Vector((0, 0, hip_drop))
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
    bl_description = ("Drive the Auto-Rig Pro controls (IK hands/feet, poles, hips, chest, head) "
                      "with the capture, using constraints. Nothing is baked yet")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = context.scene.video_mocap
        rig = s.target_rig
        if rig is None:
            self.report({'ERROR'}, "Pick the character's rig first")
            return {'CANCELLED'}
        missing = [b for b in list(ARP.values()) + [n for t in ARP_MEASURE.values() for n in t]
                   if b not in rig.data.bones]
        if missing:
            self.report({'ERROR'}, "Not an Auto-Rig Pro rig, missing bones: " + ", ".join(missing[:5]))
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
        mats, k = build_targets(tracks, rig, s.flat_feet)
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

        for key, bone in ARP.items():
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

        # Make sure arms and legs are in IK mode.
        for bone in ("c_hand_ik.l", "c_hand_ik.r", "c_foot_ik.l", "c_foot_ik.r"):
            pb = rig.pose.bones[bone]
            if "ik_fk_switch" in pb.keys():
                pb["ik_fk_switch"] = 0.0
        rig.update_tag()
        scene.frame_set(s.start_frame)
        self.report({'INFO'}, f"Rig '{rig.name}' now follows the capture ({len(frames)} frames). "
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
        bones = [rig.pose.bones[b] for b in ARP.values()]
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

        # Write keys bone by bone, parents first, re-evaluating so pb.matrix assignment is correct.
        for f, mats in samples:
            scene.frame_set(f)
            for pb, m in zip(bones, mats):
                pb.matrix = m
                context.view_layer.update()
                pb.keyframe_insert("location", frame=f)
                if pb.rotation_mode == 'QUATERNION':
                    pb.keyframe_insert("rotation_quaternion", frame=f)
                else:
                    pb.keyframe_insert("rotation_euler", frame=f)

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

        box = layout.box()
        box.label(text="1. Check the capture", icon='HIDE_OFF')
        box.prop(s, "scale")
        box.prop(s, "preview_mesh")
        box.operator(VMOCAP_OT_import.bl_idname, icon='IMPORT')

        box = layout.box()
        box.label(text="2. Character (Auto-Rig Pro)", icon='ARMATURE_DATA')
        box.prop(s, "target_rig")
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
