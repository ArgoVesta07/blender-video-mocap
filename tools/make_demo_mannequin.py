# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Oput
"""Create a simple Rigify mannequin to test Video Mocap without your own character.

Run inside Blender: open the Scripting workspace, open this file and press Run Script,
or from a terminal:  blender --python tools/make_demo_mannequin.py
Requires the Rigify add-on (bundled with Blender, enabled automatically here).
"""
import addon_utils
import bpy
from mathutils import Vector

addon_utils.enable("rigify", default_set=True)
if bpy.context.object and bpy.context.object.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')
bpy.ops.object.armature_human_metarig_add()
meta = bpy.context.active_object
bpy.ops.pose.rigify_generate()
rig = bpy.context.active_object
bpy.data.objects.remove(meta, do_unlink=True)
bpy.ops.object.mode_set(mode='OBJECT')

B = rig.data.bones
H = lambda n: B[n].head_local.copy()
T = lambda n: B[n].tail_local.copy()
pts, rad, edges = [], [], []
def add(p, rx, ry=None):
    k = 1.95
    pts.append(Vector(p)); rad.append((rx * k, (ry if ry is not None else rx) * k)); return len(pts) - 1
def chain(ids):
    for a, b in zip(ids, ids[1:]): edges.append((a, b))
# torso
pelvis = add(H("DEF-spine") + Vector((0, 0, -0.02)), 0.11, 0.08)
s1 = add(H("DEF-spine.001"), 0.095, 0.07)
s2 = add(H("DEF-spine.002"), 0.10, 0.072)
s3 = add(H("DEF-spine.003"), 0.115, 0.08)
chest_top = add(T("DEF-spine.003"), 0.09, 0.07)
neck = add(H("DEF-spine.005"), 0.035)
chin = add(H("DEF-spine.006"), 0.035)
chain([pelvis, s1, s2, s3, chest_top, neck, chin])
for S in "LR":
    clav = add((H(f"DEF-upper_arm.{S}") + T("DEF-spine.003")) * 0.5 + Vector((0, 0, -0.02)), 0.045)
    sh = add(H(f"DEF-upper_arm.{S}"), 0.042)
    el = add(H(f"DEF-forearm.{S}"), 0.03)
    wr = add(H(f"DEF-hand.{S}"), 0.024, 0.017)
    hd = add(T(f"DEF-hand.{S}") * 0.6 + H(f"DEF-hand.{S}") * 0.4, 0.03, 0.016)
    chain([chest_top, clav, sh, el, wr, hd])
    hip = add(H(f"DEF-thigh.{S}"), 0.065)
    kn = add(H(f"DEF-shin.{S}"), 0.042)
    an = add(H(f"DEF-foot.{S}"), 0.03)
    toe = add(H(f"DEF-toe.{S}"), 0.032, 0.02)
    tip = add(T(f"DEF-toe.{S}"), 0.026, 0.016)
    chain([pelvis, hip, kn, an, toe, tip])
me = bpy.data.meshes.new("Mannequin"); me.from_pydata([tuple(p) for p in pts], edges, [])
ob = bpy.data.objects.new("Mannequin", me); bpy.context.scene.collection.objects.link(ob)
mod = ob.modifiers.new("Skin", 'SKIN'); mod.use_smooth_shade = True
for i, sv in enumerate(me.skin_vertices[0].data):
    sv.radius = rad[i]
me.skin_vertices[0].data[pelvis].use_root = True
ob.modifiers.new("Sub", 'SUBSURF').levels = 2
bpy.context.view_layer.objects.active = ob; ob.select_set(True)
bpy.ops.object.modifier_apply(modifier="Skin"); bpy.ops.object.modifier_apply(modifier="Sub")
# head
bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1)
hd = bpy.context.active_object
hd.scale = (0.095, 0.11, 0.12); hd.location = H("DEF-spine.006") + Vector((0, -0.01, 0.11))
bpy.ops.object.transform_apply(scale=True, location=False)
bpy.ops.object.shade_smooth()
bpy.ops.object.select_all(action='DESELECT')
hd.select_set(True); ob.select_set(True); bpy.context.view_layer.objects.active = ob
bpy.ops.object.join()
mat = bpy.data.materials.new("MannequinMat"); mat.diffuse_color = (0.86, 0.80, 0.72, 1)
ob.data.materials.append(mat)
# bind
bpy.ops.object.select_all(action='DESELECT')
ob.select_set(True); rig.select_set(True); bpy.context.view_layer.objects.active = rig
print(bpy.ops.object.parent_set(type='ARMATURE_AUTO'))
print("verts", len(ob.data.vertices), "groups", len(ob.vertex_groups))
print(f"Mannequin bound to '{rig.name}'. Pick it as the Rig in the Video Mocap panel.")
