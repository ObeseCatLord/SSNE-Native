# Models what the driver sees in VR: the jeep's cabin with its steering wheel, the rest of the submarine's cabin with a
# control stick and a throttle, and the driver's gloves. All geometry is made here; nothing comes from the game.
#
#   blender -b --factory-startup -P tools/blender/vehicle_cabins.py -- port/models/cabins.bin [rays]
#
# Space: the vehicle's own, in game units (1.2 per metre): x right, y forward, z up here; written as right, up, back.
# The jeep's origin is the game's; the submarine's is the driver's eye. File layout: see port/src/cabin.cpp.
import math
import random
import struct
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ARGS = globals().get("ARGS") or (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
OUT = ARGS[0] if ARGS else "cabins.bin"
RAYS = int(ARGS[1]) if len(ARGS) > 1 else 112  # per vertex, for the baked light

if bpy.app.background:         # (in an open Blender: exec this file with ARGS set; the scene there is left alone)
    bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
random.seed(7)

OLIVE, OLIVE_D, VINYL, STEEL, DARK = (.23, .27, .13), (.15, .18, .09), (.035, .035, .038), (.42, .43, .42), (.06, .062, .06)
BRONZE, BRONZE_D, TEAL, TEAL_D = (.44, .31, .13), (.25, .17, .07), (.13, .25, .24), (.06, .12, .12)
SEAT, LEATHER, SKIN = (.10, .085, .055), (.05, .042, .035), (.62, .40, .27)
WHITE, RED, AMBER, GREEN, GLOW = (.85, .85, .80), (.75, .07, .04), (.95, .55, .08), (.15, .8, .25), (.75, .95, .85)


class Part:
    def __init__(self, name, pivot=None):
        self.name, self.pivot, self.items = name, pivot or Matrix(), []


class Model:
    def __init__(self, name, light, reach):
        self.name, self.light, self.reach, self.parts = name, light, reach, [Part("body")]
        self.cur = self.parts[0]

    def part(self, name, pivot):
        self.cur = Part(name, pivot)
        self.parts.append(self.cur)

    def body(self):
        self.cur = self.parts[0]


M = None  # the model being built; positions are given in the current part's space


STATS = {}


def add(bm, color, gloss=.2, emit=0., bevel=0., seg=2, smooth=35, cell=.24):
    if bevel:
        sharp = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > .6]
        bmesh.ops.bevel(bm, geom=sharp, offset=bevel, segments=seg, profile=.5, affect='EDGES', clamp_overlap=True)
    for _ in range(4):  # baked light needs vertices inside large surfaces
        long = [e for e in bm.edges if e.calc_length() > cell]
        if not long:
            break
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
        bmesh.ops.subdivide_edges(bm, edges=[e for e in bm.edges if e.calc_length() > cell], cuts=1, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("m")
    bm.to_mesh(me)
    bm.free()
    who = sys._getframe(1).f_code.co_name
    STATS[who] = STATS.get(who, 0) + len(me.vertices)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.set_sharp_from_angle(angle=math.radians(smooth))
    M.cur.items.append((me, color, gloss, emit))
    return me


def turn(rx=0, ry=0, rz=0):
    return (Matrix.Rotation(math.radians(rz), 4, 'Z') @ Matrix.Rotation(math.radians(ry), 4, 'Y')
            @ Matrix.Rotation(math.radians(rx), 4, 'X'))


def at(x, y, z, r=None):
    return Matrix.Translation((x, y, z)) @ (r or Matrix())


def box(m, size, color, bevel=.008, seg=1, **k):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1, matrix=m @ Matrix.Diagonal((*size, 1)))
    return add(bm, color, bevel=bevel, seg=seg, **k)


def cyl(m, r, h, color, r2=None, n=24, bevel=0., caps=True, **k):  # along z, centered
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=caps, segments=n, radius1=r, radius2=r if r2 is None else r2, depth=h, matrix=m)
    return add(bm, color, bevel=bevel, **k)


def ball(m, r, color, n=12, **k):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=n, v_segments=n // 2, radius=r, matrix=m)
    return add(bm, color, **k)


def lathe(m, profile, color, n=32, a0=0., a1=360., **k):  # profile: (radius, z)
    bm = bmesh.new()
    closed = abs(a1 - a0) >= 360
    rows = []
    for i in range(n + (0 if closed else 1)):
        a = math.radians(a0 + (a1 - a0) * i / n)
        rows.append([bm.verts.new(m @ Vector((r * math.cos(a), r * math.sin(a), z))) for r, z in profile])
    for i in range(n):
        a, b = rows[i], rows[(i + 1) % len(rows)]
        for j in range(len(profile) - 1):
            try:
                bm.faces.new((a[j], b[j], b[j + 1], a[j + 1]))
            except ValueError:
                pass
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    return add(bm, color, **k)


def torus(m, R, r, color, n=48, k=12, **o):
    return lathe(m, [(R + r * math.cos(t), r * math.sin(t)) for t in [2 * math.pi * i / k for i in range(k + 1)]], color, n, **o)


def extrude(profile, x0, x1, color, m=None, **k):  # profile in (y, z), along x
    bm = bmesh.new()
    a = [bm.verts.new((x0, y, z)) for y, z in profile]
    b = [bm.verts.new((x1, y, z)) for y, z in profile]
    bm.faces.new(a)
    bm.faces.new(reversed(b))
    for i in range(len(profile)):
        j = (i + 1) % len(profile)
        bm.faces.new((a[i], b[i], b[j], a[j]))
    if m:
        bm.transform(m)
    return add(bm, color, **k)


def smooth_path(pts, step=.055):  # Catmull-Rom through the points
    p = [Vector(q) for q in pts]
    p = [p[0] * 2 - p[1]] + p + [p[-1] * 2 - p[-2]]
    out = []
    for i in range(1, len(p) - 2):
        n = max(2, int((p[i + 1] - p[i]).length / step))
        for j in range(n):
            t = j / n
            out.append(.5 * (2 * p[i] + (p[i + 1] - p[i - 1]) * t + (2 * p[i - 1] - 5 * p[i] + 4 * p[i + 1] - p[i + 2]) * t * t
                             + (3 * p[i] - p[i - 1] - 3 * p[i + 1] + p[i + 2]) * t ** 3))
    return out + [p[-2]]


def tube(pts, r, color, n=8, curve=True, step=.055, **k):  # r: a number or one per point (straight pieces)
    pts = smooth_path(pts, step) if curve else [Vector(p) for p in pts]
    rs = r if isinstance(r, (list, tuple)) else [r] * len(pts)
    bm = bmesh.new()
    rows = []
    side = None
    for i, p in enumerate(pts):
        d = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        side = (side - d * side.dot(d)).normalized() if side else d.orthogonal().normalized()
        up = d.cross(side)
        rows.append([bm.verts.new(p + (side * math.cos(a) + up * math.sin(a)) * rs[i]) for a in [2 * math.pi * j / n for j in range(n)]])
    for a, b in zip(rows, rows[1:]):
        for j in range(n):
            bm.faces.new((a[j], a[(j + 1) % n], b[(j + 1) % n], b[j]))
    bm.faces.new(rows[0])
    bm.faces.new(rows[-1])
    return add(bm, color, **k)


def bolts(pts, normal, r=.011, color=STEEL):
    q = Vector(normal).to_track_quat('Z', 'Y').to_matrix().to_4x4()
    for p in pts:
        cyl(at(*p) @ q, r, .012, color, r2=r * .7, n=6, gloss=.5)


def text(m, s, size, color, emit=.6):
    cu = bpy.data.curves.new("t", 'FONT')
    cu.body, cu.size, cu.align_x, cu.align_y, cu.resolution_u = s, size, 'CENTER', 'CENTER', 1
    ob = bpy.data.objects.new("t", cu)
    scene.collection.objects.link(ob)
    bpy.context.view_layer.update()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.transform(m)
    bpy.data.objects.remove(ob)
    add(bm, color, emit=emit, cell=9)


# A round instrument facing +z of `m`; the needle turns from +135 to -135 degrees (counterclockwise is +).
def gauge(m, r, name, title, labels, color=WHITE, warn=None):
    M.body()
    lathe(m, [(r * .98, -.03), (r * 1.18, -.03), (r * 1.18, .012), (r * 1.08, .022), (r * .98, .012), (r * .98, -.03)], STEEL, 32, gloss=.6, smooth=30)
    cyl(m @ at(0, 0, -.012), r, .01, (.012, .012, .014), n=32, gloss=.1)
    for i in range(21):
        a = math.radians(135 - 270 * i / 20 + 90)
        big = i % 5 == 0
        l = r * (.2 if big else .1)
        c = warn[1] if warn and warn[0](i / 20) else color
        box(m @ at(math.cos(a) * (r * .94 - l / 2), math.sin(a) * (r * .94 - l / 2), -.005, turn(rz=math.degrees(a))), (l, r * (.045 if big else .025), .002), c, bevel=0, emit=.7)
    for i, s in enumerate(labels):
        a = math.radians(135 - 270 * i / (len(labels) - 1) + 90)
        text(m @ at(math.cos(a) * r * .58, math.sin(a) * r * .58, -.004), s, r * .23, color)
    text(m @ at(0, -r * .62, -.004), title, r * .17, color)
    M.part(name, m)
    box(at(0, r * .33, .003), (r * .055, r * .95, .004), (.95, .25, .08), bevel=0, emit=.8)
    cyl(at(0, 0, .004), r * .13, .012, DARK, n=16, gloss=.5)
    M.body()


def seat(x, y, z, color=SEAT, back=.92, width=.5):  # y: front of the back rest, z: top of the cushion
    box(at(x, y + .2, z - .19), (width * .8, .42, .16), DARK, gloss=.3)
    for i in range(5):  # rolls across the cushion
        tube([(x - width / 2 + .02, y + .02 + .1 * i, z - .05), (x, y + .02 + .1 * i, z - .065), (x + width / 2 - .02, y + .02 + .1 * i, z - .05)], .064, color, n=10, gloss=.25)
    box(at(x, y + .22, z - .085), (width - .02, .5, .07), color, bevel=.03, gloss=.25)
    lean = at(x, y - .05, z - .02, turn(rx=-9))
    lean = Matrix.Translation((x, y - .06, z - .02)) @ Matrix.Rotation(math.radians(9), 4, 'X')
    box(lean @ at(0, -.03, back / 2), (width - .02, .07, back - .06), color, bevel=.03, gloss=.25)
    for i in range(7):
        h = .06 + i * (back - .12) / 6
        w = width / 2 - .03 - .012 * max(0, i - 3)
        tube([lean @ Vector((-w, .012, h)), lean @ Vector((0, .0, h)), lean @ Vector((w, .012, h))], .063, color, n=10, gloss=.25)
    for s in (-1, 1):
        tube([lean @ Vector((s * (width / 2 + .01), -.06, .02)), lean @ Vector((s * (width / 2 + .01), -.06, back)), lean @ Vector((s * (width / 2 - .1), -.06, back + .07)), lean @ Vector((0, -.06, back + .07))], .018, DARK, gloss=.4)


# ---------------------------------------------------------------------------------------------------------------- jeep
WHEEL = (-.62, .30, 1.50)      # the steering wheel's center
WHEEL_R = .205
RAKE = 32                      # degrees its face looks upwards


def jeep():
    global M
    M = Model("jeep", (1.0, .97, .90), .5)
    W = 1.225
    # floor, transmission tunnel, firewall
    box(at(0, -.4, .70), (2 * W, 2.4, .05), OLIVE_D)
    for s in (-1, 1):
        for i in range(9):
            box(at(s * .74, -1.3 + .2 * i, .73), (.78, .03, .018), DARK, bevel=.004)
    extrude([(-1.55, .72), (-1.55, 1.30), (.05, 1.30), (.42, 1.36), (.62, 1.40), (.80, .72)], -.27, .27, OLIVE, bevel=.03, gloss=.3)
    extrude([(-1.45, 1.29), (-1.45, 1.335), (-.02, 1.335), (.02, 1.29)], -.22, .22, VINYL, bevel=.012, gloss=.35)
    extrude([(.62, .72), (.72, .95), (.74, 1.45), (.80, 1.45), (.80, .72)], -W, W, OLIVE_D, bevel=.01)
    # dashboard, from the windscreen to its edge above the knees
    extrude([(.72, 1.665), (.50, 1.655), (.462, 1.635), (.45, 1.60), (.50, 1.37), (.56, 1.34), (.72, 1.34)], -W, W, OLIVE, bevel=.012, gloss=.3)
    extrude([(.535, 1.655), (.455, 1.648), (.432, 1.625), (.437, 1.595), (.47, 1.59), (.5, 1.64)], -W, W, VINYL, bevel=.008, seg=3, gloss=.35)
    # instruments: a panel with a hood in front of the driver
    tilt = turn(rx=90 - 22)    # faces the driver, a little upwards
    face = at(-.62, .452, 1.50, tilt)
    box(face @ at(0, .0, -.03), (.52, .24, .06), DARK, bevel=.012, gloss=.3)
    lathe(at(-.62, .43, 1.50, turn(rx=90)) @ Matrix.Diagonal((1.55, 1.0, 1, 1)), [(.165, -.10), (.185, -.10), (.185, .05), (.178, .06), (.165, .05), (.165, -.10)], VINYL, 24, a0=12, a1=168, gloss=.3)
    gauge(face @ at(-.125, .01, .012), .088, "speed", "KM/H", ["0", "40", "80", "120", "160"])
    gauge(face @ at(.125, .01, .012), .088, "health", "HEALTH", ["0", "50", "100", "150", "200"], warn=(lambda t: t < .13, RED))
    for i, c in enumerate((GREEN, AMBER, RED)):
        cyl(face @ at(0, .055 - .04 * i, .004), .011, .014, c, n=12, emit=.5)
    # switches in the middle, a handle and a cover for the passenger
    mid = at(0, .47, 1.50, turn(rx=90 - 12))
    box(mid @ at(0, 0, 0), (.50, .20, .03), DARK, bevel=.008, gloss=.3)
    for i in range(5):
        p = mid @ at(-.19 + .095 * i, .035, .015)
        cyl(p, .016, .014, STEEL, n=12, gloss=.6)
        tube([p @ Vector((0, 0, 0)), p @ Vector((0, .014 * (1 if i % 2 else -1), .035))], .006, STEEL, n=8, curve=False, gloss=.7)
        cyl(mid @ at(-.19 + .095 * i, -.035, .018), .013, .012, (RED, AMBER, GREEN, AMBER, DARK)[i], n=12, emit=(.0, .4, .5, 0, 0)[i])
    box(at(.72, .465, 1.485, turn(rx=-12)), (.62, .03, .17), OLIVE_D, bevel=.01, gloss=.3)
    tube([(.46, .47, 1.53), (.47, .40, 1.53), (.52, .385, 1.53), (.92, .385, 1.53), (.97, .40, 1.53), (.98, .47, 1.53)], .015, STEEL, gloss=.5)
    bolts([(x, .448 + .0, 1.565) for x in (.44, 1.0)], (0, -1, .2))
    # gear lever, hand brake, radio on the tunnel
    lathe(at(.0, .16, 1.33), [(.09, 0), (.085, .02), (.06, .03), (.064, .05), (.045, .06), (.048, .08), (.03, .09), (.018, .10)], VINYL, 20, gloss=.3)
    tube([(.0, .16, 1.40), (-.01, .15, 1.52), (-.03, .12, 1.66)], .012, STEEL, gloss=.7)
    ball(at(-.03, .12, 1.69), .034, VINYL, gloss=.6)
    tube([(-.17, -.32, 1.33), (-.17, -.22, 1.37), (-.17, -.02, 1.46)], .014, STEEL, gloss=.5)
    tube([(-.17, -.10, 1.424), (-.17, .0, 1.468)], .023, VINYL, n=12, curve=False)
    box(at(.02, -.60, 1.45), (.36, .42, .22), OLIVE_D, bevel=.012, gloss=.3)
    for i in range(6):
        box(at(-.09 + .035 * i, -.388, 1.47), (.014, .006, .12), DARK, bevel=0)
    cyl(at(.13, -.385, 1.49, turn(rx=90)), .03, .02, STEEL, n=16, gloss=.6)
    cyl(at(.13, -.385, 1.41, turn(rx=90)), .018, .02, RED, n=12, emit=.4)
    tube([(.17, -.72, 1.56), (.18, -.80, 1.9), (.20, -.9, 2.18)], .006, DARK, n=6)
    # windscreen: two panes in a heavy frame
    lean = lambda x, z: (x, .70 - (z - 1.69) * .145, z)
    def bar(a, b, w, d, color=OLIVE):
        a, b = Vector(a), Vector(b)
        q = (b - a).to_track_quat('X', 'Z').to_matrix().to_4x4()
        box(Matrix.Translation((a + b) / 2) @ q, ((b - a).length + w * .5, d, w), color, bevel=.012, gloss=.3)
    bar(lean(-W + .02, 1.70), lean(W - .02, 1.70), .07, .07)
    bar(lean(-W + .04, 2.235), lean(W - .04, 2.235), .08, .08)
    bar(lean(0, 1.70), lean(0, 2.23), .055, .05)
    for s in (-1, 1):
        bar(lean(s * (W - .02), 1.68), lean(s * (W - .045), 2.25), .085, .085)
        for x0, x1 in ((.055, 1.145),):
            for a, b in (((s * x0, 1.745), (s * x1, 1.745)), ((s * x0, 2.185), (s * x1, 2.185)), ((s * x0, 1.745), (s * x0, 2.185)), ((s * x1, 1.745), (s * x1, 2.185))):
                bar(lean(*a), lean(*b), .022, .05, VINYL)
        p = lean(s * .35, 1.735)
        tube([(p[0], p[1] + .045, p[2]), (p[0] + .16, p[1] + .03, p[2] + .13), (p[0] + .34, p[1] + .005, p[2] + .24)], .006, DARK, n=6)
        # sun visor, folded up
        box(at(s * .62, .545, 2.205, turn(rx=14)), (.72, .22, .022), VINYL, bevel=.009, gloss=.25)
    # doors
    for s in (-1, 1):
        X = s * (W + .005)
        box(at(X - s * .01, .70, 1.2), (.06, .18, 1.0), OLIVE_D, bevel=.01)          # between door and dashboard
        for y0, y1 in ((-.60, .64), (-1.42, -.70)):
            c, l = (y0 + y1) / 2, y1 - y0
            box(at(X, c, 1.215), (.05, l, 1.0), OLIVE, bevel=.012, gloss=.3)
            box(at(X - s * .03, c, 1.22), (.02, l - .16, .74), OLIVE_D, bevel=.008, gloss=.3)
            if l > 1:
                for a, b in (((y0 + .12, .90), (y1 - .12, 1.40)), ((y0 + .12, 1.40), (y1 - .12, .90))):
                    d = Vector((0, b[0] - a[0], b[1] - a[1]))
                    box(at(X - s * .045, c, 1.15) @ Vector((0, d.y, d.z)).to_track_quat('Y', 'Z').to_matrix().to_4x4(), (.02, d.length, .05), OLIVE, bevel=.006)
                box(at(X - s * .075, -.12, 1.50), (.10, .46, .045), VINYL, bevel=.018, gloss=.35)      # arm rest
                tube([(X - s * .04, .30, 1.52), (X - s * .085, .30, 1.52), (X - s * .085, .42, 1.50), (X - s * .04, .42, 1.50)], .011, STEEL, gloss=.6, step=.015)
                cyl(at(X - s * .055, .16, 1.36, turn(ry=90)), .028, .03, STEEL, n=16, gloss=.6)        # window crank
                tube([(X - s * .075, .16, 1.36), (X - s * .08, .22, 1.30)], .010, STEEL, n=8, curve=False, gloss=.6)
                ball(at(X - s * .095, .225, 1.295), .018, VINYL)
            # window frame
            z0, z1 = 1.725, 2.205
            box(at(X - s * .012, c, z0), (.075, l, .05), OLIVE, bevel=.012, gloss=.3)
            box(at(X - s * .035, c, z1 + .025), (.07, l, .12), OLIVE, bevel=.012, gloss=.3)
            for y in (y0 + .02, y1 - .02):
                box(at(X - s * .022, y, (z0 + z1) / 2, turn(ry=-s * 2)), (.06, .055, z1 - z0), OLIVE, bevel=.012, gloss=.3)
        box(at(X - s * .02, -.65, 1.48), (.08, .10, 1.56), OLIVE, bevel=.015, gloss=.3)                  # pillar
        box(at(X - s * .02, -1.50, 1.48), (.08, .16, 1.56), OLIVE, bevel=.015, gloss=.3)
        bolts([(X - s * .062, -.65, z) for z in (1.0, 1.3, 1.6, 1.9, 2.1)], (-s, 0, 0))
    # roof
    for s in (-1, 1):
        box(at(s * (W - .02), -.45, 2.262), (.08, 2.25, .05), OLIVE_D, bevel=.01)
    box(at(0, -.45, 2.285), (2 * W + .02, 2.25, .03), OLIVE_D, gloss=.25)
    for y in (.30, -.22, -.72, -1.25):
        box(at(0, y, 2.255), (2 * W - .06, .07, .035), OLIVE, bevel=.01, gloss=.3)
    for s in (-1, 1):
        box(at(s * .62, -.45, 2.262), (.05, 2.1, .02), OLIVE, bevel=.006, gloss=.3)
        tube([(s * 1.08, .02, 2.25), (s * 1.08, .0, 2.17), (s * 1.08, -.22, 2.17), (s * 1.08, -.24, 2.25)], .012, VINYL, step=.02)
    torus(at(0, -.47, 2.25), .33, .025, OLIVE, n=40, gloss=.3)
    cyl(at(0, -.47, 2.262), .32, .02, OLIVE_D, n=40)
    box(at(0, .12, 2.243), (.18, .10, .03), WHITE, bevel=.01, emit=.35)
    # rear wall
    box(at(0, -1.60, 1.50), (2 * W, .05, 1.60), OLIVE_D, gloss=.25)
    for x in (-.9, -.45, 0, .45, .9):
        box(at(x, -1.565, 1.50), (.05, .03, 1.5), OLIVE, bevel=.008, gloss=.3)
    box(at(.68, -1.47, 1.62), (.34, .16, .26), (.55, .52, .42), bevel=.02, gloss=.3)
    box(at(.68, -1.385, 1.62), (.05, .01, .15), RED, bevel=0)
    box(at(.68, -1.385, 1.62), (.15, .01, .05), RED, bevel=0)
    for z in (1.05, 1.2):
        box(at(-.70, -1.45, z), (.55, .2, .12), (.20, .17, .09), bevel=.015)
    for s in (-1, 1):
        seat(s * .62, -.40, 1.13)
        box(at(s * .62, -.16, .83), (.46, .5, .2), OLIVE_D, bevel=.012)
    # steering column and wheel
    pivot = at(*WHEEL, turn(rx=90 - RAKE))        # +z: towards the driver
    tube([pivot @ Vector((0, 0, -.045)), pivot @ Vector((0, 0, -.42))], .036, VINYL, n=16, curve=False, gloss=.35)
    lathe(pivot, [(.036, -.13), (.056, -.13), (.06, -.10), (.06, -.055), (.05, -.045), (.03, -.045)], DARK, 24, gloss=.4)
    tube([pivot @ Vector((-.05, 0, -.085)), pivot @ Vector((-.13, .012, -.075)), pivot @ Vector((-.17, .012, -.06))], .008, VINYL, n=8, gloss=.4)
    tube([pivot @ Vector((.05, 0, -.085)), pivot @ Vector((.12, .012, -.075)), pivot @ Vector((.16, .012, -.06))], .008, VINYL, n=8, gloss=.4)
    M.part("wheel", pivot)
    k = 16
    prof = [(WHEEL_R + .0185 * math.cos(2 * math.pi * i / k), .0205 * math.sin(2 * math.pi * i / k)) for i in range(k + 1)]
    lathe(Matrix(), prof, LEATHER, 72, gloss=.45, cell=.05)
    for i in range(24):                            # finger grooves on the back
        a = 2 * math.pi * (i + .5) / 24
        ball(at(math.cos(a) * WHEEL_R, math.sin(a) * WHEEL_R, -.012), .0125, LEATHER, n=8, gloss=.45)
    tri = at(0, WHEEL_R, 0)
    box(tri, (.022, .039, .044), (.80, .62, .10), bevel=.008, seg=3, gloss=.4)  # the top
    for a in (0, 180, 270):
        r = turn(rz=a)
        extrude([(-.021, .0), (-.014, .008), (.014, .008), (.021, .0), (.014, -.008), (-.014, -.008)], .035, WHEEL_R - .004, STEEL, m=r @ at(0, 0, -.004) @ Matrix.Shear('XY', 4, (0, 0)), bevel=.002, gloss=.65)
        for d in (.085, .12, .155):
            cyl(r @ at(d, 0, -.004), .0085, .0185, DARK, n=14)
    lathe(Matrix(), [(0, .022), (.028, .021), (.044, .014), (.054, .0), (.054, -.03), (.03, -.05), (0, -.05)], VINYL, 32, gloss=.4)
    lathe(Matrix(), [(.030, .0215), (.034, .0225), (.037, .0195)], STEEL, 32, gloss=.7)
    for i in range(6):
        a = math.radians(60 * i)
        cyl(at(math.cos(a) * .045, math.sin(a) * .045, .012), .0045, .006, STEEL, n=6, gloss=.7)
    # pedals
    for name, x, w, h in (("gas", -.42, .085, .19), ("brake", -.60, .13, .10), ("clutch", -.80, .13, .10)):
        M.part(name, at(x, .66, 1.24))
        tube([(0, 0, 0), (0, -.03, -.14), (0, -.075, -.27)], .012, STEEL, n=8, gloss=.5)
        pad = at(0, -.09, -.30, turn(rx=-28))
        box(pad, (w, .018, h), DARK, bevel=.006, gloss=.4)
        for i in range(4):
            box(pad @ at(0, -.011, -h * .33 + h * .22 * i), (w * .85, .006, h * .08), VINYL, bevel=0)
    M.body()
    return M


# ----------------------------------------------------------------------------------------------------------- submarine
STICK = (0, .37, -.86)         # where the control stick turns
STICK_L = .42                  # from there to the middle of the hand
THROTTLE = (-.60, .16, -.62)


def ring(half_w, top, bottom, n=48, p=2.6):  # cross-section: a rounded barrel
    out = []
    c, h = (top + bottom) / 2, (top - bottom) / 2
    for i in range(n):
        a = 2 * math.pi * i / n
        x, z = math.cos(a), math.sin(a)
        r = (abs(x) ** p + abs(z) ** p) ** (-1 / p)
        out.append((x * r * half_w, c + z * r * h))
    return out


def loft(rows, color, **k):  # rows: (y, ring)
    bm = bmesh.new()
    v = [[bm.verts.new((x, y, z)) for x, z in r] for y, r in rows]
    n = len(v[0])
    for a, b in zip(v, v[1:]):
        for i in range(n):
            bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
    return add(bm, color, **k)


def hull_with_portholes(color):
    bm = bmesh.new()
    R = .24
    n, ys = 72, [.60 - .06 * i for i in range(27)]
    r = ring(1.02, 1.05, -1.32, n)
    v = [[bm.verts.new((x, y, z)) for x, z in r] for y in ys]
    for a, b in zip(v, v[1:]):
        for i in range(n):
            q = (a[i], a[(i + 1) % n], b[(i + 1) % n], b[i])
            c = sum((w.co for w in q), Vector()) / 4
            if abs(c.x) > .8 and math.hypot(c.y + .02, c.z - .12) < R:
                continue
            bm.faces.new(q)
    # the hole's edge becomes round
    for e in [e for e in bm.edges if len(e.link_faces) == 1]:
        for w in e.verts:
            if abs(w.co.x) > .8 and -.6 < w.co.y < .5:
                d = math.hypot(w.co.y + .02, w.co.z - .12)
                w.co.y, w.co.z = -.02 + (w.co.y + .02) * (R + .02) / d, .12 + (w.co.z - .12) * (R + .02) / d
    bmesh.ops.delete(bm, geom=[w for w in bm.verts if not w.link_faces], context='VERTS')
    return add(bm, color, gloss=.3, cell=9, smooth=60)


def submarine():
    global M
    M = Model("submarine", (.62, .88, .92), .5)
    hull_with_portholes(TEAL)
    # frames around the hull; the front one carries the collar that leads to the game's glass dome
    def frame(y, w, d, color, k=1.):
        a, b = ring(1.03, 1.06, -1.33), ring(1.03 - d, 1.06 - d, -1.33 + d)
        loft([(y - w / 2, a), (y - w / 2, b), (y + w / 2, b), (y + w / 2, a)], color, bevel=0, gloss=.4)
        r = ring(1.03 - d, 1.06 - d, -1.33 + d, 40)
        for x, z in r[::2]:
            ball(at(x, y, z), .015, BRONZE_D, n=6, gloss=.5)
    for y in (.24, -.36, -.90):
        frame(y, .085, .055, BRONZE)
    a, b = ring(1.10, 1.13, -1.33), ring(.955, .985, -1.25)
    loft([(.56, a), (.54, b), (.66, b), (.70, a)], BRONZE, gloss=.45, smooth=30)
    for x, z in ring(.985, 1.015, -1.28, 44):
        ball(at(x, .54, z), .016, BRONZE_D, n=6, gloss=.5)
    dome = [(1.475 * math.cos(2 * math.pi * i / 48), .15 + 1.475 * math.sin(2 * math.pi * i / 48)) for i in range(48)]
    loft([(.66, ring(1.04, 1.07, -1.29)), (.95, [((p[0] * .55 + q[0] * .45), (p[1] * .55 + q[1] * .45)) for p, q in zip(ring(1.04, 1.07, -1.29), dome)]), (1.34, dome)], TEAL_D, gloss=.35)
    loft([(1.30, [(x * .955, .15 + (z - .15) * .955) for x, z in dome]), (1.30, [(x * 1.02, .15 + (z - .15) * 1.02) for x, z in dome]), (1.40, [(x * 1.02, .15 + (z - .15) * 1.02) for x, z in dome]), (1.40, [(x * .97, .15 + (z - .15) * .97) for x, z in dome]), (1.30, [(x * .955, .15 + (z - .15) * .955) for x, z in dome])], BRONZE, gloss=.45, smooth=30)
    # floor with a grating, side benches
    box(at(0, .1, -1.24), (1.5, 2.1, .05), TEAL_D)
    for i in range(15):
        box(at(0, -.75 + .105 * i, -1.205), (1.2, .035, .025), BRONZE_D, bevel=.004)
    for s in (-1, 1):
        extrude([(-.95, -1.25), (-.95, -.78), (.40, -.78), (.52, -.86), (.52, -1.25)], s * .68, s * .99, TEAL, bevel=.02, gloss=.3)
        extrude([(-.9, -.785), (-.9, -.762), (.38, -.762), (.40, -.785)], s * .70, s * .97, BRONZE, bevel=.006, gloss=.4)
        for y in (-.7, -.3, .1):
            box(at(s * .675, y, -1.0), (.02, .30, .32), BRONZE_D, bevel=.008, gloss=.35)
            bolts([(s * .662, y + dy, -1.0 + dz) for dy in (-.12, .12) for dz in (-.13, .13)], (-s, 0, 0), r=.009, color=BRONZE)
        # porthole
        c = at(s * .995, -.02, .12, turn(ry=90))
        lathe(c, [(.235, -.05), (.33, -.05), (.33, .0), (.30, .035), (.25, .035), (.235, .0), (.235, -.05)] if s < 0 else [(.235, .05), (.33, .05), (.33, .0), (.30, -.035), (.25, -.035), (.235, .0), (.235, .05)], BRONZE, 40, gloss=.5, smooth=30)
        for i in range(10):
            a = 2 * math.pi * i / 10
            ball(c @ at(.292 * math.cos(a), .292 * math.sin(a), .03 * -s), .016, STEEL, n=8, gloss=.6)
        # pipes, valve, lamp
        for j, (r, col) in enumerate(((.028, BRONZE), (.02, STEEL), (.02, BRONZE_D))):
            z = .62 + .075 * j
            x = .93 - .06 * j
            tube([(s * x, .50, z), (s * x, -.2, z), (s * x, -.95, z)], r, col, n=10, gloss=.55)
            for y in (.24, -.36):
                torus(at(s * x, y, z, turn(rx=90)), r + .004, .008, STEEL, n=14, k=6, gloss=.5)
        tube([(s * .93, -.55, .62), (s * .93, -.55, .3), (s * .95, -.55, -.75)], .024, BRONZE, gloss=.55)
        v = at(s * .885, -.55, .12, turn(ry=90))
        torus(v, .075, .011, RED, n=24, k=8, gloss=.4)
        for a in (0, 60, 120):
            box(v @ turn(rz=a), (.14, .012, .010), RED, bevel=0)
        cyl(v @ at(0, 0, .02 * s), .018, .07, STEEL, n=12)
        lathe(at(s * .60, .18, .985), [(.0, -.085), (.04, -.08), (.06, -.05), (.062, -.01)], GLOW, 20, emit=.75)
        torus(at(s * .60, .18, .965), .064, .012, BRONZE, n=24, k=8, gloss=.5)
        for a in (0, 90):
            tube([(s * .60 + .07 * math.cos(math.radians(a)), .18 + .07 * math.sin(math.radians(a)), .97), (s * .60, .18, .885), (s * .60 - .07 * math.cos(math.radians(a)), .18 - .07 * math.sin(math.radians(a)), .97)], .005, BRONZE_D, n=6)
    # rear wall with a hatch
    r = ring(1.02, 1.05, -1.32)
    loft([(-.96, r), (-.99, [(x * .55, -.13 + (z + .13) * .55) for x, z in r]), (-1.0, [(x * .01, -.13 + (z + .13) * .01) for x, z in r])], TEAL, gloss=.3)
    h = at(0, -.96, -.05, turn(rx=90))
    lathe(h, [(.0, .055), (.30, .05), (.44, .02), (.50, .02), (.52, .05), (.57, .05), (.59, .0)], BRONZE, 40, gloss=.4, smooth=30)
    torus(h @ at(0, 0, .13), .17, .017, RED, n=32, k=10, gloss=.45)
    for a in (0, 60, 120):
        box(h @ at(0, 0, .13, turn(rz=a)), (.33, .022, .014), RED, bevel=.004)
    cyl(h @ at(0, 0, .09), .035, .10, STEEL, n=16, gloss=.6)
    for i in range(12):
        a = 2 * math.pi * i / 12
        ball(h @ at(.545 * math.cos(a), .545 * math.sin(a), .05), .02, BRONZE_D, n=8, gloss=.5)
    # the console under the game's own instrument panels, and what closes the gaps between them
    extrude([(.70, -.735), (1.10, -.50), (1.35, -.50), (1.35, -1.26), (.78, -1.26)], -.96, .96, TEAL_D, bevel=.015, gloss=.3)
    extrude([(.60, -.70), (.62, -.735), (.72, -.715), (.70, -.68)], -.39, .39, BRONZE, bevel=.008, gloss=.45)
    for s in (-1, 1):
        tube([(s * .395, .60, -.70), (s * .395, .85, -.56), (s * .395, 1.10, -.44)], .020, BRONZE, gloss=.45)
        extrude([(.24, -.70), (.50, -.70), (1.10, -.50), (1.10, -1.26), (.62, -1.26)], s * .45, s * .96, TEAL_D, bevel=.015, gloss=.3)
    seat(0, -.30, -.80, back=1.0, width=.54, color=(.16, .075, .035))
    cyl(at(0, -.08, -1.08), .10, .34, STEEL, n=20, gloss=.5)
    # control stick
    base = at(*STICK)
    box(at(0, .36, -1.07), (.26, .30, .32), TEAL, bevel=.03, seg=3, gloss=.35)
    box(at(0, .36, -.905), (.29, .33, .03), BRONZE, bevel=.01, gloss=.45)
    bolts([(x, .36 + y, -.888) for x in (-.12, .12) for y in (-.14, .14)], (0, 0, 1), r=.012)
    lathe(base, [(.115, -.028), (.112, -.010), (.095, .0), (.099, .014), (.080, .024), (.084, .038), (.066, .048), (.069, .06), (.050, .070), (.052, .082), (.030, .094)], VINYL, 28, gloss=.3)
    lathe(base, [(.118, -.03), (.13, -.03), (.13, -.012), (.115, -.008)], STEEL, 28, gloss=.6)
    M.part("stick", base)
    tube([(0, 0, .05), (0, 0, .2), (0, 0, STICK_L - .11)], .017, STEEL, n=14, gloss=.65)
    G = lambda x, y, z: Vector((x, y, STICK_L + z))
    rs = [(-.112, .030), (-.105, .036), (-.09, .037), (-.07, .031), (-.045, .029), (-.02, .031), (.01, .029), (.04, .030), (.065, .034), (.085, .034), (.10, .028), (.106, .014)]
    bm = bmesh.new()
    rows = []
    for i, (z, r) in enumerate(rs):
        lean_y = -.10 * (z + .02) + (.012 if z > .05 else 0)
        rows.append([bm.verts.new(G(r * .86 * math.cos(a), lean_y + r * (1.12 if math.sin(a) > 0 else 1.0) * math.sin(a), z)) for a in [2 * math.pi * j / 20 for j in range(20)]])
    for a, b in zip(rows, rows[1:]):
        for j in range(20):
            bm.faces.new((a[j], a[(j + 1) % 20], b[(j + 1) % 20], b[j]))
    bm.faces.new(rows[0]); bm.faces.new(rows[-1])
    add(bm, VINYL, gloss=.45, smooth=60, cell=.05)
    lathe(at(0, .01, STICK_L - .118), [(.0, 0), (.044, 0), (.05, .006), (.044, .014), (.03, .014)], BRONZE, 24, gloss=.5)
    tube([G(0, .035, .055), G(0, .056, .035), G(0, .050, .012), G(0, .032, .004)], .008, RED, n=8, step=.01, gloss=.5)  # trigger
    cyl(at(0, -.012, STICK_L + .112), .012, .016, STEEL, n=14, gloss=.6)
    cyl(at(0, -.012, STICK_L + .122), .017, .008, DARK, n=16, gloss=.5)
    cyl(at(-.018, -.030, STICK_L + .096, turn(rx=60)), .009, .02, RED, n=12, emit=.25)
    cyl(at(.018, -.030, STICK_L + .096, turn(rx=60)), .009, .02, AMBER, n=12, emit=.25)
    M.body()
    # throttle: a lever in a slotted quadrant at the driver's left
    t = at(*THROTTLE)
    extrude([(-.21, -.18), (-.19, -.03)] + [(.19 * math.sin(math.radians(a)), .03 + .06 * math.cos(math.radians(a))) for a in range(-60, 61, 15)] + [(.19, -.03), (.21, -.18)], -.075, .075, TEAL, m=t, bevel=.01, gloss=.35)
    box(t @ at(0, 0, .083), (.03, .27, .02), (.01, .01, .01), bevel=0)
    for i in range(9):
        a = math.radians(-44 + 11 * i)
        box(t @ at(.05, .20 * math.sin(a), .035 + .06 * math.cos(a), turn(rx=-math.degrees(a) * .3)), (.03, .007, .006), WHITE if i != 4 else AMBER, bevel=0, emit=.5)
    M.part("throttle", t)
    tube([(0, 0, .04), (0, 0, .15), (0, 0, .235)], .011, STEEL, n=12, gloss=.65)
    tube([(-.065, 0, .25), (.065, 0, .25)], .024, RED, n=16, curve=False, gloss=.5)
    for s in (-1, 1):
        ball(at(s * .065, 0, .25), .0245, RED, n=14, gloss=.5)
    M.body()
    return M


# --------------------------------------------------------------------------------------------------------------- hands
# The right hand in OpenXR's grip space: the middle of what the fist holds is the origin, +x the back of the hand, -z the
# thumb's side, +y from the knuckles to the wrist. (Below, y counts from the wrist to the knuckles: `grip` turns it.)
def hand(name, curl, spread, thumb):
    global M
    M = Model(name, (1, 1, 1), .06)
    k = 1.2
    grip = lambda x, y, z: Vector((x + .002, -z, .012 - y)) * k    # -> this file's axes
    chains = []
    # palm: from the wrist to the knuckles, behind the tube the fingers make
    knuckles = []
    for i, z in enumerate((-.034, -.012, .010, .031)):   # index ... little finger
        y = (.030, .034, .031, .023)[i]
        knuckles.append((.030, y, z))
    caps = []
    def cap(a, b, ra, rb):
        caps.append((Vector(a), Vector(b), ra, rb))
    for kn in knuckles:
        cap((.026, -.055, kn[2] * .72), kn, .0165, .0125)
    cap((.020, -.045, -.018), (.022, .0, -.030), .018, .015)
    cap((.018, -.048, .018), (.022, .005, .024), .017, .014)
    cap((.026, -.055, 0), (.028, -.115, 0), .0245, .026)          # wrist
    cap((.026, -.060, -.010), (.028, -.115, -.008), .022, .0235)
    cap((.026, -.060, .010), (.028, -.115, .008), .022, .0235)
    tips = []
    for i, kn in enumerate(knuckles):
        l = [(.040, .025, .021), (.044, .028, .022), (.041, .026, .021), (.033, .020, .019)][i]
        r = (.0105, .0108, .0102, .0092)[i]
        a = 90.                                         # direction in the x-y plane, degrees: +y
        p = Vector(kn)
        for j in range(3):
            a += curl[j]
            d = Vector((math.cos(math.radians(a)), math.sin(math.radians(a)), spread * (i - 1.5) * .10))
            q = p + d * l[j]
            cap(p, q, r * (1.08 - .06 * j), r * (1.02 - .06 * j))
            tips.append((j, p, q))
            p = q
    t = [Vector(p) for p in thumb]
    for j in range(3):
        cap(t[j], t[j + 1], (.0175, .0135, .0118)[j], (.0135, .012, .0105)[j])
    # union of the capsules, smoothed into one skin
    bm = bmesh.new()
    for a, b, ra, rb in caps:
        n = 6
        for i in range(n + 1):
            f = i / n
            bmesh.ops.create_icosphere(bm, subdivisions=2, radius=(ra + (rb - ra) * f) * k, matrix=Matrix.Translation(grip(*(a + (b - a) * f))))
    me = bpy.data.meshes.new("hand")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("hand", me)
    scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    m = ob.modifiers.new("r", 'REMESH')
    m.mode, m.voxel_size = 'VOXEL', .0028
    m = ob.modifiers.new("s", 'SMOOTH')
    m.factor, m.iterations = .5, 7
    m = ob.modifiers.new("d", 'DECIMATE')
    m.ratio = .24
    bpy.context.view_layer.update()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(ob)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    # the glove leaves the last two joints of the fingers free
    bare = [(grip(*(p + (q - p) * (.35 if j == 1 else 0))), grip(*q), j) for j, p, q in tips if j >= 1] + [(grip(*(t[1] + (t[2] - t[1]) * .7)), grip(*t[3]), 1)]
    def color(c):
        w = 0
        for a, b, j in bare:
            f = (c - a).dot(b - a) / (b - a).length_squared
            if (a + (b - a) * max(0, min(f, 1)) - c).length < .0145 * k:
                w = max(w, min(1, max(0, .5 + (f if j == 1 else 1) * (b - a).length / (.0022 * k))))
        return tuple(round(l + (s - l) * w, 3) for l, s in zip(LEATHER, SKIN))
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    M.cur.items.append((me, color, .35, 0.))
    # cuff and strap
    lathe(Matrix.Translation(grip(.027, -.102, 0)) @ Matrix.Rotation(0, 4, 'X') @ Matrix.Diagonal((1.0, 1.28, 1, 1)), [(.027 * k, -.016 * k), (.0325 * k, -.018 * k), (.034 * k, 0), (.0315 * k, .017 * k), (.026 * k, .016 * k)], DARK, 28, gloss=.4)
    box(Matrix.Translation(grip(.0605, -.102, 0)), (.006, .032, .022), STEEL, bevel=.002, gloss=.7)
    return M


# ---------------------------------------------------------------------------------------------------------------- bake
def bake(models):
    verts, idx, parts, table = [], [], [], []
    rays = []
    n = RAYS
    for i in range(n):  # cosine-weighted directions
        u, v = (i + .5) / n, (i * .6180339887) % 1
        r = math.sqrt(u)
        rays.append((r * math.cos(2 * math.pi * v), r * math.sin(2 * math.pi * v), math.sqrt(1 - u)))
    for mo in models:
        P, F = [], []
        for pt in mo.parts:
            for me, *_ in pt.items:
                b = len(P)
                P += [pt.pivot @ v.co for v in me.vertices]
                F += [[b + i for i in p.vertices] for p in me.polygons]
        tree = BVHTree.FromPolygons(P, F)
        first = len(parts)
        hands = mo.name.startswith("hand")
        for pt in mo.parts:
            start = len(idx)
            rot = pt.pivot.to_3x3()
            for me, color, gloss, emit in pt.items:
                seen = {}
                normals = me.corner_normals
                for poly in me.polygons:
                    for li in poly.loop_indices:
                        vi = me.loops[li].vertex_index
                        col = color(me.vertices[vi].co) if callable(color) else color
                        nn = normals[li].vector
                        key = (vi, round(nn.x * 24), round(nn.y * 24), round(nn.z * 24), col)
                        if key in seen:
                            idx.append(seen[key])
                            continue
                        p, w = pt.pivot @ me.vertices[vi].co, (rot @ nn).normalized()
                        light = 1.
                        if not emit:
                            s = w.orthogonal().normalized()
                            t = w.cross(s)
                            o = p + w * .004
                            amb = sky = 0
                            for a, b, c in rays:
                                d = s * a + t * b + w * c
                                h = tree.ray_cast(o, d, 6.)
                                if h[0] is None:
                                    amb += 1
                                    sky += .35 + .65 * max(0, d.z * .8 + .35)
                                else:
                                    amb += min(1, h[3] / mo.reach)
                            light = (.45 + .55 * amb / n) if hands else (.10 + .42 * amb / n + 1.05 * sky / n)
                        v = me.vertices[vi].co
                        seen[key] = len(verts)
                        idx.append(len(verts))
                        verts.append((v, nn, col, gloss, emit, light))
            parts.append((pt.name, pt.pivot, start, len(idx) - start))
        table.append((mo.name, mo.light, first, len(parts) - first))
        print("model", mo.name, "parts", len(parts) - first, "vertices so far", len(verts), "triangles", len(idx) // 3)
    return verts, idx, parts, table


def write(path, verts, idx, parts, table):
    q = lambda v, k: max(-k, min(k, round(v * k)))
    with open(path, "wb") as f:
        f.write(struct.pack("<4s5I", b"SSCB", 1, len(table), len(parts), len(verts), len(idx)))
        for name, light, first, count in table:
            f.write(struct.pack("<16s3f2I", name.encode(), *light, first, count))
        for name, m, first, count in parts:
            c = [m.col[i] for i in range(4)]
            axes = [c[0], c[2], -c[1], c[3]]             # columns right, up, back, origin; rows right, up, back
            rows = [[a[0] for a in axes], [a[2] for a in axes], [-a[1] for a in axes]]
            f.write(struct.pack("<16s12f2I", name.encode(), *[v for r in rows for v in r], first, count))
        for v, n, col, gloss, emit, light in verts:      # position / 4, normal, gloss (< 0: glows), color, light
            f.write(struct.pack("<4h4b4B", q(v.x / 4, 32767), q(v.z / 4, 32767), q(-v.y / 4, 32767), 32767, q(n.x, 127), q(n.z, 127), q(-n.y, 127),
                                q(-emit if emit else gloss, 127), *[round(255 * max(0, min(1, c)) ** (1 / 2.2)) for c in col], round(255 * max(0, min(1, light / 1.5)))))
        f.write(struct.pack(f"<{len(idx)}I", *idx))
    print("wrote", path)


models = [jeep(), submarine(),
          hand("hand_open", (18, 26, 16), .9, ((.012, -.040, -.026), (-.006, -.012, -.046), (-.016, .016, -.056), (-.022, .038, -.060))),
          hand("hand_grip", (72, 51, 54), .0, ((.012, -.040, -.026), (-.010, -.022, -.043), (-.033, .002, -.044), (-.041, .022, -.034)))]
data = bake(models)
write(OUT, *data)
print({k: v for k, v in sorted(STATS.items(), key=lambda e: -e[1])})
