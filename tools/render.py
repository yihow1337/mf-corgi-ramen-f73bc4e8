#!/usr/bin/env python3
"""Offline renderer for "Corgi Astronaut Slurping Ramen in Zero Gravity".

Pure procedural painting: signed-distance shapes, smooth-union fluff blobs,
relief shading derived from the distance fields, tapered fur strokes and
value-noise clouds.  Rendered at 2048x2048 and downscaled to 1024x1024 with
LANCZOS, which gives the final PNG its soft painterly edges.

Needs Pillow + numpy (development only).  The competition entry itself
(main.py) only copies the PNG this script bakes, so it stays stdlib-only and
byte-identical on every run.

    python3 tools/render.py            # -> entry.png + preview_300.png
"""

import argparse
import os
import sys

import numpy as np
from PIL import Image

# --------------------------------------------------------------------------
# canvas / coordinate helpers.  All geometry is expressed in normalised units
# (0..1 across the canvas, y pointing down) so the scene is resolution free.
# --------------------------------------------------------------------------

S = 2048
PX = 1.0 / S
X = None
Y = None


def init_grid(size):
    global S, PX, X, Y
    S = size
    PX = 1.0 / size
    a = ((np.arange(size, dtype=np.float32) + 0.5) / size)
    X = np.tile(a, (size, 1))
    Y = np.tile(a.reshape(-1, 1), (1, size))


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def C(h, mul=1.0):
    """'#rrggbb' -> linear-light rgb triple (optionally scaled)."""
    h = h.lstrip('#')
    v = np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)
    return (srgb_to_linear(v) * mul).astype(np.float32)


def mix(a, b, t):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return a * (1.0 - t) + b * t


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def aa(sd, soft=1.4):
    """signed distance -> coverage mask (1 inside)."""
    e = soft * PX
    return smoothstep(e, -e, sd).astype(np.float32)


def blur(a, radius_px):
    """separable 3x box blur ~ gaussian, deterministic."""
    r = max(1, int(round(radius_px)))
    out = a.astype(np.float32)
    for _ in range(3):
        out = _box(out, r)
        out = _box(out.T, r).T
    return out


def _box(a, r):
    pad = np.pad(a, ((0, 0), (r + 1, r)), mode='edge')
    cs = np.cumsum(pad, axis=1, dtype=np.float32)
    return (cs[:, 2 * r + 1:] - cs[:, :-(2 * r + 1)]) / float(2 * r + 1)


# ---------------------------------------------------------------- primitives

def _local(cx, cy, rot):
    x = X - cx
    y = Y - cy
    if rot:
        c, s = np.cos(rot), np.sin(rot)
        x, y = c * x + s * y, -s * x + c * y
    return x, y


def sd_circle(cx, cy, r):
    return np.hypot(X - cx, Y - cy) - r


def sd_ellipse(cx, cy, rx, ry, rot=0.0):
    x, y = _local(cx, cy, rot)
    k1 = np.hypot(x / rx, y / ry)
    k2 = np.hypot(x / (rx * rx), y / (ry * ry))
    return (k1 * (k1 - 1.0) / (k2 + 1e-9)).astype(np.float32)


def sd_box(cx, cy, hw, hh, rot=0.0, r=0.0):
    x, y = _local(cx, cy, rot)
    qx = np.abs(x) - (hw - r)
    qy = np.abs(y) - (hh - r)
    outer = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
    inner = np.minimum(np.maximum(qx, qy), 0.0)
    return (outer + inner - r).astype(np.float32)


def sd_segment_field(ax, ay, bx, by, xs, ys):
    pax, pay = xs - ax, ys - ay
    bax, bay = bx - ax, by - ay
    h = np.clip((pax * bax + pay * bay) / (bax * bax + bay * bay + 1e-12), 0.0, 1.0)
    return np.hypot(pax - bax * h, pay - bay * h)


def sd_capsule(ax, ay, bx, by, r):
    return sd_segment_field(ax, ay, bx, by, X, Y) - r


def sd_round_cone(ax, ay, bx, by, r1, r2, xs=None, ys=None):
    """tapered capsule (iq)."""
    xs = X if xs is None else xs
    ys = Y if ys is None else ys
    bax, bay = bx - ax, by - ay
    l2 = bax * bax + bay * bay + 1e-12
    rr = r1 - r2
    a2 = l2 - rr * rr
    il2 = 1.0 / l2
    pax, pay = xs - ax, ys - ay
    y = pax * bax + pay * bay
    z = y - l2
    x2 = (pax * l2 - bax * y) ** 2 + (pay * l2 - bay * y) ** 2
    y2 = y * y * l2
    z2 = z * z * l2
    k = np.sign(rr) * rr * rr * x2
    d = (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - r1
    d = np.where(np.sign(z) * a2 * z2 > k, np.sqrt(x2 + z2) * il2 - r2, d)
    d = np.where(np.sign(y) * a2 * y2 < k, np.sqrt(x2 + y2) * il2 - r1, d)
    return d.astype(np.float32)


def sd_convex(pts, r=0.0):
    """max of half-plane distances; pts counter-clockwise in screen space."""
    d = None
    n = len(pts)
    for i in range(n):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % n]
        ex, ey = bx - ax, by - ay
        ln = np.hypot(ex, ey) + 1e-12
        nx, ny = ey / ln, -ex / ln  # inward/outward depends on winding
        h = (X - ax) * nx + (Y - ay) * ny
        d = h if d is None else np.maximum(d, h)
    return (d - r).astype(np.float32)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return (b * (1 - h) + a * h - k * h * (1.0 - h)).astype(np.float32)


def blob(parts, k=0.02):
    """smooth union of ellipses: (cx, cy, rx, ry, rot)."""
    d = None
    for p in parts:
        cx, cy, rx, ry = p[0], p[1], p[2], p[3]
        rot = p[4] if len(p) > 4 else 0.0
        e = sd_ellipse(cx, cy, rx, ry, rot)
        d = e if d is None else smin(d, e, k)
    return d


def polyline_sd(pts, radii, clip=0.04):
    """tapered polyline distance field, computed in per-segment windows."""
    out = np.full((S, S), clip, dtype=np.float32)
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        r1, r2 = radii[i], radii[i + 1]
        pad = max(r1, r2) + clip
        x0 = int(max(0, (min(ax, bx) - pad) * S))
        x1 = int(min(S, (max(ax, bx) + pad) * S + 2))
        y0 = int(max(0, (min(ay, by) - pad) * S))
        y1 = int(min(S, (max(ay, by) + pad) * S + 2))
        if x1 <= x0 or y1 <= y0:
            continue
        xs = X[y0:y1, x0:x1]
        ys = Y[y0:y1, x0:x1]
        d = sd_round_cone(ax, ay, bx, by, r1, r2, xs, ys)
        np.minimum(out[y0:y1, x0:x1], d, out=out[y0:y1, x0:x1])
    return out


def catmull(points, n=24, closed=False):
    """resample a control polygon into a smooth curve."""
    p = [np.array(q, dtype=np.float64) for q in points]
    if closed:
        p = [p[-1]] + p + [p[0], p[1]]
    else:
        p = [p[0] + (p[0] - p[1])] + p + [p[-1] + (p[-1] - p[-2])]
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        for j in range(n):
            t = j / float(n)
            t2, t3 = t * t, t * t * t
            q = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                       + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
            out.append((float(q[0]), float(q[1])))
    out.append((float(p[-2][0]), float(p[-2][1])))
    return out


# ------------------------------------------------------------------- shading

def relief(sd, depth):
    """0 at the silhouette -> 1 deep inside, with a domed profile."""
    return np.sqrt(np.clip(-sd / depth, 0.0, 1.0)).astype(np.float32)


def facing(h, lx, ly, gain=1.0):
    """signed 'faces the light' term from a relief field."""
    gy, gx = np.gradient(h)
    f = -(gx * lx + gy * ly) * (S / 2048.0) * gain
    return f.astype(np.float32)


def axis_t(p0, p1):
    """0..1 ramp projected on the p0->p1 axis."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    l2 = dx * dx + dy * dy + 1e-12
    return np.clip(((X - p0[0]) * dx + (Y - p0[1]) * dy) / l2, 0.0, 1.0).astype(np.float32)


def ramp(c0, c1, t):
    t = t[..., None]
    return (np.asarray(c0, np.float32) * (1 - t) + np.asarray(c1, np.float32) * t)


# --------------------------------------------------------------------- noise

def value_noise(seed, cells):
    rng = np.random.RandomState(seed)
    g = rng.rand(cells + 2, cells + 2).astype(np.float32)
    im = Image.fromarray(g, mode='F').resize((S, S), Image.BICUBIC)
    return np.asarray(im, dtype=np.float32)


def fbm(seed, cells, octaves=5, gain=0.5):
    out = np.zeros((S, S), dtype=np.float32)
    amp = 1.0
    tot = 0.0
    for o in range(octaves):
        out += amp * value_noise(seed + o * 101, cells * (2 ** o))
        tot += amp
        amp *= gain
    return out / tot


def sample(field, px, py):
    """bilinear sample of `field` at pixel coords (arrays)."""
    h, w = field.shape
    px = np.clip(px, 0, w - 1.001)
    py = np.clip(py, 0, h - 1.001)
    x0 = px.astype(np.int32)
    y0 = py.astype(np.int32)
    fx = px - x0
    fy = py - y0
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    a = field[y0, x0] * (1 - fx) + field[y0, x1] * fx
    b = field[y1, x0] * (1 - fx) + field[y1, x1] * fx
    return (a * (1 - fy) + b * fy).astype(np.float32)


# -------------------------------------------------------------------- canvas

class Canvas(object):
    def __init__(self, bg):
        self.img = np.ones((S, S, 3), dtype=np.float32) * np.asarray(bg, np.float32)

    def over(self, mask, color, alpha=1.0):
        a = (mask * alpha)[..., None]
        self.img *= (1.0 - a)
        self.img += a * np.asarray(color, np.float32)

    def over_img(self, mask, rgb, alpha=1.0):
        a = (mask * alpha)[..., None]
        self.img *= (1.0 - a)
        self.img += a * rgb

    def add(self, mask, color, amt=1.0):
        self.img += (mask * amt)[..., None] * np.asarray(color, np.float32)

    def mul(self, mask, color, amt=1.0):
        a = (mask * amt)[..., None]
        self.img *= (1.0 - a) + a * np.asarray(color, np.float32)


# --------------------------------------------------------------- brush work

def strokes(cv, mask, count, color_a, color_b, length, width, angle, rng,
            alpha=0.5, curl=0.35, spread=0.5, jitter=0.0):
    """scatter tapered fur/paint strokes inside `mask`."""
    ys, xs = np.nonzero(mask > 0.45)
    if len(xs) == 0:
        return
    idx = rng.randint(0, len(xs), size=count)
    for n in range(count):
        px = (xs[idx[n]] + rng.rand()) / float(S)
        py = (ys[idx[n]] + rng.rand()) / float(S)
        ln = length * (0.55 + 0.9 * rng.rand())
        wd = width * (0.6 + 0.8 * rng.rand())
        ang = angle + (rng.rand() - 0.5) * spread
        c = rng.rand()
        col = mix(color_a, color_b, c)
        if jitter:
            col = np.clip(col * (1.0 + (rng.rand() - 0.5) * jitter), 0, 4)
        bend = (rng.rand() - 0.5) * curl
        mx = px + np.cos(ang - bend) * ln * 0.5
        my = py + np.sin(ang - bend) * ln * 0.5
        ex = px + np.cos(ang + bend) * ln
        ey = py + np.sin(ang + bend) * ln
        pad = wd + 3 * PX
        x0 = int(max(0, (min(px, mx, ex) - pad) * S))
        x1 = int(min(S, (max(px, mx, ex) + pad) * S + 2))
        y0 = int(max(0, (min(py, my, ey) - pad) * S))
        y1 = int(min(S, (max(py, my, ey) + pad) * S + 2))
        if x1 <= x0 or y1 <= y0:
            continue
        sx = X[y0:y1, x0:x1]
        sy = Y[y0:y1, x0:x1]
        d1 = sd_round_cone(px, py, mx, my, wd, wd * 0.75, sx, sy)
        d2 = sd_round_cone(mx, my, ex, ey, wd * 0.75, wd * 0.08, sx, sy)
        d = np.minimum(d1, d2)
        m = smoothstep(1.2 * PX, -1.2 * PX, d) * mask[y0:y1, x0:x1]
        a = (m * alpha)[..., None]
        tile = cv.img[y0:y1, x0:x1]
        tile *= (1.0 - a)
        tile += a * col


def dots(cv, pts, color, glow=None):
    """soft round highlights/stars: (x, y, r, amp)."""
    for (px, py, r, amp) in pts:
        pad = r * 4
        x0 = int(max(0, (px - pad) * S))
        x1 = int(min(S, (px + pad) * S + 2))
        y0 = int(max(0, (py - pad) * S))
        y1 = int(min(S, (py + pad) * S + 2))
        if x1 <= x0 or y1 <= y0:
            continue
        sx = X[y0:y1, x0:x1]
        sy = Y[y0:y1, x0:x1]
        d = np.hypot(sx - px, sy - py)
        core = smoothstep(r, r * 0.25, d)
        halo = np.exp(-(d / (r * 2.2)) ** 2) * 0.55
        tile = cv.img[y0:y1, x0:x1]
        tile += ((core + halo) * amp)[..., None] * np.asarray(
            glow if glow is not None else color, np.float32)


# ==========================================================================
# scene geometry
# ==========================================================================

# window / Earth
WIN = (0.305, 0.300)
WIN_R = 0.258

# corgi
HX, HY = 0.617, 0.398
HR = 0.132
MOUTH = (HX, HY + 0.72 * HR)
TORSO = (0.628, 0.730)
CUP_B = (0.246, 0.888)
CUP_T = (0.350, 0.726)
GLOVE_L = (0.300, 0.812)
GLOVE_R = (0.806, 0.527)

# palette
SPACE = C('#040814')
CABIN = C('#2b3950')
WARM = C('#ffb45e')
COOL = C('#7fd0ff')
SUIT = C('#f4f1ea')
SUIT_SH = C('#a9b7cd')
ORANGE = C('#ff8a2b')
ORANGE_D = C('#d85f14')
FUR = C('#d98b4a')
FUR_D = C('#a85c28')
FUR_L = C('#f0b878')
CREAM = C('#fff4e4')
CREAM_SH = C('#dcc3a6')
NOODLE = C('#f3c767')
NOODLE_L = C('#fff0bb')
NOODLE_D = C('#c99038')
BROTH = C('#ffae46')


def paint_cabin(cv):
    """station interior: panelled wall, warm light pools, rails."""
    base = ramp(C('#1c2740'), C('#39465e'), axis_t((0.0, 0.0), (1.0, 1.0)))
    cv.over_img(np.ones((S, S), np.float32), base)

    # large soft wall panels
    rng = np.random.RandomState(7)
    for i in range(5):
        for j in range(5):
            cx = 0.08 + i * 0.235
            cy = 0.06 + j * 0.235
            d = sd_box(cx, cy, 0.105, 0.105, 0.0, 0.03)
            tone = 0.82 + 0.3 * rng.rand()
            cv.over(aa(d, 2.5), CABIN * tone, 0.55)
            cv.over(aa(np.abs(d + 0.012) - 0.0016, 2.0), C('#121b2c'), 0.35)

    # painterly scuff
    rngp = np.random.RandomState(31)
    strokes(cv, np.ones((S, S), np.float32), 420, C('#44556f'), C('#1a2335'),
            0.075, 0.009, -0.5, rngp, alpha=0.1, spread=0.9, curl=0.5)

    # cool light spill from the window, warm pool from the ramen side
    cool = np.exp(-(((X - WIN[0]) ** 2 + (Y - WIN[1]) ** 2) / 0.085))
    cv.add(cool, COOL, 0.18)
    warm = np.exp(-(((X - 0.36) ** 2 + (Y - 0.80) ** 2) / 0.05))
    cv.add(warm, WARM, 0.26)
    warm2 = np.exp(-(((X - 0.88) ** 2 + (Y - 0.45) ** 2) / 0.09))
    cv.add(warm2, C('#ff9f4a'), 0.12)

    # LED strip along the top (soft, kept from blowing out under bloom)
    strip = aa(sd_box(0.5, 0.030, 0.45, 0.0065, 0.0, 0.0065))
    cv.over(strip, C('#f3c882'))
    cv.add(blur(strip, 34), WARM, 0.20)

    # grab rail bottom right
    rail = aa(sd_capsule(0.66, 0.985, 1.02, 0.86, 0.013))
    cv.over(rail, C('#8f9cb0'))
    cv.over(aa(sd_capsule(0.66, 0.979, 1.02, 0.854, 0.0045)), C('#e6edf7'), 0.7)


def paint_window(cv):
    """cupola porthole: starfield, Earth limb, atmosphere, glass."""
    cx, cy = WIN
    inner = sd_circle(cx, cy, WIN_R)
    m_in = aa(inner)

    # deep space
    sky = ramp(C('#070d22'), C('#02030a'), axis_t((cx - WIN_R, cy - WIN_R),
                                                 (cx + WIN_R, cy + WIN_R)))
    cv.over_img(m_in, sky)

    # faint nebula
    neb = (fbm(11, 3, 4) - 0.45)
    neb = np.clip(neb, 0, 1) * m_in
    cv.add(neb, C('#2a4a8a'), 0.5)

    # stars
    rng = np.random.RandomState(3)
    star_pts = []
    for _ in range(170):
        a = rng.rand() * 2 * np.pi
        rr = WIN_R * np.sqrt(rng.rand()) * 0.99
        sx, sy = cx + np.cos(a) * rr, cy + np.sin(a) * rr
        r = (0.0008 + 0.0022 * rng.rand() ** 2.5)
        star_pts.append((sx, sy, r, 0.55 + 0.9 * rng.rand()))
    star_buf = Canvas(np.zeros(3, np.float32))
    dots(star_buf, star_pts, C('#ffffff'), C('#dbe8ff'))
    cv.img += star_buf.img * m_in[..., None]

    # Earth: big sphere whose limb crosses the window
    ex, ey, er = 0.17, 0.64, 0.39
    earth = sd_circle(ex, ey, er)
    m_earth = aa(earth) * m_in

    lat = (Y - ey) / er
    lon = (X - ex) / er
    ocean = ramp(C('#1b4f93'), C('#2f86d4'), np.clip(0.5 - lat * 0.7, 0, 1))
    cv.over_img(m_earth, ocean)

    # abstract continents
    land = fbm(5, 4, 5)
    warp = fbm(9, 3, 3)
    lm = smoothstep(0.54, 0.60, land * 0.75 + warp * 0.3)
    lm = lm * m_earth
    land_col = ramp(C('#3f7f4e'), C('#b99057'), np.clip(warp * 1.4, 0, 1))
    cv.over_img(lm, land_col, 0.92)

    # clouds, warped swirls
    h, w = S, S
    cxp = X * S + (fbm(21, 3, 3) - 0.5) * 120
    cyp = Y * S + (fbm(33, 3, 3) - 0.5) * 120
    cl = sample(fbm(17, 5, 5), cxp, cyp)
    cloud = smoothstep(0.50, 0.68, cl) * m_earth
    cv.over(cloud, C('#f4f8ff'), 0.85)
    cv.over(smoothstep(0.62, 0.78, cl) * m_earth, C('#ffffff'), 0.5)

    # sphere shading: terminator sweeping to the lower right
    sph = relief(earth, er)
    shade = np.clip(0.35 + 0.95 * sph, 0, 1)
    term = smoothstep(-0.25, 0.65, 1.0 - axis_t((ex - er * 0.9, ey - er * 0.9),
                                                (ex + er, ey + er)))
    cv.img *= (1.0 - m_earth[..., None]) + m_earth[..., None] * (
        0.25 + 0.95 * (shade * (0.35 + 0.8 * term)))[..., None]

    # atmosphere glow on the limb
    limb = np.exp(-np.abs(earth) / 0.012) * m_in
    cv.add(limb, C('#8fdcff'), 0.55)
    halo = np.exp(-np.clip(earth, 0, 1) / 0.03) * m_in * aa(-earth + 0.0)
    cv.add(halo, C('#bfe9ff'), 0.25)
    cv.add(blur(m_earth, 60) * m_in, C('#5fa8e8'), 0.18)

    # glass reflections
    ref = aa(sd_ellipse(cx - 0.07, cy - 0.07, 0.035, 0.20, -0.7)) * m_in
    cv.add(blur(ref, 14), C('#cfe6ff'), 0.22)
    ref2 = aa(sd_ellipse(cx + 0.03, cy + 0.02, 0.016, 0.12, -0.7)) * m_in
    cv.add(blur(ref2, 12), C('#cfe6ff'), 0.12)

    # inner shadow under the frame
    cv.mul(smoothstep(WIN_R * 0.86, WIN_R, np.hypot(X - cx, Y - cy)) * m_in,
           C('#22304a'), 0.55)

    # metal frame
    ring = np.abs(sd_circle(cx, cy, WIN_R + 0.021)) - 0.022
    m_ring = aa(ring)
    rg = ramp(C('#e8eef7'), C('#5d6a80'), axis_t((cx - WIN_R, cy - WIN_R),
                                                 (cx + WIN_R, cy + WIN_R)))
    cv.over_img(m_ring, rg)
    hrel = relief(ring, 0.014)
    f = facing(hrel, -0.55, -0.83, 2.2)
    cv.add(m_ring * np.clip(f, 0, 1), C('#ffffff'), 0.55)
    cv.mul(m_ring * np.clip(-f, 0, 1), C('#2d3848'), 0.6)
    # bolts
    bolts = []
    for i in range(14):
        a = i * 2 * np.pi / 14 + 0.2
        bolts.append((cx + np.cos(a) * (WIN_R + 0.021), cy + np.sin(a) * (WIN_R + 0.021),
                      0.0045, 0.0))
    for (bx, by, br, _) in bolts:
        mb = aa(sd_circle(bx, by, br))
        cv.over(mb, C('#8d99ac'))
        cv.over(aa(sd_circle(bx - br * 0.25, by - br * 0.25, br * 0.45)), C('#dfe7f2'), 0.8)

    # outer frame shadow on the wall
    cv.mul(blur(aa(sd_circle(cx, cy, WIN_R + 0.045)), 30), C('#121a2b'), 0.35)


def paint_suit(cv):
    """space suit torso, arms, legs, tail, backpack."""
    tx, ty = TORSO

    # fluffy tail floating behind
    tail = blob([(0.845, 0.760, 0.055, 0.050),
                 (0.885, 0.700, 0.050, 0.044),
                 (0.905, 0.640, 0.040, 0.036)], 0.03)
    m_tail = aa(tail)
    cv.over(m_tail, FUR)
    ht = relief(tail, 0.05)
    cv.over(m_tail * np.clip(facing(ht, -0.5, 0.86, 2.0), 0, 1), FUR_L, 0.6)
    cv.over(aa(sd_ellipse(0.905, 0.635, 0.035, 0.032)), CREAM, 0.85)
    rng = np.random.RandomState(77)
    strokes(cv, m_tail, 260, FUR_L, FUR_D, 0.030, 0.0035, -1.2, rng,
            alpha=0.45, spread=0.8, curl=0.5)

    # backpack
    pack = sd_box(tx + 0.085, ty - 0.055, 0.105, 0.115, 0.22, 0.045)
    m_pack = aa(pack)
    cv.over_img(m_pack, ramp(C('#d7dde8'), C('#7d879b'), axis_t((tx, ty - 0.2), (tx + 0.2, ty))))
    cv.over(aa(sd_box(tx + 0.095, ty - 0.055, 0.075, 0.015, 0.22, 0.012)), ORANGE, 0.9)

    # legs with boots
    for (sx, sy, kx, ky, fx, fy) in [(0.566, 0.845, 0.520, 0.925, 0.560, 0.975),
                                     (0.705, 0.855, 0.760, 0.930, 0.726, 0.980)]:
        leg = smin(sd_round_cone(sx, sy, kx, ky, 0.047, 0.040),
                   sd_round_cone(kx, ky, fx, fy, 0.040, 0.036), 0.02)
        m_leg = aa(leg)
        cv.over_img(m_leg, ramp(SUIT, SUIT_SH, axis_t((sx - 0.05, sy), (sx + 0.09, sy + 0.1))))
        hl = relief(leg, 0.035)
        cv.add(m_leg * np.clip(facing(hl, -0.6, -0.8, 1.8), 0, 1), C('#ffffff'), 0.35)
        boot = aa(sd_box(fx, fy + 0.012, 0.047, 0.030, 0.1, 0.022))
        cv.over(boot, ORANGE_D)
        cv.over(aa(sd_box(fx, fy - 0.012, 0.045, 0.010, 0.1, 0.008)), ORANGE, 0.9)

    # torso
    body = blob([(tx, ty, 0.168, 0.170),
                 (tx - 0.02, ty + 0.085, 0.145, 0.095),
                 (tx, ty - 0.08, 0.140, 0.090)], 0.05)
    m_body = aa(body)
    body_rgb = ramp(SUIT, SUIT_SH, axis_t((tx - 0.15, ty - 0.1), (tx + 0.17, ty + 0.18)))
    cv.over_img(m_body, body_rgb)
    hb = relief(body, 0.085)
    fb = facing(hb, -0.55, -0.83, 1.5)
    cv.add(m_body * np.clip(fb, 0, 1), C('#ffffff'), 0.40)
    cv.mul(m_body * np.clip(-fb, 0, 1), C('#8f9cb5'), 0.55)
    # warm bounce from the ramen below
    cv.add(m_body * smoothstep(ty - 0.02, ty + 0.17, Y), C('#ffb060'), 0.22)
    # cool rim from the window
    cv.add(m_body * np.clip(facing(hb, -0.9, -0.3, 2.6), 0, 1), COOL, 0.30)

    # fabric ribbing on the belly
    for i in range(4):
        yy = ty + 0.045 + i * 0.032
        cv.over(aa(sd_box(tx - 0.012, yy, 0.115, 0.009, 0.06, 0.009)) * m_body,
                SUIT_SH, 0.35)

    # orange chest harness
    for a in (-0.62, 0.62):
        st = aa(sd_round_cone(tx + a * 0.11, ty - 0.10, tx + a * 0.055, ty + 0.11,
                              0.021, 0.016)) * m_body
        cv.over(st, ORANGE, 0.95)
        cv.add(st * smoothstep(0.1, 0.0, np.abs(X - (tx + a * 0.08)) - 0.004), C('#ffd0a0'), 0.25)

    # chest control panel
    pan = sd_box(tx - 0.005, ty + 0.012, 0.062, 0.046, -0.05, 0.016)
    m_pan = aa(pan)
    cv.over_img(m_pan, ramp(C('#4a5468'), C('#232c3c'), axis_t((tx - 0.06, ty), (tx + 0.06, ty + 0.06))))
    cv.over(aa(np.abs(pan + 0.006) - 0.002), C('#9fb0c6'), 0.8)
    lights = [(tx - 0.035, ty + 0.0, '#54e08a'), (tx - 0.008, ty + 0.0, '#ffd34a'),
              (tx + 0.019, ty + 0.0, '#ff6a5a')]
    for (lx, ly, hexc) in lights:
        ml = aa(sd_circle(lx, ly, 0.0085))
        cv.over(ml, C(hexc))
        cv.add(blur(ml, 16), C(hexc), 0.45)
    for i in range(3):
        cv.over(aa(sd_box(tx - 0.018 + i * 0.019, ty + 0.028, 0.006, 0.012, 0.0, 0.003)),
                C('#8fa0b8'), 0.75)

    # hose from the pack to the chest
    hose = catmull([(tx + 0.115, ty - 0.085), (tx + 0.145, ty + 0.03), (tx + 0.08, ty + 0.075),
                    (tx + 0.035, ty + 0.048)], 14)
    hsd = polyline_sd(hose, [0.013] * len(hose))
    m_h = aa(hsd)
    cv.over(m_h, C('#c9d2e0'))
    cv.over(aa(hsd + 0.006), C('#eef3fa'), 0.6)

    # ---- arms
    def arm(shoulder, elbow, hand, r0, r1, cuff_rot):
        upper = sd_round_cone(shoulder[0], shoulder[1], elbow[0], elbow[1], r0, r1 * 1.02)
        fore = sd_round_cone(elbow[0], elbow[1], hand[0], hand[1], r1 * 1.02, r1 * 0.92)
        d = smin(upper, fore, 0.022)
        m = aa(d)
        cv.over_img(m, ramp(SUIT, SUIT_SH, axis_t((shoulder[0] - 0.05, shoulder[1]),
                                                  (hand[0] + 0.05, hand[1] + 0.05))))
        hh = relief(d, 0.035)
        ff = facing(hh, -0.55, -0.83, 2.0)
        cv.add(m * np.clip(ff, 0, 1), C('#ffffff'), 0.45)
        cv.mul(m * np.clip(-ff, 0, 1), C('#8f9cb5'), 0.5)
        cv.add(m * np.clip(facing(hh, -0.9, -0.3, 3.0), 0, 1), COOL, 0.22)
        # shoulder cap
        cap = aa(sd_ellipse(shoulder[0], shoulder[1], r0 * 1.25, r0 * 1.15))
        cv.over(cap, ORANGE, 0.95)
        cv.add(cap * np.clip(facing(relief(sd_ellipse(shoulder[0], shoulder[1], r0 * 1.25,
                                                      r0 * 1.15), 0.03), -0.55, -0.83, 2.0), 0, 1),
               C('#ffd9a8'), 0.5)
        # cuff
        cuff = aa(sd_box(hand[0] + (shoulder[0] - hand[0]) * 0.17,
                         hand[1] + (shoulder[1] - hand[1]) * 0.17,
                         r1 * 1.25, r1 * 0.45, cuff_rot, r1 * 0.3))
        cv.over(cuff, ORANGE_D, 0.95)
        return m

    arm((0.498, 0.668), (0.395, 0.742), GLOVE_L, 0.052, 0.040, 0.7)
    arm((0.760, 0.664), (0.838, 0.612), GLOVE_R, 0.052, 0.038, 1.1)

    # gloves
    for (gx, gy, rot) in [(GLOVE_L[0], GLOVE_L[1], 0.5), (GLOVE_R[0], GLOVE_R[1], 1.2)]:
        g = blob([(gx, gy, 0.045, 0.040, rot), (gx + 0.012, gy - 0.018, 0.030, 0.026, rot)], 0.02)
        mg = aa(g)
        cv.over_img(mg, ramp(C('#fbf8f2'), C('#b7c2d4'), axis_t((gx - 0.04, gy - 0.04),
                                                               (gx + 0.04, gy + 0.05))))
        hg = relief(g, 0.03)
        cv.add(mg * np.clip(facing(hg, -0.55, -0.83, 2.2), 0, 1), C('#ffffff'), 0.45)
        cv.mul(mg * np.clip(-facing(hg, -0.55, -0.83, 2.2), 0, 1), C('#93a0b8'), 0.45)
        cv.add(mg * smoothstep(gy - 0.02, gy + 0.05, Y), WARM, 0.18)


def paint_head(cv):
    """the corgi head: ears, fluffy cheeks, big eyes, open slurping mouth."""
    hx, hy, r = HX, HY, HR

    # ---- ears (behind the skull)
    for side in (-1, 1):
        bx = hx + side * 0.70 * r
        by = hy - 0.42 * r
        tipx = bx + side * 0.40 * r
        tipy = by - 0.92 * r
        if side > 0:
            tipx += 0.05 * r
            tipy += 0.07 * r
        ear = smin(sd_round_cone(bx, by + 0.18 * r, tipx, tipy, 0.33 * r, 0.11 * r),
                   sd_ellipse(bx, by + 0.1 * r, 0.33 * r, 0.26 * r), 0.02)
        m_ear = aa(ear)
        cv.over_img(m_ear, ramp(FUR, FUR_D, axis_t((bx, by - r), (bx, by + 0.3 * r))))
        he = relief(ear, 0.045)
        cv.add(m_ear * np.clip(facing(he, -0.55, -0.83, 2.0), 0, 1), FUR_L, 0.55)
        # inner ear
        inx = bx + side * 0.05 * r
        iny = by - 0.18 * r
        inner = sd_round_cone(inx, iny + 0.22 * r, tipx - side * 0.03 * r,
                              tipy + 0.22 * r, 0.19 * r, 0.05 * r)
        m_in = aa(inner) * m_ear
        cv.over_img(m_in, ramp(C('#e8a98a'), C('#b5674f'),
                               axis_t((inx, iny - 0.4 * r), (inx, iny + 0.4 * r))))
        rng = np.random.RandomState(900 + side)
        strokes(cv, m_ear, 220, FUR_L, FUR_D, 0.022, 0.0028,
                np.arctan2(tipy - by, tipx - bx), rng, alpha=0.4, spread=0.6, curl=0.4)

    # ---- fluffy skull + cheek ruff
    head = blob([(hx, hy, 1.00 * r, 0.94 * r),
                 (hx - 0.72 * r, hy + 0.40 * r, 0.50 * r, 0.46 * r),
                 (hx + 0.72 * r, hy + 0.40 * r, 0.50 * r, 0.46 * r),
                 (hx, hy + 0.52 * r, 0.62 * r, 0.52 * r)], 0.035)
    m_head = aa(head)

    # drop shadow under the head onto the suit
    cv.mul(blur(aa(head + 0.012), 22) * (1 - m_head), C('#2b3550'), 0.30)

    head_rgb = ramp(FUR_L, FUR, axis_t((hx - r, hy - r), (hx + r, hy + r)))
    cv.over_img(m_head, head_rgb)

    hh = relief(head, 0.10)
    fh = facing(hh, -0.55, -0.80, 1.4)
    cv.add(m_head * np.clip(fh, 0, 1), C('#ffd9a8'), 0.40)
    cv.mul(m_head * np.clip(-fh, 0, 1), C('#a9703d'), 0.45)

    # white blaze + muzzle + cheeks (pembroke markings)
    blaze = blob([(hx, hy + 0.30 * r, 0.30 * r, 0.62 * r),
                  (hx, hy + 0.62 * r, 0.70 * r, 0.42 * r),
                  (hx - 0.62 * r, hy + 0.56 * r, 0.34 * r, 0.30 * r),
                  (hx + 0.62 * r, hy + 0.56 * r, 0.34 * r, 0.30 * r),
                  (hx, hy - 0.52 * r, 0.16 * r, 0.30 * r)], 0.03)
    m_blaze = aa(blaze) * m_head
    cv.over_img(m_blaze, ramp(C('#fffaf0'), CREAM_SH, axis_t((hx - r, hy), (hx + r, hy + r))))
    hbz = relief(blaze, 0.05)
    cv.mul(m_blaze * np.clip(-facing(hbz, -0.55, -0.83, 1.6), 0, 1), C('#c9a988'), 0.45)

    # warm underlight from the ramen
    cv.add(m_head * smoothstep(hy + 0.1 * r, hy + 1.0 * r, Y), WARM, 0.22)
    # cool rim from the window side
    cv.add(m_head * np.clip(facing(hh, -0.95, -0.22, 2.8), 0, 1), COOL, 0.32)

    # fur strokes
    rng = np.random.RandomState(42)
    strokes(cv, m_head, 900, FUR_L, FUR_D, 0.026, 0.0030, 1.35, rng,
            alpha=0.22, spread=1.4, curl=0.5)
    strokes(cv, m_blaze, 420, C('#ffffff'), CREAM_SH, 0.022, 0.0026, 1.5, rng,
            alpha=0.22, spread=1.2, curl=0.5)

    # ---- open mouth: a happy round slurp (cheerful, not a snarl)
    mx, my = MOUTH
    mouth = blob([(mx, my + 0.05 * r, 0.38 * r, 0.25 * r),
                  (mx, my + 0.15 * r, 0.30 * r, 0.19 * r)], 0.02)
    m_mouth = aa(mouth) * m_head
    cv.over_img(m_mouth, ramp(C('#a23c46'), C('#5c1d26'), axis_t((mx, my - 0.3 * r),
                                                                (mx, my + 0.4 * r))))
    # soft upper palate light so the mouth never reads as a black hole
    cv.add(aa(sd_ellipse(mx, my - 0.02 * r, 0.30 * r, 0.08 * r)) * m_mouth, C('#d98a7a'), 0.30)
    # big cute tongue
    tongue = blob([(mx, my + 0.14 * r, 0.27 * r, 0.16 * r),
                   (mx, my + 0.26 * r, 0.20 * r, 0.12 * r)], 0.015)
    m_tongue = aa(tongue) * m_mouth
    cv.over_img(m_tongue, ramp(C('#ff9fab'), C('#e06c80'), axis_t((mx, my), (mx, my + 0.45 * r))))
    cv.over(aa(sd_box(mx, my + 0.20 * r, 0.004 * r, 0.09 * r, 0.0, 0.004 * r)) * m_tongue,
            C('#d9566c'), 0.5)
    cv.add(aa(sd_ellipse(mx - 0.05 * r, my + 0.12 * r, 0.10 * r, 0.05 * r, -0.3)) * m_tongue,
           C('#ffffff'), 0.30)
    # two tiny rounded top teeth (friendly, not a snarl)
    for sgn in (-1, 1):
        cv.over(aa(sd_ellipse(mx + sgn * 0.15 * r, my - 0.04 * r, 0.05 * r, 0.055 * r)) * m_mouth,
                C('#fffdf8'), 0.95)
    # lip line + upturned smile creases
    cv.over(aa(np.abs(mouth) - 0.0022) * m_head, C('#5a241f'), 0.5)
    for sgn in (-1, 1):
        cv.over(aa(sd_capsule(mx + sgn * 0.33 * r, my + 0.03 * r,
                              mx + sgn * 0.46 * r, my - 0.07 * r, 0.010 * r)) * m_head,
                C('#7a3a2a'), 0.45)

    # ---- nose
    nx, ny = hx, hy + 0.30 * r
    nose = blob([(nx, ny, 0.20 * r, 0.14 * r), (nx, ny + 0.06 * r, 0.12 * r, 0.09 * r)], 0.01)
    m_nose = aa(nose)
    cv.over_img(m_nose, ramp(C('#4a3a42'), C('#160f14'), axis_t((nx, ny - 0.2 * r),
                                                               (nx, ny + 0.2 * r))))
    cv.add(aa(sd_ellipse(nx - 0.05 * r, ny - 0.045 * r, 0.07 * r, 0.04 * r, -0.4)) * m_nose,
           C('#ffffff'), 0.55)
    # philtrum
    cv.over(aa(sd_box(nx, ny + 0.14 * r, 0.006 * r, 0.09 * r, 0.0, 0.005 * r)) * m_head,
            C('#c9a384'), 0.5)

    # ---- eyes
    for side in (-1, 1):
        exx = hx + side * 0.40 * r
        eyy = hy - 0.055 * r
        er = 0.185 * r
        # soft eye socket
        cv.mul(blur(aa(sd_circle(exx, eyy, er * 1.5)), 10), C('#b88150'), 0.25)
        m_eye = aa(sd_circle(exx, eyy, er))
        cv.over_img(m_eye, ramp(C('#3a2114'), C('#120a08'),
                                axis_t((exx, eyy - er), (exx, eyy + er))))
        # iris glow + pupil, gazing down-inward at the incoming noodle
        gx = -side * er * 0.12
        cv.over(aa(sd_circle(exx + gx, eyy + er * 0.24, er * 0.72)), C('#20120c'), 0.85)
        cv.add(aa(sd_circle(exx + gx, eyy + er * 0.54, er * 0.55)), C('#8a4a20'), 0.35)
        # highlights
        cv.over(aa(sd_circle(exx + gx - er * 0.30, eyy - er * 0.18, er * 0.30)), C('#ffffff'), 0.95)
        cv.over(aa(sd_circle(exx + gx + er * 0.34, eyy + er * 0.42, er * 0.15)), C('#ffffff'), 0.7)
        cv.add(aa(sd_circle(exx + er * 0.1, eyy + er * 0.6, er * 0.35)) * 1.0, COOL, 0.20)
        # lid / lash line above
        lid = aa(sd_circle(exx, eyy - er * 0.62, er * 0.95)) * aa(sd_circle(exx, eyy, er * 1.06))
        cv.over(lid, C('#7a4a22'), 0.45)
        # brow dot
        cv.over(aa(sd_ellipse(exx + side * 0.03 * r, eyy - er * 1.55, 0.085 * r, 0.045 * r,
                              side * 0.25)), C('#f6d8ae'), 0.55)

    # blush
    for side in (-1, 1):
        cv.add(blur(aa(sd_ellipse(hx + side * 0.66 * r, hy + 0.40 * r, 0.17 * r, 0.10 * r)), 18)
               * m_head, C('#ff8a7a'), 0.30)

    # chin / cheek fluff tufts on the silhouette
    rng2 = np.random.RandomState(99)
    edge = aa(head + 0.004) * (1 - aa(head - 0.010))
    strokes(cv, edge, 520, FUR_L, FUR, 0.024, 0.0030, 1.4, rng2,
            alpha=0.5, spread=2.6, curl=0.7)


def paint_helmet(cv, back=True):
    """glass bubble helmet with the visor hinged open above the head."""
    hx, hy, r = HX, HY, HR
    cxx, cyy = hx, hy - 0.02 * r
    R = 1.42 * r
    if back:
        shell = aa(np.abs(sd_circle(cxx, cyy, R)) - 0.016)
        cv.over_img(shell, ramp(C('#cfe0f2'), C('#6d7f99'),
                                axis_t((cxx - R, cyy - R), (cxx + R, cyy + R))), 0.0)
        return

    # neck ring / collar
    ring = sd_box(hx, hy + 1.22 * r, 0.95 * r, 0.16 * r, 0.02, 0.07 * r)
    m_ring = aa(ring)
    cv.over_img(m_ring, ramp(C('#ffffff'), C('#9fadc4'),
                             axis_t((hx - r, hy + r), (hx + r, hy + 1.5 * r))))
    cv.over(aa(sd_box(hx, hy + 1.33 * r, 0.93 * r, 0.05 * r, 0.02, 0.03 * r)), ORANGE, 0.95)
    hr2 = relief(ring, 0.03)
    cv.add(m_ring * np.clip(facing(hr2, -0.55, -0.83, 2.0), 0, 1), C('#ffffff'), 0.5)

    # fluffy ruff spilling over the collar
    ruff = blob([(hx - 0.55 * r, hy + 1.02 * r, 0.34 * r, 0.20 * r),
                 (hx, hy + 1.08 * r, 0.44 * r, 0.22 * r),
                 (hx + 0.55 * r, hy + 1.02 * r, 0.34 * r, 0.20 * r)], 0.03)
    m_ruff = aa(ruff)
    cv.over_img(m_ruff, ramp(CREAM, CREAM_SH, axis_t((hx, hy + 0.8 * r), (hx, hy + 1.3 * r))))
    rng = np.random.RandomState(1234)
    strokes(cv, m_ruff, 400, C('#fffaf0'), CREAM_SH, 0.022, 0.0028, 1.5, rng,
            alpha=0.45, spread=1.6, curl=0.6)

    # hinged-up visor: a glass dome shell above and behind the head
    vx, vy = hx, hy - 0.52 * r
    VR = 1.30 * r
    outer = sd_circle(vx, vy - 0.18 * r, VR)
    shell = np.maximum(outer, -(outer + 0.075 * r))
    shell = np.maximum(shell, (Y - (hy - 0.52 * r)))
    m_shell = aa(shell)
    cv.over_img(m_shell, ramp(C('#bcd6ee'), C('#7e93b0'),
                              axis_t((vx - VR, vy - VR), (vx + VR, vy))), 0.55)
    cv.add(m_shell, COOL, 0.12)
    # bright rim on the visor edge
    cv.add(aa(np.abs(outer) - 0.004) * aa(-(Y - (hy - 0.50 * r))), C('#ffffff'), 0.5)
    cv.over(aa(np.abs(outer + 0.075 * r) - 0.004) * aa(-(Y - (hy - 0.52 * r))),
            C('#e8eef8'), 0.5)
    # gold sun-filter tint band
    band = aa(np.abs(outer + 0.028 * r) - 0.016 * r) * aa(-(Y - (hy - 0.56 * r)))
    cv.add(band, C('#ffc46a'), 0.35)

    # hinges at the sides
    for side in (-1, 1):
        hxx = hx + side * 1.03 * r
        hyy = hy + 0.72 * r
        cv.over(aa(sd_circle(hxx, hyy, 0.11 * r)), C('#aab6c8'))
        cv.over(aa(sd_circle(hxx, hyy, 0.05 * r)), C('#55617a'))


def paint_cup(cv):
    """instant-ramen cup tumbling in the corgi's paw, lid peeled open."""
    bx, by = CUP_B
    tx, ty = CUP_T
    ax, ay = tx - bx, ty - by
    ln = np.hypot(ax, ay)
    ux, uy = ax / ln, ay / ln          # bottom -> top
    px, py = -uy, ux                   # side normal

    rt, rb = 0.108, 0.074
    body = sd_round_cone(bx, by, tx, ty, rb, rt)
    # flatten the bottom a touch
    m_body = aa(body)

    cup_rgb = ramp(C('#fffdf6'), C('#b9bfcc'),
                   np.clip(((X - tx) * px + (Y - ty) * py) / (2 * rt) + 0.5, 0, 1))
    cv.over_img(m_body, cup_rgb)
    hbd = relief(body, 0.05)
    fbd = facing(hbd, -0.5, -0.86, 1.8)
    cv.add(m_body * np.clip(fbd, 0, 1), C('#ffffff'), 0.4)
    cv.mul(m_body * np.clip(-fbd, 0, 1), C('#8e96a8'), 0.5)

    # red band + abstract wave graphic (no text anywhere)
    bandc = aa(sd_round_cone(bx + ux * ln * 0.30, by + uy * ln * 0.30,
                             bx + ux * ln * 0.62, by + uy * ln * 0.62,
                             rb + (rt - rb) * 0.30 + 0.002,
                             rb + (rt - rb) * 0.62 + 0.002)) * m_body
    cv.over(bandc, C('#e8392f'), 0.92)
    cv.add(bandc * np.clip(fbd, 0, 1), C('#ff9a7a'), 0.3)
    # three stacked wavy noodle lines -> reads clearly as "noodles", never a letter
    for c0 in (0.375, 0.465, 0.555):
        seg = []
        for i in range(16):
            s = (i / 15.0 - 0.5) * 2.0          # -1..1 across the band
            wig = ln * 0.013 * np.sin(s * 3.1)  # gentle waviness along the cup axis
            cxl = bx + ux * ln * c0 + ux * wig + px * 0.052 * s
            cyl = by + uy * ln * c0 + uy * wig + py * 0.052 * s
            seg.append((cxl, cyl))
        wsd = polyline_sd(seg, [0.0036] * len(seg))
        cv.over(aa(wsd) * bandc, C('#fff0c0'), 0.9)
    # gold rim lines
    for t in (0.26, 0.66):
        rr = rb + (rt - rb) * t + 0.0022
        line = np.abs(sd_round_cone(bx + ux * ln * (t - 0.005), by + uy * ln * (t - 0.005),
                                    bx + ux * ln * (t + 0.005), by + uy * ln * (t + 0.005),
                                    rr, rr)) - 0.0022
        cv.over(aa(line) * m_body, C('#ffd887'), 0.8)

    # rim + dark interior ellipse at the top opening
    rim = sd_ellipse(tx, ty, rt, rt * 0.40, np.arctan2(uy, ux) + np.pi / 2)
    m_rim = aa(rim)
    cv.over_img(m_rim, ramp(C('#f6efe0'), C('#b8ae9a'), axis_t((tx, ty - rt), (tx, ty + rt))))
    inner = sd_ellipse(tx + ux * 0.004, ty + uy * 0.004, rt * 0.86, rt * 0.33,
                       np.arctan2(uy, ux) + np.pi / 2)
    m_inner = aa(inner)
    cv.over_img(m_inner, ramp(C('#6b3f1c'), C('#38200d'), axis_t((tx, ty - rt), (tx, ty + rt))))
    # glowing broth surface
    cv.add(m_inner, BROTH, 0.5)
    cv.add(blur(m_inner, 26), BROTH, 0.5)

    # peeled foil lid floating off the rim
    lid = catmull([(tx - 0.012, ty - 0.012), (tx + 0.055, ty - 0.085),
                   (tx + 0.025, ty - 0.165), (tx - 0.065, ty - 0.185)], 16)
    lsd = polyline_sd(lid, [0.052, 0.050, 0.046, 0.042, 0.040, 0.038, 0.036, 0.034,
                            0.032, 0.030, 0.028, 0.026, 0.024, 0.022, 0.020, 0.018]
                      + [0.016] * 64)
    m_lid = aa(lsd)
    cv.over_img(m_lid, ramp(C('#e9eef5'), C('#97a2b4'), axis_t((tx - 0.1, ty - 0.2),
                                                              (tx + 0.1, ty))))
    cv.add(m_lid * np.clip(facing(relief(lsd, 0.03), -0.6, -0.8, 2.2), 0, 1), C('#ffffff'), 0.55)


def paint_noodles(cv):
    """the hero noodle arc from the cup to the mouth, plus floating tangles."""
    tx, ty = CUP_T
    mx, my = MOUTH

    def draw(pts, w, glow=0.5, segs=22):
        cur = catmull(pts, segs)
        rad = []
        n = len(cur)
        for i in range(n):
            t = i / float(n - 1)
            rad.append(w * (0.72 + 0.38 * np.sin(t * np.pi)))
        sd = polyline_sd(cur, rad)
        m = aa(sd)
        cv.mul(blur(aa(sd - 0.004), 14), C('#7a5a2a'), 0.25)
        cv.over_img(m, ramp(NOODLE, NOODLE_D, axis_t((0.2, 0.3), (0.8, 0.95))))
        h = relief(sd, w * 1.2)
        f = facing(h, -0.5, -0.86, 1.6)
        cv.add(m * np.clip(f, 0, 1), NOODLE_L, 0.75)
        cv.mul(m * np.clip(-f, 0, 1), C('#a8762c'), 0.45)
        cv.add(blur(m, 20), BROTH, glow * 0.20)
        return m

    # main strand: out of the cup, big weightless loop, into the mouth
    main = [(tx - 0.02, ty + 0.02), (tx + 0.03, ty - 0.07), (0.42, 0.60),
            (0.50, 0.65), (0.60, 0.605), (0.666, 0.524), (mx + 0.005, my + 0.02)]
    draw(main, 0.0132, 0.85)

    # second strand following, kinked
    s2 = [(tx + 0.03, ty + 0.01), (0.40, 0.66), (0.47, 0.72), (0.56, 0.70),
          (0.60, 0.63), (0.648, 0.565), (mx + 0.03, my + 0.03)]
    draw(s2, 0.0085, 0.5)

    # a stray noodle slung comically across the muzzle (weightless chaos)
    draw([(0.548, 0.476), (0.600, 0.462), (0.655, 0.474), (0.690, 0.492)], 0.0062, 0.35, 14)

    # loose floating loops
    draw([(0.30, 0.56), (0.355, 0.50), (0.42, 0.52), (0.40, 0.60), (0.33, 0.60)],
         0.0075, 0.4, 18)
    draw([(0.80, 0.33), (0.86, 0.28), (0.92, 0.32), (0.88, 0.39)], 0.0070, 0.4, 18)
    draw([(0.47, 0.84), (0.55, 0.88), (0.62, 0.84)], 0.0065, 0.3, 16)


def paint_chopsticks(cv):
    """two chopsticks in the right glove, tips pinching a noodle."""
    gx, gy = GLOVE_R
    for (ox, oy, w) in [(0.0, 0.0, 0.0085), (0.016, 0.012, 0.0080)]:
        ax, ay = 0.882 + ox, 0.600 + oy
        bx, by = 0.668 + ox * 0.3, 0.520 + oy * 0.3
        d = sd_round_cone(ax, ay, bx, by, w, w * 0.42)
        m = aa(d)
        cv.mul(blur(aa(d - 0.004), 12), C('#6a4a28'), 0.3)
        cv.over_img(m, ramp(C('#f0cf9b'), C('#b07c42'),
                            axis_t((ax, ay - 0.05), (bx, by + 0.05))))
        h = relief(d, w * 1.4)
        f = facing(h, -0.5, -0.86, 1.8)
        cv.add(m * np.clip(f, 0, 1), C('#fff2d8'), 0.55)
        cv.mul(m * np.clip(-f, 0, 1), C('#8a5c2c'), 0.45)
        # dark tip
        tipm = aa(sd_round_cone(bx, by, bx + (ax - bx) * 0.12, by + (ay - by) * 0.12,
                                w * 0.42, w * 0.6)) * m
        cv.over(tipm, C('#6d4423'), 0.75)


def paint_food(cv):
    """floating toppings and broth spheres."""
    # --- half soft-boiled egg
    def egg(cx, cy, rr, rot):
        d = sd_ellipse(cx, cy, rr, rr * 0.92, rot)
        m = aa(d)
        cv.over_img(m, ramp(C('#fffaf0'), C('#d9cfc0'), axis_t((cx - rr, cy - rr),
                                                              (cx + rr, cy + rr))))
        h = relief(d, rr * 0.8)
        cv.add(m * np.clip(facing(h, -0.55, -0.83, 1.6), 0, 1), C('#ffffff'), 0.5)
        cv.mul(m * np.clip(-facing(h, -0.55, -0.83, 1.6), 0, 1), C('#b3a897'), 0.5)
        # cut face with a jammy yolk
        cut = aa(sd_ellipse(cx + rr * 0.1, cy + rr * 0.05, rr * 0.86, rr * 0.80, rot)) * m
        cv.over(cut, C('#fff8ea'), 0.9)
        yolk = aa(sd_ellipse(cx + rr * 0.12, cy + rr * 0.08, rr * 0.46, rr * 0.42, rot))
        cv.over_img(yolk, ramp(C('#ffd166'), C('#f09a1e'),
                               axis_t((cx - rr, cy - rr), (cx + rr, cy + rr))))
        cv.add(blur(yolk, 18), C('#ffb02e'), 0.35)
        cv.add(aa(sd_ellipse(cx - rr * 0.05, cy - rr * 0.1, rr * 0.16, rr * 0.10, -0.4)),
               C('#ffffff'), 0.45)

    egg(0.470, 0.470, 0.038, 0.4)

    # --- narutomaki slices (pink spiral)
    def naruto(cx, cy, rr, rot):
        d = sd_ellipse(cx, cy, rr, rr * 0.90, rot)
        m = aa(d)
        cv.over_img(m, ramp(C('#fffdf8'), C('#cfd4dc'), axis_t((cx - rr, cy - rr),
                                                              (cx + rr, cy + rr))))
        # spiral
        pts = []
        for i in range(46):
            t = i / 45.0
            a = rot + t * 4.6
            q = rr * 0.80 * (1.0 - t * 0.85)
            pts.append((cx + np.cos(a) * q, cy + np.sin(a) * q * 0.9))
        sd = polyline_sd(pts, [rr * 0.17] * len(pts))
        cv.over(aa(sd) * m, C('#ff7d96'), 0.95)
        h = relief(d, rr * 0.7)
        cv.add(m * np.clip(facing(h, -0.55, -0.83, 1.6), 0, 1), C('#ffffff'), 0.45)
        cv.mul(m * np.clip(-facing(h, -0.55, -0.83, 1.6), 0, 1), C('#b9bec8'), 0.4)

    naruto(0.398, 0.400, 0.030, 0.6)
    naruto(0.760, 0.282, 0.024, -0.4)

    # --- chashu pork
    def chashu(cx, cy, rr, rot):
        d = sd_ellipse(cx, cy, rr, rr * 0.84, rot)
        m = aa(d)
        cv.over_img(m, ramp(C('#e8a98e'), C('#b9704f'), axis_t((cx - rr, cy - rr),
                                                              (cx + rr, cy + rr))))
        cv.over(aa(np.abs(sd_ellipse(cx, cy, rr * 0.93, rr * 0.78, rot)) - rr * 0.07) * m,
                C('#fff0dd'), 0.8)
        # marbling
        pts = [(cx - rr * 0.5, cy + rr * 0.1), (cx, cy - rr * 0.2), (cx + rr * 0.5, cy + rr * 0.15)]
        sd = polyline_sd(catmull(pts, 10), [rr * 0.10] * 31)
        cv.over(aa(sd) * m, C('#ffe2cc'), 0.55)
        h = relief(d, rr * 0.7)
        cv.add(m * np.clip(facing(h, -0.55, -0.83, 1.6), 0, 1), C('#ffd9bd'), 0.5)

    chashu(0.300, 0.612, 0.040, -0.5)
    chashu(0.862, 0.700, 0.034, 0.7)

    # --- scallion rings
    def scallion(cx, cy, rr, rot):
        ring = np.abs(sd_ellipse(cx, cy, rr, rr * 0.62, rot)) - rr * 0.30
        m = aa(ring)
        cv.over_img(m, ramp(C('#9fd45a'), C('#4f8f2c'), axis_t((cx - rr, cy - rr),
                                                              (cx + rr, cy + rr))))
        cv.add(m * np.clip(facing(relief(ring, rr * 0.3), -0.55, -0.83, 2.2), 0, 1),
               C('#e4ffb0'), 0.5)

    for (sx, sy, sr, sa) in [(0.432, 0.332, 0.019, 0.3), (0.535, 0.555, 0.016, -0.6),
                             (0.726, 0.372, 0.014, 0.9), (0.355, 0.512, 0.013, 1.5),
                             (0.676, 0.246, 0.015, -0.2), (0.498, 0.772, 0.014, 0.5),
                             (0.845, 0.470, 0.013, 1.1)]:
        scallion(sx, sy, sr, sa)

    # --- broth spheres
    rng = np.random.RandomState(5150)
    drops = [(0.372, 0.258, 0.021), (0.520, 0.300, 0.014), (0.470, 0.640, 0.017),
             (0.700, 0.620, 0.012), (0.262, 0.690, 0.013), (0.600, 0.236, 0.011),
             (0.790, 0.560, 0.010), (0.330, 0.430, 0.010), (0.560, 0.470, 0.009),
             (0.655, 0.690, 0.011), (0.880, 0.390, 0.012), (0.420, 0.720, 0.010)]
    for (dx, dy, dr) in drops:
        d = sd_circle(dx, dy, dr)
        m = aa(d)
        cv.over_img(m, ramp(C('#ffcb6e'), C('#d4821f'), axis_t((dx - dr, dy - dr),
                                                              (dx + dr, dy + dr))), 0.88)
        h = relief(d, dr)
        cv.add(m * np.clip(facing(h, -0.55, -0.83, 2.0), 0, 1), C('#fff0c8'), 0.7)
        cv.add(aa(sd_circle(dx - dr * 0.3, dy - dr * 0.32, dr * 0.26)), C('#ffffff'), 0.8)
        cv.add(aa(np.abs(d + dr * 0.08) - dr * 0.06) * smoothstep(dy, dy + dr, Y),
               BROTH, 0.5)
        cv.add(blur(m, 22), BROTH, 0.35)


def post(cv):
    """bloom, grade, vignette, grain."""
    img = cv.img
    lum = img.max(axis=2)
    hi = np.clip(lum - 0.75, 0, None)
    bloom = blur(hi, 36) * 1.0 + blur(hi, 90) * 0.7
    img += bloom[..., None] * np.array([1.0, 0.86, 0.66], np.float32) * 0.34

    # gentle warm/cool split grade
    t = axis_t((0.1, 0.1), (0.9, 0.95))[..., None]
    img *= (1.0 + (t - 0.5) * np.array([0.10, 0.0, -0.09], np.float32))

    # vignette
    r = np.hypot((X - 0.5) * 1.03, (Y - 0.5) * 1.03)
    img *= (1.0 - 0.52 * smoothstep(0.42, 0.86, r))[..., None]

    # contrast + saturation
    img = np.clip(img, 0, 6)
    g = img.mean(axis=2, keepdims=True)
    img = g + (img - g) * 1.12
    img = np.clip(img, 0, 6)
    img = img * (1.0 + 0.07) - 0.012

    srgb = linear_to_srgb(np.clip(img, 0, 1))
    # fine grain, kept low so the PNG stays small
    rng = np.random.RandomState(1024)
    grain = rng.rand(S // 2, S // 2).astype(np.float32) - 0.5
    grain = np.asarray(Image.fromarray(grain, mode='F').resize((S, S), Image.BILINEAR))
    srgb = np.clip(srgb + grain[..., None] * 0.006, 0, 1)
    return srgb


def render():
    cv = Canvas(SPACE)
    paint_cabin(cv)
    paint_window(cv)
    paint_suit(cv)
    paint_helmet(cv, back=True)
    paint_head(cv)
    paint_helmet(cv, back=False)
    paint_cup(cv)
    paint_noodles(cv)
    paint_chopsticks(cv)
    paint_food(cv)
    return post(cv)


def save(srgb, out_path, preview_path, out_size=1024):
    arr = (np.clip(srgb, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    im = Image.fromarray(arr, mode='RGB')
    if im.size[0] != out_size:
        im = im.resize((out_size, out_size), Image.LANCZOS)
    limit = 1024 * 1024
    im.save(out_path, format='PNG', optimize=True)
    size = os.path.getsize(out_path)
    if size > limit:
        for colors in (256, 192, 128):
            q = im.convert('P', palette=Image.ADAPTIVE, colors=colors)
            q.save(out_path, format='PNG', optimize=True)
            size = os.path.getsize(out_path)
            print('  quantised to %d colours -> %d bytes' % (colors, size))
            if size <= limit:
                break
    if preview_path:
        im.resize((300, 300), Image.LANCZOS).save(preview_path, format='PNG')
    return im.size, size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ss', type=int, default=2048, help='supersample resolution')
    ap.add_argument('--out', default=None)
    ap.add_argument('--size', type=int, default=1024)
    args = ap.parse_args()

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = args.out or os.path.join(here, 'entry.png')
    preview = os.path.join(here, 'preview_300.png')

    init_grid(args.ss)
    srgb = render()
    dims, size = save(srgb, out, preview, args.size)
    print('wrote %s %sx%s %d bytes' % (out, dims[0], dims[1], size))
    return 0


if __name__ == '__main__':
    sys.exit(main())
