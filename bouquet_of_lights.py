"""
Bouquet of Lights — Procedural 3D Glowing Particle Bouquet Renderer
====================================================================
Pure mathematical 3D geometry & animation rendered with NumPy (geometry,
perspective projection, Depth-of-Field energy-conserving splatting,
additive HDR blending, filmic tone mapping), OpenCV Gaussian blur bloom,
and FFmpeg MP4 video encoding.

Usage:
    # Render a single still preview frame (default t=8.9s):
    python bouquet_of_lights.py --preview

    # Render a still frame at a specific timestamp:
    python bouquet_of_lights.py --preview --time 19.4 --out preview_title.png

    # Render the full 1080x1920, 30fps, 20s MP4 video:
    python bouquet_of_lights.py --render-video
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ==============================================================================
# EDIT ALL SCENE COLOURS IN THIS SINGLE LIST (12 hex entries):
#   [0] Rose Pink          (#ff4d88)   [6]  Fairy Lights          (#ffd57a)
#   [1] Rose Cream         (#ffe8c8)   [7]  Snowflakes & Sparkles (#f0f7ff)
#   [2] Gold Leaves        (#ffc777)   [8]  Background Maroon     (#260512)
#   [3] Wrap Deep Pink     (#c22e68)   [9]  Background Black      (#030104)
#   [4] White Ribbon       (#ffffff)   [10] Shift Palette Gold    (#ffb338)
#   [5] Tiny Blossoms      (#ffd9eb)   [11] Shift Palette Orange  (#ff5c1a)
# ==============================================================================
COLORS = ["#ff4d88", "#ffe8c8", "#ffc777", "#c22e68", "#ffffff", "#ffd9eb", "#ffd57a", "#f0f7ff", "#260512", "#030104", "#ffb338", "#ff5c1a"]


# Video & output configuration
WIDTH = 1080
HEIGHT = 1920
FPS = 30
DURATION = 20.0
TOTAL_FRAMES = int(round(FPS * DURATION))

# Point budget (165,000 points total)
N_ROSES = 10
PTS_PER_ROSE = 7500          # 75,000
PTS_LEAVES = 16000           # 16,000
PTS_BLOSSOMS = 18000         # 18,000
PTS_WRAP = 28000             # 28,000
PTS_RIBBON = 11000           # 11,000
PTS_FAIRY_LIGHTS = 9000      #  9,000
PTS_SNOW_SPARKLES = 8000     #  8,000 -> Grand total: 165,000 points

SEED = 20261228
GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))


# ==============================================================================
# Color & Easing Utilities
# ==============================================================================

def hex_to_linear_rgb(hex_str: str) -> np.ndarray:
    """Convert #RRGGBB hex string to linear-space float32 RGB array [0..1]."""
    s = hex_str.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    r = int(s[0:2], 16) / 255.0
    g = int(s[2:4], 16) / 255.0
    b = int(s[4:6], 16) / 255.0
    srgb = np.array([r, g, b], dtype=np.float32)
    return np.power(np.clip(srgb, 0.0, 1.0), 2.2).astype(np.float32)


def parse_palette() -> list[np.ndarray]:
    if len(COLORS) < 12:
        raise ValueError(f"COLORS must contain 12 hex strings, got {len(COLORS)}")
    return [hex_to_linear_rgb(c) for c in COLORS]


def smoothstep(edge0: float, edge1: float, x: float | np.ndarray) -> float | np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smootherstep(edge0: float, edge1: float, x: float | np.ndarray) -> float | np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-8), 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def ease_out_cubic(x: float | np.ndarray) -> float | np.ndarray:
    t = np.clip(x, 0.0, 1.0)
    return 1.0 - np.power(1.0 - t, 3.0)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def orthonormal_basis_from_up(up_vec: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix whose local +Y axis aligns with unit vector up_vec."""
    y_axis = up_vec / (np.linalg.norm(up_vec) + 1e-9)
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(y_axis, ref))) > 0.92:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    x_axis = np.cross(ref, y_axis)
    x_axis /= np.linalg.norm(x_axis) + 1e-9
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= np.linalg.norm(z_axis) + 1e-9
    return np.stack([x_axis, y_axis, z_axis], axis=1).astype(np.float32)


# ==============================================================================
# Procedural Geometry Generators (Pure Math & NumPy)
# ==============================================================================

def compute_rose_anchors(rng: np.random.Generator) -> list[dict[str, Any]]:
    """
    Place 10 roses across a dome via golden-angle spiral + tangent repulsion
    so each rose sits cleanly separated without merging into neighbors.
    Alternating indices 0..9 yield 5 pink and 5 cream roses.
    """
    pts_2d = np.zeros((N_ROSES, 2), dtype=np.float64)
    for i in range(N_ROSES):
        if i == 0:
            pts_2d[i] = [0.0, 0.0]
        else:
            r = 0.68 * math.sqrt(i / (N_ROSES - 1.0))
            ang = i * GOLDEN_ANGLE + 0.35
            pts_2d[i] = [r * math.cos(ang), r * math.sin(ang)]

    min_dist = 0.50
    for _ in range(180):
        forces = np.zeros_like(pts_2d)
        for i in range(N_ROSES):
            for j in range(i + 1, N_ROSES):
                diff = pts_2d[i] - pts_2d[j]
                d = math.hypot(diff[0], diff[1]) + 1e-9
                if d < min_dist:
                    push = (min_dist - d) * 0.28 / d
                    forces[i] += diff * push
                    forces[j] -= diff * push
            forces[i] -= pts_2d[i] * 0.024
        forces[0] *= 0.20
        pts_2d += forces
        radii = np.linalg.norm(pts_2d, axis=1)
        over = radii > 0.70
        if np.any(over):
            pts_2d[over] *= (0.70 / radii[over])[:, None]

    # Dome nestled tightly into the wrap collar (y ~ 0.42..0.84)
    anchors: list[dict[str, Any]] = []
    for i in range(N_ROSES):
        x, z = float(pts_2d[i, 0]), float(pts_2d[i, 1])
        r2 = x * x + z * z
        r = math.sqrt(r2)
        y = 0.84 - 0.72 * r2

        tilt = 0.92 * r
        ang = math.atan2(z, x) if r > 1e-6 else 0.0
        up_vec = np.array(
            [math.sin(tilt) * math.cos(ang), math.cos(tilt), math.sin(tilt) * math.sin(ang)],
            dtype=np.float32,
        )
        rot = orthonormal_basis_from_up(up_vec)
        scale = float(0.202 - 0.012 * r + rng.uniform(-0.004, 0.004))
        anchors.append(
            {
                "index": i,
                "is_pink": (i % 2 == 0),
                "pos": np.array([x, y, z], dtype=np.float32),
                "rot": rot,
                "scale": scale,
                "phase": float(rng.uniform(0.0, 2.0 * math.pi)),
            }
        )
    return anchors


def generate_roses_template(
    anchors: list[dict[str, Any]],
    palette: list[np.ndarray],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """
    Precompute canonical parametric attributes (u, v, layer, phi, etc.) for
    all 75,000 rose points. Petal body stays softly shadowed so bright curled
    petal edges remain sharp and every rose reads distinctly.
    """
    n_petals = 26
    pts_per_petal = 285
    pts_petal_total = n_petals * pts_per_petal  # 7410
    pts_core = PTS_PER_ROSE - pts_petal_total    # 90
    total_pts = N_ROSES * PTS_PER_ROSE           # 75,000

    u_all = np.empty(total_pts, dtype=np.float32)
    v_all = np.empty(total_pts, dtype=np.float32)
    sp_all = np.empty(total_pts, dtype=np.float32)
    phi_all = np.empty(total_pts, dtype=np.float32)
    scale_all = np.empty(total_pts, dtype=np.float32)
    is_core = np.zeros(total_pts, dtype=bool)
    base_col = np.empty((total_pts, 3), dtype=np.float32)
    rim_col = np.empty((total_pts, 3), dtype=np.float32)
    rose_pos = np.empty((total_pts, 3), dtype=np.float32)
    rose_rot = np.empty((total_pts, 3, 3), dtype=np.float32)
    brightness = np.empty(total_pts, dtype=np.float32)
    twinkle_phase = rng.uniform(0.0, 2.0 * math.pi, size=total_pts).astype(np.float32)
    twinkle_speed = rng.uniform(1.6, 4.0, size=total_pts).astype(np.float32)

    pink_col = palette[0]
    cream_col = palette[1]
    gold_col = palette[2]
    white_col = palette[4]

    idx = 0
    for anchor in anchors:
        col_main = pink_col if anchor["is_pink"] else cream_col
        col_deep = (
            col_main * np.array([0.72, 0.36, 0.56], dtype=np.float32)
            if anchor["is_pink"]
            else col_main * np.array([0.88, 0.60, 0.38], dtype=np.float32)
        )
        col_edge = np.clip(col_main * 0.80 + white_col * 0.25, 0.0, 2.0).astype(np.float32)

        for p in range(n_petals):
            sp = p / (n_petals - 1.0)
            phi_p = p * GOLDEN_ANGLE + anchor["phase"]

            # 60% velvety body, 30% bright curled upper rim, 10% side rim
            n_body = int(pts_per_petal * 0.60)
            n_rim = int(pts_per_petal * 0.30)
            n_side = pts_per_petal - n_body - n_rim

            u_b = rng.uniform(-1.0, 1.0, size=n_body)
            u_b = np.sign(u_b) * np.power(np.abs(u_b), 0.78)
            v_b = 1.0 - np.power(rng.uniform(0.0, 1.0, size=n_body), 1.45)

            u_r = rng.uniform(-0.98, 0.98, size=n_rim)
            v_r = rng.uniform(0.935, 1.0, size=n_rim)

            side_sign = np.where(rng.random(n_side) < 0.5, -1.0, 1.0)
            u_s = side_sign * rng.uniform(0.88, 1.0, size=n_side)
            v_s = rng.uniform(0.22, 0.98, size=n_side)

            u_p = np.concatenate([u_b, u_r, u_s]).astype(np.float32)
            v_p = np.concatenate([v_b, v_r, v_s]).astype(np.float32)

            sl = slice(idx, idx + pts_per_petal)
            u_all[sl] = u_p
            v_all[sl] = v_p
            sp_all[sl] = sp
            phi_all[sl] = phi_p
            scale_all[sl] = anchor["scale"]
            rose_pos[sl] = anchor["pos"]
            rose_rot[sl] = anchor["rot"]

            t_depth = np.clip(0.25 * sp + 0.75 * v_p, 0.0, 1.0)[:, None]
            c_mix = col_deep * (1.0 - t_depth) + col_main * t_depth
            rim_w = smoothstep(0.88, 1.0, v_p)
            side_w = smoothstep(0.86, 1.0, np.abs(u_p)) * smoothstep(0.25, 0.75, v_p)
            edge_glow = np.maximum(rim_w, 0.65 * side_w)

            base_col[sl] = c_mix
            rim_col[sl] = col_edge
            # Keep interior body light subtle (0.20..0.38) so curled rim (0.95..1.18) pops cleanly
            body_luma = 0.16 + 0.22 * v_p
            brightness[sl] = (body_luma + 0.78 * edge_glow) * (0.82 + 0.22 * sp)
            idx += pts_per_petal

        sl_c = slice(idx, idx + pts_core)
        ang_c = rng.uniform(0.0, 2.0 * math.pi, size=pts_core)
        rad_c = np.sqrt(rng.uniform(0.0, 1.0, size=pts_core)) * 0.20 * anchor["scale"]
        u_all[sl_c] = rad_c * np.cos(ang_c)
        v_all[sl_c] = rng.uniform(0.20, 0.44, size=pts_core) * anchor["scale"]
        sp_all[sl_c] = rad_c * np.sin(ang_c)
        phi_all[sl_c] = 0.0
        scale_all[sl_c] = anchor["scale"]
        is_core[sl_c] = True
        rose_pos[sl_c] = anchor["pos"]
        rose_rot[sl_c] = anchor["rot"]
        base_col[sl_c] = col_main * 0.45 + gold_col * 0.55
        rim_col[sl_c] = gold_col
        brightness[sl_c] = rng.uniform(0.55, 0.95, size=pts_core)
        idx += pts_core

    return {
        "u": u_all,
        "v": v_all,
        "sp": sp_all,
        "phi": phi_all,
        "scale": scale_all,
        "is_core": is_core,
        "base_col": base_col,
        "rim_col": rim_col,
        "rose_pos": rose_pos,
        "rose_rot": rose_rot,
        "brightness": brightness,
        "twinkle_phase": twinkle_phase,
        "twinkle_speed": twinkle_speed,
    }


def evaluate_roses_3d(tpl: dict[str, np.ndarray], bloom: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluate parametric curled 3D rose coordinates and outward radial normals.
    Petals use rounded upper-cap geometry so top rims form broad curved rose
    petal arcs rather than pinching to sharp tips.
    """
    u = tpl["u"]
    v = np.clip(tpl["v"], 0.0, 1.0)
    sp = np.clip(tpl["sp"], 0.0, 1.0)
    phi = tpl["phi"]
    scale = tpl["scale"]
    core_mask = tpl["is_core"]

    bp = np.clip((bloom * 1.28 - (1.0 - sp) * 0.28), 0.0, 1.0)
    bp = bp * bp * (3.0 - 2.0 * bp)

    r0 = scale * (0.045 + 0.16 * np.power(sp, 1.15) + 0.09 * bp * sp)
    alpha_closed = 0.08 + 0.20 * sp
    alpha_open = 0.18 + 1.02 * np.power(sp, 0.88)
    alpha = (1.0 - bp) * alpha_closed + bp * alpha_open

    # Broad rounded top cap: upper corners curve smoothly downward instead of pinching at v=1
    v_cap = v * (1.0 - 0.22 * u * u)
    w_v = np.power(np.clip(v_cap, 0.0, 1.0), 0.44) * (0.50 + 0.50 * np.sin(0.5 * math.pi * np.clip(v_cap, 0.0, 1.0)))
    arc_span = (1.08 - 0.34 * sp) * (0.85 + 0.20 * bp)
    theta = phi + u * w_v * arc_span

    length = scale * (0.56 + 0.52 * np.power(sp, 0.85))
    dist = v_cap * length

    cup_r = scale * 0.11 * np.sin(math.pi * v_cap) * (1.0 - 0.75 * u * u) * (0.35 + 0.65 * sp)
    curl_t = np.maximum(0.0, (v_cap - 0.54) / 0.46)
    curl = scale * (0.03 + 0.25 * bp * np.power(sp, 0.62)) * (curl_t * curl_t) * (0.72 + 0.28 * u * u)
    ruffle = scale * 0.016 * sp * bp * (v_cap * v_cap) * np.cos(2.5 * math.pi * u + 1.4 * sp)

    r_cyl = r0 + dist * np.sin(alpha) + cup_r + 0.88 * curl + ruffle
    y_loc = dist * np.cos(alpha) - 0.92 * curl + 0.03 * scale * sp * (1.0 - v_cap)
    x_loc = r_cyl * np.cos(theta)
    z_loc = r_cyl * np.sin(theta)

    x_loc = np.where(core_mask, tpl["u"], x_loc)
    y_loc = np.where(core_mask, tpl["v"], y_loc)
    z_loc = np.where(core_mask, tpl["sp"], z_loc)

    local = np.stack([x_loc, y_loc, z_loc], axis=1)
    world = np.einsum("nij,nj->ni", tpl["rose_rot"], local) + tpl["rose_pos"]

    nrm_loc = np.stack([np.cos(theta) * 0.82, np.full_like(theta, 0.56), np.sin(theta) * 0.82], axis=1)
    normals = np.einsum("nij,nj->ni", tpl["rose_rot"], nrm_loc)
    return world.astype(np.float32), normals.astype(np.float32)


def generate_gold_leaves_template(
    palette: list[np.ndarray],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """
    Generate 18 softly curved botanical rose leaves nestled neatly around the
    rose collar just above the wrap lip.
    """
    n_leaves = 18
    pts_per_leaf = PTS_LEAVES // n_leaves
    remainder = PTS_LEAVES - pts_per_leaf * n_leaves

    gold_col = palette[2]
    cream_col = palette[1]

    u_all = np.empty(PTS_LEAVES, dtype=np.float32)
    v_all = np.empty(PTS_LEAVES, dtype=np.float32)
    leaf_len = np.empty(PTS_LEAVES, dtype=np.float32)
    leaf_wid = np.empty(PTS_LEAVES, dtype=np.float32)
    leaf_pos = np.empty((PTS_LEAVES, 3), dtype=np.float32)
    leaf_rot = np.empty((PTS_LEAVES, 3, 3), dtype=np.float32)
    leaf_nrm = np.empty((PTS_LEAVES, 3), dtype=np.float32)
    base_col = np.empty((PTS_LEAVES, 3), dtype=np.float32)
    brightness = np.empty(PTS_LEAVES, dtype=np.float32)

    idx = 0
    for i in range(n_leaves):
        cnt = pts_per_leaf + (1 if i < remainder else 0)
        is_outer = i < 12
        if is_outer:
            ang = i * (2.0 * math.pi / 12.0) + rng.uniform(-0.10, 0.10)
            rad = rng.uniform(0.63, 0.72)
            y_pos = rng.uniform(0.45, 0.54)
            tilt = rng.uniform(0.72, 0.94)
            l_len = rng.uniform(0.24, 0.30)
            l_wid = rng.uniform(0.115, 0.140)
        else:
            ang = (i - 12) * (2.0 * math.pi / 6.0) + 0.30 + rng.uniform(-0.12, 0.12)
            rad = rng.uniform(0.48, 0.57)
            y_pos = rng.uniform(0.55, 0.65)
            tilt = rng.uniform(0.52, 0.74)
            l_len = rng.uniform(0.21, 0.26)
            l_wid = rng.uniform(0.098, 0.122)

        up_vec = np.array(
            [math.sin(tilt) * math.cos(ang), math.cos(tilt), math.sin(tilt) * math.sin(ang)],
            dtype=np.float32,
        )
        side_axis = np.array([-math.sin(ang), 0.0, math.cos(ang)], dtype=np.float32)
        y_axis = up_vec / (np.linalg.norm(up_vec) + 1e-9)
        z_axis = np.cross(side_axis, y_axis)
        z_axis /= np.linalg.norm(z_axis) + 1e-9
        x_axis = np.cross(y_axis, z_axis)
        rot = np.stack([x_axis, y_axis, z_axis], axis=1).astype(np.float32)

        # Rich interior leaf lamina fill (62%) + feather veins (22%) + gentle luminous rim (16%)
        n_edge = int(cnt * 0.16)
        n_vein = int(cnt * 0.22)
        n_body = cnt - n_edge - n_vein

        v_e = rng.uniform(0.04, 1.0, size=n_edge)
        u_e = np.where(rng.random(n_edge) < 0.5, -1.0, 1.0) * rng.uniform(0.92, 1.0, size=n_edge)

        n_mid = n_vein // 3
        n_lat = n_vein - n_mid
        v_m = rng.uniform(0.02, 0.96, size=n_mid)
        u_m = rng.normal(0.0, 0.032, size=n_mid)
        vein_bases = rng.choice(np.array([0.16, 0.32, 0.48, 0.64, 0.80]), size=n_lat)
        vein_t = rng.uniform(0.0, 0.92, size=n_lat)
        vein_sign = np.where(rng.random(n_lat) < 0.5, -1.0, 1.0)
        u_l = vein_sign * vein_t
        v_l = np.clip(vein_bases + 0.15 * vein_t + rng.normal(0.0, 0.015, size=n_lat), 0.02, 0.98)

        v_b = np.power(rng.uniform(0.03, 0.99, size=n_body), 0.85)
        u_b = rng.uniform(-0.92, 0.92, size=n_body)

        u_leaf = np.concatenate([u_e, u_m, u_l, u_b]).astype(np.float32)
        v_leaf = np.concatenate([v_e, v_m, v_l, v_b]).astype(np.float32)

        sl = slice(idx, idx + cnt)
        u_all[sl] = u_leaf
        v_all[sl] = v_leaf
        leaf_len[sl] = l_len
        leaf_wid[sl] = l_wid
        leaf_pos[sl] = np.array([rad * math.cos(ang), y_pos, rad * math.sin(ang)], dtype=np.float32)
        leaf_rot[sl] = rot
        leaf_nrm[sl] = y_axis

        edge_mask = np.abs(u_leaf) > 0.88
        vein_mask = np.abs(u_leaf) < 0.07
        col_l = np.where(edge_mask[:, None], gold_col * 0.84 + cream_col * 0.22, gold_col)
        base_col[sl] = col_l
        brightness[sl] = np.where(edge_mask, 0.82, np.where(vein_mask, 0.78, 0.52))
        idx += cnt

    return {
        "u": u_all,
        "v": v_all,
        "len": leaf_len,
        "wid": leaf_wid,
        "pos": leaf_pos,
        "rot": leaf_rot,
        "normals": leaf_nrm,
        "base_col": base_col,
        "brightness": brightness,
        "twinkle_phase": rng.uniform(0.0, 2.0 * math.pi, size=PTS_LEAVES).astype(np.float32),
        "twinkle_speed": rng.uniform(1.8, 3.6, size=PTS_LEAVES).astype(np.float32),
    }


def evaluate_leaves_3d(tpl: dict[str, np.ndarray], bloom: float) -> np.ndarray:
    u = tpl["u"]
    v = np.clip(tpl["v"], 0.0, 1.0)
    open_f = 0.35 + 0.65 * smoothstep(0.0, 1.0, bloom)
    # Rounded-ovate rose leaflet silhouette (never spiky triangles)
    w_profile = np.power(np.maximum(0.0, np.sin(math.pi * np.power(v, 0.52))), 0.68) * (1.0 - 0.14 * v)
    sway = 0.022 * tpl["len"] * np.sin(math.pi * v)
    x_loc = u * w_profile * tpl["wid"] * (0.72 + 0.28 * open_f) + sway
    arch = -0.14 * open_f * np.power(v, 1.8) + 0.028 * np.abs(u) * w_profile
    y_loc = v * tpl["len"] * (0.82 + 0.18 * open_f)
    z_loc = arch + 0.06 * (1.0 - open_f) * v

    local = np.stack([x_loc, y_loc, z_loc], axis=1)
    return (np.einsum("nij,nj->ni", tpl["rot"], local) + tpl["pos"]).astype(np.float32)


def generate_tiny_blossoms(
    palette: list[np.ndarray],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """
    Generate 150 delicate 5-petal starry blossoms arranged along the upper outer
    collar of the bouquet (above the wrap rim, around the roses & gold leaves).
    """
    n_blossoms = 150
    pts_per_blossom = PTS_BLOSSOMS // n_blossoms  # 120
    blossom_col = palette[5]
    cream_col = palette[1]
    pink_col = palette[0]
    gold_col = palette[2]

    xyz_closed = np.empty((PTS_BLOSSOMS, 3), dtype=np.float32)
    xyz_open = np.empty((PTS_BLOSSOMS, 3), dtype=np.float32)
    normals = np.empty((PTS_BLOSSOMS, 3), dtype=np.float32)
    base_col = np.empty((PTS_BLOSSOMS, 3), dtype=np.float32)
    brightness = np.empty(PTS_BLOSSOMS, dtype=np.float32)

    idx = 0
    for b in range(n_blossoms):
        cluster_idx = b // 6
        c_ang = cluster_idx * (2.0 * math.pi / 25.0) + (0.10 if cluster_idx % 2 else -0.06)
        c_rad = 0.78 + 0.07 * math.sin(cluster_idx * 1.9)
        c_y = 0.50 + 0.12 * math.cos(cluster_idx * 2.1)

        b_ang = c_ang + rng.uniform(-0.16, 0.16)
        b_rad = c_rad + rng.uniform(-0.08, 0.12)
        b_y = c_y + rng.uniform(-0.06, 0.15)

        center_open = np.array([b_rad * math.cos(b_ang), b_y, b_rad * math.sin(b_ang)], dtype=np.float32)
        center_closed = np.array([b_rad * 0.72 * math.cos(b_ang), b_y - 0.04, b_rad * 0.72 * math.sin(b_ang)], dtype=np.float32)

        out_normal = np.array([0.80 * math.cos(b_ang), 0.62, 0.80 * math.sin(b_ang)], dtype=np.float32)
        out_normal += rng.normal(0.0, 0.14, size=3).astype(np.float32)
        out_normal /= np.linalg.norm(out_normal) + 1e-9
        rot = orthonormal_basis_from_up(out_normal)

        pet_rot = rng.uniform(0.0, 2.0 * math.pi)
        b_scale = rng.uniform(0.038, 0.062)

        n_pet = 90
        n_ctr = 14
        n_stem = pts_per_blossom - n_pet - n_ctr

        petal_id = np.repeat(np.arange(5), n_pet // 5)
        t_theta = petal_id * (2.0 * math.pi / 5.0) + pet_rot
        p_r = np.sqrt(rng.uniform(0.18, 1.0, size=n_pet)) * b_scale
        p_w = rng.normal(0.0, 0.22, size=n_pet)
        ang_pt = t_theta + p_w * (1.0 - 0.3 * p_r / b_scale)
        cup = 0.24 * (p_r * p_r) / b_scale

        loc_pet = np.stack([p_r * np.cos(ang_pt), cup, p_r * np.sin(ang_pt)], axis=1)
        loc_pet_closed = loc_pet * np.array([0.45, 1.35, 0.45], dtype=np.float32)

        ang_c = rng.uniform(0.0, 2.0 * math.pi, size=n_ctr)
        rad_c = np.sqrt(rng.uniform(0.0, 1.0, size=n_ctr)) * b_scale * 0.24
        loc_ctr = np.stack([rad_c * np.cos(ang_c), rng.uniform(0.0, 0.008, size=n_ctr), rad_c * np.sin(ang_c)], axis=1)

        t_s = rng.uniform(0.0, 1.0, size=n_stem)
        loc_stem = np.stack([rng.normal(0.0, 0.003, size=n_stem), -t_s * 0.11, rng.normal(0.0, 0.003, size=n_stem)], axis=1)

        loc_all_open = np.concatenate([loc_pet, loc_ctr, loc_stem], axis=0).astype(np.float32)
        loc_all_closed = np.concatenate([loc_pet_closed, loc_ctr * 0.6, loc_stem], axis=0).astype(np.float32)

        sl = slice(idx, idx + pts_per_blossom)
        xyz_open[sl] = loc_all_open @ rot.T + center_open
        xyz_closed[sl] = loc_all_closed @ rot.T + center_closed
        normals[sl] = out_normal

        tint = blossom_col * 0.65 + (pink_col if b % 3 == 0 else cream_col) * 0.35
        base_col[idx : idx + n_pet] = tint
        base_col[idx + n_pet : idx + n_pet + n_ctr] = gold_col * 0.65 + cream_col * 0.40
        base_col[idx + n_pet + n_ctr : idx + pts_per_blossom] = gold_col * 0.65

        brightness[idx : idx + n_pet] = rng.uniform(0.75, 1.25, size=n_pet)
        brightness[idx + n_pet : idx + n_pet + n_ctr] = 1.35
        brightness[idx + n_pet + n_ctr : idx + pts_per_blossom] = 0.45
        idx += pts_per_blossom

    return {
        "xyz_closed": xyz_closed,
        "xyz_open": xyz_open,
        "normals": normals,
        "base_col": base_col,
        "brightness": brightness,
        "twinkle_phase": rng.uniform(0.0, 2.0 * math.pi, size=PTS_BLOSSOMS).astype(np.float32),
        "twinkle_speed": rng.uniform(2.0, 4.5, size=PTS_BLOSSOMS).astype(np.float32),
    }


def generate_cone_wrap(
    palette: list[np.ndarray],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """
    Generate a fluted, layered florist cone paper wrap in deep pink (#c22e68)
    snugly cradling the rose dome right up to the collar rim, with smooth radial
    pleats and luminous folded upper paper edge.
    """
    wrap_col = palette[3]
    rose_pink = palette[0]
    white_col = palette[4]

    n_body = int(PTS_WRAP * 0.80)
    n_rim = int(PTS_WRAP * 0.14)
    n_pleat = PTS_WRAP - n_body - n_rim

    # Height parameter s in [0, 1] from bottom skirt (y=-1.30) to top collar (y~+0.34..+0.52)
    s_b = np.power(rng.uniform(0.0, 1.0, size=n_body), 0.72)
    th_b = rng.uniform(0.0, 2.0 * math.pi, size=n_body)

    s_r = rng.uniform(0.968, 1.0, size=n_rim)
    th_r = rng.uniform(0.0, 2.0 * math.pi, size=n_rim)

    # Highlight along 7 soft radial paper fold ridges
    pleat_idx = rng.integers(0, 7, size=n_pleat)
    s_p = rng.uniform(0.28, 1.0, size=n_pleat)
    th_p = pleat_idx * (2.0 * math.pi / 7.0) - 0.07 * s_p + rng.normal(0.0, 0.032, size=n_pleat)

    s = np.concatenate([s_b, s_r, s_p]).astype(np.float32)
    th = np.concatenate([th_b, th_r, th_p]).astype(np.float32)

    above = np.maximum(0.0, (s - 0.38) / 0.62)
    below = np.maximum(0.0, (0.38 - s) / 0.38)

    r_waist = 0.175
    r_base = r_waist + 0.63 * np.power(above, 0.86) + 0.22 * np.power(below, 1.35)
    pleats = 0.034 * np.power(above, 1.15) * np.cos(7.0 * th + 0.5 * s) + 0.015 * below * np.cos(7.0 * th)
    r = r_base + pleats

    # Front rim rises cleanly to y=+0.38 to hug the outer roses tightly
    # while back collar flares softly to y=+0.52 behind the blooms
    back_lift = 0.12 * np.power(above, 1.35) * (-np.sin(th))
    scallop = 0.024 * np.power(above, 1.6) * np.cos(7.0 * th)
    y = -1.30 + 1.69 * s + back_lift + scallop

    x = r * np.cos(th)
    z = r * np.sin(th)
    xyz = np.stack([x, y, z], axis=1).astype(np.float32)
    normals = np.stack([np.cos(th), np.full_like(th, -0.35), np.sin(th)], axis=1).astype(np.float32)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9

    ridge_glow = np.power(np.maximum(0.0, np.cos(7.0 * th + 0.5 * s)), 3.0)
    rim_mask = np.zeros(PTS_WRAP, dtype=bool)
    rim_mask[n_body : n_body + n_rim] = True
    pleat_mask = np.zeros(PTS_WRAP, dtype=bool)
    pleat_mask[n_body + n_rim :] = True

    col = np.repeat(wrap_col[None, :], PTS_WRAP, axis=0)
    col = np.where(rim_mask[:, None], wrap_col * 0.72 + rose_pink * 0.34 + white_col * 0.08, col)
    col = np.where(pleat_mask[:, None], wrap_col * 0.80 + rose_pink * 0.24, col)

    brightness = 0.56 + 0.36 * above + 0.20 * ridge_glow + 0.22 * below
    bot_rim = s < 0.035
    brightness[bot_rim] = 0.88
    brightness[rim_mask] = 1.16
    brightness[pleat_mask] = 0.78

    return {
        "xyz": xyz.astype(np.float32),
        "normals": normals.astype(np.float32),
        "base_col": col.astype(np.float32),
        "brightness": brightness.astype(np.float32),
        "twinkle_phase": rng.uniform(0.0, 2.0 * math.pi, size=PTS_WRAP).astype(np.float32),
        "twinkle_speed": rng.uniform(1.4, 3.0, size=PTS_WRAP).astype(np.float32),
    }


def generate_white_ribbon(
    palette: list[np.ndarray],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """
    Generate a white satin ribbon bow at the pinched waist (y=-0.66, z=+0.18):
    waist collar band + center knot + two figure-8 loops + two flowing V-cut tails.
    """
    white_col = palette[4]
    cream_col = palette[1]

    n_band = int(PTS_RIBBON * 0.18)    # 1980
    n_knot = int(PTS_RIBBON * 0.11)    # 1210
    n_loops = int(PTS_RIBBON * 0.39)   # 4290
    n_tails = PTS_RIBBON - n_band - n_knot - n_loops  # 3520

    parts_xyz: list[np.ndarray] = []
    parts_nrm: list[np.ndarray] = []
    parts_br: list[np.ndarray] = []
    parts_tail_flag: list[np.ndarray] = []
    parts_tail_t: list[np.ndarray] = []

    waist_y = -0.66
    waist_r = 0.178

    # 1) Waist band hugging the cone waist (with outward radial normals for depth dimming)
    th_b = rng.uniform(0.0, 2.0 * math.pi, size=n_band)
    w_b = rng.uniform(-1.0, 1.0, size=n_band)
    edge_b = np.abs(w_b) > 0.78
    r_b = waist_r + 0.008 * (1.0 - w_b * w_b)
    xyz_band = np.stack([r_b * np.cos(th_b), waist_y + 0.032 * w_b, r_b * np.sin(th_b)], axis=1)
    nrm_band = np.stack([np.cos(th_b), np.zeros_like(th_b), np.sin(th_b)], axis=1)
    parts_xyz.append(xyz_band)
    parts_nrm.append(nrm_band)
    parts_br.append(np.where(edge_b, 0.96, 0.62))
    parts_tail_flag.append(np.zeros(n_band, dtype=bool))
    parts_tail_t.append(np.zeros(n_band, dtype=np.float32))

    # 2) Plump center knot at front (+Z)
    u_k = rng.uniform(-1.0, 1.0, size=n_knot)
    v_k = rng.uniform(-1.0, 1.0, size=n_knot)
    x_k = 0.054 * u_k
    y_k = waist_y + 0.048 * v_k * np.sqrt(np.maximum(0.0, 1.0 - 0.35 * u_k * u_k))
    z_k = (waist_r + 0.028) + 0.044 * np.sqrt(np.maximum(0.0, 1.0 - 0.75 * u_k * u_k)) * (1.0 - 0.35 * v_k * v_k)
    parts_xyz.append(np.stack([x_k, y_k, z_k], axis=1))
    parts_nrm.append(np.repeat(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), n_knot, axis=0))
    parts_br.append(0.90 + 0.32 * (np.abs(u_k) > 0.75))
    parts_tail_flag.append(np.zeros(n_knot, dtype=bool))
    parts_tail_t.append(np.zeros(n_knot, dtype=np.float32))

    # 3) Two sculpted bow loops (left and right)
    n_per_loop = n_loops // 2
    for idx_side, sign_x in enumerate((-1.0, 1.0)):
        cnt = n_per_loop if idx_side == 0 else (n_loops - n_per_loop)
        t = rng.uniform(0.0, 2.0 * math.pi, size=cnt)
        raw_w = rng.uniform(-1.0, 1.0, size=cnt)
        w = np.where(rng.random(cnt) < 0.35, np.sign(raw_w) * rng.uniform(0.84, 1.0, size=cnt), raw_w)

        sin_t = np.sin(t)
        cos_t = np.cos(t)
        reach = 0.5 * (1.0 - cos_t)
        cx = sign_x * (0.04 + 0.38 * reach)
        cy = waist_y + 0.142 * sin_t * np.power(np.maximum(0.0, reach), 0.55) + 0.025 * reach
        cz = (waist_r + 0.036) + 0.092 * np.sin(0.5 * t) * (1.0 - 0.32 * reach)

        rib_half_w = 0.018 + 0.062 * np.power(np.maximum(0.0, reach), 0.65)
        wy = w * rib_half_w * (0.78 + 0.22 * cos_t)
        wz = w * rib_half_w * 0.58 * sin_t

        xyz_l = np.stack([cx, cy + wy, cz + wz], axis=1)
        parts_xyz.append(xyz_l)
        parts_nrm.append(np.repeat(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), cnt, axis=0))
        parts_br.append(np.where(np.abs(w) > 0.80, 1.24, 0.72))
        parts_tail_flag.append(np.zeros(cnt, dtype=bool))
        parts_tail_t.append(np.zeros(cnt, dtype=np.float32))

    # 4) Two flowing hanging tails with swallowtail V-cut tips
    n_per_tail = n_tails // 2
    for idx_side, sign_x in enumerate((-1.0, 1.0)):
        cnt = n_per_tail if idx_side == 0 else (n_tails - n_per_tail)
        raw_w = rng.uniform(-1.0, 1.0, size=cnt)
        w = np.where(rng.random(cnt) < 0.34, np.sign(raw_w) * rng.uniform(0.84, 1.0, size=cnt), raw_w)

        max_len = 0.90 + 0.10 * np.abs(w)
        s_t = rng.uniform(0.0, 1.0, size=cnt) * max_len
        tip_mask = rng.random(cnt) < 0.08
        s_t = np.where(tip_mask, max_len * rng.uniform(0.97, 1.0, size=cnt), s_t)

        cx = sign_x * (0.04 + 0.22 * np.power(np.maximum(0.0, s_t), 0.85) + 0.042 * np.sin(3.6 * s_t + (0.0 if sign_x < 0 else 0.7)))
        cy = waist_y - 0.60 * s_t
        cz = (waist_r + 0.038) + 0.070 * np.sin(2.4 * s_t) + 0.048 * s_t

        rib_half_w = 0.030 + 0.040 * np.power(np.maximum(0.0, s_t), 0.75)
        twist = 0.35 * sign_x * np.sin(2.5 * s_t)
        wx = w * rib_half_w * np.cos(twist)
        wz = w * rib_half_w * np.sin(twist)

        xyz_t = np.stack([cx + wx, cy, cz + wz], axis=1)
        parts_xyz.append(xyz_t)
        parts_nrm.append(np.repeat(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), cnt, axis=0))
        edge_t = (np.abs(w) > 0.82) | (s_t > max_len * 0.95)
        parts_br.append(np.where(edge_t, 1.24, 0.72))
        parts_tail_flag.append(np.ones(cnt, dtype=bool))
        parts_tail_t.append(s_t.astype(np.float32))

    xyz = np.concatenate(parts_xyz, axis=0).astype(np.float32)
    normals = np.concatenate(parts_nrm, axis=0).astype(np.float32)
    brightness = np.concatenate(parts_br, axis=0).astype(np.float32)
    is_tail = np.concatenate(parts_tail_flag, axis=0)
    tail_s = np.concatenate(parts_tail_t, axis=0)
    col = np.repeat((white_col * 0.92 + cream_col * 0.08)[None, :], PTS_RIBBON, axis=0).astype(np.float32)

    return {
        "xyz": xyz,
        "normals": normals,
        "base_col": col,
        "brightness": brightness,
        "is_tail": is_tail,
        "tail_s": tail_s,
        "twinkle_phase": rng.uniform(0.0, 2.0 * math.pi, size=PTS_RIBBON).astype(np.float32),
        "twinkle_speed": rng.uniform(1.6, 3.4, size=PTS_RIBBON).astype(np.float32),
    }


def generate_fairy_lights(
    palette: list[np.ndarray],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """
    Generate two intertwined spiral strings of fairy lights wrapping cleanly around
    the exterior of the paper cone and outer bouquet collar, with bright filament
    threads and 36 twinkling bulbs per spiral.
    """
    light_col = palette[6]
    white_col = palette[4]
    cream_col = palette[1]

    n_per_strand = PTS_FAIRY_LIGHTS // 2  # 4500
    n_bulbs = 36
    pts_per_bulb = 85                     # 3060
    n_wire = n_per_strand - n_bulbs * pts_per_bulb  # 1440

    parts_xyz: list[np.ndarray] = []
    parts_nrm: list[np.ndarray] = []
    parts_col: list[np.ndarray] = []
    parts_br: list[np.ndarray] = []
    parts_phase: list[np.ndarray] = []
    parts_speed: list[np.ndarray] = []

    def spiral_curve(s_arr: np.ndarray, strand_offset: float) -> tuple[np.ndarray, np.ndarray]:
        th = strand_offset + 2.40 * 2.0 * math.pi * s_arr
        y = -1.16 + 1.66 * s_arr
        above = np.maximum(0.0, (s_arr - 0.30) / 0.70)
        below = np.maximum(0.0, (0.30 - s_arr) / 0.30)
        r = 0.21 + 0.64 * np.power(above, 0.86) + 0.16 * np.power(below, 1.35) + 0.042
        r += 0.018 * np.sin(th * 2.0 + s_arr * 4.0)
        xyz = np.stack([r * np.cos(th), y, r * np.sin(th)], axis=1).astype(np.float32)
        nrm = np.stack([np.cos(th), np.zeros_like(th), np.sin(th)], axis=1).astype(np.float32)
        return xyz, nrm

    for strand_idx in range(2):
        offset = strand_idx * math.pi
        s_w = rng.uniform(0.0, 1.0, size=n_wire)
        xyz_w, nrm_w = spiral_curve(s_w, offset)
        xyz_w += rng.normal(0.0, 0.0035, size=(n_wire, 3)).astype(np.float32)
        parts_xyz.append(xyz_w)
        parts_nrm.append(nrm_w)
        parts_col.append(np.repeat((light_col * 0.90 + cream_col * 0.10)[None, :], n_wire, axis=0))
        parts_br.append(rng.uniform(0.55, 0.85, size=n_wire).astype(np.float32))
        parts_phase.append(rng.uniform(0.0, 2.0 * math.pi, size=n_wire).astype(np.float32))
        parts_speed.append(rng.uniform(1.5, 3.0, size=n_wire).astype(np.float32))

        s_bulbs = np.linspace(0.03, 0.98, n_bulbs) + rng.uniform(-0.006, 0.006, size=n_bulbs)
        bulb_centers, bulb_nrms = spiral_curve(s_bulbs, offset)
        for b in range(n_bulbs):
            b_phase = float(rng.uniform(0.0, 2.0 * math.pi))
            b_speed = float(rng.uniform(2.6, 5.6))

            u_dir = rng.normal(0.0, 1.0, size=(pts_per_bulb, 3)).astype(np.float32)
            u_dir /= np.linalg.norm(u_dir, axis=1, keepdims=True) + 1e-9
            is_inner = np.arange(pts_per_bulb) < 32
            rad = np.where(
                is_inner,
                rng.uniform(0.0, 0.010, size=pts_per_bulb),
                rng.uniform(0.010, 0.028, size=pts_per_bulb),
            ).astype(np.float32)

            xyz_b = bulb_centers[b][None, :] + u_dir * rad[:, None]
            col_b = np.where(
                is_inner[:, None],
                white_col * 0.60 + cream_col * 0.40,
                light_col * 0.92 + cream_col * 0.12,
            ).astype(np.float32)
            br_b = np.where(is_inner, 2.15, 0.68).astype(np.float32)

            parts_xyz.append(xyz_b)
            parts_nrm.append(np.repeat(bulb_nrms[b][None, :], pts_per_bulb, axis=0))
            parts_col.append(col_b)
            parts_br.append(br_b)
            parts_phase.append(np.full(pts_per_bulb, b_phase, dtype=np.float32))
            parts_speed.append(np.full(pts_per_bulb, b_speed, dtype=np.float32))

    return {
        "xyz": np.concatenate(parts_xyz, axis=0).astype(np.float32),
        "normals": np.concatenate(parts_nrm, axis=0).astype(np.float32),
        "base_col": np.concatenate(parts_col, axis=0).astype(np.float32),
        "brightness": np.concatenate(parts_br, axis=0).astype(np.float32),
        "twinkle_phase": np.concatenate(parts_phase, axis=0).astype(np.float32),
        "twinkle_speed": np.concatenate(parts_speed, axis=0).astype(np.float32),
    }


def generate_snow_and_sparkles(
    palette: list[np.ndarray],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """
    Generate falling crystalline 6-arm math snowflakes, soft snow bokeh motes,
    and twinkling shimmer sparkles across the 3D scene volume.
    """
    snow_col = palette[7]
    gold_col = palette[2]
    pink_col = palette[0]
    cream_col = palette[1]

    n_crystals = 44
    pts_per_crystal = 66          # 2904
    n_motes = 2596
    n_sparkles = PTS_SNOW_SPARKLES - n_crystals * pts_per_crystal - n_motes  # 2500

    parts_xyz: list[np.ndarray] = []
    parts_col: list[np.ndarray] = []
    parts_br: list[np.ndarray] = []
    parts_fall: list[np.ndarray] = []
    parts_drift: list[np.ndarray] = []
    parts_phase: list[np.ndarray] = []
    parts_speed: list[np.ndarray] = []
    parts_group: list[np.ndarray] = []

    # 1) 44 geometric 6-pointed snowflakes gently tilted toward front/up so arms stay visible
    for _ in range(n_crystals):
        cx = float(rng.uniform(-1.85, 1.85))
        cy = float(rng.uniform(-2.4, 2.4))
        cz = float(rng.uniform(-1.7, 2.4))
        c_size = float(rng.uniform(0.032, 0.064))
        fall_v = float(rng.uniform(0.14, 0.28))
        drift_p = float(rng.uniform(0.0, 2.0 * math.pi))

        # Keep crystal plane roughly tilted within +-40 deg of facing camera/up
        up = np.array([rng.uniform(-0.45, 0.45), rng.uniform(-0.35, 0.45), 1.0], dtype=np.float32)
        rot = orthonormal_basis_from_up(up)

        arms = np.repeat(np.arange(6), 11)
        arm_th = arms * (math.pi / 3.0) + rng.uniform(0.0, math.pi / 3.0)
        pos_along = np.tile(np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.55, 0.55, 0.78, 0.78, 0.35]), 6)
        branch_ang = np.tile(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.7, -0.7, 0.7, -0.7, 0.0]), 6)
        branch_off = np.tile(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.22, 0.22, 0.16, 0.16, 0.0]), 6)

        px = c_size * (pos_along * np.cos(arm_th) + branch_off * np.cos(arm_th + branch_ang))
        pz = c_size * (pos_along * np.sin(arm_th) + branch_off * np.sin(arm_th + branch_ang))
        py = np.zeros_like(px)
        loc = np.stack([px, py, pz], axis=1).astype(np.float32) @ rot.T + np.array([cx, cy, cz], dtype=np.float32)

        parts_xyz.append(loc)
        parts_col.append(np.repeat(snow_col[None, :], pts_per_crystal, axis=0))
        parts_br.append(np.full(pts_per_crystal, rng.uniform(0.75, 1.25), dtype=np.float32))
        parts_fall.append(np.full(pts_per_crystal, fall_v, dtype=np.float32))
        parts_drift.append(np.full(pts_per_crystal, drift_p, dtype=np.float32))
        parts_phase.append(np.full(pts_per_crystal, float(rng.uniform(0.0, 2.0 * math.pi)), dtype=np.float32))
        parts_speed.append(np.full(pts_per_crystal, float(rng.uniform(1.8, 4.0)), dtype=np.float32))
        parts_group.append(np.zeros(pts_per_crystal, dtype=np.int32))

    # 2) Falling snow motes across wide depth range for DoF bokeh
    mote_xyz = np.stack(
        [
            rng.uniform(-2.2, 2.2, size=n_motes),
            rng.uniform(-2.7, 2.7, size=n_motes),
            rng.uniform(-2.0, 2.8, size=n_motes),
        ],
        axis=1,
    ).astype(np.float32)
    parts_xyz.append(mote_xyz)
    parts_col.append(np.repeat(snow_col[None, :], n_motes, axis=0))
    parts_br.append(rng.uniform(0.42, 1.25, size=n_motes).astype(np.float32))
    parts_fall.append(rng.uniform(0.12, 0.32, size=n_motes).astype(np.float32))
    parts_drift.append(rng.uniform(0.0, 2.0 * math.pi, size=n_motes).astype(np.float32))
    parts_phase.append(rng.uniform(0.0, 2.0 * math.pi, size=n_motes).astype(np.float32))
    parts_speed.append(rng.uniform(1.6, 4.5, size=n_motes).astype(np.float32))
    parts_group.append(np.zeros(n_motes, dtype=np.int32))

    # 3) Shimmering sparkles hovering gently around the bouquet
    sp_r = np.power(rng.uniform(0.18, 1.0, size=n_sparkles), 0.72) * 1.60
    sp_th = rng.uniform(0.0, 2.0 * math.pi, size=n_sparkles)
    sp_y = rng.uniform(-1.85, 1.65, size=n_sparkles)
    sp_xyz = np.stack([sp_r * np.cos(sp_th), sp_y, sp_r * np.sin(sp_th)], axis=1).astype(np.float32)

    choice = rng.integers(0, 3, size=n_sparkles)
    sp_col = np.where(
        (choice == 0)[:, None],
        gold_col,
        np.where((choice == 1)[:, None], cream_col, pink_col * 0.7 + snow_col * 0.3),
    ).astype(np.float32)

    parts_xyz.append(sp_xyz)
    parts_col.append(sp_col)
    parts_br.append(rng.uniform(0.55, 1.55, size=n_sparkles).astype(np.float32))
    parts_fall.append(rng.uniform(-0.07, -0.02, size=n_sparkles).astype(np.float32))
    parts_drift.append(rng.uniform(0.0, 2.0 * math.pi, size=n_sparkles).astype(np.float32))
    parts_phase.append(rng.uniform(0.0, 2.0 * math.pi, size=n_sparkles).astype(np.float32))
    parts_speed.append(rng.uniform(3.0, 7.2, size=n_sparkles).astype(np.float32))
    parts_group.append(np.ones(n_sparkles, dtype=np.int32))

    return {
        "xyz0": np.concatenate(parts_xyz, axis=0).astype(np.float32),
        "base_col": np.concatenate(parts_col, axis=0).astype(np.float32),
        "brightness": np.concatenate(parts_br, axis=0).astype(np.float32),
        "fall_v": np.concatenate(parts_fall, axis=0).astype(np.float32),
        "drift_phase": np.concatenate(parts_drift, axis=0).astype(np.float32),
        "twinkle_phase": np.concatenate(parts_phase, axis=0).astype(np.float32),
        "twinkle_speed": np.concatenate(parts_speed, axis=0).astype(np.float32),
        "group": np.concatenate(parts_group, axis=0),
    }


def make_scatter_offsets(n: int, rng: np.random.Generator, radius: float = 2.3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate initial swirling scattered 3D positions & swirl phases for assembly."""
    ang = rng.uniform(0.0, 2.0 * math.pi, size=n)
    rad = np.power(rng.uniform(0.2, 1.0, size=n), 0.65) * radius
    y = rng.uniform(-2.4, 2.2, size=n)
    scatter = np.stack([rad * np.cos(ang), y, rad * np.sin(ang)], axis=1).astype(np.float32)
    swirl_dir = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=n)
    delay = rng.uniform(0.0, 0.38, size=n).astype(np.float32)
    return scatter, swirl_dir, delay


# ==============================================================================
# Scene Construction & Frame Evaluation
# ==============================================================================

class BouquetScene:
    def __init__(self) -> None:
        self.palette = parse_palette()
        rng = np.random.default_rng(SEED)

        self.anchors = compute_rose_anchors(rng)
        self.roses = generate_roses_template(self.anchors, self.palette, rng)
        self.leaves = generate_gold_leaves_template(self.palette, rng)
        self.blossoms = generate_tiny_blossoms(self.palette, rng)
        self.wrap = generate_cone_wrap(self.palette, rng)
        self.ribbon = generate_white_ribbon(self.palette, rng)
        self.lights = generate_fairy_lights(self.palette, rng)
        self.snow = generate_snow_and_sparkles(self.palette, rng)

        self.wrap_scatter, self.wrap_swirl, self.wrap_delay = make_scatter_offsets(PTS_WRAP, rng, 2.3)
        self.ribbon_scatter, self.ribbon_swirl, self.ribbon_delay = make_scatter_offsets(PTS_RIBBON, rng, 2.0)
        self.flora_scatter, self.flora_swirl, self.flora_delay = make_scatter_offsets(
            PTS_PER_ROSE * N_ROSES + PTS_LEAVES + PTS_BLOSSOMS + PTS_FAIRY_LIGHTS,
            rng,
            2.1,
        )

        self.bg_linear = self._build_background()
        self.title_rgb, self.title_halo = self._build_title_layers()

    def _build_background(self) -> np.ndarray:
        """Create dark maroon-to-black vertical + radial backdrop glow."""
        maroon = self.palette[8]
        black = self.palette[9]

        yy = np.linspace(0.0, 1.0, HEIGHT, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, WIDTH, dtype=np.float32)[None, :]

        dx = xx * 1.05
        dy = (yy - 0.43) * 1.45
        dist2 = dx * dx + dy * dy
        radial = np.exp(-1.90 * dist2)
        vert = np.exp(-3.6 * np.square(yy - 0.44)) * 0.48
        mix = np.clip(0.95 * radial + 0.35 * vert, 0.0, 1.0)[:, :, None]

        # Slight linear lift on dark maroon so ACES mapping preserves rich maroon warmth
        maroon_glow = maroon * 2.2
        return (black[None, None, :] * (1.0 - mix) + maroon_glow[None, None, :] * mix).astype(np.float32)

    def _build_title_layers(self) -> tuple[np.ndarray, np.ndarray]:
        """Render crisp 'Bouquet of Lights' title and soft bloom halo mask."""
        img = Image.new("L", (WIDTH, HEIGHT), 0)
        draw = ImageDraw.Draw(img)

        font_candidates = [
            r"C:\Windows\Fonts\georgia.ttf",
            r"C:\Windows\Fonts\pala.ttf",
            r"C:\Windows\Fonts\segoeuil.ttf",
            r"C:\Windows\Fonts\arial.ttf",
        ]
        font_main = None
        for fp in font_candidates:
            if os.path.exists(fp):
                font_main = ImageFont.truetype(fp, 74)
                break
        if font_main is None:
            font_main = ImageFont.load_default()

        title = "Bouquet of Lights"
        bbox = draw.textbbox((0, 0), title, font=font_main)
        tw = bbox[2] - bbox[0]
        tx = (WIDTH - tw) // 2
        ty = 1660
        draw.text((tx, ty), title, fill=255, font=font_main)

        line_w = 240
        draw.line(
            [(WIDTH // 2 - line_w // 2, ty - 24), (WIDTH // 2 + line_w // 2, ty - 24)],
            fill=175,
            width=2,
        )

        mask = np.asarray(img, dtype=np.float32) / 255.0
        halo = cv2.GaussianBlur(mask, (0, 0), sigmaX=14.0, sigmaY=14.0)
        halo_wide = cv2.GaussianBlur(mask, (0, 0), sigmaX=34.0, sigmaY=34.0)
        halo_mix = np.clip(halo * 0.72 + halo_wide * 0.50, 0.0, 1.5)

        cream = self.palette[1]
        pink = self.palette[0]
        gold = self.palette[2]
        core_col = (cream * 0.75 + self.palette[4] * 0.35)[None, None, :]
        halo_col = (pink * 0.45 + gold * 0.55)[None, None, :]

        return (mask[:, :, None] * core_col).astype(np.float32), (halo_mix[:, :, None] * halo_col).astype(np.float32)

    def _fly_in_points(
        self,
        target_xyz: np.ndarray,
        scatter_xyz: np.ndarray,
        swirl_dir: np.ndarray,
        delay: np.ndarray,
        t_start: float,
        t_end: float,
        t_now: float,
        swirl_turns: float = 1.6,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Swirl scattered particles smoothly onto their target 3D positions."""
        if t_now >= t_end + 0.1:
            return target_xyz, np.ones(len(target_xyz), dtype=np.float32)

        dur = max(t_end - t_start, 1e-4)
        u = np.clip((t_now - t_start) / dur - delay * 0.55, 0.0, 1.0) / np.maximum(1.0 - delay * 0.55, 1e-4)
        u = np.clip(u, 0.0, 1.0)
        eased = ease_out_cubic(u)

        ang = swirl_dir * swirl_turns * (1.0 - eased) * math.pi
        ca = np.cos(ang)
        sa = np.sin(ang)

        pos = scatter_xyz * (1.0 - eased)[:, None] + target_xyz * eased[:, None]
        rx = pos[:, 0] * ca - pos[:, 2] * sa
        rz = pos[:, 0] * sa + pos[:, 2] * ca
        mix = smoothstep(0.0, 0.92, eased)
        out = np.stack([rx * (1.0 - mix) + pos[:, 0] * mix, pos[:, 1], rz * (1.0 - mix) + pos[:, 2] * mix], axis=1)

        vis = smoothstep(0.0, 0.25, u)
        return out.astype(np.float32), vis.astype(np.float32)

    def camera_params(self, t: float) -> dict[str, Any]:
        """
        Compute smooth camera pose across the 5 animation acts:
          0-5s : framing full bouquet assembly
          5-9s : gentle glide up & slightly closer as roses bloom open
          9-14s: zoom in close (9-11.6s), then tilt to top view (11.6-14s)
          14-17s: smoothly pull back down while palette shifts gold/orange & back
          17-20s: slow majestic rotation + title fade in
        """
        az = -0.25
        el = math.radians(24.0)
        dist = 5.45
        target_y = -0.22
        fov = 38.0
        focus_dist = 5.35
        dof_strength = 1.0

        if t < 5.0:
            u = smootherstep(0.0, 5.0, t)
            az = lerp(-0.36, -0.04, u)
            el = math.radians(lerp(15.0, 23.0, u))
            dist = lerp(5.90, 5.45, u)
            target_y = lerp(-0.28, -0.22, u)
            focus_dist = dist - 0.12
        elif t < 9.0:
            u = smootherstep(5.0, 9.0, t)
            az = lerp(-0.04, 0.22, u)
            el = math.radians(lerp(23.0, 26.5, u))
            dist = lerp(5.45, 5.18, u)
            target_y = lerp(-0.22, -0.15, u)
            focus_dist = dist - 0.14
        elif t < 11.6:
            u = smootherstep(9.0, 11.6, t)
            az = lerp(0.22, 0.62, u)
            el = math.radians(lerp(26.5, 32.0, u))
            dist = lerp(5.18, 2.75, u)
            target_y = lerp(-0.15, 0.54, u)
            focus_dist = dist - 0.14
            dof_strength = lerp(1.0, 1.32, u)
        elif t < 14.0:
            u = smootherstep(11.6, 14.0, t)
            az = lerp(0.62, 1.25, u)
            el = math.radians(lerp(32.0, 82.0, u))
            dist = lerp(2.75, 4.35, u)
            target_y = lerp(0.54, 0.54, u)
            focus_dist = dist - 0.10
            dof_strength = lerp(1.32, 0.90, u)
        elif t < 17.0:
            u = smootherstep(14.0, 17.0, t)
            az = lerp(1.25, 5.45, u)
            el = math.radians(lerp(82.0, 24.0, u))
            dist = lerp(4.35, 5.45, u)
            target_y = lerp(0.54, -0.22, u)
            focus_dist = dist - 0.12
            dof_strength = lerp(0.90, 1.05, u)
        else:
            u = (t - 17.0) / 3.0
            az = 5.45 + 0.92 * u
            el = math.radians(24.0 - 2.0 * math.sin(u * math.pi))
            dist = 5.45 + 0.10 * smootherstep(0.0, 1.0, u)
            target_y = -0.22
            focus_dist = dist - 0.12

        cam_pos = np.array(
            [
                dist * math.cos(el) * math.sin(az),
                target_y + dist * math.sin(el),
                dist * math.cos(el) * math.cos(az),
            ],
            dtype=np.float32,
        )
        target = np.array([0.0, target_y, 0.0], dtype=np.float32)
        return {
            "cam_pos": cam_pos,
            "target": target,
            "fov": fov,
            "focus_dist": focus_dist,
            "dof_strength": dof_strength,
        }

    def evaluate_frame_points(self, t: float, cam_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute all 165,000 world-space 3D points and linear HDR RGB intensities at time t."""
        bloom = float(smootherstep(5.0, 9.0, t))
        view_dir = cam_pos / (np.linalg.norm(cam_pos) + 1e-9)

        def front_shade(normals: np.ndarray, back_floor: float = 0.28) -> np.ndarray:
            ndotv = normals @ view_dir
            return np.clip(back_floor + (1.0 - back_floor) * smoothstep(-0.25, 0.65, ndotv), back_floor, 1.05)

        # 1. Cone wrap (0.0 - 3.0s fly-in); gently dim lower cone in top-down view
        top_fade = 1.0 - 0.72 * smoothstep(0.50, 0.92, view_dir[1])
        wrap_xyz, wrap_vis = self._fly_in_points(
            self.wrap["xyz"], self.wrap_scatter, self.wrap_swirl, self.wrap_delay, 0.0, 3.0, t, swirl_turns=1.6
        )
        wrap_tw = 0.86 + 0.14 * np.sin(t * self.wrap["twinkle_speed"] + self.wrap["twinkle_phase"])
        wrap_occ = front_shade(self.wrap["normals"], back_floor=0.22) * top_fade
        wrap_rgb = self.wrap["base_col"] * (self.wrap["brightness"] * wrap_tw * wrap_vis * wrap_occ)[:, None]

        # 2. White ribbon bow + gently swaying tails (2.0 - 4.7s fly-in)
        ribbon_target = self.ribbon["xyz"].copy()
        tail_mask = self.ribbon["is_tail"]
        if np.any(tail_mask):
            s_t = self.ribbon["tail_s"][tail_mask]
            sway = 0.022 * s_t * np.sin(1.9 * t + 2.5 * s_t)
            ribbon_target[tail_mask, 0] += sway
            ribbon_target[tail_mask, 2] += 0.5 * sway
        ribbon_xyz, ribbon_vis = self._fly_in_points(
            ribbon_target, self.ribbon_scatter, self.ribbon_swirl, self.ribbon_delay, 2.0, 4.7, t, swirl_turns=1.3
        )
        rib_tw = 0.88 + 0.12 * np.sin(t * self.ribbon["twinkle_speed"] + self.ribbon["twinkle_phase"])
        rib_occ = front_shade(self.ribbon["normals"], back_floor=0.20) * (1.0 - 0.96 * smoothstep(0.42, 0.84, view_dir[1]))
        ribbon_rgb = self.ribbon["base_col"] * (self.ribbon["brightness"] * rib_tw * ribbon_vis * rib_occ)[:, None]

        # 3. Roses (parametric curled petals)
        roses_target, roses_nrm = evaluate_roses_3d(self.roses, bloom)
        rim_blend = smoothstep(0.86, 1.0, self.roses["v"]) * (0.35 + 0.65 * bloom)
        roses_col = self.roses["base_col"] * (1.0 - rim_blend)[:, None] + self.roses["rim_col"] * rim_blend[:, None]
        roses_tw = 0.84 + 0.20 * np.sin(t * self.roses["twinkle_speed"] + self.roses["twinkle_phase"])
        roses_occ = front_shade(roses_nrm, back_floor=0.38)
        roses_intensity = self.roses["brightness"] * roses_tw * roses_occ * (0.85 + 0.20 * bloom)

        # 4. Gold leaves
        leaves_target = evaluate_leaves_3d(self.leaves, bloom)
        leaves_tw = 0.84 + 0.20 * np.sin(t * self.leaves["twinkle_speed"] + self.leaves["twinkle_phase"])
        leaves_occ = front_shade(self.leaves["normals"], back_floor=0.35)
        leaves_col = self.leaves["base_col"]
        leaves_intensity = self.leaves["brightness"] * leaves_tw * leaves_occ

        # 5. Tiny outer blossoms
        bl_blend = float(smootherstep(0.0, 1.0, bloom))
        bl_target = self.blossoms["xyz_closed"] * (1.0 - bl_blend) + self.blossoms["xyz_open"] * bl_blend
        bl_tw = 0.80 + 0.26 * np.sin(t * self.blossoms["twinkle_speed"] + self.blossoms["twinkle_phase"])
        bl_occ = front_shade(self.blossoms["normals"], back_floor=0.35)
        bl_col = self.blossoms["base_col"]
        bl_intensity = self.blossoms["brightness"] * bl_tw * bl_occ * (0.72 + 0.36 * bl_blend)

        # 6. Fairy lights (bright on front side of wrap, softly dimmed through back of cone)
        lights_target = self.lights["xyz"]
        li_tw = 0.56 + 0.54 * np.power(0.5 + 0.5 * np.sin(t * self.lights["twinkle_speed"] + self.lights["twinkle_phase"]), 2.0)
        li_occ = front_shade(self.lights["normals"], back_floor=0.22)
        lights_col = self.lights["base_col"]
        lights_intensity = self.lights["brightness"] * li_tw * li_occ * (0.75 + 0.40 * smoothstep(3.8, 5.8, t))

        # Assemble flora + lights cleanly during 3.2 - 5.05s so buds sit perched at t=5s
        flora_target = np.concatenate([roses_target, leaves_target, bl_target, lights_target], axis=0)
        flora_xyz, flora_vis = self._fly_in_points(
            flora_target, self.flora_scatter, self.flora_swirl, self.flora_delay, 3.2, 5.05, t, swirl_turns=1.2
        )
        flora_col = np.concatenate([roses_col, leaves_col, bl_col, lights_col], axis=0)
        flora_int = np.concatenate([roses_intensity, leaves_intensity, bl_intensity, lights_intensity], axis=0)
        flora_rgb = flora_col * (flora_int * flora_vis)[:, None]

        bouquet_xyz = np.concatenate([wrap_xyz, ribbon_xyz, flora_xyz], axis=0)
        bouquet_rgb = np.concatenate([wrap_rgb, ribbon_rgb, flora_rgb], axis=0)

        # Act 4 (14-17s): smooth palette wave to gold/orange and back
        if 14.0 <= t <= 17.0:
            shift_env = math.sin(math.pi * ((t - 14.0) / 3.0))
            shift_env = shift_env * shift_env
            y_norm = np.clip((bouquet_xyz[:, 1] + 1.32) / 2.25, 0.0, 1.0)
            local_shift = np.clip(shift_env * (0.88 + 0.24 * np.sin(y_norm * math.pi + (t - 14.0) * 2.5)), 0.0, 1.0)

            gold_c = self.palette[10]
            orange_c = self.palette[11]
            lum = (0.299 * bouquet_rgb[:, 0] + 0.587 * bouquet_rgb[:, 1] + 0.114 * bouquet_rgb[:, 2])[:, None]
            hue_mix = (0.5 + 0.5 * np.sin(y_norm * 4.5 + bouquet_xyz[:, 0] * 2.0))[:, None]
            target_palette_col = gold_c[None, :] * (1.0 - hue_mix) + orange_c[None, :] * hue_mix
            shifted_rgb = target_palette_col * (lum * 1.48 + 0.02)
            bouquet_rgb = bouquet_rgb * (1.0 - local_shift)[:, None] + shifted_rgb * local_shift[:, None]

        # 7. Falling snowflakes & ambient sparkles (continuous 0-20s)
        snow_xyz = self.snow["xyz0"].copy()
        y_span = 5.4
        snow_xyz[:, 1] = ((snow_xyz[:, 1] - self.snow["fall_v"] * t + 2.7) % y_span) - 2.7
        snow_xyz[:, 0] += 0.10 * np.sin(0.85 * t + self.snow["drift_phase"])
        snow_xyz[:, 2] += 0.07 * np.cos(0.70 * t + self.snow["drift_phase"])

        is_sp = self.snow["group"] == 1
        tw_wave = 0.5 + 0.5 * np.sin(t * self.snow["twinkle_speed"] + self.snow["twinkle_phase"])
        snow_tw = np.where(is_sp, 0.18 + 1.35 * np.power(tw_wave, 4.0), 0.72 + 0.35 * tw_wave)
        snow_rgb = self.snow["base_col"] * (self.snow["brightness"] * snow_tw)[:, None]

        all_xyz = np.concatenate([bouquet_xyz, snow_xyz], axis=0)
        all_rgb = np.concatenate([bouquet_rgb, snow_rgb], axis=0)
        return all_xyz, all_rgb


# ==============================================================================
# Perspective Projection, DoF Bucketed Additive Blending & Bloom
# ==============================================================================

def build_bokeh_kernel(radius: int) -> np.ndarray:
    """Create a normalized circular soft-edged optical lens bokeh kernel."""
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1].astype(np.float32)
    r = np.sqrt(xx * xx + yy * yy) / max(radius, 1)
    disc = np.clip(1.0 - smoothstep(0.72, 1.04, r), 0.0, 1.0)
    ring = 0.25 * np.exp(-np.square((r - 0.78) / 0.14))
    kernel = disc + ring * disc
    kernel /= np.sum(kernel)
    return kernel.astype(np.float32)


BOKEH_KER_L3 = build_bokeh_kernel(3)
BOKEH_KER_L4 = build_bokeh_kernel(4)


def splat_bincount(
    canvas: np.ndarray,
    ix: np.ndarray,
    iy: np.ndarray,
    rgb: np.ndarray,
    w: int,
    h: int,
) -> None:
    """Fast additive splat of RGB weights into (H, W, 3) float32 buffer via np.bincount."""
    if len(ix) == 0:
        return
    flat_idx = iy * w + ix
    hw = h * w
    for c in range(3):
        canvas[:, :, c] += np.bincount(flat_idx, weights=rgb[:, c], minlength=hw).reshape(h, w)


def render_frame(scene: BouquetScene, t: float) -> np.ndarray:
    """Render one 1080x1920 uint8 RGB frame at timestamp t."""
    cam = scene.camera_params(t)
    xyz, rgb = scene.evaluate_frame_points(t, cam["cam_pos"])

    forward = cam["target"] - cam["cam_pos"]
    forward /= np.linalg.norm(forward) + 1e-9
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right) + 1e-9
    up = np.cross(right, forward)
    up /= np.linalg.norm(up) + 1e-9

    rel = xyz - cam["cam_pos"][None, :]
    cx = rel @ right
    cy = rel @ up
    cz = rel @ forward

    valid = cz > 0.35
    cx = cx[valid]
    cy = cy[valid]
    cz = cz[valid]
    rgb = rgb[valid]

    f = (HEIGHT * 0.5) / math.tan(math.radians(cam["fov"] * 0.5))
    sx = WIDTH * 0.5 + (cx / cz) * f
    sy = HEIGHT * 0.5 - (cy / cz) * f

    in_view = (sx >= 1.0) & (sx <= WIDTH - 2.001) & (sy >= 1.0) & (sy <= HEIGHT - 2.001)
    sx = sx[in_view]
    sy = sy[in_view]
    cz = cz[in_view]
    rgb = rgb[in_view]

    dist_atten = np.clip((cam["focus_dist"] / cz) ** 0.45, 0.45, 1.45)[:, None]
    rgb = rgb * dist_atten

    coc = np.abs(cz - cam["focus_dist"]) / np.maximum(cz, 0.5) * 8.5 * cam["dof_strength"]

    b0 = coc < 0.65
    b1 = (coc >= 0.65) & (coc < 1.75)
    b2 = (coc >= 1.75) & (coc < 3.40)
    b3 = (coc >= 3.40) & (coc < 6.50)
    b4 = coc >= 6.50

    layer0 = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    if np.any(b0):
        sx0 = sx[b0]
        sy0 = sy[b0]
        rgb0 = rgb[b0]
        x0 = np.floor(sx0).astype(np.int32)
        y0 = np.floor(sy0).astype(np.int32)
        fx = (sx0 - x0)[:, None]
        fy = (sy0 - y0)[:, None]

        w00 = (1.0 - fx) * (1.0 - fy)
        w10 = fx * (1.0 - fy)
        w01 = (1.0 - fx) * fy
        w11 = fx * fy

        splat_bincount(layer0, x0, y0, rgb0 * w00, WIDTH, HEIGHT)
        splat_bincount(layer0, x0 + 1, y0, rgb0 * w10, WIDTH, HEIGHT)
        splat_bincount(layer0, x0, y0 + 1, rgb0 * w01, WIDTH, HEIGHT)
        splat_bincount(layer0, x0 + 1, y0 + 1, rgb0 * w11, WIDTH, HEIGHT)

    layer1 = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    if np.any(b1):
        splat_bincount(layer1, np.rint(sx[b1]).astype(np.int32), np.rint(sy[b1]).astype(np.int32), rgb[b1], WIDTH, HEIGHT)
        layer1 = cv2.GaussianBlur(layer1, (0, 0), sigmaX=1.35, sigmaY=1.35)

    hw2, hh2 = WIDTH // 2, HEIGHT // 2
    layer2_half = np.zeros((hh2, hw2, 3), dtype=np.float32)
    if np.any(b2):
        ix2 = np.clip((sx[b2] * 0.5).astype(np.int32), 0, hw2 - 1)
        iy2 = np.clip((sy[b2] * 0.5).astype(np.int32), 0, hh2 - 1)
        splat_bincount(layer2_half, ix2, iy2, rgb[b2] * 0.25, hw2, hh2)
        layer2_half = cv2.GaussianBlur(layer2_half, (0, 0), sigmaX=1.60, sigmaY=1.60)

    layer3_half = np.zeros((hh2, hw2, 3), dtype=np.float32)
    if np.any(b3):
        ix3 = np.clip((sx[b3] * 0.5).astype(np.int32), 0, hw2 - 1)
        iy3 = np.clip((sy[b3] * 0.5).astype(np.int32), 0, hh2 - 1)
        splat_bincount(layer3_half, ix3, iy3, rgb[b3] * 0.25, hw2, hh2)
        layer3_half = cv2.filter2D(layer3_half, -1, BOKEH_KER_L3, borderType=cv2.BORDER_CONSTANT)

    hw4, hh4 = WIDTH // 4, HEIGHT // 4
    layer4_q = np.zeros((hh4, hw4, 3), dtype=np.float32)
    if np.any(b4):
        ix4 = np.clip((sx[b4] * 0.25).astype(np.int32), 0, hw4 - 1)
        iy4 = np.clip((sy[b4] * 0.25).astype(np.int32), 0, hh4 - 1)
        splat_bincount(layer4_q, ix4, iy4, rgb[b4] * 0.0625, hw4, hh4)
        layer4_q = cv2.filter2D(layer4_q, -1, BOKEH_KER_L4, borderType=cv2.BORDER_CONSTANT)

    layer0_soft = cv2.GaussianBlur(layer0, (0, 0), sigmaX=0.68, sigmaY=0.68)
    hdr = layer0 * 0.66 + layer0_soft * 0.46 + layer1
    hdr += cv2.resize(layer2_half + layer3_half, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    hdr += cv2.resize(layer4_q, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)

    # Multi-scale OpenCV Gaussian Blur Bloom
    bloom_src = np.maximum(hdr - 0.16, 0.0)
    b_tight = cv2.GaussianBlur(bloom_src, (0, 0), sigmaX=4.2, sigmaY=4.2)

    half_b = cv2.resize(bloom_src, (hw2, hh2), interpolation=cv2.INTER_AREA)
    b_med = cv2.resize(cv2.GaussianBlur(half_b, (0, 0), sigmaX=6.2, sigmaY=6.2), (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)

    q_b = cv2.resize(half_b, (hw4, hh4), interpolation=cv2.INTER_AREA)
    b_wide = cv2.resize(cv2.GaussianBlur(q_b, (0, 0), sigmaX=9.0, sigmaY=9.0), (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)

    e_b = cv2.resize(q_b, (WIDTH // 8, HEIGHT // 8), interpolation=cv2.INTER_AREA)
    b_aura = cv2.resize(cv2.GaussianBlur(e_b, (0, 0), sigmaX=11.0, sigmaY=11.0), (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)

    hdr_bloomed = hdr + 0.30 * b_tight + 0.24 * b_med + 0.19 * b_wide + 0.14 * b_aura

    bg = scene.bg_linear
    if 14.0 <= t <= 17.0:
        w_env = math.sin(math.pi * ((t - 14.0) / 3.0)) ** 2
        warm_tint = (scene.palette[11] * 0.06)[None, None, :]
        bg = bg + warm_tint * (0.45 * w_env)

    canvas = bg + hdr_bloomed

    # Act 5 (17-20s): Title fades in smoothly
    if t >= 17.0:
        alpha = float(smootherstep(17.0, 19.1, t))
        if alpha > 0.0:
            canvas += alpha * (scene.title_rgb + 0.85 * scene.title_halo)

    exposure = 1.12
    x = canvas * exposure
    mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    mapped = np.clip(mapped, 0.0, 1.0)
    srgb = np.power(mapped, 1.0 / 2.2)
    return np.clip(srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


# ==============================================================================
# Multiprocessing Worker & FFmpeg Video Encoder
# ==============================================================================

_WORKER_SCENE: BouquetScene | None = None


def _init_worker() -> None:
    global _WORKER_SCENE
    cv2.setNumThreads(1)
    _WORKER_SCENE = BouquetScene()


def _render_worker(frame_idx: int) -> tuple[int, bytes]:
    assert _WORKER_SCENE is not None
    t = frame_idx / float(FPS)
    rgb = render_frame(_WORKER_SCENE, t)
    return frame_idx, rgb.tobytes()


def find_ffmpeg() -> str:
    """Locate an FFmpeg executable on PATH or known Windows install directories."""
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass

    candidates = [
        r"C:\Program Files\Softdeluxe\Free Download Manager\ffmpeg.exe",
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(
        "FFmpeg executable not found. Add ffmpeg to PATH or install imageio-ffmpeg."
    )


def pick_h264_encoder(ffmpeg_bin: str) -> list[str]:
    """Select best available H.264 encoder flags supported by the FFmpeg binary."""
    res = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=False,
    )
    out = res.stdout or ""
    if "libx264" in out:
        return ["-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p"]
    if "h264_mf" in out:
        return ["-c:v", "h264_mf", "-b:v", "14M", "-pix_fmt", "yuv420p"]
    return ["-c:v", "mpeg4", "-q:v", "2", "-pix_fmt", "yuv420p"]


def render_preview(t: float, out_path: Path) -> None:
    t0 = time.perf_counter()
    scene = BouquetScene()
    t_scene = time.perf_counter() - t0
    t1 = time.perf_counter()
    rgb = render_frame(scene, t)
    t_frame = time.perf_counter() - t1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(out_path)
    total_pts = (
        N_ROSES * PTS_PER_ROSE
        + PTS_LEAVES
        + PTS_BLOSSOMS
        + PTS_WRAP
        + PTS_RIBBON
        + PTS_FAIRY_LIGHTS
        + PTS_SNOW_SPARKLES
    )
    print(
        f"Rendered preview t={t:.2f}s ({WIDTH}x{HEIGHT}, {total_pts:,} points) -> {out_path}\n"
        f"Scene init: {t_scene:.2f}s | Frame render: {t_frame:.2f}s"
    )


def render_video(out_path: Path, workers: int) -> None:
    ffmpeg_bin = find_ffmpeg()
    enc_args = pick_h264_encoder(ffmpeg_bin)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(FPS),
        "-i",
        "-",
        *enc_args,
        "-movflags",
        "+faststart",
        str(out_path),
    ]

    print(f"Encoding {TOTAL_FRAMES} frames ({DURATION:.1f}s @ {FPS}fps, {WIDTH}x{HEIGHT}) with {workers} workers...")
    print(f"FFmpeg: {ffmpeg_bin} | Encoder: {' '.join(enc_args)}")

    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    next_to_write = 0
    pending: dict[int, bytes] = {}

    with mp.Pool(processes=workers, initializer=_init_worker) as pool:
        for frame_idx, raw in pool.imap_unordered(_render_worker, range(TOTAL_FRAMES), chunksize=4):
            pending[frame_idx] = raw
            while next_to_write in pending:
                proc.stdin.write(pending.pop(next_to_write))
                next_to_write += 1
                if next_to_write % 30 == 0 or next_to_write == TOTAL_FRAMES:
                    elapsed = time.perf_counter() - t0
                    fps_eff = next_to_write / max(elapsed, 1e-6)
                    eta = (TOTAL_FRAMES - next_to_write) / max(fps_eff, 1e-6)
                    print(
                        f"  [{next_to_write:3d}/{TOTAL_FRAMES}] {next_to_write / TOTAL_FRAMES * 100:5.1f}% "
                        f"| {fps_eff:4.2f} fps | elapsed {elapsed:5.1f}s | ETA {eta:5.1f}s",
                        flush=True,
                    )

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg exited with code {ret}")
    print(f"Done in {time.perf_counter() - t0:.1f}s -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 'Bouquet of Lights' procedural 3D dot-cloud bouquet.")
    parser.add_argument("--preview", action="store_true", help="Render a single still PNG frame.")
    parser.add_argument("--time", type=float, default=8.9, help="Timestamp in seconds for --preview (default: 8.9).")
    parser.add_argument("--render-video", action="store_true", help="Render full 20s 1080x1920 MP4 video.")
    parser.add_argument("--out", type=Path, default=None, help="Output file path.")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(6, (os.cpu_count() or 4) // 2)),
        help="Parallel CPU worker processes for video rendering.",
    )
    args = parser.parse_args()

    if args.render_video:
        out = args.out or Path("bouquet_of_lights.mp4")
        render_video(out, max(1, args.workers))
    else:
        out = args.out or Path("bouquet_of_lights_preview.png")
        render_preview(args.time, out)


if __name__ == "__main__":
    main()
