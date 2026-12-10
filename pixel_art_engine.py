"""
Clustered Pixel-Box Art Engine
------------------------------
Analyzes ANY uploaded image pixel-by-pixel, divides the full image into a crisp
grid of color boxes, and groups them into perceptual CIELAB color clusters using
K-Means clustering.

Designed specifically to look razor-sharp and faithful on normal photos, portraits,
landscapes, illustrations, and objects — no harsh cutouts or fuzzy edge artifacts.

Exports:
  - Standalone interactive .html (crisp pixel-box canvas + interactive color cluster
    highlighting, hover coordinates, and style toggles — zero external dependencies)
  - High-resolution crisp .png rendered directly in Python
  - Pure vector .svg with each color cluster grouped as <g> of <rect> boxes
"""

from __future__ import annotations

import base64
import io
import json
import time
import zlib
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps


@dataclass
class PixelClusterConfig:
    """Tunable parameters for clustered pixel-box reconstruction."""

    grid_cols: int = 110          # Number of pixel boxes horizontally (24..220)
    num_clusters: int = 24        # Number of K-Means color clusters (4..64)
    box_style: str = "crisp"      # "crisp", "merged", "rounded", "blocks"
    gap_ratio: float = 0.08       # Gap between boxes as fraction of cell size (0.0..0.28)
    smooth_clusters: int = 1      # 0 = raw exact pixels, 1 = clean clusters, 2 = bold clusters
    contrast: float = 1.05        # Subtle clarity / contrast boost (0.8..1.35)
    saturation: float = 1.08      # Subtle color richness (0.7..1.45)
    bg_hex: str = "#0b0b0e"       # Grid gap background color
    show_outline: bool = False    # Subtle highlight border around color-cluster islands


@dataclass
class PixelClusterResult:
    """Generated outputs and detailed cluster breakdown."""

    html_content: str
    png_bytes: bytes
    svg_content: str
    stats: dict[str, Any] = field(default_factory=dict)


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (11, 11, 14)
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except ValueError:
        return (11, 11, 14)


def _adjust_image(rgb: np.ndarray, contrast: float, saturation: float) -> np.ndarray:
    """Apply gentle, artifact-free contrast & saturation tuning before clustering."""
    out = rgb.astype(np.float32)
    if abs(contrast - 1.0) > 1e-3:
        out = np.clip((out - 127.5) * contrast + 127.5, 0, 255)
    out_u8 = out.astype(np.uint8)
    if abs(saturation - 1.0) > 1e-3:
        hsv = cv2.cvtColor(out_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0, 255)
        out_u8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return out_u8


def _cluster_pixels_lab(
    grid_rgb: np.ndarray,
    num_clusters: int,
    smooth_clusters: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Cluster grid pixels in perceptual CIELAB space via K-Means.
    Returns:
      - label_grid: (rows, cols) int32 array of cluster IDs [0..K-1], sorted by cluster size desc
      - palette_rgb: (K, 3) uint8 array of exact representative RGB colors
    """
    rows, cols = grid_rgb.shape[:2]
    n_pixels = rows * cols

    # Optional light edge-preserving smoothing BEFORE clustering for cleaner cluster islands
    work_rgb = grid_rgb
    if smooth_clusters >= 1:
        d = 3 if smooth_clusters == 1 else 5
        sigma = 24 if smooth_clusters == 1 else 42
        work_rgb = cv2.bilateralFilter(grid_rgb, d, sigma, sigma)

    lab = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    samples = lab.reshape(-1, 3)

    # Cap K at unique color count
    unique_count = len(np.unique(samples.view(np.dtype((np.void, samples.dtype.itemsize * 3)))))
    k = max(2, min(int(num_clusters), unique_count, n_pixels))

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    cv2.setRNGSeed(20261110)
    _, labels, _ = cv2.kmeans(samples, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    label_grid = labels.reshape(rows, cols).astype(np.int32)

    # Optional majority pass to remove isolated 1-box noise while keeping sharp edges
    if smooth_clusters >= 2 and rows >= 3 and cols >= 3:
        padded = np.pad(label_grid, 1, mode="edge")
        # 4-connected neighbors: replace only if ALL 4 cardinal neighbors agree and differ from center
        up = padded[:-2, 1:-1]
        dn = padded[2:, 1:-1]
        lf = padded[1:-1, :-2]
        rt = padded[1:-1, 2:]
        all_same = (up == dn) & (up == lf) & (up == rt) & (up != label_grid)
        label_grid = np.where(all_same, up, label_grid)

    # Compute exact mean RGB from ORIGINAL crisp grid_rgb for each cluster, sorted by frequency
    counts = np.bincount(label_grid.ravel(), minlength=k)
    active = np.where(counts > 0)[0]
    order = active[np.argsort(-counts[active])]

    remap = np.zeros(k, dtype=np.int32)
    remap[order] = np.arange(len(order), dtype=np.int32)
    label_grid = remap[label_grid]

    final_k = len(order)
    palette_rgb = np.zeros((final_k, 3), dtype=np.uint8)
    flat_rgb = grid_rgb.reshape(-1, 3).astype(np.float64)
    flat_lbl = label_grid.ravel()
    for cid in range(final_k):
        members = flat_rgb[flat_lbl == cid]
        if len(members) > 0:
            palette_rgb[cid] = np.clip(np.round(members.mean(axis=0)), 0, 255).astype(np.uint8)

    return label_grid, palette_rgb


def _count_cluster_islands(label_grid: np.ndarray, k: int) -> int:
    """Count total 4-connected contiguous color-cluster groups (islands of boxes)."""
    total = 0
    for cid in range(k):
        mask = (label_grid == cid).astype(np.uint8)
        if np.any(mask):
            n_lbl, _ = cv2.connectedComponents(mask, connectivity=4)
            total += max(0, n_lbl - 1)
    return int(total)


def _render_pixel_boxes_png(
    label_grid: np.ndarray,
    palette_rgb: np.ndarray,
    cfg: PixelClusterConfig,
    target_max_px: int = 1440,
) -> bytes:
    """
    Render a crystal-clear, ultra-sharp high-resolution PNG of the clustered pixel boxes.
    """
    rows, cols = label_grid.shape
    cell = max(6, int(round(target_max_px / max(rows, cols))))
    w = cols * cell
    h = rows * cell

    bg_rgb = _hex_to_rgb(cfg.bg_hex)
    style = cfg.box_style
    gap = 0 if style == "merged" else max(0, int(round(cell * cfg.gap_ratio)))
    if style in {"crisp", "rounded", "blocks"} and cfg.gap_ratio > 0 and gap == 0 and cell >= 6:
        gap = 1

    # Fast vectorized rendering for crisp / merged / blocks styles
    if style in {"crisp", "merged", "blocks"}:
        canvas = np.empty((h, w, 3), dtype=np.uint8)
        canvas[:, :] = bg_rgb

        # Map cluster labels -> RGB per box (rows, cols, 3)
        color_grid = palette_rgb[label_grid]

        # Build full-cell image by Kronecker repeat
        full = np.repeat(np.repeat(color_grid, cell, axis=0), cell, axis=1)

        if style == "merged":
            canvas = full
            # Optional crisp outline between different color clusters
            if cfg.show_outline:
                border_v = label_grid[:, 1:] != label_grid[:, :-1]
                border_h = label_grid[1:, :] != label_grid[:-1, :]
                by_v, bx_v = np.where(border_v)
                for y, x in zip(by_v.tolist(), bx_v.tolist()):
                    px = (x + 1) * cell
                    canvas[y * cell:(y + 1) * cell, max(0, px - 1):px] = bg_rgb
                by_h, bx_h = np.where(border_h)
                for y, x in zip(by_h.tolist(), bx_h.tolist()):
                    py = (y + 1) * cell
                    canvas[max(0, py - 1):py, x * cell:(x + 1) * cell] = bg_rgb
        else:
            # Apply clean gap around each pixel box
            inner = max(1, cell - gap)
            pad0 = gap // 2
            pad1 = pad0 + inner
            mask_cell = np.zeros((cell, cell), dtype=bool)
            mask_cell[pad0:pad1, pad0:pad1] = True
            tiled_mask = np.tile(mask_cell, (rows, cols))
            canvas[tiled_mask] = full[tiled_mask]

            if style == "blocks" and inner >= 4:
                # Subtle top-left highlight & bottom-right shadow bevel on each pixel block
                hi = np.clip(full.astype(np.int16) + 26, 0, 255).astype(np.uint8)
                lo = np.clip(full.astype(np.int16) - 30, 0, 255).astype(np.uint8)

                hi_cell = np.zeros((cell, cell), dtype=bool)
                hi_cell[pad0:pad0 + 1, pad0:pad1] = True
                hi_cell[pad0:pad1, pad0:pad0 + 1] = True
                hi_mask = np.tile(hi_cell, (rows, cols))

                lo_cell = np.zeros((cell, cell), dtype=bool)
                lo_cell[pad1 - 1:pad1, pad0:pad1] = True
                lo_cell[pad0:pad1, pad1 - 1:pad1] = True
                lo_mask = np.tile(lo_cell, (rows, cols))

                canvas[hi_mask] = hi[hi_mask]
                canvas[lo_mask] = lo[lo_mask]

            if cfg.show_outline:
                # Stronger cluster boundary lines between differing neighbor clusters
                border_v = label_grid[:, 1:] != label_grid[:, :-1]
                border_h = label_grid[1:, :] != label_grid[:-1, :]
                by_v, bx_v = np.where(border_v)
                for y, x in zip(by_v.tolist(), bx_v.tolist()):
                    px = (x + 1) * cell
                    canvas[y * cell:(y + 1) * cell, max(0, px - 1):min(w, px + 1)] = (0, 0, 0)
                by_h, bx_h = np.where(border_h)
                for y, x in zip(by_h.tolist(), bx_h.tolist()):
                    py = (y + 1) * cell
                    canvas[max(0, py - 1):min(h, py + 1), x * cell:(x + 1) * cell] = (0, 0, 0)

        pil_out = Image.fromarray(canvas, mode="RGB")
    else:
        # Rounded tactile pixel tiles via Pillow
        pil_out = Image.new("RGB", (w, h), bg_rgb)
        draw = ImageDraw.Draw(pil_out)
        inner = max(2, cell - max(1, gap))
        pad0 = (cell - inner) // 2
        radius = max(1, int(round(inner * 0.28)))
        pal_tuples = [tuple(int(v) for v in c) for c in palette_rgb]
        for r in range(rows):
            y0 = r * cell + pad0
            y1 = y0 + inner - 1
            row_lbl = label_grid[r]
            for c in range(cols):
                x0 = c * cell + pad0
                x1 = x0 + inner - 1
                draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=pal_tuples[int(row_lbl[c])])

    buf = io.BytesIO()
    pil_out.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _build_clustered_svg(
    label_grid: np.ndarray,
    palette_hex: list[str],
    cfg: PixelClusterConfig,
) -> str:
    """
    Build a pure vector SVG where each color cluster is an explicit <g> group
    of <rect> boxes (horizontal run-merged when style=='merged', individual boxes otherwise).
    """
    rows, cols = label_grid.shape
    cell = 10
    w = cols * cell
    h = rows * cell
    gap = 0.0 if cfg.box_style == "merged" else round(cell * cfg.gap_ratio, 2)
    size = round(cell - gap, 2)
    off = round(gap * 0.5, 2)
    rx = round(size * 0.26, 2) if cfg.box_style == "rounded" else 0.0
    rx_attr = f' rx="{rx}"' if rx > 0 else ""

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" shape-rendering="crispEdges">',
        f'  <rect width="{w}" height="{h}" fill="{cfg.bg_hex}"/>',
    ]

    for cid, hex_col in enumerate(palette_hex):
        rects: list[str] = []
        if cfg.box_style == "merged":
            # Merge horizontal runs inside each cluster for ultra-clean compact SVG
            for r in range(rows):
                row_m = label_grid[r] == cid
                if not np.any(row_m):
                    continue
                c = 0
                while c < cols:
                    if row_m[c]:
                        start = c
                        while c < cols and row_m[c]:
                            c += 1
                        rw = (c - start) * cell
                        rects.append(f'<rect x="{start * cell}" y="{r * cell}" width="{rw}" height="{cell}"/>')
                    else:
                        c += 1
        else:
            ys, xs = np.where(label_grid == cid)
            for y, x in zip(ys.tolist(), xs.tolist()):
                rects.append(
                    f'<rect x="{x * cell + off:g}" y="{y * cell + off:g}" width="{size:g}" height="{size:g}"{rx_attr}/>'
                )
        if rects:
            lines.append(f'  <g id="cluster-{cid + 1}" data-cluster="{cid + 1}" fill="{hex_col}">')
            lines.append("    " + "".join(rects))
            lines.append("  </g>")

    lines.append("</svg>")
    return "\n".join(lines)


def _build_standalone_html(
    label_grid: np.ndarray,
    palette_hex: list[str],
    cluster_counts: list[int],
    title: str,
    cfg: PixelClusterConfig,
) -> str:
    """
    Create a sleek, self-contained interactive HTML file representing the full image
    as color-clustered pixel boxes:
      - Renders crisply at any screen resolution / DPR
      - Click or hover any color cluster swatch (or click any box on the image!)
        to isolate that cluster's group of boxes
      - Switch box styles live (Crisp Boxes / Merged Clusters / Rounded / 3D Blocks)
      - Toggle cluster outlines, inspect box (x, y) & hex color, or export PNG
      - Zero external dependencies; works offline from file://
    """
    rows, cols = label_grid.shape
    raw_labels = label_grid.astype(np.uint8).tobytes()
    comp = zlib.compressobj(level=9, wbits=31)
    gz = comp.compress(raw_labels) + comp.flush()
    grid_b64 = base64.b64encode(gz).decode("ascii")

    meta_json = json.dumps({
        "rows": rows,
        "cols": cols,
        "palette": palette_hex,
        "counts": cluster_counts,
        "style": cfg.box_style,
        "gap": cfg.gap_ratio,
        "bg": cfg.bg_hex,
        "outline": cfg.show_outline,
    })
    safe_title = (title or "Clustered Pixel Art").replace("<", "").replace(">", "").replace('"', "'")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{safe_title} — Pixel Clusters</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  html,body{{height:100%;background:#09090b;color:#f4f4f5;font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;overflow:hidden}}
  .app{{display:flex;flex-direction:column;height:100%}}
  .bar{{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;padding:10px 14px;background:#111114;border-bottom:1px solid rgba(255,255,255,.08);font-size:12px}}
  .bar-left{{display:flex;align-items:center;gap:8px;flex-wrap:wrap}}
  .title{{font-weight:600;color:#fff;margin-right:4px}}
  .pill{{border:1px solid rgba(255,255,255,.12);background:rgba(255,255,255,.03);color:#a1a1aa;font:inherit;font-size:11.5px;padding:4px 10px;border-radius:999px;cursor:pointer;transition:.14s}}
  .pill:hover{{color:#fff;background:rgba(255,255,255,.08)}}
  .pill.active{{color:#09090b;background:#fff;border-color:#fff;font-weight:600}}
  .stage{{position:relative;flex:1;display:grid;place-items:center;padding:14px;overflow:hidden;background:#09090b}}
  canvas{{display:block;max-width:100%;max-height:100%;border-radius:8px;box-shadow:0 18px 55px rgba(0,0,0,.65);cursor:crosshair}}
  .hud{{position:absolute;left:16px;bottom:14px;display:flex;align-items:center;gap:8px;background:rgba(17,17,20,.82);backdrop-filter:blur(10px);border:1px solid rgba(255,255,255,.12);padding:5px 11px;border-radius:999px;font-size:11.5px;font-family:ui-monospace,Menlo,Consolas,monospace;color:#d4d4d8;pointer-events:none}}
  .hud-dot{{width:11px;height:11px;border-radius:3px;border:1px solid rgba(255,255,255,.3)}}
  .clusters{{display:flex;align-items:center;gap:6px;padding:9px 14px;background:#111114;border-top:1px solid rgba(255,255,255,.08);overflow-x:auto}}
  .cbtn{{flex:0 0 auto;display:inline-flex;align-items:center;gap:6px;padding:4px 9px 4px 5px;border-radius:999px;border:1px solid rgba(255,255,255,.1);background:rgba(255,255,255,.025);color:#a1a1aa;font-size:11px;font-family:ui-monospace,Menlo,Consolas,monospace;cursor:pointer;transition:.14s}}
  .cbtn:hover{{border-color:rgba(255,255,255,.3);color:#fff}}
  .cbtn.active{{border-color:#fff;background:rgba(255,255,255,.14);color:#fff}}
  .cdot{{width:13px;height:13px;border-radius:4px;border:1px solid rgba(255,255,255,.22)}}
</style>
</head>
<body>
<div class="app">
  <div class="bar">
    <div class="bar-left">
      <span class="title">{safe_title}</span>
      <button class="pill" data-style="crisp">Crisp Boxes</button>
      <button class="pill" data-style="merged">Merged Clusters</button>
      <button class="pill" data-style="rounded">Rounded Tiles</button>
      <button class="pill" data-style="blocks">3D Blocks</button>
      <button class="pill" id="outlineBtn">Cluster Borders</button>
    </div>
    <div class="bar-left">
      <button class="pill" id="resetBtn" style="display:none">Show All Clusters</button>
      <button class="pill" id="savePngBtn">Save PNG</button>
    </div>
  </div>
  <div class="stage" id="stage">
    <canvas id="cv"></canvas>
    <div class="hud" id="hud"><span class="hud-dot" id="hudDot"></span><span id="hudText">Hover or click any box to inspect its color cluster</span></div>
  </div>
  <div class="clusters" id="clusterBar"></div>
</div>
<script>
const META = {meta_json};
const GRID_B64 = "{grid_b64}";

let labels = null;
let style = META.style;
let showOutline = !!META.outline;
let selectedCluster = -1;
let hoverCell = null;

const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
const stage = document.getElementById('stage');
const hudDot = document.getElementById('hudDot');
const hudText = document.getElementById('hudText');
const resetBtn = document.getElementById('resetBtn');
const outlineBtn = document.getElementById('outlineBtn');

function hexToRgb(h){{ return [parseInt(h.slice(1,3),16), parseInt(h.slice(3,5),16), parseInt(h.slice(5,7),16)]; }}
const palRgb = META.palette.map(hexToRgb);

async function decodeGrid(b64){{
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const ds = new DecompressionStream('gzip');
  const ab = await new Response(new Blob([bytes]).stream().pipeThrough(ds)).arrayBuffer();
  return new Uint8Array(ab);
}}

function drawRounded(x, y, w, h, r){{
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
  ctx.fill();
}}

function render(){{
  if (!labels) return;
  const rect = stage.getBoundingClientRect();
  const availW = Math.max(120, rect.width - 28);
  const availH = Math.max(120, rect.height - 28);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cellCss = Math.max(2, Math.min(availW / META.cols, availH / META.rows));
  const wCss = Math.floor(cellCss * META.cols);
  const hCss = Math.floor(cellCss * META.rows);

  cv.style.width = wCss + 'px';
  cv.style.height = hCss + 'px';
  cv.width = Math.round(wCss * dpr);
  cv.height = Math.round(hCss * dpr);

  const cell = cv.width / META.cols;
  const gap = style === 'merged' ? 0 : Math.max(cell >= 5 ? 1 : 0, cell * META.gap);
  const inner = Math.max(1, cell - gap);
  const off = gap * 0.5;

  ctx.fillStyle = META.bg;
  ctx.fillRect(0, 0, cv.width, cv.height);

  for (let r = 0; r < META.rows; r++) {{
    const y = r * cell;
    for (let c = 0; c < META.cols; c++) {{
      const cid = labels[r * META.cols + c];
      const dimmed = selectedCluster !== -1 && cid !== selectedCluster;
      ctx.globalAlpha = dimmed ? 0.14 : 1.0;
      ctx.fillStyle = META.palette[cid];
      const x = c * cell;

      if (style === 'merged') {{
        ctx.fillRect(x, y, Math.ceil(cell), Math.ceil(cell));
      }} else if (style === 'rounded') {{
        drawRounded(x + off, y + off, inner, inner, Math.max(1, inner * 0.26));
      }} else {{
        ctx.fillRect(x + off, y + off, inner, inner);
        if (style === 'blocks' && inner >= 4) {{
          const [R, G, B] = palRgb[cid];
          ctx.fillStyle = `rgb(${{Math.min(255,R+28)}},${{Math.min(255,G+28)}},${{Math.min(255,B+28)}})`;
          ctx.fillRect(x + off, y + off, inner, Math.max(1, inner * 0.14));
          ctx.fillRect(x + off, y + off, Math.max(1, inner * 0.14), inner);
          ctx.fillStyle = `rgb(${{Math.max(0,R-32)}},${{Math.max(0,G-32)}},${{Math.max(0,B-32)}})`;
          ctx.fillRect(x + off, y + off + inner - Math.max(1, inner * 0.14), inner, Math.max(1, inner * 0.14));
          ctx.fillRect(x + off + inner - Math.max(1, inner * 0.14), y + off, Math.max(1, inner * 0.14), inner);
        }}
      }}
    }}
  }}
  ctx.globalAlpha = 1.0;

  if (showOutline) {{
    ctx.fillStyle = 'rgba(0,0,0,0.85)';
    const bw = Math.max(1, Math.round(cell * 0.12));
    for (let r = 0; r < META.rows; r++) {{
      for (let c = 0; c < META.cols; c++) {{
        const cid = labels[r * META.cols + c];
        if (c + 1 < META.cols && labels[r * META.cols + c + 1] !== cid) {{
          ctx.fillRect((c + 1) * cell - bw * 0.5, r * cell, bw, cell);
        }}
        if (r + 1 < META.rows && labels[(r + 1) * META.cols + c] !== cid) {{
          ctx.fillRect(c * cell, (r + 1) * cell - bw * 0.5, cell, bw);
        }}
      }}
    }}
  }}

  if (hoverCell) {{
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = Math.max(1.5, dpr);
    ctx.strokeRect(hoverCell.c * cell + 0.5, hoverCell.r * cell + 0.5, cell - 1, cell - 1);
  }}
}}

function syncButtons(){{
  document.querySelectorAll('[data-style]').forEach(b => b.classList.toggle('active', b.dataset.style === style));
  outlineBtn.classList.toggle('active', showOutline);
  resetBtn.style.display = selectedCluster === -1 ? 'none' : 'inline-flex';
  document.querySelectorAll('.cbtn').forEach(b => b.classList.toggle('active', Number(b.dataset.cid) === selectedCluster));
}}

function buildClusterBar(){{
  const bar = document.getElementById('clusterBar');
  bar.innerHTML = '';
  META.palette.forEach((hex, idx) => {{
    const btn = document.createElement('button');
    btn.className = 'cbtn';
    btn.dataset.cid = idx;
    btn.innerHTML = `<span class="cdot" style="background:${{hex}}"></span><span>#${{idx+1}} ${{hex}} (${{META.counts[idx]}})</span>`;
    btn.onclick = () => {{
      selectedCluster = selectedCluster === idx ? -1 : idx;
      syncButtons();
      render();
    }};
    bar.appendChild(btn);
  }});
}}

document.querySelectorAll('[data-style]').forEach(b => {{
  b.onclick = () => {{ style = b.dataset.style; syncButtons(); render(); }};
}});
outlineBtn.onclick = () => {{ showOutline = !showOutline; syncButtons(); render(); }};
resetBtn.onclick = () => {{ selectedCluster = -1; syncButtons(); render(); }};
document.getElementById('savePngBtn').onclick = () => {{
  const a = document.createElement('a');
  a.download = '{safe_title}-pixel-clusters.png';
  a.href = cv.toDataURL('image/png');
  a.click();
}};

function cellFromEvent(e){{
  const r = cv.getBoundingClientRect();
  const c = Math.floor((e.clientX - r.left) / r.width * META.cols);
  const row = Math.floor((e.clientY - r.top) / r.height * META.rows);
  if (c < 0 || c >= META.cols || row < 0 || row >= META.rows) return null;
  return {{ c, r: row }};
}}

cv.addEventListener('pointermove', e => {{
  if (!labels) return;
  const hit = cellFromEvent(e);
  hoverCell = hit;
  if (hit) {{
    const cid = labels[hit.r * META.cols + hit.c];
    const hex = META.palette[cid];
    hudDot.style.background = hex;
    hudText.textContent = `Box (${{hit.c}}, ${{hit.r}}) · Cluster #${{cid+1}} · ${{hex}} · ${{META.counts[cid].toLocaleString()}} boxes`;
  }}
  render();
}});
cv.addEventListener('pointerleave', () => {{ hoverCell = null; render(); }});
cv.addEventListener('click', e => {{
  if (!labels) return;
  const hit = cellFromEvent(e);
  if (!hit) return;
  const cid = labels[hit.r * META.cols + hit.c];
  selectedCluster = selectedCluster === cid ? -1 : cid;
  syncButtons();
  render();
}});

window.addEventListener('resize', render);
decodeGrid(GRID_B64).then(arr => {{
  labels = arr;
  buildClusterBar();
  syncButtons();
  render();
}});
</script>
</body>
</html>"""


def generate_pixel_clusters(
    image_bytes: bytes,
    filename: str = "artwork",
    cfg: PixelClusterConfig | None = None,
) -> PixelClusterResult:
    """
    Divide the full uploaded image into crisp color pixel boxes, group them into
    perceptual CIELAB color clusters, and generate interactive HTML + PNG + SVG.
    """
    t0 = time.perf_counter()
    cfg = cfg or PixelClusterConfig()

    pil_img = Image.open(io.BytesIO(image_bytes))
    pil_img = ImageOps.exif_transpose(pil_img)

    # Composite transparent images cleanly onto bg_hex so full image stays crisp
    if pil_img.mode in ("RGBA", "LA") or ("transparency" in pil_img.info):
        bg = Image.new("RGBA", pil_img.size, _hex_to_rgb(cfg.bg_hex) + (255,))
        pil_img = Image.alpha_composite(bg, pil_img.convert("RGBA")).convert("RGB")
    else:
        pil_img = pil_img.convert("RGB")

    orig_w, orig_h = pil_img.size

    # Compute exact aspect-preserving pixel box grid dimensions
    cols = int(np.clip(cfg.grid_cols, 24, 220))
    rows = max(16, int(round(cols * (orig_h / max(1, orig_w)))))
    if rows > 240:
        rows = 240
        cols = max(16, int(round(rows * (orig_w / max(1, orig_h)))))

    # Area-average downsampling so each box captures the true pixel block color
    src_rgb = np.array(pil_img, dtype=np.uint8)
    grid_rgb = cv2.resize(src_rgb, (cols, rows), interpolation=cv2.INTER_AREA)
    grid_rgb = _adjust_image(grid_rgb, cfg.contrast, cfg.saturation)

    # Perceptual CIELAB K-Means clustering into color-cluster box groups
    label_grid, palette_rgb = _cluster_pixels_lab(grid_rgb, cfg.num_clusters, cfg.smooth_clusters)
    k = len(palette_rgb)
    palette_hex = [f"#{int(r):02x}{int(g):02x}{int(b):02x}" for r, g, b in palette_rgb]

    counts = np.bincount(label_grid.ravel(), minlength=k).tolist()
    total_boxes = rows * cols
    islands = _count_cluster_islands(label_grid, k)

    clusters_meta = [
        {
            "id": cid + 1,
            "hex": palette_hex[cid],
            "boxes": int(counts[cid]),
            "percent": round(counts[cid] / max(1, total_boxes) * 100.0, 1),
        }
        for cid in range(k)
    ]

    stem = filename.rsplit(".", 1)[0] if "." in filename else filename
    html_content = _build_standalone_html(label_grid, palette_hex, counts, stem, cfg)
    png_bytes = _render_pixel_boxes_png(label_grid, palette_rgb, cfg, target_max_px=1440)
    svg_content = _build_clustered_svg(label_grid, palette_hex, cfg)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    stats = {
        "orig_width": orig_w,
        "orig_height": orig_h,
        "grid_cols": cols,
        "grid_rows": rows,
        "total_boxes": total_boxes,
        "num_clusters": k,
        "cluster_islands": islands,
        "box_style": cfg.box_style,
        "html_size_kb": round(len(html_content.encode("utf-8")) / 1024, 1),
        "png_size_kb": round(len(png_bytes) / 1024, 1),
        "svg_size_kb": round(len(svg_content.encode("utf-8")) / 1024, 1),
        "elapsed_ms": elapsed_ms,
        "clusters": clusters_meta,
    }

    return PixelClusterResult(
        html_content=html_content,
        png_bytes=png_bytes,
        svg_content=svg_content,
        stats=stats,
    )
