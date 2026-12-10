"""
PixelBox Studio — Clustered Pixel-Box Portal Server
---------------------------------------------------
FastAPI backend powering a sleek ChatGPT / Antigravity-style portal where users
upload any normal image, divide it into color-clustered pixel boxes in Python,
inspect the clusters interactively right below, and download the standalone
.html, .png, or vector .svg file.

Run:
    python app.py
Then open:
    http://127.0.0.1:8000
"""

from __future__ import annotations

import re
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response

from pixel_art_engine import (
    PixelClusterConfig,
    PixelClusterResult,
    generate_pixel_clusters,
)

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_PATH = BASE_DIR / "templates" / "index.html"
SAMPLE_IMAGE_PATH = BASE_DIR / "preview.png"

app = FastAPI(title="PixelBox Studio — Clustered Pixel-Box Portal")

MAX_CACHED_JOBS = 16
JOBS: OrderedDict[str, dict[str, Any]] = OrderedDict()


def _safe_stem(filename: str) -> str:
    stem = Path(filename or "artwork").stem
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", stem).strip("-")
    return cleaned[:48] or "artwork"


def _store_job(stem: str, result: PixelClusterResult) -> str:
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {
        "stem": stem,
        "html": result.html_content,
        "png": result.png_bytes,
        "svg": result.svg_content,
        "stats": result.stats,
    }
    while len(JOBS) > MAX_CACHED_JOBS:
        JOBS.popitem(last=False)
    return job_id


def _build_config(
    grid_cols: int,
    num_clusters: int,
    box_style: str,
    gap_ratio: float,
    smooth_clusters: int,
    contrast: float,
    saturation: float,
    show_outline: bool,
) -> PixelClusterConfig:
    style = box_style if box_style in {"crisp", "merged", "rounded", "blocks"} else "crisp"
    return PixelClusterConfig(
        grid_cols=int(max(24, min(220, grid_cols))),
        num_clusters=int(max(4, min(64, num_clusters))),
        box_style=style,
        gap_ratio=float(max(0.0, min(0.28, gap_ratio))),
        smooth_clusters=int(max(0, min(2, smooth_clusters))),
        contrast=float(max(0.8, min(1.35, contrast))),
        saturation=float(max(0.7, min(1.45, saturation))),
        show_outline=bool(show_outline),
    )


def _job_response(job_id: str, stem: str, result: PixelClusterResult) -> JSONResponse:
    return JSONResponse({
        "job_id": job_id,
        "stem": stem,
        "stats": result.stats,
        "preview_html_url": f"/api/result/{job_id}/preview",
        "png_url": f"/api/result/{job_id}/png",
        "download_html_url": f"/api/result/{job_id}/download/html",
        "download_png_url": f"/api/result/{job_id}/download/png",
        "download_svg_url": f"/api/result/{job_id}/download/svg",
    })


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    if not TEMPLATE_PATH.exists():
        raise HTTPException(status_code=500, detail="Portal template not found.")
    return HTMLResponse(TEMPLATE_PATH.read_text(encoding="utf-8"))


@app.post("/api/generate")
async def api_generate(
    image: UploadFile = File(...),
    grid_cols: int = Form(110),
    num_clusters: int = Form(24),
    box_style: str = Form("crisp"),
    gap_ratio: float = Form(0.08),
    smooth_clusters: int = Form(1),
    contrast: float = Form(1.05),
    saturation: float = Form(1.08),
    show_outline: bool = Form(False),
) -> JSONResponse:
    raw = await image.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    if len(raw) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image too large (max 25 MB).")

    cfg = _build_config(
        grid_cols=grid_cols,
        num_clusters=num_clusters,
        box_style=box_style,
        gap_ratio=gap_ratio,
        smooth_clusters=smooth_clusters,
        contrast=contrast,
        saturation=saturation,
        show_outline=show_outline,
    )

    try:
        stem = _safe_stem(image.filename or "artwork")
        result = generate_pixel_clusters(raw, filename=stem, cfg=cfg)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not process image: {exc}") from exc

    job_id = _store_job(stem, result)
    return _job_response(job_id, stem, result)


@app.post("/api/sample")
async def api_sample(
    grid_cols: int = Form(110),
    num_clusters: int = Form(24),
    box_style: str = Form("crisp"),
    gap_ratio: float = Form(0.08),
    smooth_clusters: int = Form(1),
    contrast: float = Form(1.05),
    saturation: float = Form(1.08),
    show_outline: bool = Form(False),
) -> JSONResponse:
    if not SAMPLE_IMAGE_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample preview.png not found.")

    raw = SAMPLE_IMAGE_PATH.read_bytes()
    cfg = _build_config(
        grid_cols=grid_cols,
        num_clusters=num_clusters,
        box_style=box_style,
        gap_ratio=gap_ratio,
        smooth_clusters=smooth_clusters,
        contrast=contrast,
        saturation=saturation,
        show_outline=show_outline,
    )
    result = generate_pixel_clusters(raw, filename="lily-sample", cfg=cfg)
    job_id = _store_job("lily-sample", result)
    return _job_response(job_id, "lily-sample", result)


@app.get("/api/sample/original")
async def api_sample_original() -> Response:
    if not SAMPLE_IMAGE_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample preview.png not found.")
    return Response(content=SAMPLE_IMAGE_PATH.read_bytes(), media_type="image/png")


@app.get("/api/result/{job_id}/preview", response_class=HTMLResponse)
async def get_preview_html(job_id: str) -> HTMLResponse:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Session expired. Please generate again.")
    return HTMLResponse(job["html"])


@app.get("/api/result/{job_id}/png")
async def get_png(job_id: str) -> Response:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Session expired. Please generate again.")
    return Response(content=job["png"], media_type="image/png")


@app.get("/api/result/{job_id}/download/html")
async def download_html(job_id: str) -> Response:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Session expired. Please generate again.")
    filename = f"{job['stem']}-pixel-clusters.html"
    return Response(
        content=job["html"].encode("utf-8"),
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/result/{job_id}/download/png")
async def download_png(job_id: str) -> Response:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Session expired. Please generate again.")
    filename = f"{job['stem']}-pixel-clusters.png"
    return Response(
        content=job["png"],
        media_type="image/png",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/result/{job_id}/download/svg")
async def download_svg(job_id: str) -> Response:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Session expired. Please generate again.")
    filename = f"{job['stem']}-pixel-clusters.svg"
    return Response(
        content=job["svg"].encode("utf-8"),
        media_type="image/svg+xml; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


if __name__ == "__main__":
    print("\n  PixelBox Studio — Clustered Pixel-Box Portal")
    print("  Open in your browser: http://127.0.0.1:8000\n")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
