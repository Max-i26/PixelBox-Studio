# Lily & PixelBox Studio

This repository contains two creative visual tools:

1. **PixelBox Studio (Python Web Portal)** — Upload any normal image (portraits, landscapes, objects, logos, illustrations) and convert the full image into crisp, color-clustered **pixel boxes** using perceptual CIELAB K-Means clustering. Preview interactively right below the uploader and export standalone **HTML**, high-resolution **PNG**, or grouped vector **SVG**.
2. **Lily Point-Lines (`lily.html`)** — A single-file native WebGL 3D procedural animation of a lily plant rendered using thousands of tiny points and thin lines against a black background.

![Lily Point-Lines preview](preview.png)

---

## Project Structure

```text
.
├── app.py                  # FastAPI server for PixelBox Studio portal & downloads
├── pixel_art_engine.py     # CIELAB K-Means pixel-box clustering + HTML/PNG/SVG exporters
├── templates/
│   └── index.html          # Dark portal UI (upload, presets, live preview, split compare)
├── requirements.txt        # Python dependencies
├── lily.html               # Standalone procedural WebGL lily animation
├── preview.png             # Preview image (also used as built-in portal sample)
├── .gitignore
└── README.md
```

---

## Part 1: PixelBox Studio (Python Pixel-Cluster Portal)

### Features

- **Full-Image Pixel Box Grid**: Preserves 100% of any uploaded image (no harsh background deletion or distortion) using area-averaged downsampling (`cv2.INTER_AREA`) across `32`–`200` horizontal boxes.
- **CIELAB K-Means Color Clustering**: Groups pixels in perceptual CIELAB color space into `6`–`64` cohesive color clusters so similar tones form clean, recognizable clusters of boxes.
- **4 Box Styles**:
  - **Crisp Boxes** — Sharp square pixel tiles with subtle grid spacing.
  - **Merged Clusters** — Adjacent boxes of the same color cluster fuse into clean color islands.
  - **Rounded Tiles** — Tactile rounded-corner pixel boxes.
  - **3D Pixel Blocks** — Subtle top-highlight and bottom-shadow beveled blocks.
- **Interactive Cluster Inspector (Portal & Downloaded HTML)**:
  - Hover any box to inspect `(x, y)` coordinates, hex color, and cluster box count.
  - Click any box or color cluster pill to isolate and highlight that cluster's group of boxes.
  - Toggle styles, cluster borders, and save PNG right inside the standalone HTML file.
- **3 Export Formats**:
  - **Standalone `.html`** — Compact (~14–40 KB), zero-dependency, works offline directly from `file://`.
  - **High-Res `.png`** — Crisp Python-rendered raster output (up to 1440px).
  - **Vector `.svg`** — Pure scalable vector graphics with each color cluster grouped in its own `<g>` of `<rect>` boxes.

### Prerequisites

- **Python 3.10+** (tested on Python 3.13)
- Modern web browser (Chrome, Edge, Firefox, or Safari)

### Installation

1. Clone the repository and enter the folder:

   ```bash
   git clone https://github.com/Max-i26/PixelBox-Studio.git
   cd PixelBox-Studio
   ```

2. *(Optional)* Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. Install the Python dependencies:

   ```bash
   pip install -r requirements.txt
   ```

### Running the Portal

Start the local FastAPI server:

```bash
python app.py
```

Then open your browser and visit:

```text
http://127.0.0.1:8000
```

### How to Operate PixelBox Studio

1. **Upload an Image**:
   - Drag and drop any image (`PNG`, `JPG`, `WEBP`, etc.) into the upload box, click to browse, press `Ctrl+V` to paste from your clipboard, or click **Try Sample** in the top-right bar.
2. **Choose a Preset** (or click **Controls** to fine-tune):
   - **Crisp Pixel Boxes** — Balanced 110-box grid, 24 color clusters, crisp grid spacing.
   - **HD Mosaic** — High-detail 164-box grid, 36 color clusters for detailed photos.
   - **Bold Color Clusters** — Artistic 84-box grid, 14 merged color clusters.
   - **3D Pixel Blocks** — 96-box beveled block style.
3. **Fine-Tune Sliders (Optional)**:
   - **Grid Width (Boxes)**: `32`–`200` horizontal pixel boxes.
   - **Color Clusters (K)**: `6`–`64` K-Means color groups.
   - **Box Spacing**: `0%`–`24%` gap between boxes.
   - **Color Richness**: Adjust color saturation (`0.80x`–`1.40x`).
   - **Box Style**: `Crisp`, `Merged`, `Rounded`, or `3D`.
   - **Cluster Grouping**: `Raw` (exact pixels), `Clean` (edge-preserving smoothing), or `Bold` (noise-filtered cluster islands).
4. **Convert & Inspect Below**:
   - Click **Convert to Pixel Boxes**.
   - Switch between **Interactive Clusters**, **Crisp PNG**, and the draggable **Before / After** comparison slider.
   - Review the **Box Grid**, **Total Boxes**, **Color Clusters**, and **Extracted Color Clusters** palette below (click any swatch to copy its hex code).
5. **Download**:
   - Click **Download HTML** for a self-contained interactive file you can open anywhere offline.
   - Click **PNG** or **SVG** to save raster or vector versions.

### API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the PixelBox Studio web portal |
| `POST` | `/api/generate` | Accepts `multipart/form-data` (`image` + config fields) and returns job URLs & cluster stats |
| `POST` | `/api/sample` | Runs pixel-box clustering on the built-in `preview.png` |
| `GET` | `/api/result/{job_id}/preview` | Serves the live interactive HTML preview |
| `GET` | `/api/result/{job_id}/png` | Serves the rendered crisp PNG |
| `GET` | `/api/result/{job_id}/download/html` | Downloads standalone `*-pixel-clusters.html` |
| `GET` | `/api/result/{job_id}/download/png` | Downloads `*-pixel-clusters.png` |
| `GET` | `/api/result/{job_id}/download/svg` | Downloads grouped vector `*-pixel-clusters.svg` |

---

## Part 2: Lily Point-Lines (`lily.html`)

A standalone native HTML/CSS/JavaScript/WebGL 3D procedural animation of a lily plant with zero external libraries.

### What's in the Scene

- **Three fully bloomed lilies** with curved two-layer petals, crimson-pink gradients, and markings.
- **One wilted lily** with drooping petals and faded yellow-pink tones.
- **One ribbed flower bud**, **procedural green leaves**, and **branching stems**.
- **Connecting lines** and **organic breathing animation** in the GLSL vertex shader.

### Run `lily.html`

Open `lily.html` directly in any WebGL-capable browser, or serve locally:

```bash
python -m http.server 8000
```

Then open `http://localhost:8000/lily.html`.

### Controls (`lily.html`)

| Input | Effect |
| --- | --- |
| Move the mouse / finger | Gently rotates the 3D lily plant |
| `Space` | Pause / resume the animation |

---

## Tech Stack

- **Backend & Pixel Engine**: Python, FastAPI, Uvicorn, OpenCV, NumPy, Pillow
- **Frontend & Exporters**: HTML5 Canvas, Vanilla JavaScript, CSS3, SVG, WebGL
