"""
Video Denoiser - Local Web Server (GUI Backend)
Run this to launch the browser-based interface
"""

import http.server
import socketserver
import json
import os
import subprocess
import threading
import time
import base64
import urllib.parse
from http import HTTPStatus
import sys

# Add CUDA DLL directories before importing cv2.
# Covers nvidia-*-cu12 PyPI packages and PyTorch bundled CUDA libs.
def _add_cuda_dll_dirs():
    import site
    search_roots = site.getsitepackages() + [site.getusersitepackages()]
    candidates = []
    for root in search_roots:
        if not os.path.isdir(root):
            continue
        for pkg in os.listdir(root):
            for sub in ('bin', 'lib', os.path.join('nvidia', 'cuda_runtime', 'bin')):
                p = os.path.join(root, pkg, sub)
                if os.path.isdir(p):
                    candidates.append(p)
    # Also add PyTorch lib dir
    try:
        import torch
        candidates.append(os.path.join(os.path.dirname(torch.__file__), 'lib'))
    except Exception:
        pass
    for p in candidates:
        try:
            os.add_dll_directory(p)
        except Exception:
            pass

_add_cuda_dll_dirs()

import cv2
import numpy as np

# Ensure the script's own directory is on sys.path regardless of cwd
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from denoise_engine import VideoDenoiser, DenoiseConfig, GPUDetector

# Global state
denoiser = VideoDenoiser()
current_job = {"thread": None, "stats": None}
job_lock = threading.Lock()

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>GPU Video Denoiser</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:ital,wght@0,400;0,700;1,400&family=Syne:wght@400;600;700;800&display=swap');

  :root {
    --bg: #0a0a0f;
    --surface: #111118;
    --card: #16161f;
    --border: #2a2a3a;
    --accent: #00f5a0;
    --accent2: #00d4ff;
    --accent3: #ff6b6b;
    --text: #e8e8f0;
    --muted: #6b6b8a;
    --glow: 0 0 20px rgba(0, 245, 160, 0.15);
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'Syne', sans-serif;
    min-height: 100vh;
    overflow-x: hidden;
  }

  /* Background grid */
  body::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
      linear-gradient(rgba(0, 245, 160, 0.03) 1px, transparent 1px),
      linear-gradient(90deg, rgba(0, 245, 160, 0.03) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
    z-index: 0;
  }

  .container {
    max-width: 1100px;
    margin: 0 auto;
    padding: 0 24px 60px;
    position: relative;
    z-index: 1;
  }

  header {
    padding: 40px 0 32px;
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    border-bottom: 1px solid var(--border);
    margin-bottom: 36px;
  }

  .logo {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }

  .logo-tag {
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    color: var(--accent);
    letter-spacing: 3px;
    text-transform: uppercase;
  }

  h1 {
    font-size: 42px;
    font-weight: 800;
    letter-spacing: -1px;
    line-height: 1;
    background: linear-gradient(135deg, #fff 0%, var(--accent) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
  }

  .gpu-badge {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 16px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 40px;
    font-family: 'Space Mono', monospace;
    font-size: 12px;
    color: var(--muted);
  }

  .gpu-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--muted);
    animation: pulse 2s infinite;
  }

  .gpu-dot.active { background: var(--accent); box-shadow: 0 0 8px var(--accent); }

  @keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
  }

  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
  .grid.full { grid-template-columns: 1fr; }

  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 24px;
    transition: border-color 0.2s;
  }

  .card:hover { border-color: #3a3a5a; }

  .card-title {
    font-size: 11px;
    font-family: 'Space Mono', monospace;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .card-title::before {
    content: '';
    display: block;
    width: 3px;
    height: 14px;
    background: var(--accent);
    border-radius: 2px;
  }

  /* Drop zone */
  .drop-zone {
    border: 2px dashed var(--border);
    border-radius: 10px;
    padding: 48px 24px;
    text-align: center;
    cursor: pointer;
    transition: all 0.2s;
    background: var(--surface);
    position: relative;
  }

  .drop-zone:hover, .drop-zone.dragover {
    border-color: var(--accent);
    background: rgba(0, 245, 160, 0.04);
    box-shadow: var(--glow);
  }

  .drop-zone input[type=file] {
    position: absolute;
    inset: 0;
    opacity: 0;
    cursor: pointer;
    width: 100%;
    height: 100%;
  }

  .drop-icon {
    font-size: 48px;
    margin-bottom: 12px;
    display: block;
  }

  .drop-zone h3 {
    font-size: 18px;
    font-weight: 700;
    margin-bottom: 6px;
  }

  .drop-zone p { color: var(--muted); font-size: 13px; }

  .file-info {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px;
    font-family: 'Space Mono', monospace;
    font-size: 12px;
    display: none;
  }

  .file-info.visible { display: block; }

  .file-info-row {
    display: flex;
    justify-content: space-between;
    padding: 4px 0;
    border-bottom: 1px solid rgba(255,255,255,0.04);
  }

  .file-info-row:last-child { border: none; }
  .file-info-key { color: var(--muted); }
  .file-info-val { color: var(--accent); }

  /* Controls */
  label {
    display: block;
    font-size: 13px;
    font-weight: 600;
    margin-bottom: 8px;
    color: var(--text);
  }

  .form-group { margin-bottom: 20px; }

  select, input[type=text], input[type=number] {
    width: 100%;
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 10px 14px;
    border-radius: 8px;
    font-family: 'Space Mono', monospace;
    font-size: 13px;
    outline: none;
    transition: border-color 0.2s;
    appearance: none;
  }

  select:focus, input:focus {
    border-color: var(--accent);
    box-shadow: 0 0 0 3px rgba(0, 245, 160, 0.1);
  }

  /* Slider */
  .slider-wrap {
    display: flex;
    align-items: center;
    gap: 12px;
  }

  input[type=range] {
    flex: 1;
    -webkit-appearance: none;
    height: 4px;
    border-radius: 2px;
    background: var(--border);
    outline: none;
    cursor: pointer;
  }

  input[type=range]::-webkit-slider-thumb {
    -webkit-appearance: none;
    width: 18px;
    height: 18px;
    border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 8px rgba(0, 245, 160, 0.5);
    cursor: pointer;
    transition: transform 0.1s;
  }

  input[type=range]::-webkit-slider-thumb:hover { transform: scale(1.2); }

  .slider-val {
    font-family: 'Space Mono', monospace;
    font-size: 13px;
    color: var(--accent);
    min-width: 36px;
    text-align: right;
  }

  /* Method cards */
  .method-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin-bottom: 20px;
  }

  .method-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    cursor: pointer;
    transition: all 0.2s;
    text-align: center;
  }

  .method-card:hover { border-color: var(--accent); }

  .method-card.selected {
    border-color: var(--accent);
    background: rgba(0, 245, 160, 0.08);
    box-shadow: var(--glow);
  }

  .method-icon { font-size: 24px; margin-bottom: 4px; }
  .method-name { font-size: 12px; font-weight: 700; margin-bottom: 2px; }
  .method-desc { font-size: 10px; color: var(--muted); line-height: 1.3; }

  /* Buttons */
  .btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    padding: 14px 28px;
    border-radius: 8px;
    border: none;
    font-family: 'Syne', sans-serif;
    font-size: 15px;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.2s;
    letter-spacing: 0.5px;
  }

  .btn-primary {
    background: var(--accent);
    color: #000;
    width: 100%;
  }

  .btn-primary:hover { background: #00ffa8; box-shadow: 0 0 24px rgba(0, 245, 160, 0.4); transform: translateY(-1px); }
  .btn-primary:disabled { background: var(--muted); color: var(--surface); cursor: not-allowed; transform: none; box-shadow: none; }

  .btn-danger {
    background: transparent;
    color: var(--accent3);
    border: 1px solid var(--accent3);
    padding: 10px 20px;
    font-size: 13px;
  }

  .btn-danger:hover { background: rgba(255, 107, 107, 0.1); }

  .btn-secondary {
    background: transparent;
    color: var(--accent2);
    border: 1px solid var(--accent2);
    padding: 10px 20px;
    font-size: 13px;
  }

  .btn-secondary:hover { background: rgba(0, 212, 255, 0.1); }

  /* Progress */
  .progress-section { display: none; }
  .progress-section.visible { display: block; }

  .progress-bar-wrap {
    background: var(--surface);
    border-radius: 100px;
    height: 8px;
    overflow: hidden;
    margin: 16px 0;
    border: 1px solid var(--border);
  }

  .progress-bar {
    height: 100%;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    border-radius: 100px;
    transition: width 0.3s;
    width: 0%;
    position: relative;
    overflow: hidden;
  }

  .progress-bar::after {
    content: '';
    position: absolute;
    inset: 0;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
    animation: shimmer 1.5s infinite;
  }

  @keyframes shimmer {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(100%); }
  }

  .stats-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin: 16px 0;
  }

  .stat {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    text-align: center;
  }

  .stat-val {
    font-family: 'Space Mono', monospace;
    font-size: 20px;
    font-weight: 700;
    color: var(--accent);
    display: block;
  }

  .stat-label {
    font-size: 10px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 4px;
  }

  .status-text {
    font-family: 'Space Mono', monospace;
    font-size: 13px;
    color: var(--muted);
    text-align: center;
    padding: 8px;
  }

  .status-done { color: var(--accent); }
  .status-error { color: var(--accent3); }

  /* Preview */
  .preview-wrap {
    display: none;
    margin-top: 16px;
  }

  .preview-wrap.visible { display: block; }

  .preview-compare {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
  }

  .preview-img-wrap {
    position: relative;
    border-radius: 8px;
    overflow: hidden;
    background: var(--surface);
    border: 1px solid var(--border);
  }

  .preview-img-wrap img {
    width: 100%;
    display: block;
  }

  .preview-label {
    position: absolute;
    top: 8px;
    left: 8px;
    background: rgba(0,0,0,0.8);
    padding: 4px 10px;
    border-radius: 4px;
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    color: var(--accent);
    letter-spacing: 1px;
  }

  .output-link {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 16px;
    background: rgba(0, 245, 160, 0.06);
    border: 1px solid var(--accent);
    border-radius: 8px;
    margin-top: 16px;
    font-family: 'Space Mono', monospace;
    font-size: 13px;
    color: var(--accent);
    word-break: break-all;
  }

  .actions-row {
    display: flex;
    gap: 10px;
    margin-top: 16px;
  }

  .section-divider {
    height: 1px;
    background: var(--border);
    margin: 24px 0;
  }

  /* Tooltip */
  .tip {
    font-size: 11px;
    color: var(--muted);
    margin-top: 4px;
    font-family: 'Space Mono', monospace;
  }

  /* Log */
  .log {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    color: var(--muted);
    max-height: 120px;
    overflow-y: auto;
    line-height: 1.8;
  }

  .log-entry { color: var(--muted); }
  .log-entry.info { color: var(--accent2); }
  .log-entry.success { color: var(--accent); }
  .log-entry.error { color: var(--accent3); }

  @media (max-width: 700px) {
    .grid { grid-template-columns: 1fr; }
    .method-grid { grid-template-columns: repeat(2, 1fr); }
    .stats-row { grid-template-columns: repeat(2, 1fr); }
    h1 { font-size: 30px; }
  }
</style>
</head>
<body>
<div class="container">
  <header>
    <div class="logo">
      <span class="logo-tag">// GPU Accelerated</span>
      <h1>Video Denoiser</h1>
    </div>
    <div class="gpu-badge">
      <div class="gpu-dot" id="gpuDot"></div>
      <span id="gpuLabel">Detecting GPU...</span>
    </div>
  </header>

  <div class="grid">
    <!-- Left: Input + Settings -->
    <div>
      <div class="card" style="margin-bottom:20px">
        <div class="card-title">Input Video</div>

        <div class="drop-zone" id="dropZone">
          <input type="file" id="fileInput" accept="video/*">
          <span class="drop-icon">🎬</span>
          <h3>Drop video here</h3>
          <p>or click to browse · MP4, MKV, AVI, MOV, WebM</p>
        </div>

        <div class="file-info" id="fileInfo" style="margin-top:12px">
          <div class="file-info-row"><span class="file-info-key">Resolution</span><span class="file-info-val" id="infoRes">—</span></div>
          <div class="file-info-row"><span class="file-info-key">Duration</span><span class="file-info-val" id="infoDur">—</span></div>
          <div class="file-info-row"><span class="file-info-key">FPS</span><span class="file-info-val" id="infoFps">—</span></div>
          <div class="file-info-row"><span class="file-info-key">Frames</span><span class="file-info-val" id="infoFrames">—</span></div>
          <div class="file-info-row"><span class="file-info-key">Size</span><span class="file-info-val" id="infoSize">—</span></div>
        </div>
      </div>

      <div class="card">
        <div class="card-title">Output Settings</div>

        <div class="form-group">
          <label>Output Path</label>
          <div style="display:flex;gap:8px;align-items:center">
            <input type="text" id="outputPath" placeholder="Click 📁 to choose save location..." style="flex:1">
            <button class="btn btn-secondary" onclick="browseOutputPath()" title="Choose save location" style="padding:10px 14px;white-space:nowrap;flex-shrink:0">📁 Browse</button>
          </div>
          <p class="tip" style="margin-top:6px">Click Browse to pick folder and filename</p>
        </div>

        <div class="form-group">
          <label>Codec</label>
          <select id="codec">
            <option value="libx264">H.264 (libx264) — Best compatibility</option>
            <option value="libx265">H.265 (libx265) — Smaller file</option>
            <option value="libvpx-vp9">VP9 — Open source</option>
          </select>
        </div>

        <div class="form-group">
          <label>Quality (CRF — lower = better)</label>
          <div class="slider-wrap">
            <input type="range" id="quality" min="15" max="35" value="23"
              oninput="document.getElementById('qualityVal').textContent=this.value">
            <span class="slider-val" id="qualityVal">23</span>
          </div>
        </div>
      </div>
    </div>

    <!-- Right: Algorithm + Params -->
    <div>
      <div class="card" style="margin-bottom:20px">
        <div class="card-title">Denoising Algorithm</div>

        <div class="method-grid" id="methodGrid">
          <div class="method-card selected" data-method="nlmeans">
            <div class="method-icon">🔬</div>
            <div class="method-name">NL-Means</div>
            <div class="method-desc">Best quality<br>Slower</div>
          </div>
          <div class="method-card" data-method="bilateral">
            <div class="method-icon">⚡</div>
            <div class="method-name">Bilateral</div>
            <div class="method-desc">Fast + GPU<br>Edge-preserve</div>
          </div>
          <div class="method-card" data-method="temporal">
            <div class="method-icon">🎞️</div>
            <div class="method-name">Temporal</div>
            <div class="method-desc">Multi-frame<br>Video-aware</div>
          </div>
          <div class="method-card" data-method="wavelet">
            <div class="method-icon">〰️</div>
            <div class="method-name">Wavelet</div>
            <div class="method-desc">Frequency<br>domain</div>
          </div>
          <div class="method-card" data-method="gaussian">
            <div class="method-icon">💨</div>
            <div class="method-name">Gaussian</div>
            <div class="method-desc">Fastest<br>Smooth</div>
          </div>
          <div class="method-card" data-method="adaptive">
            <div class="method-icon">🧠</div>
            <div class="method-name">Adaptive</div>
            <div class="method-desc">Smart blend<br>Best detail</div>
          </div>
          <div class="method-card" data-method="realesrgan" style="grid-column:1/-1;border-color:#a855f7;background:rgba(168,85,247,0.06)">
            <div class="method-icon">✨</div>
            <div class="method-name" style="color:#c084fc">RealESRGAN <span style="font-size:9px;background:#a855f7;color:#fff;padding:2px 6px;border-radius:4px;vertical-align:middle;margin-left:4px">AI</span></div>
            <div class="method-desc">Deep learning · GPU · Denoise + Upscale</div>
          </div>
        </div>

        <!-- RealESRGAN settings panel -->
        <div id="realesrganGroup" style="display:none;background:rgba(168,85,247,0.06);border:1px solid rgba(168,85,247,0.3);border-radius:8px;padding:16px;margin-bottom:16px">
          <div style="font-size:11px;font-family:Space Mono,monospace;letter-spacing:2px;color:#a855f7;margin-bottom:14px;text-transform:uppercase">✨ RealESRGAN Settings</div>

          <div class="form-group" style="margin-bottom:12px">
            <label>Model</label>
            <select id="realesrganModel" style="border-color:rgba(168,85,247,0.4)">
              <option value="RealESRGAN_x4plus">RealESRGAN x4plus — General photo/video (recommended)</option>
              <option value="RealESRGAN_x2plus">RealESRGAN x2plus — ×2 upscale, faster</option>
              <option value="RealESRGAN_x4plus_anime_6B">RealESRGAN Anime 6B — Anime/illustration</option>
              <option value="realesr-general-x4v3">realesr-general-x4v3 — General v3, fastest</option>
            </select>
          </div>

          <div class="form-group" style="margin-bottom:12px">
            <label>Output Scale</label>
            <div class="slider-wrap">
              <input type="range" id="realesrganScale" min="0.5" max="4" step="0.5" value="1"
                oninput="document.getElementById('realesrganScaleVal').textContent=this.value+'×'">
              <span class="slider-val" id="realesrganScaleVal" style="color:#c084fc">1×</span>
            </div>
            <p class="tip">1× = denoise only (same resolution) · 2–4× = upscale</p>
          </div>

          <div class="form-group" style="margin-bottom:12px">
            <label>Tile Size (VRAM management)</label>
            <select id="realesrganTile" style="border-color:rgba(168,85,247,0.4)">
              <option value="0">No tiling (fastest, needs 8GB+ VRAM)</option>
              <option value="512">512px tiles (4GB VRAM safe)</option>
              <option value="256">256px tiles (2GB VRAM safe)</option>
              <option value="128">128px tiles (1GB VRAM / CPU)</option>
            </select>
          </div>

          <div id="realesrganStatus" style="font-family:Space Mono,monospace;font-size:11px;padding:10px;background:rgba(0,0,0,0.3);border-radius:6px;margin-bottom:12px;color:#6b6b8a">
            Checking dependencies...
          </div>

          <div style="display:flex;gap:8px;flex-wrap:wrap">
            <button class="btn" onclick="checkRealESRGAN()"
              style="background:transparent;border:1px solid #a855f7;color:#c084fc;padding:8px 14px;font-size:12px">
              🔍 Check Status
            </button>
            <button class="btn" id="downloadModelBtn" onclick="downloadModel()"
              style="background:transparent;border:1px solid #a855f7;color:#c084fc;padding:8px 14px;font-size:12px">
              ⬇ Download Model
            </button>
          </div>
        </div>

        <div class="section-divider"></div>

        <div class="form-group">
          <label>Denoise Strength</label>
          <div class="slider-wrap">
            <input type="range" id="strength" min="1" max="30" value="10"
              oninput="document.getElementById('strengthVal').textContent=this.value">
            <span class="slider-val" id="strengthVal">10</span>
          </div>
          <p class="tip">Higher = more aggressive noise removal (may blur detail)</p>
        </div>

        <div class="form-group" id="colorStrengthGroup">
          <label>Color Strength (NL-Means)</label>
          <div class="slider-wrap">
            <input type="range" id="colorStrength" min="1" max="30" value="10"
              oninput="document.getElementById('colorStrengthVal').textContent=this.value">
            <span class="slider-val" id="colorStrengthVal">10</span>
          </div>
        </div>

        <div class="form-group" id="temporalGroup" style="display:none">
          <label>Temporal Radius (frames)</label>
          <div class="slider-wrap">
            <input type="range" id="temporalRadius" min="1" max="5" value="2"
              oninput="document.getElementById('temporalRadiusVal').textContent=this.value">
            <span class="slider-val" id="temporalRadiusVal">2</span>
          </div>
          <p class="tip">More frames = smoother but slower</p>
        </div>
      </div>

    </div>
  </div>

  <!-- Full-width Preview Section -->
  <div class="card" style="margin-top:20px">
    <div class="card-title">Frame Preview</div>
    <div style="display:flex;gap:8px;align-items:center;margin-bottom:16px;flex-wrap:wrap">
      <label style="margin:0;font-size:13px;color:var(--muted)">Frame #</label>
      <input type="number" id="previewFrame" value="0" min="0" style="width:90px">
      <button class="btn btn-secondary" onclick="requestPreview()">▶ Preview Frame</button>
      <span id="previewLoading" style="display:none;font-family:Space Mono,monospace;font-size:12px;color:var(--accent2)">Processing...</span>
      <p class="tip" style="margin:0;flex:1;text-align:right">Preview before processing the full video</p>
    </div>
    <div class="preview-wrap" id="previewWrap">
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px">
        <div class="preview-img-wrap" style="border-radius:10px;overflow:hidden;border:1px solid var(--border)">
          <img id="previewOrig" src="" alt="Original" style="width:100%;display:block">
          <div class="preview-label">ORIGINAL</div>
        </div>
        <div class="preview-img-wrap" style="border-radius:10px;overflow:hidden;border:1px solid var(--accent);box-shadow:0 0 20px rgba(0,245,160,0.1)">
          <img id="previewDenoise" src="" alt="Denoised" style="width:100%;display:block">
          <div class="preview-label" style="background:rgba(0,245,160,0.2);color:var(--accent)">DENOISED</div>
        </div>
      </div>
    </div>
  </div>

  <!-- Process Section -->
  <div class="card" style="margin-top:20px">
    <div class="card-title">Processing</div>

    <button class="btn btn-primary" id="processBtn" onclick="startProcess()" disabled>
      ▶ Start Denoising
    </button>

    <div class="progress-section" id="progressSection" style="margin-top:20px">
      <div class="progress-bar-wrap">
        <div class="progress-bar" id="progressBar"></div>
      </div>

      <div class="stats-row">
        <div class="stat">
          <span class="stat-val" id="statFrames">0/0</span>
          <div class="stat-label">Frames</div>
        </div>
        <div class="stat">
          <span class="stat-val" id="statFps">—</span>
          <div class="stat-label">fps</div>
        </div>
        <div class="stat">
          <span class="stat-val" id="statElapsed">—</span>
          <div class="stat-label">Elapsed</div>
        </div>
        <div class="stat">
          <span class="stat-val" id="statEta">—</span>
          <div class="stat-label">ETA</div>
        </div>
      </div>

      <div class="status-text" id="statusText">Initializing...</div>

      <div class="actions-row">
        <button class="btn btn-danger" onclick="cancelProcess()">✕ Cancel</button>
      </div>
    </div>

    <div class="output-link" id="outputLink" style="display:none">
      ✅ <span id="outputLinkPath"></span>
      <a id="downloadBtn" href="/api/download" download
         style="margin-left:auto;padding:8px 18px;background:var(--accent);color:#000;
                border-radius:6px;text-decoration:none;font-weight:600;font-size:0.9em;">
        ⬇ Download
      </a>
    </div>
  </div>

  <!-- Log -->
  <div class="card" style="margin-top:20px">
    <div class="card-title">Log</div>
    <div class="log" id="log"></div>
  </div>
</div>

<script>
let selectedMethod = 'nlmeans';
let uploadedFilePath = null;
let pollInterval = null;

// Init
fetch('/api/gpu_info')
  .then(r => r.json())
  .then(info => {
    const dot = document.getElementById('gpuDot');
    const label = document.getElementById('gpuLabel');
    if (info.cuda || info.opencl || info.onnx_gpu) {
      dot.classList.add('active');
      label.textContent = info.gpu_name;
    } else {
      label.textContent = `CPU (${info.num_cpus} threads)`;
    }
    addLog(`GPU Info: ${info.gpu_name}`, 'info');
    addLog(`CPUs: ${info.num_cpus}`, 'info');
  });

// Method selection
document.querySelectorAll('.method-card').forEach(card => {
  card.addEventListener('click', () => {
    document.querySelectorAll('.method-card').forEach(c => c.classList.remove('selected'));
    card.classList.add('selected');
    selectedMethod = card.dataset.method;
    
    document.getElementById('colorStrengthGroup').style.display =
      selectedMethod === 'nlmeans' ? 'block' : 'none';
    document.getElementById('temporalGroup').style.display =
      selectedMethod === 'temporal' ? 'block' : 'none';
    document.getElementById('realesrganGroup').style.display =
      selectedMethod === 'realesrgan' ? 'block' : 'none';
    // Strength slider not relevant for RealESRGAN
    document.getElementById('strength').parentElement.parentElement.style.display =
      selectedMethod === 'realesrgan' ? 'none' : 'block';
    if (selectedMethod === 'realesrgan') checkRealESRGAN();
  });
});

// Drag and drop
const dropZone = document.getElementById('dropZone');
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('dragover'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  const file = e.dataTransfer.files[0];
  if (file) uploadFile(file);
});

document.getElementById('fileInput').addEventListener('change', e => {
  if (e.target.files[0]) uploadFile(e.target.files[0]);
});

const CHUNK_SIZE = 50 * 1024 * 1024; // 50 MB — stays under Cloudflare's 100 MB per-request limit

async function uploadFile(file) {
  const totalChunks = Math.ceil(file.size / CHUNK_SIZE);
  const uploadId = Date.now().toString(36) + Math.random().toString(36).slice(2);
  addLog(`Uploading: ${file.name} (${(file.size/1024/1024).toFixed(1)} MB) in ${totalChunks} chunk(s)...`, 'info');

  for (let i = 0; i < totalChunks; i++) {
    const start = i * CHUNK_SIZE;
    const chunk = file.slice(start, start + CHUNK_SIZE);
    const form = new FormData();
    form.append('upload_id', uploadId);
    form.append('chunk_index', i);
    form.append('total_chunks', totalChunks);
    form.append('filename', file.name);
    form.append('data', chunk, file.name);

    try {
      await new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        xhr.open('POST', '/api/upload_chunk');
        xhr.upload.onprogress = e => {
          if (e.lengthComputable) {
            const total = Math.round((i + e.loaded / e.total) / totalChunks * 100);
            addLog(`Uploading: ${total}% (chunk ${i+1}/${totalChunks})`, 'info');
          }
        };
        xhr.onload = () => {
          if (xhr.status !== 200) { reject(new Error(`HTTP ${xhr.status}`)); return; }
          let d; try { d = JSON.parse(xhr.responseText); } catch(e) { reject(new Error('Bad response')); return; }
          if (d.error) reject(new Error(d.error)); else resolve(d);
        };
        xhr.onerror = () => reject(new Error('Network error on chunk ' + i));
        xhr.send(form);
      });
    } catch(err) {
      addLog(`Upload failed on chunk ${i+1}: ${err.message}`, 'error');
      return;
    }
  }

  // All chunks received — ask server to assemble
  addLog('Assembling chunks on server...', 'info');
  let data;
  try {
    const resp = await fetch('/api/upload_finalize', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({upload_id: uploadId, filename: file.name})
    });
    data = await resp.json();
  } catch(err) {
    addLog('Finalize failed: ' + err.message, 'error');
    return;
  }
  if (data.error) { addLog(data.error, 'error'); return; }

  uploadedFilePath = data.path;
  addLog(`Ready: ${data.path}`, 'success');
  const info = data.info;
  document.getElementById('infoRes').textContent = `${info.width}x${info.height}`;
  document.getElementById('infoDur').textContent = `${info.duration}s`;
  document.getElementById('infoFps').textContent = `${info.fps}`;
  document.getElementById('infoFrames').textContent = info.total_frames;
  document.getElementById('infoSize').textContent = `${info.file_size_mb} MB`;
  document.getElementById('fileInfo').classList.add('visible');
  const fname = file.name.replace(/\.[^.]+$/, '') + '_denoised.mp4';
  document.getElementById('outputPath').value = fname;
  document.getElementById('processBtn').disabled = false;
  document.getElementById('previewFrame').max = info.total_frames - 1;
}

function browseOutputPath() {
  // Get suggested filename from current input or uploaded file
  const current = document.getElementById('outputPath').value;
  const suggested = current || (uploadedFilePath
    ? uploadedFilePath.replace(/\.[^.]+$/, '_denoised.mp4').split(/[\\/]/).pop()
    : 'output_denoised.mp4');

  fetch('/api/browse_save?suggested=' + encodeURIComponent(suggested))
    .then(r => r.json())
    .then(data => {
      if (data.path) {
        document.getElementById('outputPath').value = data.path;
        addLog('Output path set: ' + data.path, 'success');
      } else if (data.cancelled) {
        // user closed dialog — do nothing
      } else if (data.error) {
        addLog('Dialog error: ' + data.error, 'error');
      }
    })
    .catch(e => {
      addLog('Browse failed: ' + e, 'error');
    });
}

// RealESRGAN helpers
function checkRealESRGAN() {
  const el = document.getElementById('realesrganStatus');
  if (!el) return;
  el.style.color = '#6b6b8a';
  el.textContent = 'Checking...';
  fetch('/api/realesrgan_info')
    .then(r => r.json())
    .then(info => {
      const deps = info.deps;
      const model = document.getElementById('realesrganModel').value;
      const minfo = info.models[model];
      let lines = [];
      lines.push(deps.torch ? `✅ PyTorch ${deps.torch_version}` : '❌ PyTorch not installed');
      lines.push(deps.cuda ? '✅ CUDA GPU available' : '⚠️ CUDA not found — will use CPU (slow)');
      lines.push(deps.basicsr ? '✅ basicsr' : '❌ basicsr not installed');
      lines.push(deps.realesrgan ? '✅ realesrgan' : '❌ realesrgan not installed');
      lines.push(minfo && minfo.downloaded
        ? `✅ Model downloaded (${minfo.size_mb} MB)`
        : `❌ Model not downloaded (~65 MB)`);
      if (!deps.ready) {
        lines.push('');
        lines.push('Run: ' + deps.install_cmd);
      }
      el.style.color = deps.ready && minfo?.downloaded ? '#00f5a0' : '#ff6b6b';
      el.innerHTML = lines.join('<br>');
      document.getElementById('downloadModelBtn').disabled = !deps.ready;
    })
    .catch(() => { el.textContent = 'Could not reach server'; });
}

function downloadModel() {
  const model = document.getElementById('realesrganModel').value;
  const el = document.getElementById('realesrganStatus');
  el.style.color = '#00d4ff';
  el.textContent = 'Starting download...';
  document.getElementById('downloadModelBtn').disabled = true;
  fetch('/api/realesrgan_download', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ model })
  }).then(r => r.json()).then(d => {
    if (d.started) {
      addLog(`Downloading ${model}...`, 'info');
      // Poll until done
      const poll = setInterval(() => {
        fetch('/api/realesrgan_download_status')
          .then(r => r.json())
          .then(s => {
            if (s.pct !== undefined) {
              el.textContent = `Downloading... ${s.pct.toFixed(1)}% (${(s.done/1024/1024).toFixed(1)} MB)`;
            }
            if (s.done_flag) {
              clearInterval(poll);
              addLog('Model downloaded!', 'success');
              checkRealESRGAN();
            } else if (s.error) {
              clearInterval(poll);
              el.style.color = '#ff6b6b';
              el.textContent = 'Download failed: ' + s.error;
              document.getElementById('downloadModelBtn').disabled = false;
            }
          });
      }, 800);
    }
  });
}

function getConfig() {
  return {
    method: selectedMethod,
    strength: parseFloat(document.getElementById('strength').value),
    color_strength: parseFloat(document.getElementById('colorStrength').value),
    temporal_radius: parseInt(document.getElementById('temporalRadius').value),
    output_codec: document.getElementById('codec').value,
    output_quality: parseInt(document.getElementById('quality').value),
    output_path: document.getElementById('outputPath').value,
    realesrgan_model: document.getElementById('realesrganModel')?.value || 'RealESRGAN_x4plus',
    realesrgan_outscale: parseFloat(document.getElementById('realesrganScale')?.value || 1),
    realesrgan_tile: parseInt(document.getElementById('realesrganTile')?.value || 0),
  };
}

function startProcess() {
  if (!uploadedFilePath) return;
  const cfg = getConfig();
  // output_path is optional — server auto-assigns a temp path if blank (enables remote download)
  if (!cfg.output_path) {
    addLog('No output path set — file will be available via ⬇ Download when done.', 'info');
  }

  document.getElementById('processBtn').disabled = true;
  document.getElementById('progressSection').classList.add('visible');
  document.getElementById('outputLink').style.display = 'none';
  document.getElementById('statusText').textContent = 'Starting...';
  document.getElementById('statusText').className = 'status-text';

  addLog(`Starting ${selectedMethod} denoising...`, 'info');

  fetch('/api/process', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ input_path: uploadedFilePath, ...cfg })
  })
  .then(r => r.json())
  .then(data => {
    if (data.error) { addLog(data.error, 'error'); return; }
    addLog('Processing started', 'success');
    if (pollInterval) clearInterval(pollInterval);
    pollInterval = setInterval(pollStatus, 1000);
  });
}

function pollStatus() {
  fetch('/api/status')
    .then(r => r.json())
    .then(stats => {
      const pct = stats.total_frames > 0
        ? Math.round((stats.processed_frames / stats.total_frames) * 100) : 0;

      document.getElementById('progressBar').style.width = pct + '%';
      document.getElementById('statFrames').textContent = `${stats.processed_frames}/${stats.total_frames}`;
      document.getElementById('statFps').textContent = stats.fps || '—';
      document.getElementById('statElapsed').textContent = stats.elapsed ? `${stats.elapsed}s` : '—';
      document.getElementById('statEta').textContent = stats.eta ? `${stats.eta}s` : '—';

      const statusEl = document.getElementById('statusText');
      if (stats.status === 'done') {
        clearInterval(pollInterval);
        document.getElementById('progressBar').style.width = '100%';
        statusEl.textContent = '✅ Complete!';
        statusEl.className = 'status-text status-done';
        document.getElementById('processBtn').disabled = false;
        addLog(`Done! Output: ${stats.output_path}`, 'success');
        const ol = document.getElementById('outputLink');
        document.getElementById('outputLinkPath').textContent = stats.output_path;
        ol.style.display = 'flex';
      } else if (stats.status === 'error') {
        clearInterval(pollInterval);
        statusEl.textContent = `❌ Error: ${stats.error}`;
        statusEl.className = 'status-text status-error';
        document.getElementById('processBtn').disabled = false;
        addLog(`Error: ${stats.error}`, 'error');
      } else if (stats.status === 'cancelled') {
        clearInterval(pollInterval);
        statusEl.textContent = 'Cancelled.';
        document.getElementById('processBtn').disabled = false;
        addLog('Processing cancelled', 'error');
      } else {
        const s = stats.status === 'encoding' ? '🔧 Encoding...' : `⚙️ Processing... ${pct}%`;
        statusEl.textContent = s;
      }
    });
}

function cancelProcess() {
  fetch('/api/cancel', {method:'POST'})
    .then(() => addLog('Cancel requested', 'error'));
}

function requestPreview() {
  if (!uploadedFilePath) { addLog('Upload a video first', 'error'); return; }
  const frame = parseInt(document.getElementById('previewFrame').value) || 0;
  const cfg = getConfig();
  const loading = document.getElementById('previewLoading');

  addLog(`Generating preview for frame ${frame} using ${selectedMethod}...`, 'info');
  if (loading) loading.style.display = 'inline';

  fetch('/api/preview', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ input_path: uploadedFilePath, frame_number: frame, ...cfg })
  })
  .then(r => r.json())
  .then(data => {
    if (loading) loading.style.display = 'none';
    if (data.error) { addLog(data.error, 'error'); return; }
    document.getElementById('previewOrig').src = 'data:image/jpeg;base64,' + data.original;
    document.getElementById('previewDenoise').src = 'data:image/jpeg;base64,' + data.denoised;
    document.getElementById('previewWrap').classList.add('visible');
    // Scroll preview into view
    document.getElementById('previewWrap').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    addLog('Preview ready', 'success');
  })
  .catch(e => {
    if (loading) loading.style.display = 'none';
    addLog('Preview failed: ' + e, 'error');
  });
}

function addLog(msg, type='') {
  const log = document.getElementById('log');
  const ts = new Date().toLocaleTimeString();
  const el = document.createElement('div');
  el.className = `log-entry ${type}`;
  el.textContent = `[${ts}] ${msg}`;
  log.appendChild(el);
  log.scrollTop = log.scrollHeight;
}
</script>
</body>
</html>"""


class DenoiserHandler(http.server.BaseHTTPRequestHandler):
    
    def log_message(self, format, *args):
        pass  # Suppress default logging
    
    def send_json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', len(body))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(body)
    
    def do_GET(self):
        if self.path == '/' or self.path == '/index.html':
            body = HTML_PAGE.encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.send_header('Content-Length', len(body))
            self.end_headers()
            self.wfile.write(body)
        
        elif self.path == '/api/gpu_info':
            self.send_json(denoiser.gpu.get_info())
        
        elif self.path == '/api/status':
            import dataclasses
            from denoise_engine import asdict
            self.send_json(asdict(denoiser.stats))
        
        elif self.path.startswith('/api/browse_save'):
            self._handle_browse_save()

        elif self.path == '/api/realesrgan_info':
            self._handle_realesrgan_info()

        elif self.path == '/api/realesrgan_download_status':
            self._handle_realesrgan_download_status()

        elif self.path == '/api/download':
            self._handle_download()

        else:
            self.send_response(404)
            self.end_headers()
    
    def do_POST(self):
        if self.path == '/api/upload':
            self._handle_upload()
        elif self.path == '/api/upload_chunk':
            self._handle_upload_chunk()
        elif self.path == '/api/upload_finalize':
            self._handle_upload_finalize()
        elif self.path == '/api/process':
            self._handle_process()
        elif self.path == '/api/preview':
            self._handle_preview()
        elif self.path == '/api/cancel':
            denoiser.cancel()
            self.send_json({'ok': True})
        elif self.path == '/api/realesrgan_download':
            self._handle_realesrgan_download()
        else:
            self.send_response(404)
            self.end_headers()
    
    def _handle_upload(self):
        import tempfile as _tf2
        content_type = self.headers.get('Content-Type', '')
        content_length = int(self.headers.get('Content-Length', 0))
        transfer_encoding = self.headers.get('Transfer-Encoding', '')
        print(f"[upload] content_length={content_length} transfer_encoding={transfer_encoding!r} content_type={content_type[:80]}")

        # Stream multipart upload to disk in 64KB chunks — never loads full file into RAM
        CHUNK = 65536
        boundary = ('--' + content_type.split('boundary=')[-1].strip()).encode()
        end_boundary = boundary + b'--'

        # Read initial buffer to locate part headers
        # Use content_length if available, otherwise read until connection closes (chunked)
        use_length = content_length > 0
        buf = b''
        bytes_read = 0
        while b'\r\n\r\n' not in buf:
            to_read = min(CHUNK, content_length - bytes_read) if use_length else CHUNK
            chunk = self.rfile.read(to_read)
            if not chunk:
                break
            buf += chunk
            bytes_read += len(chunk)
            if use_length and bytes_read >= content_length:
                break

        # Find boundary and part headers
        boundary_pos = buf.find(boundary)
        if boundary_pos == -1:
            self.send_json({'error': 'Invalid multipart data'}, 400)
            return
        header_start = boundary_pos + len(boundary) + 2  # skip \r\n
        header_end = buf.find(b'\r\n\r\n', header_start)
        if header_end == -1:
            self.send_json({'error': 'Multipart headers not found'}, 400)
            return

        # Extract filename from Content-Disposition
        headers_raw = buf[header_start:header_end].decode('utf-8', errors='ignore')
        filename = ''
        for h in headers_raw.split('\r\n'):
            if 'filename=' in h:
                filename = h.split('filename=')[-1].strip().strip('"')
        if not filename:
            self.send_json({'error': 'No filename in upload'}, 400)
            return

        upload_dir = os.path.join(_tf2.gettempdir(), 'denoiser_uploads')
        os.makedirs(upload_dir, exist_ok=True)
        safe_name = os.path.basename(filename).replace(' ', '_')
        path = os.path.join(upload_dir, safe_name)

        # Stream file data directly to disk
        trailing = b'\r\n' + boundary + b'--\r\n'  # final boundary to strip
        keep = len(trailing) + CHUNK               # bytes to retain in tail buffer
        data_start = header_end + 4                # skip \r\n\r\n

        with open(path, 'wb') as f:
            tail = buf[data_start:]
            while True:
                if use_length and bytes_read >= content_length:
                    break
                to_read = min(CHUNK, content_length - bytes_read) if use_length else CHUNK
                chunk = self.rfile.read(to_read)
                if not chunk:
                    break
                bytes_read += len(chunk)
                tail += chunk
                if len(tail) > keep:
                    f.write(tail[:-keep])
                    tail = tail[-keep:]
            print(f"[upload] finished streaming: bytes_read={bytes_read} file={path}")
            # Strip trailing multipart boundary from final bytes
            for suffix in (b'\r\n' + boundary + b'--\r\n',
                           b'\r\n' + boundary + b'--',
                           b'\r\n'):
                if tail.endswith(suffix):
                    tail = tail[:-len(suffix)]
                    break
            f.write(tail)

        info = denoiser.get_video_info(path)
        self.send_json({'path': path, 'info': info})
    
    def _handle_upload_chunk(self):
        """Receive one 50 MB chunk and save it to a temp staging folder."""
        import tempfile as _tf3
        content_type = self.headers.get('Content-Type', '')
        content_length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(content_length)

        # Parse multipart fields: upload_id, chunk_index, total_chunks, filename, data
        boundary = ('--' + content_type.split('boundary=')[-1].strip()).encode()
        fields = {}
        file_data = b''
        for part in body.split(boundary):
            if b'Content-Disposition' not in part:
                continue
            header_end = part.find(b'\r\n\r\n')
            if header_end == -1:
                continue
            hdr = part[:header_end].decode('utf-8', errors='ignore')
            value = part[header_end + 4:]
            if value.endswith(b'\r\n'):
                value = value[:-2]
            name = ''
            for seg in hdr.split(';'):
                seg = seg.strip()
                if seg.startswith('name='):
                    name = seg[5:].strip('"')
            if name == 'data':
                file_data = value
            elif name:
                fields[name] = value.decode('utf-8', errors='ignore').strip()

        upload_id = fields.get('upload_id', '')
        chunk_index = int(fields.get('chunk_index', 0))
        filename = fields.get('filename', 'upload.mp4')
        if not upload_id or not file_data:
            self.send_json({'error': 'Missing chunk data'}, 400)
            return

        chunk_dir = os.path.join(_tf3.gettempdir(), 'denoiser_chunks', upload_id)
        os.makedirs(chunk_dir, exist_ok=True)
        chunk_path = os.path.join(chunk_dir, f'chunk_{chunk_index:06d}')
        with open(chunk_path, 'wb') as f:
            f.write(file_data)

        print(f"[chunk] upload_id={upload_id} chunk={chunk_index} size={len(file_data)}")
        self.send_json({'ok': True, 'chunk': chunk_index})

    def _handle_upload_finalize(self):
        """Assemble all chunks into the final upload file and return video info."""
        import tempfile as _tf3
        import glob as _glob
        data = self._parse_json_body()
        upload_id = data.get('upload_id', '')
        filename = data.get('filename', 'upload.mp4')
        if not upload_id:
            self.send_json({'error': 'Missing upload_id'}, 400)
            return

        chunk_dir = os.path.join(_tf3.gettempdir(), 'denoiser_chunks', upload_id)
        chunk_files = sorted(_glob.glob(os.path.join(chunk_dir, 'chunk_*')))
        if not chunk_files:
            self.send_json({'error': 'No chunks found for upload_id'}, 400)
            return

        upload_dir = os.path.join(_tf3.gettempdir(), 'denoiser_uploads')
        os.makedirs(upload_dir, exist_ok=True)
        safe_name = os.path.basename(filename).replace(' ', '_')
        path = os.path.join(upload_dir, safe_name)

        print(f"[finalize] assembling {len(chunk_files)} chunks -> {path}")
        with open(path, 'wb') as out:
            for cf in chunk_files:
                with open(cf, 'rb') as f:
                    out.write(f.read())
                os.remove(cf)
        try:
            os.rmdir(chunk_dir)
        except Exception:
            pass

        info = denoiser.get_video_info(path)
        print(f"[finalize] done size={os.path.getsize(path)} info={info}")
        self.send_json({'path': path, 'info': info})

    def _parse_json_body(self):
        length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(length)
        return json.loads(body)
    
    def _handle_process(self):
        data = self._parse_json_body()
        
        input_path = data.get('input_path')
        output_path = data.get('output_path')

        if not input_path:
            self.send_json({'error': 'Missing input_path'}, 400)
            return

        if not output_path:
            import tempfile as _tf3
            import server as _srv
            out_dir = os.path.join(_tf3.gettempdir(), 'denoiser_outputs')
            os.makedirs(out_dir, exist_ok=True)
            base = os.path.splitext(os.path.basename(input_path))[0]
            output_path = os.path.join(out_dir, f"{base}_denoised.mp4")
            _srv._remote_output_path = output_path
        
        cfg = DenoiseConfig(
            method=data.get('method', 'nlmeans'),
            strength=float(data.get('strength', 10)),
            color_strength=float(data.get('color_strength', 10)),
            temporal_radius=int(data.get('temporal_radius', 2)),
            output_codec=data.get('output_codec', 'libx264'),
            output_quality=int(data.get('output_quality', 23)),
            output_preset='fast',
            realesrgan_model=data.get('realesrgan_model', 'RealESRGAN_x4plus'),
            realesrgan_outscale=float(data.get('realesrgan_outscale', 1.0)),
            realesrgan_tile=int(data.get('realesrgan_tile', 0)),
        )
        
        def run():
            # Ensure output directory exists
            out_dir = os.path.dirname(os.path.abspath(output_path))
            try:
                os.makedirs(out_dir, exist_ok=True)
            except Exception as e:
                denoiser.stats.status = "error"
                denoiser.stats.error = f"Cannot create output directory: {e}"
                return
            denoiser.process_video(input_path, output_path, cfg)
        
        t = threading.Thread(target=run, daemon=True)
        t.start()
        
        self.send_json({'ok': True})
    
    def _handle_preview(self):
        data = self._parse_json_body()
        input_path = data.get('input_path')
        frame_number = int(data.get('frame_number', 0))
        
        cfg = DenoiseConfig(
            method=data.get('method', 'nlmeans'),
            strength=float(data.get('strength', 10)),
            color_strength=float(data.get('color_strength', 10)),
            realesrgan_model=data.get('realesrgan_model', 'RealESRGAN_x4plus'),
            realesrgan_outscale=float(data.get('realesrgan_outscale', 1.0)),
            realesrgan_tile=int(data.get('realesrgan_tile', 0)),
        )
        
        # Get original frame
        cap = cv2.VideoCapture(input_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, orig = cap.read()
        cap.release()
        
        if not ret:
            self.send_json({'error': 'Cannot read frame'}, 400)
            return
        
        denoised = denoiser.denoise_frame(orig, cfg)
        
        # Resize for preview — use larger size for full-width display
        h, w = orig.shape[:2]
        max_w = 900
        if w > max_w:
            scale = max_w / w
            orig = cv2.resize(orig, (max_w, int(h * scale)))
            denoised = cv2.resize(denoised, (max_w, int(h * scale)))
        
        _, orig_enc = cv2.imencode('.jpg', orig, [cv2.IMWRITE_JPEG_QUALITY, 85])
        _, den_enc = cv2.imencode('.jpg', denoised, [cv2.IMWRITE_JPEG_QUALITY, 85])
        
        self.send_json({
            'original': base64.b64encode(orig_enc.tobytes()).decode(),
            'denoised': base64.b64encode(den_enc.tobytes()).decode(),
        })


    def _handle_browse_save(self):
        from urllib.parse import urlparse, parse_qs
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        suggested = qs.get('suggested', ['output_denoised.mp4'])[0]
        suggested_name = os.path.basename(suggested)
        home = os.path.expanduser('~')
        desktop = os.path.join(home, 'Desktop')
        default_dir = desktop if os.path.isdir(desktop) else home

        # Launch browse_dialog.py as a fully independent process with its own console
        # This gives it a real window station so dialogs appear on screen
        dialog_script = os.path.join(_HERE, 'browse_dialog.py')
        chosen = None
        try:
            result = subprocess.run(
                [sys.executable, dialog_script, default_dir, suggested_name],
                capture_output=True, text=True, encoding='utf-8', timeout=120
            )
            out = result.stdout.strip()
            if out:
                chosen = out
        except Exception as e:
            print(f"Dialog error: {e}")

        if chosen:
            self.send_json({'path': chosen})
        else:
            self.send_json({'cancelled': True})


    def _handle_realesrgan_info(self):
        try:
            from realesrgan_denoiser import get_denoiser
            info = get_denoiser().get_info()
        except Exception as e:
            # Return safe fallback so UI still shows dep status
            from realesrgan_denoiser import check_dependencies, MODELS, is_model_downloaded
            deps = check_dependencies()
            info = {
                "deps": deps,
                "models": {
                    name: {"scale": v[1], "description": v[2],
                           "downloaded": is_model_downloaded(name), "size_mb": None}
                    for name, v in MODELS.items()
                },
                "loaded_model": None,
                "error": str(e)
            }
        self.send_json(info)

    def _handle_realesrgan_download(self):
        data = self._parse_json_body()
        model_name = data.get('model', 'RealESRGAN_x4plus')
        import importlib, sys as _sys
        # Force reload from correct path
        if 'realesrgan_denoiser' not in _sys.modules:
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                'realesrgan_denoiser',
                os.path.join(_HERE, 'realesrgan_denoiser.py')
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _sys.modules['realesrgan_denoiser'] = mod
        from realesrgan_denoiser import download_model_async, MODELS
        if model_name not in MODELS:
            self.send_json({'error': 'Unknown model'}, 400)
            return
        # Track download progress globally
        import server as _srv
        _srv._download_state = {'pct': 0, 'done': 0, 'total': 0, 'done_flag': False, 'error': None}

        def on_progress(pct, done, total):
            _srv._download_state.update({'pct': pct, 'done': done, 'total': total})

        def on_done(ok, result):
            if ok:
                _srv._download_state['done_flag'] = True
            else:
                _srv._download_state['error'] = result

        download_model_async(model_name, on_done=on_done, on_progress=on_progress)
        self.send_json({'started': True})

    def _handle_realesrgan_download_status(self):
        import server as _srv
        state = getattr(_srv, '_download_state', {'pct': 0, 'done': 0, 'done_flag': False, 'error': None})
        self.send_json(state)

    def _handle_download(self):
        import server as _srv
        # Use explicitly stored remote output path, or fall back to stats.output_path
        path = getattr(_srv, '_remote_output_path', None) or getattr(denoiser.stats, 'output_path', None)
        if not path or not os.path.isfile(path):
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'Output file not found. Has processing completed?')
            return
        size = os.path.getsize(path)
        filename = os.path.basename(path)
        self.send_response(200)
        self.send_header('Content-Type', 'video/mp4')
        self.send_header('Content-Length', str(size))
        self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
        self.end_headers()
        with open(path, 'rb') as f:
            while True:
                chunk = f.read(1024 * 1024)  # 1 MB chunks
                if not chunk:
                    break
                self.wfile.write(chunk)


def run_server(port=7890):
    with socketserver.ThreadingTCPServer(('', port), DenoiserHandler) as server:
        server.allow_reuse_address = True
        print(f"\n{'='*50}")
        print(f"  Video Denoiser GUI")
        print(f"  Open: http://localhost:{port}")
        print(f"{'='*50}\n")
        server.serve_forever()


if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 7890
    run_server(port)
