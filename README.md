# 🎬 GPU Video Denoiser

A local, GPU-accelerated video denoiser with both a browser GUI and CLI interface. Accessible remotely via Cloudflare Tunnel at [denoise.blackholeinside.com](https://denoise.blackholeinside.com).

## Features

- **7 denoising algorithms**: NL-Means, Bilateral, Temporal, Wavelet, Gaussian, Adaptive, RealESRGAN (AI)
- **GPU acceleration**: CUDA (NVIDIA), OpenCL (AMD/Intel), ONNX Runtime
- **Browser GUI**: Drag-and-drop web interface, accessible locally and remotely
- **Remote access**: Upload, process on local GPU, and download result via browser — no local install needed
- **CLI mode**: Scriptable command-line interface
- **Frame preview**: See before/after on any frame before processing
- **Audio preserved**: Original audio track is kept in output
- **FFmpeg encoding**: High-quality H.264/H.265/VP9 output

## Requirements

```bash
pip install opencv-python numpy scipy onnxruntime
# For NVIDIA GPU:
pip install onnxruntime-gpu
# For ffmpeg: install via your package manager
```

## Usage

### Browser GUI (recommended)
```bash
python server.py
# Then open http://localhost:7890
# Or remotely: https://denoise.blackholeinside.com
```

**Remote usage**: Leave the output path blank, click Start, and use the **⬇ Download** button that appears when processing completes. No files stay on your machine.

### CLI
```bash
# Basic usage
python denoise_cli.py input.mp4 output.mp4

# Choose method and strength
python denoise_cli.py input.mp4 output.mp4 --method bilateral --strength 15

# Temporal denoising (video-aware)
python denoise_cli.py input.mp4 output.mp4 --method temporal --temporal-radius 3

# High quality, small output
python denoise_cli.py input.mp4 output.mp4 --method adaptive --codec libx265 --quality 20

# Show GPU and video info
python denoise_cli.py --info input.mp4

# Launch GUI from CLI
python denoise_cli.py --gui
```

## Algorithms

| Method | Quality | Speed | GPU | Best For |
|--------|---------|-------|-----|----------|
| **NL-Means** | ⭐⭐⭐⭐⭐ | Slow | CUDA | Final quality output |
| **Bilateral** | ⭐⭐⭐⭐ | Fast | CUDA/OpenCL | Real-time preview |
| **Temporal** | ⭐⭐⭐⭐ | Medium | - | Video grain/flicker |
| **Wavelet** | ⭐⭐⭐⭐ | Medium | - | Preserving texture |
| **Gaussian** | ⭐⭐⭐ | Very fast | CUDA | Light noise |
| **Adaptive** | ⭐⭐⭐⭐⭐ | Slow | CUDA | Unknown noise type |
| **RealESRGAN** | ⭐⭐⭐⭐⭐ | Slowest | CUDA | AI denoise + upscale |

## GPU Support

The tool automatically detects and uses:
- **NVIDIA CUDA** via `opencv-contrib-python` with CUDA build or `onnxruntime-gpu`
- **AMD/Intel OpenCL** via OpenCV's OpenCL backend (T-API)
- **CPU fallback** with multi-threading via OpenCV

To check your GPU:
```bash
python denoise_cli.py --info
```

## Install CUDA-enabled OpenCV (for best GPU performance)

```bash
# Option 1: Pre-built wheel
pip install opencv-contrib-python

# Option 2: Build from source with CUDA
# See: https://docs.opencv.org/master/d7/d9f/tutorial_linux_install.html

# Option 3: Use ONNX Runtime with GPU
pip install onnxruntime-gpu
```

## Remote Access

The GUI is publicly available at **[https://denoise.blackholeinside.com](https://denoise.blackholeinside.com)** via Cloudflare Tunnel (Zero Trust protected).

The tunnel routes through the existing `blackhole-tunnel` (`09d3409e-c77c-4044-a5d9-4b31a086fbf7`) configured in `C:\cloudflared\config.yml`. To restart the tunnel service after config changes:

```powershell
# Run in PowerShell as Administrator
net stop cloudflared
net start cloudflared
```
