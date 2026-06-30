"""
RealESRGAN Denoiser Module
Handles model download, loading, and inference for AI-powered denoise+upscale.
Requires: pip install torch torchvision basicsr realesrgan
"""

import os
import cv2
import numpy as np
from typing import Optional, Tuple
import urllib.request
import threading

# Model registry — name: (url, scale, description)
MODELS = {
    "RealESRGAN_x4plus": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        4,
        "General photo/video ×4 — best all-round"
    ),
    "RealESRGAN_x2plus": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        2,
        "×2 upscale — less aggressive, faster"
    ),
    "RealESRGAN_x4plus_anime_6B": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        4,
        "Anime/illustration optimised ×4"
    ),
    "realesr-general-x4v3": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        4,
        "General v3 — faster, good quality"
    ),
}

DEFAULT_MODEL = "RealESRGAN_x4plus"
MODELS_DIR = os.path.join(os.path.expanduser("~"), ".cache", "realesrgan_models")


# ── Dependency check ──────────────────────────────────────────────────────────

def check_dependencies() -> dict:
    """Return status of all required packages."""
    status = {
        "torch": False,
        "torch_version": None,
        "cuda": False,
        "basicsr": False,
        "realesrgan": False,
        "ready": False,
        "install_cmd": "pip install torch torchvision basicsr realesrgan",
        "install_cmd_gpu": "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 && pip install basicsr realesrgan",
    }
    try:
        import torch
        status["torch"] = True
        status["torch_version"] = torch.__version__
        status["cuda"] = torch.cuda.is_available()
    except ImportError:
        pass

    try:
        import basicsr  # noqa
        status["basicsr"] = True
    except Exception:
        pass

    try:
        from realesrgan import RealESRGANer  # noqa
        status["realesrgan"] = True
    except Exception:
        pass

    status["ready"] = status["torch"] and status["basicsr"] and status["realesrgan"]
    return status


# ── Model download ────────────────────────────────────────────────────────────

def model_path(model_name: str) -> str:
    return os.path.join(MODELS_DIR, f"{model_name}.pth")


def is_model_downloaded(model_name: str) -> bool:
    return os.path.isfile(model_path(model_name))


def download_model(model_name: str,
                   progress_cb=None) -> Tuple[bool, str]:
    """Download model weights. progress_cb(pct, bytes_done, total) optional."""
    if model_name not in MODELS:
        return False, f"Unknown model: {model_name}"

    url, _, _ = MODELS[model_name]
    dest = model_path(model_name)
    os.makedirs(MODELS_DIR, exist_ok=True)

    if os.path.isfile(dest):
        return True, dest

    tmp = dest + ".tmp"
    try:
        # Try requests first (better progress reporting)
        try:
            import requests
            resp = requests.get(url, stream=True, timeout=30)
            resp.raise_for_status()
            total = int(resp.headers.get('content-length', 0))
            done = 0
            with open(tmp, 'wb') as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
                        done += len(chunk)
                        if progress_cb and total > 0:
                            progress_cb(min(done / total * 100, 100), done, total)
        except ImportError:
            # Fallback to urllib
            def _report(block, block_size, total):
                if progress_cb and total > 0:
                    done = block * block_size
                    progress_cb(min(done / total * 100, 100), done, total)
            urllib.request.urlretrieve(url, tmp, reporthook=_report)

        os.replace(tmp, dest)
        return True, dest
    except Exception as e:
        if os.path.exists(tmp):
            try: os.remove(tmp)
            except: pass
        return False, str(e)


def download_model_async(model_name: str, on_done=None, on_progress=None):
    """Non-blocking download in a background thread."""
    def _run():
        ok, result = download_model(model_name, progress_cb=on_progress)
        if on_done:
            on_done(ok, result)
    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


# ── Inference engine ──────────────────────────────────────────────────────────

class RealESRGANDenoiser:
    """
    Wraps the RealESRGANer upsampler for video frame denoising.
    Keeps the model loaded in GPU memory between frames for speed.
    """

    def __init__(self):
        self._upsampler = None
        self._loaded_model = None
        self._lock = threading.Lock()

    # ── public API ────────────────────────────────────────────────────────────

    def is_ready(self) -> bool:
        deps = check_dependencies()
        return deps["ready"]

    def load_model(self, model_name: str = DEFAULT_MODEL,
                   tile: int = 0, half_precision: bool = True) -> Tuple[bool, str]:
        """
        Load (or reload if different model) into GPU/CPU.
        tile=0 means no tiling (needs enough VRAM).
        tile=512 is safe for 4GB VRAM at 1080p.
        """
        with self._lock:
            if self._loaded_model == model_name and self._upsampler is not None:
                return True, "Already loaded"

            deps = check_dependencies()
            if not deps["ready"]:
                missing = [k for k in ("torch", "basicsr", "realesrgan") if not deps[k]]
                return False, f"Missing packages: {', '.join(missing)}\nRun: {deps['install_cmd']}"

            if not is_model_downloaded(model_name):
                return False, f"Model not downloaded: {model_name}"

            try:
                import torch
                from basicsr.archs.rrdbnet_arch import RRDBNet
                from realesrgan import RealESRGANer

                scale = MODELS[model_name][1]

                # Choose architecture based on model
                if "anime_6B" in model_name:
                    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                                    num_block=6, num_grow_ch=32, scale=scale)
                elif "general-x4v3" in model_name:
                    # SRVGGNetCompact
                    from realesrgan.archs.srvgg_arch import SRVGGNetCompact
                    model = SRVGGNetCompact(num_in_ch=3, num_out_ch=3,
                                           num_feat=64, num_conv=32,
                                           upscale=scale, act_type='prelu')
                else:
                    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                                    num_block=23, num_grow_ch=32, scale=scale)

                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                self._upsampler = RealESRGANer(
                    scale=scale,
                    model_path=model_path(model_name),
                    model=model,
                    tile=tile,
                    tile_pad=10,
                    pre_pad=0,
                    half=half_precision and device == 'cuda',
                    device=device,
                )
                self._loaded_model = model_name
                return True, f"Loaded on {device.upper()}"

            except Exception as e:
                self._upsampler = None
                self._loaded_model = None
                return False, str(e)

    def unload(self):
        with self._lock:
            self._upsampler = None
            self._loaded_model = None

    def enhance_frame(self, frame: np.ndarray,
                      outscale: float = 1.0) -> Tuple[Optional[np.ndarray], str]:
        """
        Denoise (and optionally upscale) a single BGR frame.
        outscale=1.0  → keep original resolution (denoise only)
        outscale=2.0  → 2× upscale
        outscale=4.0  → 4× upscale
        Returns (result_bgr, error_string).
        """
        if self._upsampler is None:
            return None, "Model not loaded — call load_model() first"

        try:
            with self._lock:
                # RealESRGAN expects BGR uint8
                output, _ = self._upsampler.enhance(frame, outscale=outscale)

            # If outscale < model scale, resize back down
            if outscale != self._upsampler.scale:
                h, w = frame.shape[:2]
                out_h = int(h * outscale)
                out_w = int(w * outscale)
                output = cv2.resize(output, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)

            return output, ""
        except Exception as e:
            return None, str(e)

    def get_info(self) -> dict:
        deps = check_dependencies()
        downloaded = {name: is_model_downloaded(name) for name in MODELS}
        return {
            "deps": deps,
            "models": {
                name: {
                    "scale": info[1],
                    "description": info[2],
                    "downloaded": downloaded[name],
                    "size_mb": round(os.path.getsize(model_path(name)) / 1024 / 1024, 1)
                               if downloaded[name] else None,
                }
                for name, info in MODELS.items()
            },
            "loaded_model": self._loaded_model,
        }


# ── Singleton ─────────────────────────────────────────────────────────────────
_instance: Optional[RealESRGANDenoiser] = None

def get_denoiser() -> RealESRGANDenoiser:
    global _instance
    if _instance is None:
        _instance = RealESRGANDenoiser()
    return _instance
