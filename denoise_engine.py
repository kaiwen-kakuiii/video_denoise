"""
Video Denoiser Engine - GPU-accelerated via OpenCL/CUDA/ONNX
Supports multiple denoising algorithms with parallel processing
"""

import os

# Add CUDA DLL directories before importing cv2
def _add_cuda_dll_dirs():
    import site
    search_roots = site.getsitepackages() + [site.getusersitepackages()]
    for root in search_roots:
        if not os.path.isdir(root):
            continue
        for pkg in os.listdir(root):
            for sub in ('bin', 'lib'):
                p = os.path.join(root, pkg, sub)
                if os.path.isdir(p):
                    try:
                        os.add_dll_directory(p)
                    except Exception:
                        pass
    try:
        import torch
        os.add_dll_directory(os.path.join(os.path.dirname(torch.__file__), 'lib'))
    except Exception:
        pass

_add_cuda_dll_dirs()

import cv2
import numpy as np
import time
import threading
import json
from dataclasses import dataclass, asdict
from typing import Optional, Callable
import subprocess
import tempfile
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing


@dataclass
class DenoiseConfig:
    method: str = "nlmeans"          # nlmeans, bilateral, gaussian, wavelet, temporal, adaptive, realesrgan
    strength: float = 10.0           # Denoising strength (0-30)
    color_strength: float = 10.0     # Color denoising (NLMeans)
    template_window: int = 7         # NLMeans template window
    search_window: int = 21          # NLMeans search window
    bilateral_d: int = 9             # Bilateral filter diameter
    bilateral_sigma_color: float = 75.0
    bilateral_sigma_space: float = 75.0
    temporal_radius: int = 2         # Frames to look back/forward for temporal
    use_gpu: bool = True             # Attempt GPU acceleration
    num_threads: int = 0             # 0 = auto
    output_codec: str = "libx264"
    output_quality: int = 23         # CRF for x264
    output_preset: str = "medium"
    # RealESRGAN settings
    realesrgan_model: str = "RealESRGAN_x4plus"
    realesrgan_outscale: float = 1.0   # 1.0=denoise only, 2.0=2x, 4.0=4x
    realesrgan_tile: int = 0           # 0=no tile, 512=safe for 4GB VRAM


@dataclass
class ProcessingStats:
    total_frames: int = 0
    processed_frames: int = 0
    fps: float = 0.0
    elapsed: float = 0.0
    eta: float = 0.0
    gpu_active: bool = False
    method_used: str = ""
    status: str = "idle"
    error: Optional[str] = None
    output_path: Optional[str] = None


class GPUDetector:
    """Detect and configure available GPU acceleration"""
    
    def __init__(self):
        self.cuda_available = False   # cv2.cuda (OpenCV built with CUDA)
        self.torch_cuda = False       # PyTorch CUDA (for RealESRGAN only)
        self.opencl_available = False
        self.onnx_gpu = False
        self.gpu_name = "CPU only"
        self._detect()
    
    def _detect(self):
        # Check OpenCV CUDA
        try:
            if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                self.cuda_available = True
                try:
                    info = cv2.cuda.DeviceInfo(0)
                    self.gpu_name = f"CUDA: {info.name()}"
                except Exception:
                    self.gpu_name = "CUDA GPU"
        except:
            pass
        
        # Check OpenCL
        try:
            if cv2.ocl.haveOpenCL():
                cv2.ocl.setUseOpenCL(True)
                if cv2.ocl.useOpenCL():
                    self.opencl_available = True
                    if not self.cuda_available:
                        self.gpu_name = "OpenCL GPU"
        except:
            pass
        
        # Check ONNX CUDA
        try:
            import onnxruntime as ort
            providers = ort.get_available_providers()
            if 'CUDAExecutionProvider' in providers:
                self.onnx_gpu = True
                if not self.cuda_available:
                    self.gpu_name = "ONNX CUDA"
            elif 'DirectMLExecutionProvider' in providers:
                self.onnx_gpu = True
                self.gpu_name = "DirectML GPU"
        except:
            pass
        
        # Check PyTorch CUDA — only for RealESRGAN, does NOT enable cv2.cuda paths
        try:
            import torch
            if torch.cuda.is_available():
                self.torch_cuda = True
                if not self.cuda_available:
                    self.gpu_name = f"RTX/CUDA: {torch.cuda.get_device_name(0)}"
        except Exception:
            pass

        # Check system GPU via nvidia-smi (fallback label only)
        if not self.cuda_available and not self.torch_cuda:
            try:
                result = subprocess.run(
                    ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                    capture_output=True, text=True, timeout=3
                )
                if result.returncode == 0:
                    name = result.stdout.strip().split('\n')[0]
                    # nvidia-smi already includes "NVIDIA" in the name
                    if name:
                        self.gpu_name = f"{name} (no cv2.cuda)"
            except:
                pass
        
        # Check for Apple Metal / AMD
        if not self.cuda_available and not self.opencl_available:
            try:
                result = subprocess.run(
                    ['system_profiler', 'SPDisplaysDataType'],
                    capture_output=True, text=True, timeout=3
                )
                if 'AMD' in result.stdout or 'Apple M' in result.stdout:
                    self.gpu_name = "Metal GPU (via OpenCL)"
            except:
                pass
    
    def get_info(self) -> dict:
        return {
            "cuda": self.cuda_available,
            "torch_cuda": self.torch_cuda,
            "opencl": self.opencl_available,
            "onnx_gpu": self.onnx_gpu,
            "gpu_name": self.gpu_name,
            "num_cpus": multiprocessing.cpu_count()
        }


class VideoDenoiser:
    """Core denoising engine with GPU acceleration"""
    
    def __init__(self):
        self.gpu = GPUDetector()
        self.stats = ProcessingStats()
        self._cancel_flag = threading.Event()
        self._progress_callback: Optional[Callable] = None
        self._temporal_buffer = []
        
        # Configure thread count
        cpu_count = multiprocessing.cpu_count()
        cv2.setNumThreads(cpu_count)
    
    def set_progress_callback(self, callback: Callable):
        self._progress_callback = callback
    
    def cancel(self):
        self._cancel_flag.set()
    
    def _report_progress(self):
        if self._progress_callback:
            self._progress_callback(asdict(self.stats))
    
    def _denoise_nlmeans(self, frame: np.ndarray, cfg: DenoiseConfig) -> np.ndarray:
        """Non-local means - best quality, slowest"""
        h = cfg.strength
        hColor = cfg.color_strength
        templateWindowSize = cfg.template_window
        searchWindowSize = cfg.search_window
        
        if self.gpu.cuda_available:
            try:
                gpu_frame = cv2.cuda_GpuMat()
                gpu_frame.upload(frame)
                gpu_dst = cv2.cuda.fastNlMeansDenoisingColored(
                    gpu_frame, h, hColor, search_window=searchWindowSize, block_size=templateWindowSize
                )
                return gpu_dst.download()
            except:
                pass
        
        return cv2.fastNlMeansDenoisingColored(
            frame, None, h, hColor, templateWindowSize, searchWindowSize
        )
    
    def _denoise_bilateral(self, frame: np.ndarray, cfg: DenoiseConfig) -> np.ndarray:
        """Bilateral filter - fast, good edge preservation"""
        d = cfg.bilateral_d
        sigmaColor = cfg.bilateral_sigma_color * (cfg.strength / 10.0)
        sigmaSpace = cfg.bilateral_sigma_space * (cfg.strength / 10.0)
        
        if self.gpu.cuda_available:
            try:
                gpu_frame = cv2.cuda_GpuMat()
                gpu_frame.upload(frame)
                return cv2.cuda.bilateralFilter(gpu_frame, d, sigmaColor, sigmaSpace).download()
            except:
                pass
        
        return cv2.bilateralFilter(frame, d, sigmaColor, sigmaSpace)
    
    def _denoise_gaussian(self, frame: np.ndarray, cfg: DenoiseConfig) -> np.ndarray:
        """Gaussian blur - fastest, preserves less detail"""
        ksize = max(3, int(cfg.strength / 3) * 2 + 1)  # must be odd
        sigma = cfg.strength / 5.0
        
        if self.gpu.cuda_available:
            try:
                gpu_frame = cv2.cuda_GpuMat()
                gpu_frame.upload(frame)
                gaussian = cv2.cuda.createGaussianFilter(
                    cv2.CV_8UC3, cv2.CV_8UC3, (ksize, ksize), sigma
                )
                return gaussian.apply(gpu_frame).download()
            except:
                pass
        
        return cv2.GaussianBlur(frame, (ksize, ksize), sigma)
    
    def _denoise_wavelet(self, frame: np.ndarray, cfg: DenoiseConfig) -> np.ndarray:
        """Wavelet-based denoising using scipy"""
        try:
            import scipy.ndimage as ndimage
            
            threshold = cfg.strength / 30.0 * 255
            
            def wavelet_denoise_channel(channel):
                # Use scipy's gaussian_filter as approximation of wavelet
                # For true wavelet: apply threshold to DWT coefficients
                blurred = ndimage.uniform_filter(channel.astype(np.float32), size=3)
                detail = channel.astype(np.float32) - blurred
                # Soft threshold
                detail_thresh = np.sign(detail) * np.maximum(np.abs(detail) - threshold * 0.3, 0)
                return np.clip(blurred + detail_thresh, 0, 255).astype(np.uint8)
            
            channels = cv2.split(frame)
            denoised = [wavelet_denoise_channel(c) for c in channels]
            return cv2.merge(denoised)
        except ImportError:
            # Fallback to bilateral
            return self._denoise_bilateral(frame, cfg)
    
    def _denoise_temporal(self, frame: np.ndarray, cfg: DenoiseConfig, 
                          frame_idx: int) -> np.ndarray:
        """Temporal denoising - average nearby frames"""
        self._temporal_buffer.append(frame.copy())
        radius = cfg.temporal_radius
        
        # Keep buffer size manageable
        max_buf = radius * 2 + 1
        if len(self._temporal_buffer) > max_buf:
            self._temporal_buffer.pop(0)
        
        if len(self._temporal_buffer) < 2:
            return frame
        
        # Weighted average of temporal buffer
        weights = np.array([
            np.exp(-abs(i - len(self._temporal_buffer) + 1) * 0.5)
            for i in range(len(self._temporal_buffer))
        ], dtype=np.float32)
        weights /= weights.sum()
        
        result = np.zeros_like(frame, dtype=np.float32)
        for w, f in zip(weights, self._temporal_buffer):
            result += w * f.astype(np.float32)
        
        # Also apply mild spatial denoising
        spatial = self._denoise_bilateral(frame, cfg)
        
        # Blend temporal and spatial
        alpha = min(cfg.strength / 15.0, 0.8)
        blended = cv2.addWeighted(result.astype(np.uint8), alpha, spatial, 1 - alpha, 0)
        return blended
    
    def _denoise_adaptive(self, frame: np.ndarray, cfg: DenoiseConfig) -> np.ndarray:
        """Adaptive denoising - NLMeans on noisy regions, bilateral elsewhere"""
        # Estimate local noise via Laplacian variance
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        
        # Create noise map
        noise_map = np.abs(laplacian)
        noise_map = cv2.normalize(noise_map, None, 0, 1, cv2.NORM_MINMAX).astype(np.float32)
        
        # Apply bilateral everywhere (fast)
        bilateral = self._denoise_bilateral(frame, cfg)
        
        # Apply NLMeans to high-noise regions
        import dataclasses as _dc
        nlm_cfg = _dc.replace(cfg, strength=min(cfg.strength * 1.5, 30))
        nlm = cv2.fastNlMeansDenoisingColored(frame, None, 
                                               min(nlm_cfg.strength, 30), 
                                               min(nlm_cfg.color_strength, 30), 7, 21)
        
        # Blend based on noise map
        noise_3ch = cv2.cvtColor(
            (noise_map * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR
        ).astype(np.float32) / 255.0
        
        result = bilateral.astype(np.float32) * (1 - noise_3ch) + nlm.astype(np.float32) * noise_3ch
        return np.clip(result, 0, 255).astype(np.uint8)
    
    def _denoise_realesrgan(self, frame: np.ndarray, cfg: DenoiseConfig) -> np.ndarray:
        """AI-powered denoise+upscale using RealESRGAN"""
        import sys as _sys, importlib.util as _ilu
        if 'realesrgan_denoiser' not in _sys.modules:
            _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'realesrgan_denoiser.py')
            _spec = _ilu.spec_from_file_location('realesrgan_denoiser', _p)
            _mod = _ilu.module_from_spec(_spec)
            _spec.loader.exec_module(_mod)
            _sys.modules['realesrgan_denoiser'] = _mod
        from realesrgan_denoiser import get_denoiser
        d = get_denoiser()

        # Load model if not already loaded
        if d._loaded_model != cfg.realesrgan_model:
            ok, msg = d.load_model(
                model_name=cfg.realesrgan_model,
                tile=cfg.realesrgan_tile,
            )
            if not ok:
                # Fallback to bilateral if model unavailable
                print(f"[RealESRGAN] Load failed: {msg} — falling back to bilateral")
                return self._denoise_bilateral(frame, cfg)

        result, err = d.enhance_frame(frame, outscale=cfg.realesrgan_outscale)
        if result is None:
            print(f"[RealESRGAN] Inference failed: {err} — falling back to bilateral")
            return self._denoise_bilateral(frame, cfg)
        return result

    def denoise_frame(self, frame: np.ndarray, cfg: DenoiseConfig, 
                      frame_idx: int = 0) -> np.ndarray:
        """Apply selected denoising to a single frame"""
        method = cfg.method.lower()
        
        if method == "nlmeans":
            return self._denoise_nlmeans(frame, cfg)
        elif method == "bilateral":
            return self._denoise_bilateral(frame, cfg)
        elif method == "gaussian":
            return self._denoise_gaussian(frame, cfg)
        elif method == "wavelet":
            return self._denoise_wavelet(frame, cfg)
        elif method == "temporal":
            return self._denoise_temporal(frame, cfg, frame_idx)
        elif method == "adaptive":
            return self._denoise_adaptive(frame, cfg)
        elif method == "realesrgan":
            return self._denoise_realesrgan(frame, cfg)
        else:
            return self._denoise_bilateral(frame, cfg)
    
    def process_video(self, input_path: str, output_path: str, 
                      cfg: DenoiseConfig) -> ProcessingStats:
        """Process entire video with selected denoising method"""
        self._cancel_flag.clear()
        self._temporal_buffer.clear()
        
        self.stats = ProcessingStats(
            status="initializing",
            method_used=cfg.method,
            gpu_active=self.gpu.cuda_available or self.gpu.opencl_available
        )
        self._report_progress()
        
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            self.stats.status = "error"
            self.stats.error = f"Cannot open video: {input_path}"
            return self.stats
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        self.stats.total_frames = total_frames
        
        # Write to temp file, then encode with ffmpeg for best quality
        temp_dir = tempfile.mkdtemp()
        temp_video = os.path.join(temp_dir, "temp_denoised.avi")

        # For RealESRGAN the output size depends on outscale — calculate it now
        if cfg.method == 'realesrgan' and cfg.realesrgan_outscale != 1.0:
            out_width  = int(width  * cfg.realesrgan_outscale)
            out_height = int(height * cfg.realesrgan_outscale)
        else:
            out_width, out_height = width, height

        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        out = cv2.VideoWriter(temp_video, fourcc, fps, (out_width, out_height))
        
        if not out.isOpened():
            cap.release()
            self.stats.status = "error"
            self.stats.error = "Cannot create output video writer"
            return self.stats
        
        self.stats.status = "processing"
        start_time = time.time()
        frame_idx = 0
        
        try:
            while True:
                if self._cancel_flag.is_set():
                    self.stats.status = "cancelled"
                    break
                
                ret, frame = cap.read()
                if not ret:
                    break
                
                denoised = self.denoise_frame(frame, cfg, frame_idx)

                # Safety: ensure frame matches writer dimensions before writing
                dh, dw = denoised.shape[:2]
                if (dw, dh) != (out_width, out_height):
                    denoised = cv2.resize(denoised, (out_width, out_height))

                out.write(denoised)
                
                frame_idx += 1
                elapsed = time.time() - start_time
                fps_proc = frame_idx / elapsed if elapsed > 0 else 0
                remaining = (total_frames - frame_idx) / fps_proc if fps_proc > 0 else 0
                
                self.stats.processed_frames = frame_idx
                self.stats.fps = round(fps_proc, 2)
                self.stats.elapsed = round(elapsed, 1)
                self.stats.eta = round(remaining, 1)
                
                if frame_idx % 5 == 0:
                    self._report_progress()
        
        finally:
            cap.release()
            out.release()
        
        if self.stats.status == "processing":
            self.stats.status = "encoding"
            self._report_progress()

            # Locate ffmpeg
            import glob as _glob

            def _find_ffmpeg():
                # 1. Explicit env override
                ep = os.environ.get('FFMPEG_PATH', '')
                if ep and os.path.isfile(ep):
                    return ep
                # 2. Standard PATH
                found = shutil.which('ffmpeg') or shutil.which('ffmpeg.exe')
                if found:
                    return found
                # 3. Windows `where.exe` (works even when Python doesn't inherit full PATH)
                try:
                    r = subprocess.run(['where.exe', 'ffmpeg'],
                                       capture_output=True, text=True, timeout=5)
                    for line in r.stdout.splitlines():
                        line = line.strip()
                        if line and os.path.isfile(line):
                            return line
                except Exception:
                    pass
                # 4. Known exact path confirmed by user (ffmpeg 8.1 via winget)
                home = os.path.expanduser('~')
                known = os.path.join(
                    home, 'AppData', 'Local', 'Microsoft', 'WinGet', 'Packages',
                    'Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe',
                    'ffmpeg-8.1-full_build', 'bin', 'ffmpeg.exe'
                )
                if os.path.isfile(known):
                    return known
                # 5. Glob entire WinGet packages dir for any ffmpeg version
                try:
                    winget_base = os.path.join(
                        home, 'AppData', 'Local', 'Microsoft', 'WinGet', 'Packages')
                    for hit in _glob.glob(
                            os.path.join(winget_base, '*ffmpeg*', '**', 'ffmpeg.exe'),
                            recursive=True):
                        if os.path.isfile(hit):
                            return hit
                except Exception:
                    pass
                # 6. Other common locations
                pf = os.environ.get('ProgramFiles', 'C:\\Program Files')
                pd = os.environ.get('ProgramData',  'C:\\ProgramData')
                for p in [
                    os.path.join('C:\\', 'ffmpeg', 'bin', 'ffmpeg.exe'),
                    os.path.join(pf, 'ffmpeg', 'bin', 'ffmpeg.exe'),
                    os.path.join(pd, 'chocolatey', 'bin', 'ffmpeg.exe'),
                    os.path.join(home, 'scoop', 'shims', 'ffmpeg.exe'),
                ]:
                    if os.path.isfile(p):
                        return p
                return None

            ffmpeg_exe = _find_ffmpeg()

            if not ffmpeg_exe:
                self.stats.status = "error"
                self.stats.error = (
                    "ffmpeg not found.\n"
                    "Fix: open PowerShell and run:\n"
                    "  $env:FFMPEG_PATH = (where.exe ffmpeg)\n"
                    "Or set FFMPEG_PATH as a system environment variable."
                )
                try: shutil.rmtree(temp_dir)
                except: pass
                self._report_progress()
                return self.stats

            # Build a safe audio temp path using os.path tools (not string replace)
            out_base, out_ext = os.path.splitext(output_path)
            if not out_ext:
                out_ext = '.mp4'
                output_path = output_path + out_ext
            try:
                # Step 1: encode denoised frames + copy audio from original in one pass
                cmd = [
                    ffmpeg_exe, '-y',
                    '-i', temp_video,
                    '-i', input_path,
                    '-c:v', cfg.output_codec,
                    '-crf', str(cfg.output_quality),
                    '-preset', cfg.output_preset,
                    '-c:a', 'copy',
                    '-map', '0:v:0',
                    '-map', '1:a:0?',
                    '-movflags', '+faststart',
                    output_path
                ]
                result = subprocess.run(cmd, capture_output=True, text=True)

                if result.returncode != 0:
                    # Fallback: video only, no audio
                    cmd_noaudio = [
                        ffmpeg_exe, '-y',
                        '-i', temp_video,
                        '-c:v', cfg.output_codec,
                        '-crf', str(cfg.output_quality),
                        '-preset', cfg.output_preset,
                        '-movflags', '+faststart',
                        output_path
                    ]
                    r2 = subprocess.run(cmd_noaudio, capture_output=True, text=True)
                    if r2.returncode != 0:
                        self.stats.status = "error"
                        self.stats.error = f"ffmpeg failed: {r2.stderr[-300:] if r2.stderr else 'unknown error'}"
                        try: shutil.rmtree(temp_dir)
                        except: pass
                        self._report_progress()
                        return self.stats

                self.stats.status = "done"
                self.stats.output_path = output_path
            except Exception as e:
                self.stats.status = "error"
                self.stats.error = str(e)
            finally:
                # Clean up temp dir only after ffmpeg is done
                try: shutil.rmtree(temp_dir)
                except: pass
        
        self._report_progress()
        return self.stats
    
    def preview_frame(self, input_path: str, frame_number: int,
                      cfg: DenoiseConfig) -> Optional[np.ndarray]:
        """Get a single denoised frame for preview using FFmpeg to avoid HEVC decoder issues"""
        import shutil, subprocess

        # Get FPS to calculate timestamp
        info = self.get_video_info(input_path)
        fps = info.get("fps", 0)
        if fps <= 0:
            return None
        timestamp = frame_number / fps

        # Find ffmpeg
        ffmpeg_exe = os.environ.get('FFMPEG_PATH', '') or shutil.which('ffmpeg')
        if not ffmpeg_exe:
            # fallback to OpenCV if ffmpeg not available
            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                return None
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ret, frame = cap.read()
            cap.release()
            if not ret:
                return None
            return self.denoise_frame(frame, cfg)

        # Use FFmpeg to extract the frame — avoids HEVC multithreaded buffer allocation failures
        cmd = [
            ffmpeg_exe,
            '-ss', str(timestamp),
            '-i', input_path,
            '-vframes', '1',
            '-f', 'image2pipe',
            '-vcodec', 'png',
            '-'
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, timeout=30)
            if result.returncode != 0 or not result.stdout:
                return None
            buf = np.frombuffer(result.stdout, dtype=np.uint8)
            frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if frame is None:
                return None
        except Exception:
            return None

        return self.denoise_frame(frame, cfg)
    
    def get_video_info(self, path: str) -> dict:
        """Get video metadata"""
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return {"error": "Cannot open file"}
        
        info = {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": round(cap.get(cv2.CAP_PROP_FPS), 2),
            "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "duration": 0,
            "codec": int(cap.get(cv2.CAP_PROP_FOURCC)),
            "file_size_mb": round(os.path.getsize(path) / 1024 / 1024, 2)
        }
        fps = info["fps"]
        if fps > 0:
            info["duration"] = round(info["total_frames"] / fps, 2)
        
        cap.release()
        return info
