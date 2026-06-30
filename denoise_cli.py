#!/usr/bin/env python3
"""
Video Denoiser CLI
Usage: python denoise_cli.py input.mp4 output.mp4 [options]
"""

import argparse
import sys
import os
import time

sys.path.insert(0, os.path.dirname(__file__))
from denoise_engine import VideoDenoiser, DenoiseConfig


def format_time(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    return f"{m}m{s:02d}s" if m else f"{s}s"


def progress_bar(current, total, width=40):
    pct = current / total if total else 0
    filled = int(width * pct)
    bar = '█' * filled + '░' * (width - filled)
    return f"[{bar}] {pct*100:.1f}%"


def main():
    parser = argparse.ArgumentParser(
        description='GPU-Accelerated Video Denoiser',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Methods:
  nlmeans   - Non-local means (best quality, slow)
  bilateral - Bilateral filter (fast, GPU-accelerated)
  gaussian  - Gaussian blur (fastest)
  wavelet   - Wavelet-based denoising
  temporal  - Multi-frame temporal denoising
  adaptive  - Adaptive hybrid (smart auto-selection)

Examples:
  python denoise_cli.py input.mp4 output.mp4
  python denoise_cli.py input.mp4 output.mp4 --method bilateral --strength 15
  python denoise_cli.py input.mp4 output.mp4 --method temporal --temporal-radius 3
  python denoise_cli.py --info input.mp4
        """
    )
    
    parser.add_argument('input', nargs='?', help='Input video path')
    parser.add_argument('output', nargs='?', help='Output video path')
    parser.add_argument('--method', '-m', default='nlmeans',
                        choices=['nlmeans', 'bilateral', 'gaussian', 'wavelet', 'temporal', 'adaptive'],
                        help='Denoising method (default: nlmeans)')
    parser.add_argument('--strength', '-s', type=float, default=10.0,
                        help='Denoising strength 1-30 (default: 10)')
    parser.add_argument('--color-strength', type=float, default=10.0,
                        help='Color denoising strength for NLMeans (default: 10)')
    parser.add_argument('--temporal-radius', type=int, default=2,
                        help='Temporal radius in frames (default: 2)')
    parser.add_argument('--codec', default='libx264',
                        choices=['libx264', 'libx265', 'libvpx-vp9'],
                        help='Output codec (default: libx264)')
    parser.add_argument('--quality', '-q', type=int, default=23,
                        help='Output CRF quality 15-35 (lower=better, default: 23)')
    parser.add_argument('--preset', default='medium',
                        choices=['ultrafast', 'superfast', 'veryfast', 'faster', 'fast', 'medium', 'slow'],
                        help='Encoding speed preset (default: medium)')
    parser.add_argument('--no-gpu', action='store_true', help='Disable GPU acceleration')
    parser.add_argument('--info', action='store_true', help='Show video info and GPU info, then exit')
    parser.add_argument('--gui', action='store_true', help='Launch browser GUI instead')
    parser.add_argument('--port', type=int, default=7890, help='GUI server port (default: 7890)')
    
    args = parser.parse_args()
    
    # Launch GUI mode
    if args.gui:
        from server import run_server
        run_server(args.port)
        return
    
    denoiser = VideoDenoiser()
    gpu_info = denoiser.gpu.get_info()
    
    # Info mode
    if args.info:
        print("\n=== GPU / System Info ===")
        print(f"  GPU:     {gpu_info['gpu_name']}")
        print(f"  CUDA:    {'✅' if gpu_info['cuda'] else '❌'}")
        print(f"  OpenCL:  {'✅' if gpu_info['opencl'] else '❌'}")
        print(f"  ONNX:    {'✅' if gpu_info['onnx_gpu'] else '❌'}")
        print(f"  CPUs:    {gpu_info['num_cpus']}")
        
        if args.input:
            info = denoiser.get_video_info(args.input)
            print(f"\n=== Video Info: {args.input} ===")
            for k, v in info.items():
                print(f"  {k:20s}: {v}")
        print()
        return
    
    if not args.input or not args.output:
        parser.print_help()
        sys.exit(1)
    
    if not os.path.exists(args.input):
        print(f"❌ Error: Input file not found: {args.input}")
        sys.exit(1)
    
    cfg = DenoiseConfig(
        method=args.method,
        strength=args.strength,
        color_strength=args.color_strength,
        temporal_radius=args.temporal_radius,
        use_gpu=not args.no_gpu,
        output_codec=args.codec,
        output_quality=args.quality,
        output_preset=args.preset,
    )
    
    video_info = denoiser.get_video_info(args.input)
    
    print("\n" + "="*55)
    print("  🎬 GPU Video Denoiser")
    print("="*55)
    print(f"  Input:    {args.input}")
    print(f"  Output:   {args.output}")
    print(f"  Method:   {args.method}")
    print(f"  Strength: {args.strength}")
    print(f"  GPU:      {gpu_info['gpu_name']}")
    print(f"  Video:    {video_info.get('width')}×{video_info.get('height')} "
          f"@ {video_info.get('fps')}fps, "
          f"{video_info.get('total_frames')} frames, "
          f"{video_info.get('duration')}s")
    print("="*55)
    
    last_print = [time.time()]
    
    def on_progress(stats):
        now = time.time()
        if now - last_print[0] < 0.5 and stats['status'] not in ('done', 'error', 'encoding'):
            return
        last_print[0] = now
        
        status = stats['status']
        if status == 'processing':
            bar = progress_bar(stats['processed_frames'], stats['total_frames'])
            eta = format_time(stats['eta']) if stats['eta'] else '?'
            fps = f"{stats['fps']:.1f}" if stats['fps'] else '?'
            print(f"\r  {bar} | {fps} fps | ETA: {eta}  ", end='', flush=True)
        elif status == 'encoding':
            print(f"\r  🔧 Encoding final output...                          ", end='', flush=True)
        elif status == 'done':
            elapsed = format_time(stats['elapsed'])
            print(f"\r  ✅ Complete! ({elapsed} total)                        ")
        elif status == 'error':
            print(f"\r  ❌ Error: {stats['error']}                            ")
    
    denoiser.set_progress_callback(on_progress)
    
    print("\n  Processing...\n")
    stats = denoiser.process_video(args.input, args.output, cfg)
    
    if stats.status == 'done':
        out_size = os.path.getsize(args.output) / 1024 / 1024
        in_size = video_info.get('file_size_mb', 0)
        print(f"\n  Output size: {out_size:.2f} MB (input: {in_size:.2f} MB)")
        print(f"  Saved to:    {args.output}")
    
    print()


if __name__ == '__main__':
    main()
