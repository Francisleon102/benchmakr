"""
image_ops.py
Image Processing Benchmark — 4 operations across distinct complexity classes.
CPT S 350 — Francis Njoku | Dr. Jodeiri Akbarfam

Operations:
    1. Grayscale  — O(n)              — trivially parallel, baseline
    2. Blur       — O(n * k^2)        — convolution, GPU's natural workload
    3. Histeq     — O(n)              — counting sort + CDF (RadixSort kin)
    4. Median     — O(n * k^2 * log k) — sort per pixel window

Each operation runs in 3 modes:
    - Serial CPU      (single-threaded numpy/scipy)
    - Parallel CPU    (ThreadPoolExecutor, numpy releases GIL)
    - GPU             (CuPy/OpenCL, try/catch — skipped if unavailable)

Output: processed images + CSV metrics (same format as benchmark.py)

Usage:
    python image_ops.py image.png
    python image_ops.py image.jpg --runs 5 --no-gpu
"""

import argparse, time, os, sys, json
import numpy as np
import pandas as pd
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import convolve

CPU_CORES    = __import__('multiprocessing').cpu_count()
DEFAULT_RUNS = 5
OUTPUT_DIR   = "image_results"

# ═══════════════════════════════════════════════════════════════════
# GPU SETUP — try CuPy (sm_86), fallback OpenCL, skip sm_120
# ═══════════════════════════════════════════════════════════════════

GPU_AVAILABLE = False
GPU_NAME      = "Not Available"
GPU_BACKEND   = None
_cp           = None
_cl_ctx       = _cl_queue = None

def _init_gpu():
    global GPU_AVAILABLE, GPU_NAME, GPU_BACKEND, _cp, _cl_ctx, _cl_queue

    try:
        import cupy as cp
        props = cp.cuda.runtime.getDeviceProperties(0)
        sm    = props['major'] * 10 + props['minor']
        name  = props['name'].decode() if isinstance(props['name'], bytes) else props['name']
        if sm >= 120:
            print(f"[GPU] CuPy skipped — sm_{sm} ({name}) not yet supported")
        else:
            t = cp.array([1.0, 2.0, 3.0], dtype=cp.float32)
            assert cp.sum(t).item() == 6.0
            _cp = cp
            GPU_AVAILABLE = True
            GPU_NAME      = name
            GPU_BACKEND   = "cupy"
            print(f"[GPU] CuPy OK — {name} (sm_{sm})")
            return
    except Exception as e:
        print(f"[GPU] CuPy: {e}")

    try:
        import os as _os
        _os.environ.setdefault("OCL_ICD_VENDORS", "/etc/OpenCL/vendors")
        import pyopencl as cl
        devs = [d for p in cl.get_platforms()
                  for d in p.get_devices(cl.device_type.GPU)]
        if devs:
            _cl_ctx   = cl.Context([devs[0]])
            _cl_queue = cl.CommandQueue(_cl_ctx)
            GPU_NAME  = devs[0].name.strip()
            GPU_AVAILABLE = True
            GPU_BACKEND   = "opencl"
            print(f"[GPU] OpenCL OK — {GPU_NAME}")
    except Exception as e:
        print(f"[GPU] OpenCL: {e}")


# ═══════════════════════════════════════════════════════════════════
# IMAGE I/O
# ═══════════════════════════════════════════════════════════════════

def load_image(path):
    ext = os.path.splitext(path)[1].lower()
    supported = {'.png','.jpg','.jpeg','.bmp','.tiff','.tif','.webp'}
    if ext not in supported:
        print(f"[WARN] Extension {ext} may not be supported. Trying anyway.")
    img = Image.open(path).convert("RGB")
    arr = np.array(img, dtype=np.float32) / 255.0
    print(f"[IMG] {os.path.basename(path)} — {img.size[0]}x{img.size[1]} "
          f"({img.size[0]*img.size[1]:,} px, {os.path.getsize(path)//1024} KB)")
    return arr

def save_image(arr, path):
    clipped = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    mode = "L" if clipped.ndim == 2 else "RGB"
    Image.fromarray(clipped, mode=mode).save(path)


# ═══════════════════════════════════════════════════════════════════
# GAUSSIAN KERNEL
# ═══════════════════════════════════════════════════════════════════

def _gaussian_kernel(size=5, sigma=1.4):
    ax = np.linspace(-(size//2), size//2, size)
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return (k / k.sum()).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════
# LAYER 1 — SERIAL CPU
# Single-threaded numpy/scipy baseline
# ═══════════════════════════════════════════════════════════════════

def serial_grayscale(img):
    """
    O(n) — one weighted sum per pixel, fully independent.
    n = total pixels. No neighbor access, no data dependencies.
    """
    return (0.2989*img[:,:,0] + 0.5870*img[:,:,1] + 0.1140*img[:,:,2])

def serial_blur(img, ksize=5):
    """
    O(n * k^2) — Gaussian convolution. Each pixel reads k^2 neighbors.
    n = total pixels, k = kernel size. Classic GPU workload pattern.
    """
    k    = _gaussian_kernel(ksize)
    gray = serial_grayscale(img)
    return convolve(gray, k)

# ═══════════════════════════════════════════════════════════════════
# LAYER 2 — PARALLEL CPU
# ThreadPoolExecutor — shares memory, numpy releases GIL
# No spawn overhead, no pickle cost
# ═══════════════════════════════════════════════════════════════════

def _blur_strip(strip, ksize):
    """Process one image strip — called by thread pool."""
    k    = _gaussian_kernel(ksize)
    gray = 0.2989*strip[:,:,0] + 0.5870*strip[:,:,1] + 0.1140*strip[:,:,2]
    return convolve(gray, k)

def parallel_grayscale(img):
    """
    O(n) — split into strips, each thread processes independently.
    No border effects — grayscale has zero pixel dependencies.
    """
    cores    = min(CPU_CORES, 8)
    h        = img.shape[0]
    strip_h  = max(1, h // cores)
    strips   = [img[i*strip_h:(i+1)*strip_h if i<cores-1 else h] for i in range(cores)]
    with ThreadPoolExecutor(max_workers=cores) as ex:
        results = list(ex.map(
            lambda s: 0.2989*s[:,:,0] + 0.5870*s[:,:,1] + 0.1140*s[:,:,2],
            strips
        ))
    return np.concatenate(results, axis=0)

def parallel_blur(img, ksize=5):
    """
    O(n * k^2) — strip-based parallel convolution.
    Border artifacts at strip boundaries are acceptable for benchmarking.
    Each thread handles independent spatial region.
    """
    cores   = min(CPU_CORES, 8)
    h       = img.shape[0]
    strip_h = max(1, h // cores)
    strips  = [img[i*strip_h:(i+1)*strip_h if i<cores-1 else h] for i in range(cores)]
    with ThreadPoolExecutor(max_workers=cores) as ex:
        results = list(ex.map(lambda s: _blur_strip(s, ksize), strips))
    return np.concatenate(results, axis=0)

# ═══════════════════════════════════════════════════════════════════
# LAYER 3 — GPU
# CuPy (sm_86) or OpenCL — try/catch, falls back to CPU result
# ═══════════════════════════════════════════════════════════════════

def gpu_grayscale(img):
    """
    O(n) — each CUDA thread handles one pixel independently.
    Shows GPU transfer overhead vs trivial compute for simple ops.
    """
    if GPU_BACKEND == "cupy":
        g  = _cp.asarray(img)
        gr = 0.2989*g[:,:,0] + 0.5870*g[:,:,1] + 0.1140*g[:,:,2]
        out = _cp.asnumpy(gr)
        _cp.cuda.Stream.null.synchronize()
        return out
    elif GPU_BACKEND == "opencl":
        import pyopencl as cl, pyopencl.array as cla
        g = cla.to_device(_cl_queue, img)
        r = (0.2989*g[:,:,0] + 0.5870*g[:,:,1] + 0.1140*g[:,:,2]).get()
        _cl_queue.finish(); return r
    raise RuntimeError(f"GPU backend unavailable: {GPU_NAME}")

def gpu_blur(img, ksize=5):
    """
    O(n * k^2) — convolution maps perfectly to GPU threads.
    CuPy uses cuDNN/Thrust. OpenCL uses manual conv2d kernel.
    This is where GPU begins to show real advantage.
    """
    if GPU_BACKEND == "cupy":
        from cupyx.scipy.ndimage import convolve as cp_conv
        # Do grayscale on device — avoids a CPU pass and the extra H2D
        # of the grayscale array. We transfer the color image once.
        g_img = _cp.asarray(img)
        gray  = 0.2989*g_img[:,:,0] + 0.5870*g_img[:,:,1] + 0.1140*g_img[:,:,2]
        k     = _cp.asarray(_gaussian_kernel(ksize))
        out   = _cp.asnumpy(cp_conv(gray, k))
        _cp.cuda.Stream.null.synchronize()
        return out
    elif GPU_BACKEND == "opencl":
        import pyopencl as cl
        gray = serial_grayscale(img).astype(np.float32)
        k    = _gaussian_kernel(ksize).flatten()
        h, w = gray.shape
        src  = gray.flatten()
        dst  = np.zeros_like(src)
        src_buf  = cl.Buffer(_cl_ctx, cl.mem_flags.READ_ONLY  | cl.mem_flags.COPY_HOST_PTR, hostbuf=src)
        kern_buf = cl.Buffer(_cl_ctx, cl.mem_flags.READ_ONLY  | cl.mem_flags.COPY_HOST_PTR, hostbuf=k)
        dst_buf  = cl.Buffer(_cl_ctx, cl.mem_flags.WRITE_ONLY, dst.nbytes)
        _get_ocl_conv()(_cl_queue, (w, h), None,
                        src_buf, kern_buf, dst_buf,
                        np.int32(w), np.int32(h), np.int32(ksize))
        _cl_queue.finish()
        cl.enqueue_copy(_cl_queue, dst, dst_buf); _cl_queue.finish()
        return dst.reshape(h, w)
    raise RuntimeError(f"GPU backend unavailable: {GPU_NAME}")

# ── OpenCL conv2d kernel ──────────────────────────────────────────
_OCL_CONV = """
__kernel void conv2d(__global const float* src, __global const float* kern,
                     __global float* dst, const int w, const int h, const int ks) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= w || y >= h) return;
    int half = ks / 2; float acc = 0.0f;
    for (int ky = -half; ky <= half; ky++)
        for (int kx = -half; kx <= half; kx++) {
            int sx = min(max(x+kx,0),w-1), sy = min(max(y+ky,0),h-1);
            acc += src[sy*w+sx] * kern[(ky+half)*ks+(kx+half)];
        }
    dst[y*w+x] = acc;
}
"""
_ocl_conv = None
def _get_ocl_conv():
    global _ocl_conv
    if _ocl_conv is None:
        import pyopencl as cl
        _ocl_conv = cl.Program(_cl_ctx, _OCL_CONV).build().conv2d
    return _ocl_conv


# ── Registries ────────────────────────────────────────────────────
SERIAL   = {"grayscale": serial_grayscale,   "blur": serial_blur}
PARALLEL = {"grayscale": parallel_grayscale, "blur": parallel_blur}
GPU      = {"grayscale": gpu_grayscale,      "blur": gpu_blur}

COMPLEXITY = {
    "grayscale": "O(n)",
    "blur":      "O(n * k^2)  k=5",
    "histeq":    "O(n)  — counting sort on pixel intensities",
    "median":    "O(n * k^2 * log k)  — sort per pixel window  k=5",
}

OPS = ["grayscale", "blur", "histeq", "median"]


# ═══════════════════════════════════════════════════════════════════
# HISTOGRAM EQUALIZATION — SORTING CONNECTION
# The counting phase is algorithmically identical to RadixSort's
# counting sort pass. Instead of digit buckets we use 256 intensity
# buckets. CDF remapping is a prefix sum — same as scan operations
# in parallel RadixSort.
# ═══════════════════════════════════════════════════════════════════

def serial_histeq(img):
    """
    O(n) — counting sort on pixel intensities.
    Step 1: count frequency per intensity (0-255)  ← counting sort
    Step 2: compute CDF (prefix sum)               ← same as RadixSort scan
    Step 3: remap each pixel using CDF             ← O(n) map
    Operates per channel independently.
    """
    result = np.zeros_like(img)
    for c in range(3):
        ch  = (img[:,:,c] * 255).astype(np.uint8)
        # Counting sort — identical to RadixSort digit pass
        hist, _ = np.histogram(ch.flatten(), bins=256, range=(0,255))
        # Prefix sum (CDF)
        cdf = hist.cumsum()
        cdf_min = cdf[cdf > 0].min()
        n = ch.size
        # Remap: CDF normalization
        lut = ((cdf - cdf_min) / (n - cdf_min) * 255).clip(0, 255).astype(np.uint8)
        result[:,:,c] = lut[ch] / 255.0
    return result.astype(np.float32)

def _histeq_channel(channel):
    """Equalize one channel — called by thread pool."""
    ch  = (channel * 255).astype(np.uint8)
    hist, _ = np.histogram(ch.flatten(), bins=256, range=(0,255))
    cdf = hist.cumsum()
    cdf_min = cdf[cdf > 0].min()
    lut = ((cdf - cdf_min) / (ch.size - cdf_min) * 255).clip(0,255).astype(np.uint8)
    return (lut[ch] / 255.0).astype(np.float32)

def parallel_histeq(img):
    """
    O(n) — 3 channels equalized in parallel threads.
    Each channel's counting sort + CDF is independent.
    """
    with ThreadPoolExecutor(max_workers=3) as ex:
        futures  = [ex.submit(_histeq_channel, img[:,:,c]) for c in range(3)]
        channels = [f.result() for f in futures]
    return np.stack(channels, axis=-1)

def gpu_histeq(img):
    """
    O(n) — counting sort on GPU. CuPy histogramming + vectorized LUT lookup.
    Single H2D for full image; do scaling, cast, and final /255 on device;
    single D2H of the float32 result.
    """
    if GPU_BACKEND == "cupy":
        g_img = _cp.asarray(img)                            # one H2D
        g_out = _cp.empty_like(g_img)
        for c in range(3):
            ch = (g_img[:,:,c] * 255.0).astype(_cp.uint8)   # GPU scale + cast
            hist, _ = _cp.histogram(ch.ravel(), bins=256, range=(0,255))
            cdf = _cp.cumsum(hist)
            cdf_min = cdf[cdf > 0].min()                    # stays on device
            n   = ch.size
            lut = _cp.clip(((cdf - cdf_min) / (n - cdf_min) * 255),
                           0, 255).astype(_cp.uint8)
            g_out[:,:,c] = lut[ch].astype(_cp.float32) / 255.0
        out = _cp.asnumpy(g_out)                            # one D2H
        _cp.cuda.Stream.null.synchronize()
        return out
    raise RuntimeError(f"GPU histeq requires CuPy — backend: {GPU_NAME}")


# ═══════════════════════════════════════════════════════════════════
# MEDIAN FILTER — SORTING CONNECTION
# For each pixel, sort the k*k neighborhood and pick the middle value.
# Complexity: O(n * k^2 * log k) — dominated by sort per window.
# Preserves edges better than Gaussian blur (which just averages).
# Window sort shows why algorithm choice matters at micro level.
# ═══════════════════════════════════════════════════════════════════

def serial_median(img, ksize=5):
    """
    O(n * k^2 * log k) — sort k^2 neighbors per pixel, pick median.
    scipy.ndimage.median_filter uses optimized histogram-based median
    (O(k^2) per pixel) but the algorithmic concept is a sort.
    """
    from scipy.ndimage import median_filter
    gray = serial_grayscale(img)
    return median_filter(gray, size=ksize)

def _median_strip(strip, ksize):
    """Median filter on one strip — called by thread pool."""
    from scipy.ndimage import median_filter
    gray = 0.2989*strip[:,:,0] + 0.5870*strip[:,:,1] + 0.1140*strip[:,:,2]
    return median_filter(gray, size=ksize)

def parallel_median(img, ksize=5):
    """
    Strip-based parallel median filter.
    Strip borders have minor artifacts (acceptable for benchmarking).
    """
    cores   = min(CPU_CORES, 8)
    h       = img.shape[0]
    strip_h = max(ksize*2, h // cores)  # strips must be > kernel size
    strips  = [img[i*strip_h:(i+1)*strip_h if i<cores-1 else h] for i in range(cores)]
    with ThreadPoolExecutor(max_workers=cores) as ex:
        results = list(ex.map(lambda s: _median_strip(s, ksize), strips))
    return np.concatenate(results, axis=0)

def gpu_median(img, ksize=5):
    """
    O(n * k^2 * log k) — median filter on GPU via CuPy.
    cupyx.scipy.ndimage.median_filter uses GPU-parallel histogram method.
    Grayscale done on device (avoids CPU pass + extra H2D).
    """
    if GPU_BACKEND == "cupy":
        from cupyx.scipy.ndimage import median_filter as cp_median
        g_img = _cp.asarray(img)
        gray  = 0.2989*g_img[:,:,0] + 0.5870*g_img[:,:,1] + 0.1140*g_img[:,:,2]
        out   = _cp.asnumpy(cp_median(gray, size=ksize))
        _cp.cuda.Stream.null.synchronize()
        return out
    raise RuntimeError(f"GPU median requires CuPy — backend: {GPU_NAME}")


# ── Add to registries ─────────────────────────────────────────────
SERIAL["histeq"]   = serial_histeq
SERIAL["median"]   = serial_median
PARALLEL["histeq"] = parallel_histeq
PARALLEL["median"] = parallel_median
GPU["histeq"]      = gpu_histeq
GPU["median"]      = gpu_median


# ═══════════════════════════════════════════════════════════════════
# TIMING
# ═══════════════════════════════════════════════════════════════════

def _timed(fn, img, runs, warmup=1):
    for _ in range(warmup):
        try: fn(img.copy())
        except: pass
    ts = []
    for _ in range(runs):
        # Pre-copy outside the timer — copy is prep cost, not algorithm cost.
        a  = img.copy()
        t0 = time.perf_counter()
        result = fn(a)
        ts.append((time.perf_counter() - t0) * 1000)
    return round(float(np.mean(ts)), 3), round(float(np.std(ts)), 3), result


# ═══════════════════════════════════════════════════════════════════
# RUNNER
# ═══════════════════════════════════════════════════════════════════

def run(img_path, ops, n_runs, do_gpu):
    img  = load_image(img_path)
    h, w = img.shape[:2]
    base = os.path.splitext(os.path.basename(img_path))[0]

    os.makedirs(os.path.join(OUTPUT_DIR, "images"), exist_ok=True)

    print(f"\n{'='*65}")
    print(f"  {w}x{h} = {w*h:,} pixels  |  {CPU_CORES} CPU cores  |  GPU: {GPU_NAME}")
    print(f"{'='*65}")

    rows = []
    for idx, op in enumerate(ops):
        print(f"\n  [{idx+1}/{len(ops)}] {op.upper():<14}  {COMPLEXITY[op]}")
        row = {"Operation": op, "Image": base, "Width": w, "Height": h,
               "Pixels": w*h, "Complexity": COMPLEXITY[op], "Runs": n_runs}

        # ── Serial ────────────────────────────────────────────────
        print(f"    Serial    ...", end="", flush=True)
        ms, std, res_s = _timed(SERIAL[op], img, n_runs)
        row["Serial_ms"] = ms; row["Serial_std"] = std
        print(f" {ms:8.1f}ms  ±{std:.1f}")
        save_image(res_s, os.path.join(OUTPUT_DIR, "images", f"{base}_{op}_serial.png"))

        # ── Parallel ──────────────────────────────────────────────
        print(f"    Parallel  ...", end="", flush=True)
        ms_p, std_p, res_p = _timed(PARALLEL[op], img, n_runs)
        row["Parallel_ms"]  = ms_p; row["Parallel_std"] = std_p
        row["Speedup_CPU"]  = round(ms / ms_p, 3) if ms_p > 0 else None
        print(f" {ms_p:8.1f}ms  ±{std_p:.1f}  ({row['Speedup_CPU']}x)")
        save_image(res_p, os.path.join(OUTPUT_DIR, "images", f"{base}_{op}_parallel.png"))

        # ── GPU ───────────────────────────────────────────────────
        print(f"    GPU       ...", end="", flush=True)
        if not do_gpu or not GPU_AVAILABLE:
            row["GPU_ms"] = row["GPU_std"] = row["Speedup_GPU"] = None
            print(f" skipped ({GPU_NAME})")
        else:
            try:
                ms_g, std_g, res_g = _timed(GPU[op], img, n_runs, warmup=2)
                row["GPU_ms"]      = ms_g; row["GPU_std"] = std_g
                row["Speedup_GPU"] = round(ms / ms_g, 3) if ms_g > 0 else None
                print(f" {ms_g:8.1f}ms  ±{std_g:.1f}  ({row['Speedup_GPU']}x)")
                save_image(res_g, os.path.join(OUTPUT_DIR, "images",
                                               f"{base}_{op}_gpu.png"))
            except Exception as e:
                row["GPU_ms"] = row["GPU_std"] = row["Speedup_GPU"] = None
                print(f" failed ({type(e).__name__}: {e})")

        rows.append(row)

    return rows


def save_results(rows):
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "image_results.csv"), index=False)
    with open(os.path.join(OUTPUT_DIR, "image_results.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\n[SAVED] {OUTPUT_DIR}/image_results.csv")
    print(f"[SAVED] {OUTPUT_DIR}/image_results.json")
    print(f"[SAVED] {OUTPUT_DIR}/images/  ({len(rows)*3} images)")


def print_summary(rows):
    print(f"\n{'─'*65}")
    print(f"{'SUMMARY':^65}")
    print(f"{'─'*65}")
    print(f"{'Operation':<18} {'Serial':>9} {'Parallel':>10} {'GPU':>10} {'CPU Spd':>8} {'GPU Spd':>8}")
    print(f"{'─'*65}")
    for row in rows:
        s  = f"{row['Serial_ms']:.1f}ms"
        p  = f"{row['Parallel_ms']:.1f}ms" if row.get('Parallel_ms') else "—"
        g  = f"{row['GPU_ms']:.1f}ms"      if row.get('GPU_ms')      else "—"
        cs = f"{row['Speedup_CPU']}x"       if row.get('Speedup_CPU') else "—"
        gs = f"{row['Speedup_GPU']}x"       if row.get('Speedup_GPU') else "—"
        print(f"{row['Operation']:<18} {s:>9} {p:>10} {g:>10} {cs:>8} {gs:>8}")
    print(f"{'─'*65}")
    print(f"Note: Single-thread numpy often wins on small ops due to BLAS")
    print(f"      optimization and zero overhead vs thread/GPU transfer cost.")


# ═══════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CPT S 350 Image Processing Benchmark")
    parser.add_argument("image",    help="Input image (png/jpg/bmp/tiff/webp)")
    parser.add_argument("--ops",    nargs="+", default=OPS, choices=OPS)
    parser.add_argument("--runs",   type=int, default=DEFAULT_RUNS)
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument("--out",    default=OUTPUT_DIR)
    args = parser.parse_args()

    OUTPUT_DIR = args.out

    if not os.path.exists(args.image):
        print(f"[ERROR] Not found: {args.image}"); sys.exit(1)

    print("=" * 65)
    print("  CPT S 350 — Image Processing Benchmark")
    print("  Francis Njoku | Dr. Jodeiri Akbarfam")
    print("=" * 65)
    print(f"  Ops: {args.ops}  |  Runs: {args.runs}")

    if not args.no_gpu:
        _init_gpu()
    else:
        print("[GPU] Skipped")

    rows = run(args.image, args.ops, args.runs, not args.no_gpu)
    save_results(rows)
    print_summary(rows)
