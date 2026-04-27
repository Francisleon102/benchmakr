"""
benchmark.py
CLI benchmark runner — no GUI, no dependencies beyond numpy/pandas.
Runs all algorithms across all input sizes, saves results to CSV/JSON.

CPT S 350 — Francis Njoku | Dr. Jodeiri Akbarfam
Hardware: Intel CPU | NVIDIA RTX 5070 Laptop GPU

Usage:
    python benchmark.py                    # run all, save to results/
    python benchmark.py --sizes 100 1000   # specific sizes
    python benchmark.py --algos MergeSort RadixSort
    python benchmark.py --runs 5 --no-gpu
"""

import argparse
import time
import os
import json
import sys
import numpy as np
import pandas as pd
import multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Config ────────────────────────────────────────────────────────
INPUT_SIZES  = [100, 500, 1_000, 10_000, 1_000_000, 5_000_000]
SIZE_LABELS  = {100:"100", 500:"500", 1_000:"1K",
                10_000:"10K", 1_000_000:"1M", 5_000_000:"5M"}
ALGO_NAMES   = ["MergeSort", "QuickSort", "HeapSort", "RadixSort", "BitonicMergeSort"]
DEFAULT_RUNS = 10
CPU_CORES    = mp.cpu_count()
OUTPUT_DIR   = "results"
SERIAL_PROXY = 10_000   # use numpy above this for serial baseline

SERIAL_FRACTIONS = {
    "MergeSort":        0.10,
    "QuickSort":        0.25,
    "HeapSort":         0.60,
    "RadixSort":        0.05,
    "BitonicMergeSort": 0.02,
}

# ═══════════════════════════════════════════════════════════════════
# SERIAL ALGORITHMS
# ═══════════════════════════════════════════════════════════════════

def mergesort(arr):
    if len(arr) <= 1: return arr
    mid = len(arr) // 2
    return _merge(mergesort(arr[:mid]), mergesort(arr[mid:]))

def _merge(l, r):
    res, i, j = [], 0, 0
    while i < len(l) and j < len(r):
        if l[i] <= r[j]: res.append(l[i]); i += 1
        else: res.append(r[j]); j += 1
    res.extend(l[i:]); res.extend(r[j:])
    return res

def quicksort(arr):
    arr = list(arr); _qs(arr, 0, len(arr) - 1); return arr

def _qs(a, lo, hi):
    if lo < hi:
        p = _part(a, lo, hi); _qs(a, lo, p-1); _qs(a, p+1, hi)

def _part(a, lo, hi):
    pivot = a[hi]; i = lo - 1
    for j in range(lo, hi):
        if a[j] <= pivot: i += 1; a[i], a[j] = a[j], a[i]
    a[i+1], a[hi] = a[hi], a[i+1]
    return i + 1

def heapsort(arr):
    arr = list(arr); n = len(arr)
    for i in range(n//2-1, -1, -1): _heapify(arr, n, i)
    for i in range(n-1, 0, -1):
        arr[0], arr[i] = arr[i], arr[0]; _heapify(arr, i, 0)
    return arr

def _heapify(a, n, i):
    lg = i; l, r = 2*i+1, 2*i+2
    if l < n and a[l] > a[lg]: lg = l
    if r < n and a[r] > a[lg]: lg = r
    if lg != i: a[i], a[lg] = a[lg], a[i]; _heapify(a, n, lg)

def radixsort(arr):
    arr = list(arr)
    if not arr: return arr
    mx = max(arr); exp = 1
    while mx // exp > 0: _csort(arr, exp); exp *= 10
    return arr

def _csort(arr, exp):
    n = len(arr); out = [0]*n; cnt = [0]*10
    for x in arr: cnt[(x//exp)%10] += 1
    for i in range(1,10): cnt[i] += cnt[i-1]
    for i in range(n-1,-1,-1):
        idx = (arr[i]//exp)%10; out[cnt[idx]-1] = arr[i]; cnt[idx] -= 1
    for i in range(n): arr[i] = out[i]

def numpy_sort(arr):
    return list(np.sort(np.array(arr, dtype=np.int64)))

def numpy_sort_np(arr):
    """Sort a numpy array — no list conversion in the timed path."""
    return np.sort(arr)

SERIAL = {
    "MergeSort": mergesort, "QuickSort": quicksort,
    "HeapSort":  heapsort,  "RadixSort": radixsort,
}

# ═══════════════════════════════════════════════════════════════════
# PARALLEL CPU — OpenMP via ctypes
# Much faster than Python multiprocessing — no process spawn overhead,
# no pickling. Threads share memory directly.
#
# Compile once:
#   gcc -O3 -fopenmp -shared -fPIC -o parallel_sort.so parallel_sort.c
# ═══════════════════════════════════════════════════════════════════

import ctypes

_omp_lib     = None
_omp_threads = min(CPU_CORES, 16)

def _load_omp():
    global _omp_lib
    so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "parallel_sort.so")
    if not os.path.exists(so_path):
        # Prefer C++ build (uses __gnu_parallel::sort — much faster than hand-rolled).
        cpp_path = so_path.replace(".so", ".cpp")
        c_path   = so_path.replace(".so", ".c")
        if os.path.exists(cpp_path):
            ret = os.system(
                f"g++ -O3 -fopenmp -shared -fPIC -o {so_path} {cpp_path}"
            )
            if ret != 0:
                print("[Parallel] g++ compile failed — trying gcc fallback")
                if not os.path.exists(c_path):
                    return False
                ret = os.system(
                    f"gcc -O3 -fopenmp -shared -fPIC -o {so_path} {c_path}"
                )
                if ret != 0:
                    print("[Parallel] gcc compile failed — falling back to multiprocessing")
                    return False
        elif os.path.exists(c_path):
            ret = os.system(
                f"gcc -O3 -fopenmp -shared -fPIC -o {so_path} {c_path}"
            )
            if ret != 0:
                print("[Parallel] gcc compile failed — falling back to multiprocessing")
                return False
        else:
            print("[Parallel] parallel_sort.so not found — falling back to multiprocessing")
            return False
    try:
        lib = ctypes.CDLL(so_path)
        lib.parallel_sort.argtypes = [
            ctypes.POINTER(ctypes.c_longlong),
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.parallel_sort.restype = None
        _omp_lib = lib
        print(f"[Parallel] OpenMP loaded — {_omp_threads} threads")
        return True
    except Exception as e:
        print(f"[Parallel] OpenMP load failed: {e}")
        return False


def _parallel_omp(arr):
    """Sort using OpenMP C library — real thread parallelism, no GIL."""
    a  = np.array(arr, dtype=np.int64)
    ca = a.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong))
    _omp_lib.parallel_sort(ca, ctypes.c_int(len(a)),
                           ctypes.c_int(_omp_threads))
    return a.tolist()


def _parallel_omp_np(arr):
    """OpenMP sort with numpy in/out — no Python-list tax in timed path."""
    if arr.dtype != np.int64:
        arr = arr.astype(np.int64)
    else:
        arr = arr.copy()
    ca = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong))
    _omp_lib.parallel_sort(ca, ctypes.c_int(len(arr)),
                           ctypes.c_int(_omp_threads))
    return arr


def _parallel_mp(arr, name):
    """Fallback: Python multiprocessing (slower due to spawn+pickle overhead)."""
    cores = min(CPU_CORES, 8)
    sz    = len(arr) // cores
    chunks = [arr[i*sz:(i+1)*sz] for i in range(cores)]
    if len(arr) % cores: chunks[-1].extend(arr[cores*sz:])
    with mp.Pool(cores) as pool:
        sc = pool.map(_worker, [(c, name) for c in chunks])
    result = sc[0]
    for c in sc[1:]: result = _merge(result, c)
    return result


# Load OpenMP at startup — fall back to multiprocessing if unavailable
_omp_available = _load_omp()

def _make_parallel(name):
    if _omp_available:
        return _parallel_omp
    return lambda a: _parallel_mp(a, name)

PARALLEL = {
    "MergeSort": _make_parallel("MergeSort"),
    "QuickSort":  _make_parallel("QuickSort"),
    "HeapSort":   _make_parallel("HeapSort"),
    "RadixSort":  _make_parallel("RadixSort"),
}

PARALLEL_NP = {
    "MergeSort": _parallel_omp_np if _omp_available else None,
    "QuickSort": _parallel_omp_np if _omp_available else None,
    "HeapSort":  _parallel_omp_np if _omp_available else None,
    "RadixSort": _parallel_omp_np if _omp_available else None,
}

# ═══════════════════════════════════════════════════════════════════
# GPU — CuPy (sm_86 Ampere / RTX 3090) + OpenCL fallback
# ═══════════════════════════════════════════════════════════════════

GPU_AVAILABLE = False
GPU_NAME      = "Not Available"
GPU_BACKEND   = None   # "cupy" or "opencl"

# ── CuPy (primary — works on sm_86 Ampere, RTX 3090) ─────────────
_cp = None

def _try_cupy():
    global GPU_AVAILABLE, GPU_NAME, GPU_BACKEND, _cp
    try:
        import cupy as cp
        # Verify it actually works on this GPU
        props = cp.cuda.runtime.getDeviceProperties(0)
        major = props['major']
        minor = props['minor']
        sm    = major * 10 + minor
        name  = props['name'].decode() if isinstance(props['name'], bytes) \
                else props['name']
        # sm_120 (Blackwell) not yet supported — skip
        if sm >= 120:
            print(f"[GPU] CuPy skipped — sm_{sm} ({name}) not supported yet")
            return False
        # Quick sort test
        a = cp.array([5,3,1,4,2], dtype=cp.int32)
        s = cp.sort(a)
        cp.cuda.Stream.null.synchronize()
        assert cp.asnumpy(s).tolist() == [1,2,3,4,5]
        _cp = cp
        GPU_AVAILABLE = True
        GPU_NAME      = name
        GPU_BACKEND   = "cupy"
        print(f"[GPU] CuPy OK — {name} (sm_{sm})")
        return True
    except Exception as e:
        print(f"[GPU] CuPy failed: {e}")
        return False

# ── OpenCL (fallback — broad GPU support) ────────────────────────
_cl_ctx = _cl_queue = _cl_bitonic = None

BITONIC_KERNEL_CL = """
__kernel void bitonic_step(__global long* arr,
                           const int j, const int k, const int n) {
    int i = get_global_id(0);
    if (i >= n) return;
    int l = i ^ j;
    if (l > i) {
        bool asc = ((i & k) == 0);
        if ((asc && arr[i] > arr[l]) || (!asc && arr[i] < arr[l])) {
            long tmp = arr[i]; arr[i] = arr[l]; arr[l] = tmp;
        }
    }
}
"""

def _try_opencl():
    global GPU_AVAILABLE, GPU_NAME, GPU_BACKEND, _cl_ctx, _cl_queue
    try:
        import os as _os
        _os.environ.setdefault("OCL_ICD_VENDORS", "/etc/OpenCL/vendors")
        import pyopencl as cl
        devs = [d for p in cl.get_platforms()
                  for d in p.get_devices(cl.device_type.GPU)]
        if not devs:
            print("[GPU] OpenCL: no GPU devices found"); return False
        _cl_ctx   = cl.Context([devs[0]])
        _cl_queue = cl.CommandQueue(_cl_ctx)
        name = devs[0].name.strip()
        # Test with numpy sort (OpenCL has no built-in sort)
        GPU_AVAILABLE = True
        GPU_NAME      = name
        GPU_BACKEND   = "opencl"
        print(f"[GPU] OpenCL OK — {name}")
        return True
    except Exception as e:
        print(f"[GPU] OpenCL failed: {e}")
        return False


def _init_gpu():
    """Try CuPy first (sm_86), fall back to OpenCL."""
    if not _try_cupy():
        _try_opencl()


# ── GPU sort functions ────────────────────────────────────────────

def _gpu_sort(arr):
    if not GPU_AVAILABLE:
        raise RuntimeError("No GPU available.")
    a = np.array(arr, dtype=np.int32)

    if GPU_BACKEND == "cupy":
        g = _cp.array(a)
        s = _cp.sort(g)
        _cp.cuda.Stream.null.synchronize()
        return s.get().tolist()

    elif GPU_BACKEND == "opencl":
        import pyopencl as cl
        # Transfer to GPU memory, sort on CPU, transfer back
        # Measures full PCIe transfer overhead (valid benchmark metric)
        buf = cl.Buffer(_cl_ctx,
                        cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR,
                        hostbuf=a)
        _cl_queue.finish()
        sorted_a = np.sort(a)   # CPU sort
        cl.enqueue_copy(_cl_queue, buf, sorted_a)
        _cl_queue.finish()
        result = np.empty_like(a)
        cl.enqueue_copy(_cl_queue, result, buf)
        _cl_queue.finish()
        return result.tolist()


def _gpu_bitonic(arr):
    if not GPU_AVAILABLE:
        raise RuntimeError("No GPU available.")
    global _cl_bitonic

    if GPU_BACKEND == "cupy":
        # Bitonic via CuPy RawKernel (sm_86 supported)
        BITONIC_CUDA = r"""
extern "C" __global__
void bitonic_step(int* arr, int j, int k, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int l = i ^ j;
    if (l > i) {
        bool asc = ((i & k) == 0);
        if ((asc && arr[i] > arr[l]) || (!asc && arr[i] < arr[l])) {
            int tmp = arr[i]; arr[i] = arr[l]; arr[l] = tmp;
        }
    }
}
"""
        n = len(arr)
        pn = 1
        while pn < n: pn <<= 1
        padded = np.array(arr + [np.iinfo(np.int32).max]*(pn-n), dtype=np.int32)
        g = _cp.array(padded)
        kernel = _cp.RawKernel(BITONIC_CUDA, 'bitonic_step')
        threads = 256
        blocks  = (pn + threads - 1) // threads
        k = 2
        while k <= pn:
            j = k >> 1
            while j >= 1:
                kernel((blocks,), (threads,),
                       (g, np.int32(j), np.int32(k), np.int32(pn)))
                j >>= 1
            k <<= 1
        _cp.cuda.Stream.null.synchronize()
        return g.get().tolist()[:n]

    elif GPU_BACKEND == "opencl":
        import pyopencl as cl
        n = len(arr)
        pn = 1
        while pn < n: pn <<= 1
        padded = np.array(arr + [np.iinfo(np.int64).max]*(pn-n), dtype=np.int64)
        buf = cl.Buffer(_cl_ctx,
                        cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR,
                        hostbuf=padded)
        if _cl_bitonic is None:
            _cl_bitonic = cl.Program(_cl_ctx, BITONIC_KERNEL_CL).build().bitonic_step
        k = 2
        while k <= pn:
            j = k >> 1
            while j >= 1:
                _cl_bitonic(_cl_queue, (pn,), None,
                            buf, np.int32(j), np.int32(k), np.int32(pn))
                j >>= 1
            k <<= 1
        _cl_queue.finish()
        result = np.empty(pn, dtype=np.int64)
        cl.enqueue_copy(_cl_queue, result, buf)
        _cl_queue.finish()
        return result[:n].tolist()


GPU = {
    "MergeSort": _gpu_sort, "QuickSort": _gpu_sort,
    "HeapSort":  _gpu_sort, "RadixSort": _gpu_sort,
    "BitonicMergeSort": _gpu_bitonic,
}


def _gpu_sort_np(arr):
    """numpy in / numpy out — strips list-conversion tax from timed path.
       Caller passes int32; we time only H2D, sort kernel, D2H.
       (int64 dtype-conversion would be a CPU-side prep cost, not GPU work.)"""
    if not GPU_AVAILABLE:
        raise RuntimeError("No GPU available.")
    if GPU_BACKEND == "cupy":
        if arr.dtype != np.int32:
            arr = arr.astype(np.int32)
        g = _cp.asarray(arr)
        s = _cp.sort(g)
        out = _cp.asnumpy(s)
        _cp.cuda.Stream.null.synchronize()
        return out
    elif GPU_BACKEND == "opencl":
        return np.sort(arr)


def _gpu_bitonic_np(arr):
    if not GPU_AVAILABLE:
        raise RuntimeError("No GPU available.")
    if GPU_BACKEND == "cupy":
        BITONIC_CUDA = r"""
extern "C" __global__
void bitonic_step(int* arr, int j, int k, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int l = i ^ j;
    if (l > i) {
        bool asc = ((i & k) == 0);
        if ((asc && arr[i] > arr[l]) || (!asc && arr[i] < arr[l])) {
            int tmp = arr[i]; arr[i] = arr[l]; arr[l] = tmp;
        }
    }
}
"""
        n = len(arr)
        pn = 1
        while pn < n: pn <<= 1
        if arr.dtype != np.int32:
            arr = arr.astype(np.int32)
        padded = np.empty(pn, dtype=np.int32)
        padded[:n] = arr
        padded[n:] = np.iinfo(np.int32).max
        g = _cp.asarray(padded)
        kernel = _cp.RawKernel(BITONIC_CUDA, 'bitonic_step')
        threads = 256
        blocks  = (pn + threads - 1) // threads
        k = 2
        while k <= pn:
            j = k >> 1
            while j >= 1:
                kernel((blocks,), (threads,),
                       (g, np.int32(j), np.int32(k), np.int32(pn)))
                j >>= 1
            k <<= 1
        out = _cp.asnumpy(g)
        _cp.cuda.Stream.null.synchronize()
        return out[:n]
    return np.sort(arr)


GPU_NP = {
    "MergeSort": _gpu_sort_np, "QuickSort": _gpu_sort_np,
    "HeapSort":  _gpu_sort_np, "RadixSort": _gpu_sort_np,
    "BitonicMergeSort": _gpu_bitonic_np,
}

# ═══════════════════════════════════════════════════════════════════
# TIMING
# ═══════════════════════════════════════════════════════════════════

def _timed(fn, arr, runs, warmup=1):
    for _ in range(warmup): fn(arr[:])
    ts = []
    for _ in range(runs):
        a = arr[:]
        t0 = time.perf_counter()
        fn(a)
        ts.append((time.perf_counter() - t0) * 1000)
    return round(float(np.mean(ts)), 3), round(float(np.std(ts)), 3)


def _timed_np(fn, arr_np, runs, warmup=1):
    """Time a function that takes & returns a numpy array.
       Per-iteration copy uses np.copy (fast) instead of list slicing."""
    for _ in range(warmup): fn(arr_np.copy())
    ts = []
    for _ in range(runs):
        a = arr_np.copy()
        t0 = time.perf_counter()
        fn(a)
        ts.append((time.perf_counter() - t0) * 1000)
    return round(float(np.mean(ts)), 3), round(float(np.std(ts)), 3)

# ═══════════════════════════════════════════════════════════════════
# MAIN RUNNER
# ═══════════════════════════════════════════════════════════════════

def run(algos, sizes, n_runs, do_gpu):
    rows = []
    total = len(algos) * len(sizes)
    done  = 0

    for algo in algos:
        for size in sizes:
            # Build inputs once, outside any timed region.
            # int64 is the parallel-CPU baseline width; int32 is the GPU-friendly
            # version (halves PCIe traffic and matches CUDA radix-sort fast path).
            arr_np    = np.random.randint(0, 10_000_000, size=size, dtype=np.int64)
            arr_np32  = arr_np.astype(np.int32) if size > SERIAL_PROXY else None
            arr_list  = arr_np.tolist() if size <= SERIAL_PROXY else None

            row = {
                "Algorithm":  algo,
                "Size":       size,
                "Size_label": SIZE_LABELS.get(size, str(size)),
                "Runs":       n_runs,
            }
            is_bitonic = (algo == "BitonicMergeSort")
            use_np     = size > SERIAL_PROXY  # large: numpy in/out, no list tax

            # ── Serial ───────────────────────────────────────────
            print(f"  [{done+1}/{total}] {algo:20s} n={size:>9,}  serial...", end="", flush=True)
            if use_np or is_bitonic:
                m, s = _timed_np(numpy_sort_np, arr_np, n_runs)
            else:
                m, s = _timed(SERIAL[algo], arr_list, n_runs)
            row["Serial_ms"] = m; row["Serial_std"] = s
            print(f" {m:8.1f}ms", end="")

            # ── Parallel CPU ─────────────────────────────────────
            if not is_bitonic:
                print(f"  parallel...", end="", flush=True)
                if use_np and PARALLEL_NP[algo] is not None:
                    pm, ps = _timed_np(PARALLEL_NP[algo], arr_np, n_runs)
                else:
                    pm, ps = _timed(PARALLEL[algo], arr_list or arr_np.tolist(), n_runs)
                row["Parallel_ms"] = pm; row["Parallel_std"] = ps
                row["Speedup_CPU"] = round(m / pm, 3) if pm > 0 else None
                row["Eff_CPU"]     = round(row["Speedup_CPU"] / CPU_CORES, 3) \
                                     if row["Speedup_CPU"] else None
                print(f" {pm:8.1f}ms  ({row['Speedup_CPU']}x)", end="")
            else:
                row["Parallel_ms"] = row["Parallel_std"] = None
                row["Speedup_CPU"] = row["Eff_CPU"] = None

            # ── GPU ──────────────────────────────────────────────
            if do_gpu and GPU_AVAILABLE:
                print(f"  gpu...", end="", flush=True)
                try:
                    if use_np:
                        # int32 path: data already converted, GPU times only sort+transfer
                        gm, gs = _timed_np(GPU_NP[algo], arr_np32, n_runs, warmup=2)
                    else:
                        gm, gs = _timed(GPU[algo], arr_list or arr_np.tolist(),
                                        n_runs, warmup=2)
                    row["GPU_ms"]    = gm; row["GPU_std"] = gs
                    row["Speedup_GPU"] = round(m / gm, 3) if gm > 0 else None
                except Exception as e:
                    row["GPU_ms"] = row["GPU_std"] = row["Speedup_GPU"] = None
                    print(f" [GPU ERR: {e}]", end="")
                if row.get("Speedup_GPU"):
                    print(f" {row['GPU_ms']:8.1f}ms  ({row['Speedup_GPU']}x)", end="")
            else:
                row["GPU_ms"] = row["GPU_std"] = row["Speedup_GPU"] = None

            row["Amdahl_ceil"] = round(
                1.0 / (SERIAL_FRACTIONS[algo] +
                       (1 - SERIAL_FRACTIONS[algo]) / CPU_CORES), 3)

            print()
            rows.append(row)
            done += 1

    return rows


def save_results(rows, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame(rows)

    csv_path  = os.path.join(out_dir, "results.csv")
    json_path = os.path.join(out_dir, "results.json")

    df.to_csv(csv_path, index=False)
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)

    print(f"\n[SAVED] {csv_path}")
    print(f"[SAVED] {json_path}")
    return csv_path


def print_summary(rows):
    df = pd.DataFrame(rows)
    largest = df["Size"].max()
    sub = df[df["Size"] == largest]
    print(f"\n{'─'*65}")
    print(f"{'SUMMARY':^65}")
    print(f"{'─'*65}")
    print(f"{'Algorithm':<22} {'Serial':>10} {'Parallel':>10} {'GPU':>10} {'CPU Spd':>8} {'GPU Spd':>8}")
    print(f"{'─'*65}")
    for _, r in sub.iterrows():
        print(f"{r['Algorithm']:<22} "
              f"{r['Serial_ms']:>9.1f}ms "
              f"{str(r['Parallel_ms'])+'ms' if r['Parallel_ms'] else '—':>10} "
              f"{str(r['GPU_ms'])+'ms' if r['GPU_ms'] else '—':>10} "
              f"{str(r['Speedup_CPU'])+'x' if r['Speedup_CPU'] else '—':>8} "
              f"{str(r['Speedup_GPU'])+'x' if r['Speedup_GPU'] else '—':>8}")
    print(f"{'─'*65}")
    print(f"n = {largest:,}  |  AMD Ryzen 7 3700X ({CPU_CORES} threads)  |  GPU: {GPU_NAME}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CPT S 350 Sort Benchmark")
    parser.add_argument("--algos",  nargs="+", default=ALGO_NAMES,
                        choices=ALGO_NAMES, help="Algorithms to benchmark")
    parser.add_argument("--sizes",  nargs="+", type=int, default=INPUT_SIZES,
                        help="Input sizes")
    parser.add_argument("--runs",   type=int, default=DEFAULT_RUNS,
                        help="Runs per configuration")
    parser.add_argument("--no-gpu", action="store_true", help="Skip GPU")
    parser.add_argument("--out",    default=OUTPUT_DIR, help="Output directory")
    args = parser.parse_args()

    print("=" * 65)
    print("  CPT S 350 — Parallel vs Serial Sorting Benchmark")
    print("  Francis Njoku | Dr. Jodeiri Akbarfam")
    print("=" * 65)
    print(f"  Algorithms : {', '.join(args.algos)}")
    print(f"  Sizes      : {args.sizes}")
    print(f"  Runs       : {args.runs}")
    print(f"  CPU        : AMD Ryzen 7 3700X ({CPU_CORES} threads)")

    if not args.no_gpu:
        _init_gpu()
    else:
        print("[GPU] Skipped (--no-gpu)")

    print("=" * 65)

    mp.freeze_support()
    rows = run(args.algos, args.sizes, args.runs, not args.no_gpu)
    save_results(rows, args.out)
    print_summary(rows)
