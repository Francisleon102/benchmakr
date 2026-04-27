"""
visualizer.py
Real-time sorting algorithm visualizer.
CPT S 350 — Francis Njoku | Dr. Jodeiri Akbarfam

Each algorithm yields (array_state, highlight_indices, color_code) after
every comparison/swap so the animation can show the sort in progress.

Usage:
    python visualizer.py
"""

import sys, os, time, csv
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QLabel, QPushButton, QSlider, QComboBox, QGroupBox, QFrame,
    QSizePolicy
)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# ── Benchmark data ───────────────────────────────────────────────
# Visualizer name → benchmark CSV name.
ALGO_CSV_NAME = {
    "Merge Sort":   "MergeSort",
    "Quick Sort":   "QuickSort",
    "Heap Sort":    "HeapSort",
    "Radix Sort":   "RadixSort",
    "Bitonic Sort": "BitonicMergeSort",
}

# Visualization is capped at this many bars regardless of selected
# benchmark size — 1M / 5M just can't be drawn as bars, so we render
# a 100-element representative sample and report the real timings
# from the benchmark below the chart.
VIS_BARS_MAX = 100

def _size_label(n):
    if n < 1_000:        return str(n)
    if n < 1_000_000:    return f"{n//1000}K"
    return f"{n//1_000_000}M"

def load_benchmark_csv():
    """results/results.csv → {(algo_name, size): {Serial_ms, Parallel_ms, GPU_ms,
    Speedup_CPU, Speedup_GPU}}. Returns ({}, []) if the file is missing."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "results", "results.csv")
    data, sizes = {}, set()
    if not os.path.exists(path):
        return data, []
    try:
        with open(path) as f:
            for row in csv.DictReader(f):
                algo = row["Algorithm"]
                size = int(row["Size"])
                sizes.add(size)
                def _f(k):
                    v = row.get(k, "")
                    try: return float(v) if v not in ("", None) else None
                    except ValueError: return None
                data[(algo, size)] = {
                    "Serial_ms":    _f("Serial_ms"),
                    "Parallel_ms":  _f("Parallel_ms"),
                    "GPU_ms":       _f("GPU_ms"),
                    "Speedup_CPU":  _f("Speedup_CPU"),
                    "Speedup_GPU":  _f("Speedup_GPU"),
                }
    except Exception as e:
        print(f"[visualizer] failed to load results.csv: {e}")
    return data, sorted(sizes)

BENCH_DATA, BENCH_SIZES = load_benchmark_csv()

# ── Theme ─────────────────────────────────────────────────────────
DARK_BG  = "#0d1117"; PANEL_BG = "#161b22"; BORDER = "#30363d"
ACCENT   = "#58a6ff"; GREEN    = "#3fb950"; RED    = "#f85149"
ORANGE   = "#d29922"; PURPLE   = "#bc8cff"
TEXT     = "#e6edf3"; SUBTEXT  = "#8b949e"

# Bar colors
C_DEFAULT  = "#378ADD"   # unsorted bar
C_COMPARE  = "#d29922"   # bars being compared (orange)
C_SWAP     = "#f85149"   # bars being swapped (red)
C_SORTED   = "#3fb950"   # confirmed sorted (green)
C_PIVOT    = "#bc8cff"   # pivot element (purple)

QSS = f"""
QMainWindow,QWidget{{background:{DARK_BG};color:{TEXT};font-family:'Consolas',monospace;}}
QGroupBox{{border:1px solid {BORDER};border-radius:6px;margin-top:10px;
           padding-top:8px;color:{ACCENT};font-weight:bold;}}
QGroupBox::title{{subcontrol-origin:margin;left:10px;padding:0 4px;}}
QPushButton{{background:{ACCENT};color:#0d1117;border:none;border-radius:5px;
             padding:8px 16px;font-weight:bold;font-size:12px;}}
QPushButton:hover{{background:#79c0ff;}}
QPushButton:disabled{{background:{BORDER};color:{SUBTEXT};}}
QPushButton#danger{{background:{RED};color:white;}}
QPushButton#green{{background:{GREEN};color:#0d1117;}}
QPushButton#neutral{{background:{BORDER};color:{TEXT};}}
QPushButton#neutral:hover{{background:#444c56;}}
QLabel{{color:{TEXT};}}
QSlider::groove:horizontal{{height:4px;background:{BORDER};border-radius:2px;}}
QSlider::handle:horizontal{{width:14px;height:14px;margin:-5px 0;
    background:{ACCENT};border-radius:7px;}}
QSlider::sub-page:horizontal{{background:{ACCENT};border-radius:2px;}}
QComboBox{{background:{PANEL_BG};color:{TEXT};border:1px solid {BORDER};
           border-radius:4px;padding:4px 10px;}}
QComboBox::drop-down{{border:none;}}
QComboBox QAbstractItemView{{background:{PANEL_BG};color:{TEXT};
    border:1px solid {BORDER};selection-background-color:{ACCENT};}}
"""

# ═══════════════════════════════════════════════════════════════════
# GENERATOR-BASED SORTING ALGORITHMS
# Each yields: (array_copy, [highlight_indices], state)
# state: "compare" | "swap" | "pivot" | "sorted"
# ═══════════════════════════════════════════════════════════════════

def bubble_sort_gen(arr):
    a = arr[:]
    n = len(a)
    for i in range(n):
        for j in range(n - i - 1):
            yield a[:], [j, j+1], "compare"
            if a[j] > a[j+1]:
                a[j], a[j+1] = a[j+1], a[j]
                yield a[:], [j, j+1], "swap"
        yield a[:], [n-i-1], "sorted"
    yield a[:], list(range(n)), "sorted"


def selection_sort_gen(arr):
    a = arr[:]
    n = len(a)
    for i in range(n):
        min_idx = i
        for j in range(i+1, n):
            yield a[:], [min_idx, j], "compare"
            if a[j] < a[min_idx]:
                min_idx = j
        if min_idx != i:
            a[i], a[min_idx] = a[min_idx], a[i]
            yield a[:], [i, min_idx], "swap"
        yield a[:], [i], "sorted"
    yield a[:], list(range(n)), "sorted"


def insertion_sort_gen(arr):
    a = arr[:]
    n = len(a)
    yield a[:], [0], "sorted"
    for i in range(1, n):
        key = a[i]
        j = i - 1
        yield a[:], [i], "compare"
        while j >= 0 and a[j] > key:
            yield a[:], [j, j+1], "compare"
            a[j+1] = a[j]
            yield a[:], [j, j+1], "swap"
            j -= 1
        a[j+1] = key
        yield a[:], [j+1], "sorted"
    yield a[:], list(range(n)), "sorted"


def merge_sort_gen(arr):
    a = arr[:]
    yield from _merge_gen(a, 0, len(a) - 1)
    yield a[:], list(range(len(a))), "sorted"

def _merge_gen(a, lo, hi):
    if lo >= hi: return
    mid = (lo + hi) // 2
    yield from _merge_gen(a, lo, mid)
    yield from _merge_gen(a, mid+1, hi)
    yield from _do_merge(a, lo, mid, hi)

def _do_merge(a, lo, mid, hi):
    left  = a[lo:mid+1]
    right = a[mid+1:hi+1]
    i = j = 0; k = lo
    while i < len(left) and j < len(right):
        yield a[:], [lo+i, mid+1+j], "compare"
        if left[i] <= right[j]:
            a[k] = left[i]; i += 1
        else:
            a[k] = right[j]; j += 1
        yield a[:], [k], "swap"
        k += 1
    while i < len(left):
        a[k] = left[i]; i += 1; k += 1
        yield a[:], [k-1], "swap"
    while j < len(right):
        a[k] = right[j]; j += 1; k += 1
        yield a[:], [k-1], "swap"


def quick_sort_gen(arr):
    a = arr[:]
    yield from _quick_gen(a, 0, len(a) - 1)
    yield a[:], list(range(len(a))), "sorted"

def _quick_gen(a, lo, hi):
    if lo >= hi: return
    pivot = a[hi]
    yield a[:], [hi], "pivot"
    i = lo - 1
    for j in range(lo, hi):
        yield a[:], [j, hi], "compare"
        if a[j] <= pivot:
            i += 1
            a[i], a[j] = a[j], a[i]
            if i != j: yield a[:], [i, j], "swap"
    a[i+1], a[hi] = a[hi], a[i+1]
    yield a[:], [i+1], "sorted"
    p = i + 1
    yield from _quick_gen(a, lo, p-1)
    yield from _quick_gen(a, p+1, hi)


def heap_sort_gen(arr):
    a = arr[:]
    n = len(a)
    for i in range(n//2 - 1, -1, -1):
        yield from _heapify_gen(a, n, i)
    for i in range(n-1, 0, -1):
        a[0], a[i] = a[i], a[0]
        yield a[:], [0, i], "swap"
        yield a[:], [i], "sorted"
        yield from _heapify_gen(a, i, 0)
    yield a[:], list(range(n)), "sorted"

def _heapify_gen(a, n, i):
    largest = i; l = 2*i+1; r = 2*i+2
    if l < n:
        yield a[:], [i, l], "compare"
        if a[l] > a[largest]: largest = l
    if r < n:
        yield a[:], [i, r], "compare"
        if a[r] > a[largest]: largest = r
    if largest != i:
        a[i], a[largest] = a[largest], a[i]
        yield a[:], [i, largest], "swap"
        yield from _heapify_gen(a, n, largest)


def radix_sort_gen(arr):
    a = arr[:]
    if not a:
        return
    max_val = max(a); exp = 1
    while max_val // exp > 0:
        yield from _radix_pass_gen(a, exp)
        exp *= 10
    yield a[:], list(range(len(a))), "sorted"

def _radix_pass_gen(a, exp):
    n = len(a); out = [0]*n; cnt = [0]*10
    for x in a: cnt[(x//exp)%10] += 1
    for i in range(1,10): cnt[i] += cnt[i-1]
    for i in range(n-1,-1,-1):
        idx = (a[i]//exp)%10
        out[cnt[idx]-1] = a[i]; cnt[idx] -= 1
        yield a[:], [i], "compare"
    for i in range(n):
        a[i] = out[i]
        yield a[:], [i], "swap"


ALGORITHMS = {
    "Merge Sort":   merge_sort_gen,
    "Quick Sort":   quick_sort_gen,
    "Radix Sort":   radix_sort_gen,
    "Heap Sort":    heap_sort_gen,
}

# ═══════════════════════════════════════════════════════════════════
# GPU-PARALLEL GENERATORS
# These simulate how the GPU executes the algorithm — all independent
# operations in a stage fire simultaneously (shown as one bulk highlight)
# ═══════════════════════════════════════════════════════════════════

def merge_sort_gpu_gen(arr):
    """
    GPU Merge Sort — bottom-up parallel merge.
    Each level: ALL merges fire simultaneously → bulk blue highlight.
    Serial does each merge one at a time (top-down recursion).
    """
    a = arr[:]
    n = len(a)
    width = 1
    while width < n:
        pairs = []
        lo = 0
        while lo < n:
            mid = min(lo + width - 1, n - 1)
            hi  = min(lo + 2*width - 1, n - 1)
            if mid < hi: pairs.append((lo, mid, hi))
            lo += 2 * width

        all_active = []
        for (lo, mid, hi) in pairs:
            all_active.extend(range(lo, hi+1))
        yield a[:], all_active, "compare"   # ALL regions light up at once

        for (lo, mid, hi) in pairs:
            left  = a[lo:mid+1]
            right = a[mid+1:hi+1]
            i = j = 0; k = lo
            while i < len(left) and j < len(right):
                if left[i] <= right[j]: a[k] = left[i]; i += 1
                else:                   a[k] = right[j]; j += 1
                k += 1
            while i < len(left):  a[k] = left[i];  i += 1; k += 1
            while j < len(right): a[k] = right[j]; j += 1; k += 1

        yield a[:], all_active, "swap"
        width *= 2

    yield a[:], list(range(n)), "sorted"


def bitonic_sort_gpu_gen(arr):
    """
    Bitonic Sort — GPU native.
    Every comparison in a stage is independent — ALL fire simultaneously.
    One kernel launch per stage = one bulk highlight per stage.
    """
    a = arr[:]
    n = len(a)
    pn = 1
    while pn < n: pn <<= 1
    pad = max(a) + 1
    a_pad = a + [pad] * (pn - n)

    k = 2
    while k <= pn:
        j = k >> 1
        while j >= 1:
            pairs = [(i, i^j, (i&k)==0)
                     for i in range(pn) if (i^j) > i]
            visible = list(set(
                idx for (i, l, _) in pairs
                for idx in (i, l) if i < n or l < n
                if idx < n
            ))
            yield a_pad[:n], visible, "compare"   # entire stage at once

            for (i, l, asc) in pairs:
                if (asc and a_pad[i] > a_pad[l]) or (not asc and a_pad[i] < a_pad[l]):
                    a_pad[i], a_pad[l] = a_pad[l], a_pad[i]

            yield a_pad[:n], visible, "swap"
            j >>= 1
        k <<= 1

    yield a_pad[:n], list(range(n)), "sorted"


def radix_sort_gpu_gen(arr):
    """
    Radix Sort — GPU parallel digit pass.
    Each digit pass: ALL elements bucketed simultaneously.
    Serial processes one element at a time per pass.
    GPU: n threads each read their digit and write to output in parallel.
    """
    a = arr[:]
    if not a: return
    mx = max(a); exp = 1

    while mx // exp > 0:
        n = len(a)
        # Show ALL elements being read for this digit simultaneously
        yield a[:], list(range(n)), "compare"   # all threads read digit at once

        # counting sort pass
        out = [0]*n; cnt = [0]*10
        for x in a: cnt[(x//exp)%10] += 1
        for i in range(1, 10): cnt[i] += cnt[i-1]
        for i in range(n-1, -1, -1):
            idx = (a[i]//exp)%10; out[cnt[idx]-1] = a[i]; cnt[idx] -= 1
        for i in range(n): a[i] = out[i]

        # Show ALL elements written simultaneously
        yield a[:], list(range(n)), "swap"
        exp *= 10

    yield a[:], list(range(n)), "sorted"


def quick_sort_gpu_gen(arr):
    """
    Quick Sort — parallel partition.
    After pivot selection each sub-array at a level sorts independently.
    GPU: multiple partitions at the same recursion depth run in parallel.
    Serial: each partition runs sequentially.
    """
    a = arr[:]
    n = len(a)

    # Iterative level-by-level parallel quicksort simulation
    # At each depth level, all active segments partition simultaneously
    segments = [(0, n - 1)]

    while segments:
        next_segments = []
        all_pivots = []
        all_active = []

        for (lo, hi) in segments:
            if lo >= hi:
                continue
            # All segments at this depth pick pivot simultaneously
            pivot_idx = hi
            all_pivots.append(pivot_idx)
            all_active.extend(range(lo, hi+1))

        if all_active:
            yield a[:], all_pivots, "pivot"     # all pivots selected at once
            yield a[:], all_active, "compare"   # all partitions active at once

        for (lo, hi) in segments:
            if lo >= hi:
                if lo == hi: pass  # single element, already sorted
                continue
            # Partition this segment
            pivot = a[hi]; i = lo - 1
            for j in range(lo, hi):
                if a[j] <= pivot:
                    i += 1
                    a[i], a[j] = a[j], a[i]
            a[i+1], a[hi] = a[hi], a[i+1]
            p = i + 1
            next_segments.append((lo, p-1))
            next_segments.append((p+1, hi))

        if all_active:
            yield a[:], all_active, "swap"

        segments = next_segments

    yield a[:], list(range(n)), "sorted"


GPU_ALGORITHMS = {
    "Merge Sort":   merge_sort_gpu_gen,
    "Quick Sort":   quick_sort_gpu_gen,
    "Radix Sort":   radix_sort_gpu_gen,
    "Bitonic Sort": bitonic_sort_gpu_gen,
    # Heap is sequential on GPU; benchmark.py uses cp.sort (Thrust radix)
    # for it. Mirror that here so the dual-canvas timing matches the
    # numbers in results.csv. Title makes the substitution explicit.
    "Heap Sort":    radix_sort_gpu_gen,
}

# Add Bitonic now that it's defined
ALGORITHMS["Bitonic Sort"] = bitonic_sort_gpu_gen

# All 5 algorithms support a CPU-vs-GPU view. Heap's GPU side runs the
# same kernel benchmark.py measures (cp.sort = Thrust radix) — labeled as such.
GPU_COMPARE_ALGOS = {"Merge Sort", "Quick Sort", "Radix Sort", "Bitonic Sort",
                     "Heap Sort"}

# ═══════════════════════════════════════════════════════════════════
# VISUALIZER CANVAS
# ═══════════════════════════════════════════════════════════════════

class VisualizerCanvas(FigureCanvas):
    def __init__(self):
        self.fig = Figure(figsize=(11, 6), facecolor=DARK_BG)
        super().__init__(self.fig)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.ax = self.fig.add_subplot(111)
        self._setup_ax()
        self.bars = None

    def _setup_ax(self):
        self.ax.set_facecolor(PANEL_BG)
        self.ax.tick_params(colors=SUBTEXT, labelsize=0)
        self.ax.set_yticks([])
        for sp in self.ax.spines.values(): sp.set_color(BORDER)
        self.ax.set_xlim(-0.5, 99.5)
        self.ax.set_ylim(0, 105)

    def init_bars(self, arr):
        self.ax.clear(); self._setup_ax()
        n = len(arr)
        self.ax.set_xlim(-0.5, n - 0.5)
        self.ax.set_ylim(0, max(arr) * 1.05 + 1)
        colors = [C_DEFAULT] * n
        self.bars = self.ax.bar(range(n), arr, color=colors,
                                width=0.85, align='center')
        self.fig.tight_layout(pad=0.4)
        self.draw()

    def update_bars(self, arr, highlights, state):
        if self.bars is None: return
        color_map = {
            "compare": C_COMPARE,
            "swap":    C_SWAP,
            "pivot":   C_PIVOT,
            "sorted":  C_SORTED,
        }
        hi_color = color_map.get(state, C_COMPARE)

        for i, (bar, val) in enumerate(zip(self.bars, arr)):
            bar.set_height(val)
            if i in highlights:
                bar.set_color(hi_color)
            elif bar.get_facecolor()[1] > 0.55:
                # keep green (sorted) bars green
                bar.set_color(C_SORTED)
            else:
                bar.set_color(C_DEFAULT)

        self.draw_idle()

    def mark_all_sorted(self):
        if self.bars is None: return
        for bar in self.bars: bar.set_color(C_SORTED)
        self.draw()


# ═══════════════════════════════════════════════════════════════════
# DUAL CANVAS — Serial (left) vs GPU-Parallel (right) side by side
# ═══════════════════════════════════════════════════════════════════

C_GPU_ACTIVE = "#58a6ff"   # all parallel threads active (blue burst)

class DualCanvas(FigureCanvas):
    """Two side-by-side bar charts: Serial CPU vs GPU-Parallel."""
    def __init__(self):
        self.fig = Figure(figsize=(13, 5), facecolor=DARK_BG)
        super().__init__(self.fig)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.ax_serial = self.fig.add_subplot(121)
        self.ax_gpu    = self.fig.add_subplot(122)
        self.bars_serial = None
        self.bars_gpu    = None
        self._setup()

    def _setup_ax(self, ax, title, title_color):
        ax.set_facecolor(PANEL_BG)
        ax.tick_params(colors=SUBTEXT, labelsize=0)
        ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_color(BORDER)
        ax.set_title(title, color=title_color, fontsize=12,
                     fontweight='bold', pad=6)

    def _setup(self):
        self._setup_ax(self.ax_serial, "Serial CPU", SUBTEXT)
        self._setup_ax(self.ax_gpu,    "GPU Parallel", C_GPU_ACTIVE)
        self.fig.tight_layout(pad=1.2)
        self.draw()

    def init_bars(self, arr, serial_title="Serial CPU", gpu_title="GPU Parallel"):
        n = len(arr); mx = max(arr) * 1.05 + 1
        for ax, attr, title, tc in [
            (self.ax_serial, "bars_serial", serial_title, SUBTEXT),
            (self.ax_gpu,    "bars_gpu",    gpu_title,    C_GPU_ACTIVE),
        ]:
            ax.clear()
            self._setup_ax(ax, title, tc)
            ax.set_xlim(-0.5, n - 0.5)
            ax.set_ylim(0, mx)
            bars = ax.bar(range(n), arr, color=C_DEFAULT, width=0.85, align='center')
            setattr(self, attr, bars)
        self.fig.tight_layout(pad=1.2)
        self.draw()

    def update_serial(self, arr, highlights, state):
        self._update(self.bars_serial, arr, highlights, state, gpu=False)

    def update_gpu(self, arr, highlights, state):
        self._update(self.bars_gpu, arr, highlights, state, gpu=True)

    def _update(self, bars, arr, highlights, state, gpu=False):
        if bars is None: return
        color_map = {
            "compare": C_GPU_ACTIVE if gpu else C_COMPARE,
            "swap":    C_GPU_ACTIVE if gpu else C_SWAP,
            "pivot":   C_PIVOT,
            "sorted":  C_SORTED,
        }
        hi_color = color_map.get(state, C_COMPARE)
        h_set = set(highlights)
        for i, (bar, val) in enumerate(zip(bars, arr)):
            bar.set_height(val)
            if i in h_set:
                bar.set_color(hi_color)
            elif bar.get_facecolor()[1] > 0.55:
                bar.set_color(C_SORTED)
            else:
                bar.set_color(C_DEFAULT)
        self.draw_idle()

    def mark_all_sorted(self):
        for bars in [self.bars_serial, self.bars_gpu]:
            if bars:
                for bar in bars: bar.set_color(C_SORTED)
        self.draw()

# ═══════════════════════════════════════════════════════════════════
# MAIN WINDOW
# ═══════════════════════════════════════════════════════════════════

class VisualizerWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sorting Visualizer — CPT S 350")
        self.setMinimumSize(1200, 720)
        self.setStyleSheet(QSS)

        self._arr          = []
        self._generator    = None
        self._gpu_gen      = None        # second generator for GPU side
        self._running      = False
        self._done         = False
        self._gpu_done     = False
        self._gpu_mode     = False       # dual canvas mode
        self._steps        = 0
        self._gpu_steps    = 0
        self._swaps        = 0
        self._comps        = 0
        self._t_start      = 0.0

        self._timer = QTimer()
        self._timer.timeout.connect(self._step)

        self._build()
        self._reset()

    def _build(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(10,10,10,10); root.setSpacing(10)

        # ── LEFT CONTROLS ─────────────────────────────────────────
        left = QWidget(); left.setFixedWidth(240)
        left.setStyleSheet(
            f"background:{PANEL_BG};border-radius:8px;border:1px solid {BORDER};"
        )
        lv = QVBoxLayout(left); lv.setContentsMargins(14,14,14,14); lv.setSpacing(10)

        title = QLabel("Sorting Visualizer")
        title.setFont(QFont("Consolas", 13, QFont.Weight.Bold))
        title.setStyleSheet(f"color:{ACCENT};border:none;")
        lv.addWidget(title)
        lv.addWidget(QLabel("CPT S 350 — Francis Njoku"))
        lv.addWidget(self._line())

        # Algorithm
        ag = QGroupBox("Algorithm")
        av = QVBoxLayout(ag)
        self.algo_combo = QComboBox()
        for name in ALGORITHMS: self.algo_combo.addItem(name)
        self.algo_combo.currentTextChanged.connect(self._on_algo_change)
        av.addWidget(self.algo_combo)
        lv.addWidget(ag)

        # GPU Compare toggle — only shown for Merge/Bitonic
        self.gpu_grp = QGroupBox("GPU Compare Mode")
        gv = QVBoxLayout(self.gpu_grp)
        self.gpu_btn = QPushButton("Enable CPU vs GPU")
        self.gpu_btn.setObjectName("neutral")
        self.gpu_btn.clicked.connect(self._toggle_gpu_mode)
        gv.addWidget(self.gpu_btn)
        self.gpu_info = QLabel("")
        self.gpu_info.setStyleSheet(f"color:{SUBTEXT};font-size:9px;border:none;")
        self.gpu_info.setWordWrap(True)
        gv.addWidget(self.gpu_info)
        lv.addWidget(self.gpu_grp)
        self.gpu_grp.setVisible(False)

        # Benchmark Size — pulled from results/results.csv. Visualization
        # always renders <= VIS_BARS_MAX bars, so 1M / 5M show a scaled
        # representative sample and the real timings appear below.
        sg = QGroupBox("Benchmark Size")
        sv = QVBoxLayout(sg)
        self.size_combo = QComboBox()
        sizes_for_combo = BENCH_SIZES if BENCH_SIZES else [100, 500, 1000, 10_000]
        for n in sizes_for_combo:
            self.size_combo.addItem(_size_label(n), n)
        # Default to a reasonable mid-tier (1K if available, else first)
        default_idx = next((i for i, n in enumerate(sizes_for_combo) if n == 1000),
                           0)
        self.size_combo.setCurrentIndex(default_idx)
        self.size_combo.currentIndexChanged.connect(self._on_size_change)
        sv.addWidget(self.size_combo)
        self.size_scale_lbl = QLabel("")
        self.size_scale_lbl.setStyleSheet(
            f"color:{SUBTEXT};font-size:9px;border:none;")
        self.size_scale_lbl.setWordWrap(True)
        sv.addWidget(self.size_scale_lbl)
        lv.addWidget(sg)

        # Speed
        spg = QGroupBox("Speed")
        spv = QVBoxLayout(spg)
        speed_row = QHBoxLayout()
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(1, 100)
        self.speed_slider.setValue(60)
        self.speed_slider.valueChanged.connect(self._on_speed_change)
        self.speed_lbl = QLabel("Fast")
        speed_row.addWidget(self.speed_slider)
        speed_row.addWidget(self.speed_lbl)
        spv.addLayout(speed_row)
        lv.addWidget(spg)

        # Input type
        ig = QGroupBox("Input Order")
        iv = QVBoxLayout(ig)
        self.input_combo = QComboBox()
        for opt in ["Random", "Nearly Sorted", "Reverse Sorted", "Few Unique"]:
            self.input_combo.addItem(opt)
        self.input_combo.currentTextChanged.connect(self._reset)
        iv.addWidget(self.input_combo)
        lv.addWidget(ig)

        # Real benchmark data — shown for the current (algo, size). Populated
        # from results/results.csv. Animation above is a scaled-down sample;
        # these numbers are the actual measurements at the selected scale.
        self.bench_grp = QGroupBox("Real Benchmark Data")
        bgv = QVBoxLayout(self.bench_grp)
        self.bench_lbl = QLabel("No benchmark data loaded")
        self.bench_lbl.setStyleSheet(
            f"color:{TEXT};font-size:10px;border:none;font-family:'Consolas',monospace;")
        self.bench_lbl.setWordWrap(True)
        bgv.addWidget(self.bench_lbl)
        lv.addWidget(self.bench_grp)

        lv.addWidget(self._line())

        self.play_btn = QPushButton("Play")
        self.play_btn.setObjectName("green")
        self.play_btn.clicked.connect(self._toggle_play)
        lv.addWidget(self.play_btn)

        step_btn = QPushButton("Step")
        step_btn.setObjectName("neutral")
        step_btn.clicked.connect(self._manual_step)
        lv.addWidget(step_btn)

        reset_btn = QPushButton("Reset")
        reset_btn.setObjectName("danger")
        reset_btn.clicked.connect(self._reset)
        lv.addWidget(reset_btn)

        lv.addStretch()
        lv.addWidget(self._line())

        # Legend
        leg = QGroupBox("Legend")
        lev = QVBoxLayout(leg); lev.setSpacing(4)
        for label, color in [
            ("Comparing",      C_COMPARE),
            ("Swapping",       C_SWAP),
            ("Pivot",          C_PIVOT),
            ("Sorted",         C_SORTED),
            ("GPU — all active", "#58a6ff"),
            ("Unsorted",       C_DEFAULT),
        ]:
            row = QHBoxLayout()
            dot = QLabel("  ")
            dot.setStyleSheet(f"background:{color};border-radius:3px;")
            dot.setFixedSize(14, 14)
            lbl = QLabel(label)
            lbl.setStyleSheet(f"color:{SUBTEXT};font-size:10px;border:none;")
            row.addWidget(dot); row.addWidget(lbl); row.addStretch()
            lev.addLayout(row)
        lv.addWidget(leg)

        root.addWidget(left)

        # ── RIGHT: CHART + STATS ──────────────────────────────────
        right = QWidget()
        rv = QVBoxLayout(right); rv.setContentsMargins(0,0,0,0); rv.setSpacing(6)

        # Stats bar
        stats_row = QHBoxLayout()
        self.algo_lbl = QLabel("Merge Sort")
        self.algo_lbl.setFont(QFont("Consolas", 13, QFont.Weight.Bold))
        self.algo_lbl.setStyleSheet(f"color:{ACCENT};border:none;")
        stats_row.addWidget(self.algo_lbl)
        stats_row.addStretch()

        for attr, label in [
            ("steps_lbl",     "Steps: 0"),
            ("gpu_steps_lbl", "GPU Steps: 0"),
            ("comps_lbl",     "Comparisons: 0"),
            ("swaps_lbl",     "Swaps: 0"),
            ("time_lbl",      "Time: 0.0s"),
        ]:
            lbl = QLabel(label)
            lbl.setStyleSheet(f"color:{SUBTEXT};font-size:11px;border:none;padding:0 10px;")
            setattr(self, attr, lbl)
            stats_row.addWidget(lbl)

        rv.addLayout(stats_row)

        # Single canvas (default)
        self.canvas = VisualizerCanvas()
        rv.addWidget(self.canvas, 1)

        # Dual canvas (GPU compare mode)
        self.dual_canvas = DualCanvas()
        self.dual_canvas.setVisible(False)
        rv.addWidget(self.dual_canvas, 1)

        self.complexity_lbl = QLabel("")
        self.complexity_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.complexity_lbl.setStyleSheet(
            f"color:{SUBTEXT};font-size:11px;border:none;padding:4px;"
        )
        rv.addWidget(self.complexity_lbl)

        root.addWidget(right, 1)

    def _line(self):
        f = QFrame(); f.setFrameShape(QFrame.Shape.HLine)
        f.setStyleSheet(f"color:{BORDER};"); return f

    # ── Controls ──────────────────────────────────────────────────
    def _on_algo_change(self):
        algo = self.algo_combo.currentText()
        can_gpu = algo in GPU_COMPARE_ALGOS
        self.gpu_grp.setVisible(can_gpu)
        if not can_gpu and self._gpu_mode:
            self._gpu_mode = False
            self._switch_canvas(dual=False)
        self._reset()

    def _toggle_gpu_mode(self):
        algo = self.algo_combo.currentText()
        self._gpu_mode = not self._gpu_mode
        self._switch_canvas(dual=self._gpu_mode)
        self.gpu_btn.setText(
            "Disable CPU vs GPU" if self._gpu_mode else "Enable CPU vs GPU"
        )
        self.gpu_btn.setStyleSheet(
            f"background:{'#1f4d2e' if self._gpu_mode else BORDER};"
            f"color:{GREEN if self._gpu_mode else TEXT};"
            f"border:1px solid {GREEN if self._gpu_mode else BORDER};"
            f"border-radius:5px;padding:6px 12px;font-weight:bold;"
        )
        gpu_info_text = {
            "Merge Sort":   "Left: serial top-down recursion\nRight: GPU bottom-up — all merges per level fire at once",
            "Quick Sort":   "Left: serial recursive partitions\nRight: GPU — all partitions at same depth fire at once",
            "Radix Sort":   "Left: serial element-by-element pass\nRight: GPU — all n elements bucketed simultaneously per pass",
            "Bitonic Sort": "Left: serial radix sort baseline\nRight: Bitonic GPU — every comparison independent per stage",
            "Heap Sort":    "Left: serial heap (sift-down chain)\nRight: cp.sort (Thrust radix) — what the GPU column in results.csv actually measures",
        }
        self.gpu_info.setText(
            gpu_info_text.get(algo, "Blue = all parallel operations fire at once")
            if self._gpu_mode else ""
        )
        self._reset()

    def _switch_canvas(self, dual):
        self.canvas.setVisible(not dual)
        self.dual_canvas.setVisible(dual)

    def _on_size_change(self, _idx=None):
        self._reset()

    def _on_speed_change(self, v):
        delay = max(1, int(500 * (1 - v/100)))
        self.speed_lbl.setText("Fast" if v > 70 else "Medium" if v > 30 else "Slow")
        if self._running: self._timer.setInterval(delay)

    def _get_delay(self):
        v = self.speed_slider.value()
        return max(1, int(500 * (1 - v/100)))

    def _make_array(self):
        bench_n = self.size_combo.currentData() or 100
        n = min(bench_n, VIS_BARS_MAX)
        # Update the "Showing X of Y" hint under the dropdown
        if bench_n > n:
            self.size_scale_lbl.setText(
                f"Rendering {n} bars (scaled from {_size_label(bench_n)} = "
                f"1 bar per {bench_n // n:,} elements)")
        else:
            self.size_scale_lbl.setText(f"Rendering {n} bars (1:1)")

        order = self.input_combo.currentText()
        if order == "Random":
            return list(np.random.randint(1, 100, n))
        elif order == "Nearly Sorted":
            a = list(range(1, n+1))
            for _ in range(max(1, n//10)):
                i, j = np.random.randint(0, n, 2)
                a[i], a[j] = a[j], a[i]
            return a
        elif order == "Reverse Sorted":
            return list(range(n, 0, -1))
        else:
            return list(np.random.choice([10,25,50,75,90], n))

    def _reset(self):
        self._timer.stop()
        self._running = self._done = self._gpu_done = False
        self._steps = self._gpu_steps = self._swaps = self._comps = 0
        self._t_start = 0.0

        algo = self.algo_combo.currentText()
        self.algo_lbl.setText(algo + (" — CPU vs GPU" if self._gpu_mode else ""))
        self.play_btn.setText("Play")
        self.play_btn.setObjectName("green")
        self.play_btn.setStyleSheet(
            f"background:{GREEN};color:#0d1117;border:none;"
            f"border-radius:5px;padding:8px 16px;font-weight:bold;font-size:12px;"
        )

        self._arr = self._make_array()

        if self._gpu_mode:
            serial_fn = radix_sort_gen if algo == "Bitonic Sort" else ALGORITHMS[algo]
            self._generator = serial_fn(self._arr[:])
            self._gpu_gen   = GPU_ALGORITHMS[algo](self._arr[:])
            gpu_titles = {
                "Merge Sort":   "Merge Sort — GPU (parallel levels)",
                "Quick Sort":   "Quick Sort — GPU (parallel depth)",
                "Radix Sort":   "Radix Sort — GPU (all elements per pass)",
                "Bitonic Sort": "Bitonic Sort — GPU (all comparisons per stage)",
                "Heap Sort":    "GPU — cp.sort (Thrust radix)",
            }
            serial_titles = {
                "Bitonic Sort": "Radix Sort — Serial (baseline)",
                "Heap Sort":    "Heap Sort — Serial",
            }
            self.dual_canvas.init_bars(
                self._arr,
                serial_titles.get(algo, f"{algo} — Serial"),
                gpu_titles.get(algo, f"{algo} — GPU Parallel")
            )
        else:
            self._generator = ALGORITHMS[algo](self._arr[:])
            self._gpu_gen   = None
            self.canvas.init_bars(self._arr)

        self._update_stats()

        complexity = {
            "Merge Sort":   "O(n log n)  |  O(n) space  |  Stable  |  GPU: all merges per level simultaneously",
            "Quick Sort":   "O(n log n) avg  |  O(n²) worst  |  GPU: all partitions at same depth simultaneously",
            "Radix Sort":   "O(nk)  |  O(n+k) space  |  Stable  |  GPU: all n elements bucketed per pass simultaneously",
            "Bitonic Sort": "O(n log²n)  |  GPU-native  |  Every comparison independent — pure SIMT parallelism",
            "Heap Sort":    "O(n log n)  |  O(1) space  |  Not stable  |  Sequential heap dependencies",
        }
        self.complexity_lbl.setText(complexity.get(algo, ""))
        self.gpu_steps_lbl.setVisible(self._gpu_mode)

        # Populate Real Benchmark Data panel for current (algo, size)
        self._update_bench_panel(algo)

    def _update_bench_panel(self, algo):
        bench_n  = self.size_combo.currentData()
        csv_name = ALGO_CSV_NAME.get(algo)
        row = BENCH_DATA.get((csv_name, bench_n)) if csv_name else None
        if row is None:
            self.bench_lbl.setText(
                f"No measurement for {algo} @ {_size_label(bench_n or 0)}\n"
                f"(run benchmark.py to populate results.csv)")
            return
        def _fmt(v): return f"{v:7.2f} ms" if v is not None else "    —"
        def _spd(v): return f"{v:5.2f}×"   if v is not None else "  —"
        lines = [
            f"n = {_size_label(bench_n)}",
            f"  Serial    {_fmt(row['Serial_ms'])}",
            f"  Parallel  {_fmt(row['Parallel_ms'])}   {_spd(row['Speedup_CPU'])}",
            f"  GPU       {_fmt(row['GPU_ms'])}   {_spd(row['Speedup_GPU'])}",
        ]
        # Heap has no GPU-parallel form; benchmark.py uses cp.sort here, so
        # both the visualizer's GPU panel and this number reflect that.
        if algo == "Heap Sort":
            lines.append("  (GPU column = cp.sort / Thrust radix)")
        self.bench_lbl.setText("\n".join(lines))

    def _toggle_play(self):
        if self._done and (not self._gpu_mode or self._gpu_done):
            self._reset(); return
        if self._running:
            self._timer.stop()
            self._running = False
            self.play_btn.setText("Resume")
        else:
            if self._t_start == 0.0:
                self._t_start = time.perf_counter()
            self._running = True
            self.play_btn.setText("Pause")
            self._timer.start(self._get_delay())

    def _manual_step(self):
        if self._done: return
        if self._t_start == 0.0:
            self._t_start = time.perf_counter()
        self._advance()

    def _step(self): self._advance()

    def _advance(self):
        if self._gpu_mode:
            self._advance_dual()
        else:
            self._advance_single()

    def _advance_single(self):
        if self._generator is None or self._done: return
        try:
            arr, highlights, state = next(self._generator)
            self._steps += 1
            if state == "compare": self._comps += 1
            if state == "swap":    self._swaps += 1
            self.canvas.update_bars(arr, set(highlights), state)
            self._update_stats()
        except StopIteration:
            self._done = True; self._running = False
            self._timer.stop()
            self.canvas.mark_all_sorted()
            self.play_btn.setText("Reset")
            self._update_stats()

    def _advance_dual(self):
        """Advance both serial and GPU generators simultaneously."""
        any_active = False

        if not self._done and self._generator:
            try:
                arr, highlights, state = next(self._generator)
                self._steps += 1
                if state == "compare": self._comps += 1
                if state == "swap":    self._swaps += 1
                self.dual_canvas.update_serial(arr, set(highlights), state)
                any_active = True
            except StopIteration:
                self._done = True
                self.dual_canvas.ax_serial.set_title(
                    "Serial — Done ✓", color=C_SORTED,
                    fontsize=12, fontweight='bold')

        if not self._gpu_done and self._gpu_gen:
            try:
                arr, highlights, state = next(self._gpu_gen)
                self._gpu_steps += 1
                self.dual_canvas.update_gpu(arr, set(highlights), state)
                any_active = True
            except StopIteration:
                self._gpu_done = True
                self.dual_canvas.ax_gpu.set_title(
                    "GPU Parallel — Done ✓", color=C_SORTED,
                    fontsize=12, fontweight='bold')

        if not any_active:
            self._running = False; self._timer.stop()
            self.dual_canvas.mark_all_sorted()
            self.play_btn.setText("Reset")

        self._update_stats()

    def _update_stats(self):
        elapsed = (time.perf_counter() - self._t_start) if self._t_start > 0 else 0
        self.steps_lbl.setText(f"CPU Steps: {self._steps:,}")
        self.gpu_steps_lbl.setText(f"GPU Steps: {self._gpu_steps:,}")
        self.comps_lbl.setText(f"Comparisons: {self._comps:,}")
        self.swaps_lbl.setText(f"Swaps: {self._swaps:,}")
        self.time_lbl.setText(f"Time: {elapsed:.2f}s")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Consolas", 10))
    win = VisualizerWindow()
    win.show()
    sys.exit(app.exec())