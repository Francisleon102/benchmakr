"""
image_visualizer.py
Real-time image-op visualizer — watch the CPU fill in strip-by-strip while
the GPU result appears all-at-once on the right.

CPT S 350 — Francis Njoku | Dr. Jodeiri Akbarfam

Usage:
    python image_visualizer.py
    python image_visualizer.py path/to/image.png
"""

import sys, os, time
import numpy as np
from PIL import Image

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QLabel, QPushButton, QComboBox, QGroupBox, QFileDialog, QFrame,
    QSizePolicy, QSlider
)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import image_ops as iops

# ── Theme (matches visualizer.py) ─────────────────────────────────
DARK_BG  = "#0d1117"; PANEL_BG = "#161b22"; BORDER = "#30363d"
ACCENT   = "#58a6ff"; GREEN    = "#3fb950"; RED    = "#f85149"
TEXT     = "#e6edf3"; SUBTEXT  = "#8b949e"
GPU_BLUE = "#58a6ff"

QSS = f"""
QMainWindow,QWidget{{background:{DARK_BG};color:{TEXT};font-family:'Consolas',monospace;}}
QGroupBox{{border:1px solid {BORDER};border-radius:6px;margin-top:10px;
           padding-top:8px;color:{ACCENT};font-weight:bold;}}
QGroupBox::title{{subcontrol-origin:margin;left:10px;padding:0 4px;}}
QPushButton{{background:{ACCENT};color:#0d1117;border:none;border-radius:5px;
             padding:8px 16px;font-weight:bold;font-size:12px;}}
QPushButton:hover{{background:#79c0ff;}}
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

N_STRIPS  = 32    # CPU progressive update granularity

# ═══════════════════════════════════════════════════════════════════
# CPU PROGRESSIVE GENERATORS
# Each yields (current_partial_image, fraction_done) after every strip.
# The visualizer renders the partial after each yield.
# ═══════════════════════════════════════════════════════════════════

def _gray_weights(img_strip):
    return 0.2989*img_strip[:,:,0] + 0.5870*img_strip[:,:,1] + 0.1140*img_strip[:,:,2]

def cpu_grayscale_gen(img):
    h, w, _ = img.shape
    out = img.copy().mean(axis=2)            # placeholder so canvas size matches
    out = np.zeros((h, w), dtype=np.float32)
    strip = max(1, h // N_STRIPS)
    for i in range(0, h, strip):
        e = min(h, i + strip)
        out[i:e] = _gray_weights(img[i:e])
        yield out, e / h

def cpu_blur_gen(img, ksize=5):
    from scipy.ndimage import convolve
    k    = iops._gaussian_kernel(ksize)
    gray = _gray_weights(img)
    h, w = gray.shape
    out  = np.zeros_like(gray)
    strip = max(ksize*2, h // N_STRIPS)
    for i in range(0, h, strip):
        e = min(h, i + strip)
        # Pull a halo so convolution is accurate at strip boundaries.
        s_pad, e_pad = max(0, i - ksize), min(h, e + ksize)
        blurred = convolve(gray[s_pad:e_pad], k)
        out[i:e] = blurred[i - s_pad : e - s_pad]
        yield out, e / h

def cpu_histeq_gen(img):
    """Histeq is naturally per-channel; yield after each channel."""
    out = img.copy()
    for c in range(3):
        ch  = (img[:,:,c] * 255).astype(np.uint8)
        hist, _ = np.histogram(ch.flatten(), bins=256, range=(0,255))
        cdf = hist.cumsum()
        cdf_min = cdf[cdf > 0].min() if (cdf > 0).any() else 0
        n   = ch.size
        denom = max(1, n - cdf_min)
        lut = ((cdf - cdf_min) / denom * 255).clip(0, 255).astype(np.uint8)
        out[:,:,c] = lut[ch] / 255.0
        yield out, (c + 1) / 3

def cpu_median_gen(img, ksize=5):
    from scipy.ndimage import median_filter
    gray = _gray_weights(img)
    h, w = gray.shape
    out  = np.zeros_like(gray)
    strip = max(ksize*2, h // N_STRIPS)
    for i in range(0, h, strip):
        e = min(h, i + strip)
        s_pad, e_pad = max(0, i - ksize), min(h, e + ksize)
        filt = median_filter(gray[s_pad:e_pad], size=ksize)
        out[i:e] = filt[i - s_pad : e - s_pad]
        yield out, e / h

CPU_GENS = {
    "grayscale": cpu_grayscale_gen,
    "blur":      cpu_blur_gen,
    "histeq":    cpu_histeq_gen,
    "median":    cpu_median_gen,
}

# Each op's output type for the canvas (gray=2D vs rgb=3D)
OUTPUT_GRAY = {"grayscale": True, "blur": True, "histeq": False, "median": True}

GPU_FNS = {
    "grayscale": iops.gpu_grayscale,
    "blur":      iops.gpu_blur,
    "histeq":    iops.gpu_histeq,
    "median":    iops.gpu_median,
}

# ═══════════════════════════════════════════════════════════════════
# IMAGE CANVAS
# ═══════════════════════════════════════════════════════════════════

class ImageCanvas(FigureCanvas):
    def __init__(self, title, title_color):
        self.fig = Figure(facecolor=DARK_BG)
        super().__init__(self.fig)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.title = title
        self.title_color = title_color
        self.ax = self.fig.add_subplot(111)
        self._setup_ax()
        self._im = None

    def _setup_ax(self):
        self.ax.set_facecolor(PANEL_BG)
        self.ax.set_xticks([]); self.ax.set_yticks([])
        for sp in self.ax.spines.values(): sp.set_color(BORDER)
        self.ax.set_title(self.title, color=self.title_color,
                          fontsize=11, fontweight='bold', pad=6)

    def set_title(self, title, color=None):
        self.title = title
        if color is not None: self.title_color = color
        self.ax.set_title(self.title, color=self.title_color,
                          fontsize=11, fontweight='bold', pad=6)
        self.draw_idle()

    def show(self, img, gray=False):
        self.ax.clear(); self._setup_ax()
        clipped = np.clip(img, 0, 1)
        if gray and clipped.ndim == 2:
            self._im = self.ax.imshow(clipped, cmap='gray', vmin=0, vmax=1,
                                      interpolation='nearest')
        else:
            self._im = self.ax.imshow(clipped, interpolation='nearest')
        self.fig.tight_layout(pad=0.4); self.draw()

    def refresh(self, img, gray=False):
        if self._im is None or gray != (self._im.get_array().ndim == 2):
            self.show(img, gray); return
        self._im.set_data(np.clip(img, 0, 1))
        self.draw_idle()


# ═══════════════════════════════════════════════════════════════════
# MAIN WINDOW
# ═══════════════════════════════════════════════════════════════════

class ImageVisualizerWindow(QMainWindow):
    def __init__(self, image_path=None):
        super().__init__()
        self.setWindowTitle("Image Op Visualizer — CPT S 350")
        self.setMinimumSize(1300, 720)
        self.setStyleSheet(QSS)

        self.img         = None     # source image (float32, [0,1], RGB)
        self.cpu_gen     = None
        self.gpu_result  = None
        self._cpu_done   = False
        self._gpu_shown  = False
        self._running    = False
        self._t_start    = 0.0
        self._cpu_strips = 0

        self._timer = QTimer()
        self._timer.timeout.connect(self._step)

        # Try to bring up GPU once at startup
        try:
            iops._init_gpu()
        except Exception as e:
            print(f"[ImageVis] GPU init failed: {e}")

        self._build()
        if image_path and os.path.exists(image_path):
            self._load_path(image_path)

    # ─────────────────────────────────────────────────────────────
    def _build(self):
        central = QWidget(); self.setCentralWidget(central)
        root = QHBoxLayout(central); root.setContentsMargins(10,10,10,10); root.setSpacing(10)

        # ── LEFT PANEL ────────────────────────────────────────────
        left = QWidget(); left.setFixedWidth(240)
        left.setStyleSheet(f"background:{PANEL_BG};border-radius:8px;border:1px solid {BORDER};")
        lv = QVBoxLayout(left); lv.setContentsMargins(14,14,14,14); lv.setSpacing(10)

        title = QLabel("Image Op Visualizer")
        title.setFont(QFont("Consolas", 13, QFont.Weight.Bold))
        title.setStyleSheet(f"color:{ACCENT};border:none;")
        lv.addWidget(title)
        lv.addWidget(QLabel("CPT S 350 — Francis Njoku"))
        lv.addWidget(self._line())

        load_btn = QPushButton("Load Image")
        load_btn.clicked.connect(self._load_dialog)
        lv.addWidget(load_btn)

        self.file_lbl = QLabel("No image loaded")
        self.file_lbl.setStyleSheet(f"color:{SUBTEXT};font-size:10px;border:none;")
        self.file_lbl.setWordWrap(True)
        lv.addWidget(self.file_lbl)
        lv.addWidget(self._line())

        # Operation
        og = QGroupBox("Operation")
        ov = QVBoxLayout(og)
        self.op_combo = QComboBox()
        for op in ["grayscale", "blur", "histeq", "median"]:
            self.op_combo.addItem(op)
        self.op_combo.currentTextChanged.connect(self._reset)
        ov.addWidget(self.op_combo)
        lv.addWidget(og)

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

        # Stats
        sg = QGroupBox("Status")
        sv = QVBoxLayout(sg); sv.setSpacing(2)
        self.cpu_progress_lbl = QLabel("CPU:  0%")
        self.gpu_progress_lbl = QLabel("GPU:  —")
        self.elapsed_lbl      = QLabel("Time: 0.00s")
        for l in (self.cpu_progress_lbl, self.gpu_progress_lbl, self.elapsed_lbl):
            l.setStyleSheet(f"color:{TEXT};font-size:10px;border:none;")
            sv.addWidget(l)
        lv.addWidget(sg)

        # GPU info
        self.gpu_info_lbl = QLabel(f"GPU: {iops.GPU_NAME}")
        self.gpu_info_lbl.setStyleSheet(f"color:{SUBTEXT};font-size:9px;border:none;")
        self.gpu_info_lbl.setWordWrap(True)
        lv.addWidget(self.gpu_info_lbl)

        lv.addStretch()
        lv.addWidget(self._line())

        self.play_btn = QPushButton("Play")
        self.play_btn.setObjectName("green")
        self.play_btn.clicked.connect(self._toggle_play)
        lv.addWidget(self.play_btn)

        reset_btn = QPushButton("Reset")
        reset_btn.setObjectName("danger")
        reset_btn.clicked.connect(self._reset)
        lv.addWidget(reset_btn)

        root.addWidget(left)

        # ── RIGHT: TWO IMAGE CANVASES ─────────────────────────────
        right = QWidget()
        rv = QVBoxLayout(right); rv.setContentsMargins(0,0,0,0); rv.setSpacing(6)

        canvas_row = QHBoxLayout(); canvas_row.setSpacing(8)
        self.cpu_canvas = ImageCanvas("CPU — strip-by-strip", SUBTEXT)
        self.gpu_canvas = ImageCanvas("GPU — all pixels at once", GPU_BLUE)
        for c in (self.cpu_canvas, self.gpu_canvas):
            wrap = QWidget()
            wrap.setStyleSheet(f"background:{PANEL_BG};border-radius:8px;border:1px solid {BORDER};")
            wl = QVBoxLayout(wrap); wl.setContentsMargins(4,4,4,4); wl.addWidget(c)
            canvas_row.addWidget(wrap, 1)
        rv.addLayout(canvas_row, 1)

        self.hint_lbl = QLabel(
            "Load an image, pick an operation, hit Play. CPU updates "
            "strip-by-strip; GPU result appears on the first tick.")
        self.hint_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint_lbl.setStyleSheet(f"color:{SUBTEXT};font-size:11px;border:none;padding:4px;")
        rv.addWidget(self.hint_lbl)

        root.addWidget(right, 1)

    def _line(self):
        f = QFrame(); f.setFrameShape(QFrame.Shape.HLine)
        f.setStyleSheet(f"color:{BORDER};"); return f

    # ── Loading ───────────────────────────────────────────────────
    def _load_dialog(self):
        start_dir = os.path.dirname(os.path.abspath(__file__))
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", start_dir,
            "Images (*.png *.jpg *.jpeg *.bmp *.tiff *.tif *.webp)")
        if path: self._load_path(path)

    def _load_path(self, path):
        try:
            img = Image.open(path).convert("RGB")
            self.img = np.array(img, dtype=np.float32) / 255.0
            self.file_lbl.setText(
                f"{os.path.basename(path)}\n{img.size[0]}x{img.size[1]}")
            self._reset()
        except Exception as e:
            self.file_lbl.setText(f"Error: {e}")

    # ── Controls ──────────────────────────────────────────────────
    def _on_speed_change(self, v):
        self.speed_lbl.setText("Fast" if v > 70 else "Medium" if v > 30 else "Slow")
        if self._running: self._timer.setInterval(self._delay())

    def _delay(self):
        v = self.speed_slider.value()
        return max(5, int(200 * (1 - v/100)))

    def _reset(self):
        self._timer.stop()
        self._running    = False
        self._cpu_done   = False
        self._gpu_shown  = False
        self._cpu_strips = 0
        self._t_start    = 0.0
        self.cpu_gen     = None
        self.gpu_result  = None

        self.play_btn.setText("Play")
        self.cpu_progress_lbl.setText("CPU:  0%")
        self.gpu_progress_lbl.setText("GPU:  —")
        self.elapsed_lbl.setText("Time: 0.00s")

        if self.img is not None:
            self.cpu_canvas.show(self.img)
            self.gpu_canvas.show(self.img)

    def _toggle_play(self):
        if self.img is None: return
        if self._cpu_done and self._gpu_shown:
            self._reset(); return
        if self._running:
            self._timer.stop()
            self._running = False
            self.play_btn.setText("Resume")
            return

        op = self.op_combo.currentText()
        if self.cpu_gen is None:
            self.cpu_gen = CPU_GENS[op](self.img)
            # Pre-compute GPU result; we'll display it on the first tick.
            if iops.GPU_AVAILABLE:
                try:
                    self.gpu_result = GPU_FNS[op](self.img)
                except Exception as e:
                    self.gpu_result = None
                    self.gpu_progress_lbl.setText(f"GPU: error ({type(e).__name__})")
            else:
                self.gpu_progress_lbl.setText("GPU: unavailable")
            self._t_start = time.perf_counter()

        self._running = True
        self.play_btn.setText("Pause")
        self._timer.start(self._delay())

    # ── Stepping ──────────────────────────────────────────────────
    def _step(self):
        op   = self.op_combo.currentText()
        gray = OUTPUT_GRAY[op]

        # GPU pops the answer on the very first tick.
        if not self._gpu_shown:
            if self.gpu_result is not None:
                self.gpu_canvas.refresh(self.gpu_result, gray=gray)
                self.gpu_progress_lbl.setText("GPU: 100% (single shot)")
                self.gpu_canvas.set_title("GPU — done ✓", GREEN)
            self._gpu_shown = True

        # CPU advances one strip per tick.
        if not self._cpu_done and self.cpu_gen is not None:
            try:
                partial, frac = next(self.cpu_gen)
                self.cpu_canvas.refresh(partial, gray=gray)
                self._cpu_strips += 1
                self.cpu_progress_lbl.setText(f"CPU:  {frac*100:5.1f}%")
            except StopIteration:
                self._cpu_done = True
                self.cpu_canvas.set_title("CPU — done ✓", GREEN)

        self.elapsed_lbl.setText(f"Time: {time.perf_counter() - self._t_start:.2f}s")

        if self._cpu_done and self._gpu_shown:
            self._timer.stop()
            self._running = False
            self.play_btn.setText("Reset")


# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Consolas", 10))
    img_path = sys.argv[1] if len(sys.argv) > 1 else None
    win = ImageVisualizerWindow(img_path)
    win.show()
    sys.exit(app.exec())
