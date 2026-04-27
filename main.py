"""
main.py
GUI — loads benchmark CSV/JSON and displays stats, plots, and analysis.
No benchmark logic here — just visualization and analysis.

CPT S 350 — Francis Njoku | Dr. Jodeiri Akbarfam

Usage:
    python main.py                        # opens file picker
    python main.py results/results.csv    # load directly
"""

import sys, os
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
sys.path.insert(0, SCRIPT_DIR)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QLabel, QPushButton, QFileDialog, QTabWidget, QFrame,
    QSizePolicy, QTableWidget, QTableWidgetItem, QHeaderView,
    QComboBox, QGroupBox
)
from PyQt6.QtGui import QFont
from PyQt6.QtCore import Qt

# ── Theme ─────────────────────────────────────────────────────────
DARK_BG  = "#0d1117"; PANEL_BG = "#161b22"; BORDER = "#30363d"
ACCENT   = "#58a6ff"; GREEN    = "#3fb950"; RED    = "#f85149"
TEXT     = "#e6edf3"; SUBTEXT  = "#8b949e"

ALGO_COLORS = {
    "MergeSort":        "#58a6ff",
    "QuickSort":        "#d29922",
    "HeapSort":         "#bc8cff",
    "RadixSort":        "#3fb950",
    "BitonicMergeSort": "#f78166",
}
MODE_COLORS = {
    "Serial": "#8b949e", "Parallel": "#58a6ff",
    "GPU":    "#3fb950", "Amdahl":   "#f85149",
}

QSS = f"""
QMainWindow,QWidget{{background:{DARK_BG};color:{TEXT};font-family:'Consolas',monospace;}}
QGroupBox{{border:1px solid {BORDER};border-radius:6px;margin-top:10px;
           padding-top:8px;color:{ACCENT};font-weight:bold;}}
QGroupBox::title{{subcontrol-origin:margin;left:10px;padding:0 4px;}}
QPushButton{{background:{ACCENT};color:#0d1117;border:none;border-radius:5px;
             padding:8px 16px;font-weight:bold;font-size:12px;}}
QPushButton:hover{{background:#79c0ff;}}
QPushButton#sec{{background:{BORDER};color:{TEXT};}}
QPushButton#sec:hover{{background:#444c56;}}
QLabel{{color:{TEXT};}}
QTabWidget::pane{{border:1px solid {BORDER};background:{PANEL_BG};}}
QTabBar::tab{{background:{DARK_BG};color:{SUBTEXT};padding:8px 18px;border:1px solid {BORDER};}}
QTabBar::tab:selected{{background:{PANEL_BG};color:{ACCENT};border-bottom:2px solid {ACCENT};}}
QTableWidget{{background:{PANEL_BG};border:1px solid {BORDER};
              gridline-color:{BORDER};color:{TEXT};}}
QTableWidget::item:selected{{background:{ACCENT};color:#0d1117;}}
QHeaderView::section{{background:{DARK_BG};color:{ACCENT};border:1px solid {BORDER};
                      padding:4px;font-weight:bold;}}
QComboBox{{background:{PANEL_BG};color:{TEXT};border:1px solid {BORDER};
           border-radius:4px;padding:4px 8px;}}
QComboBox::drop-down{{border:none;}}
QFrame[frameShape="4"]{{color:{BORDER};}}
"""

# ═══════════════════════════════════════════════════════════════════
# CANVAS BASE
# ═══════════════════════════════════════════════════════════════════

class Canvas(FigureCanvas):
    def __init__(self, figsize=(11, 6)):
        self.fig = Figure(figsize=figsize, facecolor=DARK_BG)
        super().__init__(self.fig)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def _ax(self, ax):
        ax.set_facecolor(PANEL_BG)
        ax.tick_params(colors=SUBTEXT)
        ax.xaxis.label.set_color(SUBTEXT)
        ax.yaxis.label.set_color(SUBTEXT)
        for sp in ax.spines.values(): sp.set_color(BORDER)
        ax.grid(True, alpha=0.2, color=BORDER)
        return ax

# ═══════════════════════════════════════════════════════════════════
# 3-COLUMN RUNTIME VIEW
# ═══════════════════════════════════════════════════════════════════

class ColumnCanvas(Canvas):
    def __init__(self, mode, color):
        super().__init__(figsize=(4, 6))
        self.mode  = mode
        self.color = color
        self._empty()

    def _empty(self):
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor(PANEL_BG)
        ax.set_title(self.mode, color=self.color, fontsize=13, fontweight='bold')
        ax.text(0.5, 0.5, "Load CSV to begin", ha='center', va='center',
                color=SUBTEXT, transform=ax.transAxes)
        for sp in ax.spines.values(): sp.set_color(BORDER)
        self.fig.tight_layout(); self.draw()

    def refresh(self, df, size_filter):
        ms_col  = {"Serial":"Serial_ms","Parallel":"Parallel_ms","GPU":"GPU_ms"}[self.mode]
        std_col = {"Serial":"Serial_std","Parallel":"Parallel_std","GPU":"GPU_std"}[self.mode]
        sp_col  = {"Serial":None,"Parallel":"Speedup_CPU","GPU":"Speedup_GPU"}[self.mode]

        sub = df[df["Size"] == size_filter].dropna(subset=[ms_col])
        if sub.empty: return

        algos    = sub["Algorithm"].values
        runtimes = sub[ms_col].values
        stds     = sub[std_col].fillna(0).values if std_col in sub else np.zeros(len(algos))
        max_rt   = max(runtimes) if max(runtimes) > 0 else 1

        short = lambda a: a.replace("MergeSort","Merge").replace("QuickSort","Quick")\
                           .replace("HeapSort","Heap").replace("RadixSort","Radix")\
                           .replace("BitonicMergeSort","Bitonic")

        self.fig.clear()
        ax = self._ax(self.fig.add_subplot(111))

        bars = ax.barh(range(len(algos)), runtimes,
                       xerr=stds, error_kw={"ecolor":SUBTEXT,"capsize":3},
                       color=[ALGO_COLORS.get(a, self.color) for a in algos],
                       alpha=0.85, height=0.55)

        for bar, val, algo in zip(bars, runtimes, algos):
            ax.text(val + max_rt*0.02, bar.get_y() + bar.get_height()/2,
                    f"{val:.1f}ms", va='center', color=TEXT, fontsize=9)
            if sp_col and sp_col in sub.columns:
                spd = sub[sub["Algorithm"]==algo][sp_col].values
                if len(spd) and spd[0] and spd[0] > 0:
                    ax.text(max_rt*1.22, bar.get_y() + bar.get_height()/2,
                            f"{spd[0]:.1f}×", va='center', ha='right',
                            color=self.color, fontsize=9, fontweight='bold')

        ax.set_yticks(range(len(algos)))
        ax.set_yticklabels([short(a) for a in algos], color=TEXT, fontsize=10)
        ax.set_xlabel("ms", color=SUBTEXT, fontsize=9)
        ax.set_title(self.mode, color=self.color, fontsize=13, fontweight='bold')
        ax.set_xlim(right=max_rt * 1.35)
        self.fig.tight_layout(); self.draw()

# ═══════════════════════════════════════════════════════════════════
# SPEEDUP + AMDAHL CANVAS
# ═══════════════════════════════════════════════════════════════════

class SpeedupCanvas(Canvas):
    def refresh(self, df):
        self.fig.clear()
        algos = [a for a in df["Algorithm"].unique() if a != "BitonicMergeSort"]
        n = len(algos); rows, cols = (n+1)//2, 2
        axes = self.fig.subplots(rows, cols)
        flat = [ax for row in (axes if n > 1 else [[axes]])
                for ax in (row if hasattr(row,'__iter__') else [row])]

        sizes  = sorted(df["Size"].unique())
        slabels = [str(s) if s < 1000 else
                   f"{s//1000}K" if s < 1_000_000 else
                   f"{s//1_000_000}M" for s in sizes]

        for ax, algo in zip(flat, algos):
            sub = df[df["Algorithm"]==algo].sort_values("Size")
            self._ax(ax)
            if "Speedup_CPU" in sub and sub["Speedup_CPU"].notna().any():
                ax.plot(range(len(sub)), sub["Speedup_CPU"], 's-',
                        color=MODE_COLORS["Parallel"], lw=2, label="CPU speedup")
            if "Speedup_GPU" in sub and sub["Speedup_GPU"].notna().any():
                ax.plot(range(len(sub)), sub["Speedup_GPU"], '^-',
                        color=MODE_COLORS["GPU"], lw=2, label="GPU speedup")
            if "Amdahl_ceil" in sub:
                ceil = sub["Amdahl_ceil"].iloc[0]
                ax.axhline(ceil, color=MODE_COLORS["Amdahl"], ls='--', lw=1.5,
                           label=f"Amdahl = {ceil:.1f}×")
            ax.set_xticks(range(len(slabels)))
            ax.set_xticklabels(slabels, color=SUBTEXT, fontsize=8)
            ax.set_ylabel("Speedup ×", color=SUBTEXT)
            ax.set_ylim(bottom=0)
            ax.set_title(algo, color=ALGO_COLORS.get(algo,ACCENT),
                         fontweight='bold', fontsize=10)
            ax.legend(fontsize=7, facecolor=DARK_BG, edgecolor=BORDER, labelcolor=TEXT)

        for ax in flat[n:]: ax.set_visible(False)
        self.fig.suptitle("Speedup + Amdahl's Law", color=TEXT, fontsize=12, fontweight='bold')
        self.fig.tight_layout(); self.draw()

# ═══════════════════════════════════════════════════════════════════
# EFFICIENCY HEATMAP
# ═══════════════════════════════════════════════════════════════════

class EffCanvas(Canvas):
    def __init__(self): super().__init__(figsize=(11, 4))

    def refresh(self, df):
        self.fig.clear()
        ax = self._ax(self.fig.add_subplot(111))
        try:
            sizes  = sorted(df["Size"].unique())
            slabels = [str(s) if s < 1000 else
                       f"{s//1000}K" if s < 1_000_000 else
                       f"{s//1_000_000}M" for s in sizes]
            pivot = df.pivot_table(index="Algorithm", columns="Size",
                                   values="Eff_CPU", aggfunc='mean').fillna(0)
            pivot.columns = slabels[:len(pivot.columns)]
            im = ax.imshow(pivot.values, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
            ax.set_xticks(range(len(pivot.columns)))
            ax.set_xticklabels(pivot.columns, color=TEXT)
            ax.set_yticks(range(len(pivot.index)))
            ax.set_yticklabels(pivot.index, color=TEXT)
            for i in range(len(pivot.index)):
                for j in range(len(pivot.columns)):
                    v = pivot.values[i, j]
                    ax.text(j, i, f"{v:.2f}", ha='center', va='center',
                            fontsize=11, fontweight='bold',
                            color='black' if v > 0.45 else 'white')
            cb = self.fig.colorbar(im, ax=ax)
            cb.ax.tick_params(colors=TEXT)
            cb.set_label("Efficiency", color=TEXT)
        except Exception as e:
            ax.text(0.5, 0.5, str(e), ha='center', va='center',
                    color=SUBTEXT, transform=ax.transAxes)
        ax.set_title("Parallel CPU Efficiency", color=TEXT, fontsize=12, fontweight='bold')
        self.fig.tight_layout(); self.draw()

# ═══════════════════════════════════════════════════════════════════
# MAIN WINDOW
# ═══════════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):
    def __init__(self, csv_path=None):
        super().__init__()
        self.setWindowTitle("Sort Benchmark Viewer — CPT S 350")
        self.setMinimumSize(1300, 780)
        self.setStyleSheet(QSS)
        self.df = None
        self._build()
        if csv_path and os.path.exists(csv_path):
            self._load_file(csv_path)

    def _build(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(10,10,10,10); root.setSpacing(10)

        # ── LEFT PANEL ────────────────────────────────────────────
        left = QWidget(); left.setFixedWidth(220)
        left.setStyleSheet(f"background:{PANEL_BG};border-radius:8px;border:1px solid {BORDER};")
        lv = QVBoxLayout(left); lv.setContentsMargins(12,12,12,12); lv.setSpacing(10)

        t = QLabel("Sort Bench")
        t.setFont(QFont("Consolas", 14, QFont.Weight.Bold))
        t.setStyleSheet(f"color:{ACCENT};border:none;")
        lv.addWidget(t)
        lv.addWidget(QLabel("CPT S 350 — Francis Njoku"))
        lv.addWidget(self._line())

        load_btn = QPushButton("Load CSV / JSON")
        load_btn.clicked.connect(self._open_file)
        lv.addWidget(load_btn)

        self.file_lbl = QLabel("No file loaded")
        self.file_lbl.setStyleSheet(f"color:{SUBTEXT};font-size:10px;border:none;")
        self.file_lbl.setWordWrap(True)
        lv.addWidget(self.file_lbl)
        lv.addWidget(self._line())

        sg = QGroupBox("Input Size")
        sv = QVBoxLayout(sg)
        self.size_combo = QComboBox()
        self.size_combo.currentIndexChanged.connect(self._on_size_change)
        sv.addWidget(self.size_combo)
        lv.addWidget(sg)

        self.info_lbl = QLabel("")
        self.info_lbl.setStyleSheet(f"color:{SUBTEXT};font-size:11px;border:none;")
        self.info_lbl.setWordWrap(True)
        lv.addWidget(self.info_lbl)

        lv.addStretch()

        save_btn = QPushButton("Save Plots")
        save_btn.setObjectName("sec")
        save_btn.clicked.connect(self._save_plots)
        lv.addWidget(save_btn)

        root.addWidget(left)

        # ── RIGHT: TABS ───────────────────────────────────────────
        self.tabs = QTabWidget()

        # 3-column runtime view
        col_widget = QWidget()
        cl = QHBoxLayout(col_widget); cl.setContentsMargins(6,6,6,6); cl.setSpacing(8)
        self.col_serial   = ColumnCanvas("Serial",   MODE_COLORS["Serial"])
        self.col_parallel = ColumnCanvas("Parallel", MODE_COLORS["Parallel"])
        self.col_gpu      = ColumnCanvas("GPU",      MODE_COLORS["GPU"])
        for col in [self.col_serial, self.col_parallel, self.col_gpu]:
            w = QWidget()
            w.setStyleSheet(f"background:{PANEL_BG};border-radius:8px;border:1px solid {BORDER};")
            wl = QVBoxLayout(w); wl.setContentsMargins(4,4,4,4); wl.addWidget(col)
            cl.addWidget(w, 1)
        self.tabs.addTab(col_widget,          "Runtime")
        self.speedup_canvas = SpeedupCanvas()
        self.tabs.addTab(self.speedup_canvas, "Speedup + Amdahl")
        self.eff_canvas = EffCanvas()
        self.tabs.addTab(self.eff_canvas,     "Efficiency")
        self.table = self._make_table()
        self.tabs.addTab(self.table,          "Data Table")

        root.addWidget(self.tabs, 1)

    def _line(self):
        f = QFrame(); f.setFrameShape(QFrame.Shape.HLine); return f

    def _make_table(self):
        cols = ["Algorithm","Size","Serial(ms)","±","Parallel(ms)","±",
                "GPU(ms)","±","CPU Speedup","GPU Speedup","Efficiency","Amdahl"]
        t = QTableWidget()
        t.setColumnCount(len(cols))
        t.setHorizontalHeaderLabels(cols)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        t.setAlternatingRowColors(True)
        t.verticalHeader().setVisible(False)
        return t

    def _populate_table(self):
        self.table.setRowCount(0)
        for _, row in self.df.iterrows():
            r = self.table.rowCount(); self.table.insertRow(r)
            vals = [
                row["Algorithm"],
                str(row["Size"]),
                f"{row['Serial_ms']:.1f}",
                f"±{row['Serial_std']:.1f}",
                f"{row['Parallel_ms']:.1f}" if pd.notna(row.get("Parallel_ms")) else "—",
                f"±{row['Parallel_std']:.1f}" if pd.notna(row.get("Parallel_std")) else "—",
                f"{row['GPU_ms']:.1f}" if pd.notna(row.get("GPU_ms")) else "—",
                f"±{row['GPU_std']:.1f}" if pd.notna(row.get("GPU_std")) else "—",
                f"{row['Speedup_CPU']:.2f}×" if pd.notna(row.get("Speedup_CPU")) else "—",
                f"{row['Speedup_GPU']:.2f}×" if pd.notna(row.get("Speedup_GPU")) else "—",
                f"{row['Eff_CPU']:.2f}" if pd.notna(row.get("Eff_CPU")) else "—",
                f"{row['Amdahl_ceil']:.1f}×" if pd.notna(row.get("Amdahl_ceil")) else "—",
            ]
            for c, v in enumerate(vals):
                item = QTableWidgetItem(str(v))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.table.setItem(r, c, item)

    def _open_file(self):
        start_dir = RESULTS_DIR if os.path.isdir(RESULTS_DIR) else SCRIPT_DIR
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Results", start_dir,
            "Data files (*.csv *.json)"
        )
        if path: self._load_file(path)

    def _load_file(self, path):
        try:
            if path.endswith(".json"):
                self.df = pd.read_json(path)
            else:
                self.df = pd.read_csv(path)
            self.file_lbl.setText(os.path.basename(path))
            sizes = sorted(self.df["Size"].unique())
            self.size_combo.clear()
            for s in sizes:
                lbl = str(s) if s < 1000 else \
                      f"{s//1000}K" if s < 1_000_000 else f"{s//1_000_000}M"
                self.size_combo.addItem(lbl, s)
            self.size_combo.setCurrentIndex(len(sizes)-1)
            n_configs = len(self.df)
            algos = self.df["Algorithm"].nunique()
            self.info_lbl.setText(
                f"{n_configs} configs\n{algos} algorithms\n"
                f"{len(sizes)} input sizes\n"
                f"Runs: {self.df.get('Runs', pd.Series(['-'])).iloc[0]}"
            )
            self._redraw()
            self._populate_table()
        except Exception as e:
            self.file_lbl.setText(f"Error: {e}")

    def _on_size_change(self):
        if self.df is not None: self._redraw()

    def _redraw(self):
        if self.df is None: return
        size = self.size_combo.currentData()
        if size is None: return
        self.col_serial.refresh(self.df,   size)
        self.col_parallel.refresh(self.df, size)
        self.col_gpu.refresh(self.df,      size)
        self.speedup_canvas.refresh(self.df)
        self.eff_canvas.refresh(self.df)

    def _save_plots(self):
        if self.df is None: return
        os.makedirs(RESULTS_DIR, exist_ok=True)
        for canvas, name in [
            (self.col_serial,      "col_serial"),
            (self.col_parallel,    "col_parallel"),
            (self.col_gpu,         "col_gpu"),
            (self.speedup_canvas,  "speedup_amdahl"),
            (self.eff_canvas,      "efficiency"),
        ]:
            canvas.fig.savefig(os.path.join(RESULTS_DIR, f"{name}.png"),
                               dpi=150, bbox_inches='tight',
                               facecolor=canvas.fig.get_facecolor())
        self.file_lbl.setText(f"Plots saved to {RESULTS_DIR}")


if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Consolas", 10))
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
    else:
        default_csv = os.path.join(RESULTS_DIR, "results.csv")
        csv_path = default_csv if os.path.exists(default_csv) else None
    win = MainWindow(csv_path)
    win.show()
    sys.exit(app.exec())
