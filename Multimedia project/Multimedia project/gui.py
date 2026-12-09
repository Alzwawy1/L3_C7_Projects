
"""gui.py - Image Restoration & Enhancement GUI (Person 4: Mohamed).

Run from this project folder:
    python gui.py

Check the real project functions without opening the GUI:
    python gui.py --check

The GUI loads functions ONLY from the local noise.py, deblur.py and
enhance.py files. It never falls back to mocks.py. If a real module or
required function is missing, startup stops with a clear error message.
"""
import csv
import importlib.util
import os
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image

import matplotlib

matplotlib.use("Agg" if "--check" in sys.argv else "TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# ----------------------------------------------------------------------------
# Load the real project modules from the SAME folder as gui.py.
# Do not use mocks.py: missing implementations must be visible to the user.
# ----------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent


def _load_local_module(module_name):
    """Load <module_name>.py from this project folder, not another package."""
    module_path = PROJECT_DIR / f"{module_name}.py"
    if not module_path.is_file():
        raise FileNotFoundError(
            f"Required file was not found: {module_path}\n"
            f"Make sure {module_name}.py is in the same folder as gui.py."
        )

    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create a loader for {module_path}")

    module = importlib.util.module_from_spec(spec)
    # Register before execution so imports between the project modules work.
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


MODULES = {
    "noise": ["add_gaussian_noise", "add_salt_pepper", "mean_filter",
              "median_filter", "gaussian_filter"],
    "deblur": ["gaussian_psf", "motion_psf", "apply_blur",
               "inverse_filter", "wiener_filter"],
    "enhance": ["contrast_stretch", "gamma_correct", "hist_equalize",
                "sharpen_laplacian", "unsharp_mask"],
}

# metrics.py is also loaded explicitly from the project folder.
metrics = _load_local_module("metrics")
LOADED_MODULES = {}
MODULE_LOAD_ERRORS = {}
for _module_name in MODULES:
    try:
        LOADED_MODULES[_module_name] = _load_local_module(_module_name)
    except Exception as _error:
        MODULE_LOAD_ERRORS[_module_name] = _error

F = {}       # function name -> REAL callable from a local project module
REAL = {}    # function name -> True (all entries are real implementations)
MISSING_FUNCTIONS = []
for _module_name, _names in MODULES.items():
    _module = LOADED_MODULES.get(_module_name)
    for _function_name in _names:
        if _module is not None and callable(getattr(_module, _function_name, None)):
            F[_function_name] = getattr(_module, _function_name)
            REAL[_function_name] = True
        else:
            MISSING_FUNCTIONS.append(f"{_module_name}.py -> {_function_name}()")

if MODULE_LOAD_ERRORS or MISSING_FUNCTIONS:
    _problems = []
    for _module_name, _error in MODULE_LOAD_ERRORS.items():
        _problems.append(f"- {_module_name}.py: {type(_error).__name__}: {_error}")
    if MISSING_FUNCTIONS:
        _problems.append("Missing required functions:\n  " + "\n  ".join(MISSING_FUNCTIONS))
    raise ImportError(
        "The GUI cannot start because some REAL project functions are unavailable.\n\n"
        + "\n".join(_problems)
        + "\n\nPut noise.py, deblur.py, enhance.py and metrics.py beside gui.py, "
          "and make sure they contain the required function names."
    )


def _image_only(result):
    """Accept a plain image or the (image, diagnostic_steps) pair used by enhance.py."""
    if isinstance(result, tuple):
        result = result[0]
    return np.asarray(result)


def _low_contrast(img, factor, shift):
    """GUI-side degradation for the 'dark / low contrast' test scenario."""
    out = 128.0 + (img.astype(np.float64) - 128.0) * factor + shift
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------
# Operation registry.  param spec: (key, label, default, min, max, step, is_int)
# ----------------------------------------------------------------------------
GB = [("size", "PSF size", 15, 3, 61, 2, True), ("sigma", "PSF sigma", 3.0, 0.5, 20, 0.5, False)]
MB = [("length", "Length", 15, 3, 60, 1, True), ("angle", "Angle", 30.0, 0, 180, 5, False)]
EPS = ("eps", "eps", 0.01, 1e-6, 1, 0.005, False)
KK = ("K", "K", 0.01, 1e-6, 1, 0.005, False)

OPS = {
    "[Degrade] Gaussian Noise": dict(
        kind="degrade", params=[("sigma", "Sigma", 25.0, 1, 100, 1, False)],
        run=lambda img, sigma: F["add_gaussian_noise"](img, sigma=sigma),
        funcs=["add_gaussian_noise"]),
    "[Degrade] Salt & Pepper": dict(
        kind="degrade", params=[("amount", "Amount", 0.05, 0.001, 0.5, 0.01, False)],
        run=lambda img, amount: F["add_salt_pepper"](img, amount),
        funcs=["add_salt_pepper"]),
    "[Degrade] Gaussian Blur": dict(
        kind="degrade", params=GB, group="gaussian",
        run=lambda img, size, sigma: F["apply_blur"](img, F["gaussian_psf"](size, sigma)),
        funcs=["apply_blur", "gaussian_psf"]),
    "[Degrade] Motion Blur": dict(
        kind="degrade", params=MB, group="motion",
        run=lambda img, length, angle: F["apply_blur"](img, F["motion_psf"](length, angle)),
        funcs=["apply_blur", "motion_psf"]),
    "[Degrade] Dark / Low Contrast": dict(
        kind="degrade",
        params=[("factor", "Contrast x", 0.4, 0.05, 1, 0.05, False),
                ("shift", "Brightness", -40.0, -120, 120, 5, False)],
        run=_low_contrast, funcs=[]),
    "[Restore] Mean Filter": dict(
        kind="restore", params=[("size", "Size", 3, 3, 21, 2, True)],
        run=lambda img, size: F["mean_filter"](img, size), funcs=["mean_filter"]),
    "[Restore] Median Filter": dict(
        kind="restore", params=[("size", "Size", 3, 3, 21, 2, True)],
        run=lambda img, size: F["median_filter"](img, size), funcs=["median_filter"]),
    "[Restore] Gaussian Filter": dict(
        kind="restore",
        params=[("size", "Size", 5, 3, 31, 2, True), ("sigma", "Sigma", 1.0, 0.3, 10, 0.1, False)],
        run=lambda img, size, sigma: F["gaussian_filter"](img, size, sigma),
        funcs=["gaussian_filter"]),
    "[Restore] Inverse (Gaussian blur)": dict(
        kind="restore", params=GB + [EPS], group="gaussian",
        run=lambda img, size, sigma, eps: F["inverse_filter"](img, F["gaussian_psf"](size, sigma), eps),
        funcs=["inverse_filter", "gaussian_psf"]),
    "[Restore] Inverse (Motion blur)": dict(
        kind="restore", params=MB + [EPS], group="motion",
        run=lambda img, length, angle, eps: F["inverse_filter"](img, F["motion_psf"](length, angle), eps),
        funcs=["inverse_filter", "motion_psf"]),
    "[Restore] Wiener (Gaussian blur)": dict(
        kind="restore", params=GB + [KK], group="gaussian",
        run=lambda img, size, sigma, K: F["wiener_filter"](img, F["gaussian_psf"](size, sigma), K),
        funcs=["wiener_filter", "gaussian_psf"]),
    "[Restore] Wiener (Motion blur)": dict(
        kind="restore", params=MB + [KK], group="motion",
        run=lambda img, length, angle, K: F["wiener_filter"](img, F["motion_psf"](length, angle), K),
        funcs=["wiener_filter", "motion_psf"]),
    "[Restore] Contrast Stretch": dict(
        kind="restore", params=[],
        run=lambda img: _image_only(F["contrast_stretch"](img)), funcs=["contrast_stretch"]),
    "[Restore] Gamma Correction": dict(
        kind="restore", params=[("gamma", "Gamma", 0.6, 0.1, 5, 0.1, False)],
        run=lambda img, gamma: _image_only(F["gamma_correct"](img, gamma)), funcs=["gamma_correct"]),
    "[Restore] Histogram Equalization": dict(
        kind="restore", params=[],
        run=lambda img: _image_only(F["hist_equalize"](img)), funcs=["hist_equalize"]),
    "[Restore] Laplacian Sharpen": dict(
        kind="restore", params=[("strength", "Strength", 1.0, 0.1, 5, 0.1, False)],
        run=lambda img, strength: _image_only(F["sharpen_laplacian"](img, strength)),
        funcs=["sharpen_laplacian"]),
    "[Restore] Unsharp Mask": dict(
        kind="restore",
        params=[("size", "Size", 5, 3, 31, 2, True), ("sigma", "Sigma", 1.0, 0.3, 10, 0.1, False),
                ("amount", "Amount", 1.5, 0.1, 5, 0.1, False)],
        run=lambda img, size, sigma, amount: _image_only(F["unsharp_mask"](img, size, sigma, amount)),
        funcs=["unsharp_mask"]),
}


def defaults_of(name):
    return {p[0]: p[2] for p in OPS[name]["params"]}


def with_inherited_psf(name, pipeline):
    """Default params of `name`; PSF params copied from a matching blur in the pipeline."""
    params = defaults_of(name)
    group = OPS[name].get("group")
    if group and OPS[name]["kind"] == "restore":
        for dname, dparams in reversed(pipeline):
            if OPS[dname]["kind"] == "degrade" and OPS[dname].get("group") == group:
                for k in params:
                    if k in dparams:
                        params[k] = dparams[k]
                break
    return params


def make_test_image(n=256):
    """Built-in synthetic image (gradient + shapes + stripes + text-like bars)."""
    y, x = np.mgrid[0:n, 0:n]
    img = 50 + 110 * (x / n)
    img[(x - n * 0.3) ** 2 + (y - n * 0.35) ** 2 < (n * 0.15) ** 2] = 220
    img[int(n * 0.55):int(n * 0.85), int(n * 0.5):int(n * 0.9)] = 30
    for i in range(6):
        img[int(n * 0.6) + i * 8: int(n * 0.6) + i * 8 + 3, int(n * 0.55):int(n * 0.85)] = 200
    ys, xs = slice(int(n * 0.75), int(n * 0.9)), slice(int(n * 0.1), int(n * 0.4))
    img[ys, xs] += 40 * np.sin(x[ys, xs] / 3.0)
    return np.clip(img, 0, 255).astype(np.uint8)


def fmt(v, nd=2):
    return "inf" if v == float("inf") else f"{v:.{nd}f}"


# ----------------------------------------------------------------------------
# Application
# ----------------------------------------------------------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Image Restoration & Enhancement - Project 06")
        self.geometry("1320x800")
        self.original = None
        self.steps = []          # [(label, image)]
        self.degraded = None
        self.result = None
        self.pipeline = []       # [(op_name, params)]
        self.compare_rows = []
        self.param_vars = {}
        self._build_ui()
        self._update_status()

    # ---------------- UI construction ----------------
    def _build_ui(self):
        left = ttk.Frame(self, padding=8)
        left.pack(side=tk.LEFT, fill=tk.Y)
        right = ttk.Frame(self, padding=4)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        ttk.Button(left, text="Load Image...", command=self.load_image).pack(fill=tk.X)
        ttk.Button(left, text="Use built-in test image", command=self.use_test_image).pack(fill=tk.X, pady=(2, 8))

        row = ttk.Frame(left)
        row.pack(fill=tk.X)
        ttk.Label(row, text="Random seed:").pack(side=tk.LEFT)
        self.seed_var = tk.StringVar(value="0")
        ttk.Spinbox(row, from_=0, to=99999, width=8, textvariable=self.seed_var).pack(side=tk.LEFT, padx=4)

        ttk.Separator(left).pack(fill=tk.X, pady=8)
        ttk.Label(left, text="Operation:").pack(anchor="w")
        self.op_var = tk.StringVar(value=list(OPS)[0])
        cb = ttk.Combobox(left, textvariable=self.op_var, values=list(OPS), state="readonly", width=34)
        cb.pack(fill=tk.X)
        cb.bind("<<ComboboxSelected>>", lambda e: self._build_params())

        self.param_frame = ttk.Frame(left)
        self.param_frame.pack(fill=tk.X, pady=6)
        ttk.Button(left, text="Add step to pipeline", command=self.add_step).pack(fill=tk.X)

        ttk.Label(left, text="Pipeline (runs top to bottom):").pack(anchor="w", pady=(10, 0))
        self.listbox = tk.Listbox(left, height=9, width=44)
        self.listbox.pack(fill=tk.X)
        r = ttk.Frame(left)
        r.pack(fill=tk.X, pady=2)
        ttk.Button(r, text="Remove", command=self.remove_step).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(r, text="Clear", command=self.clear_pipeline).pack(side=tk.LEFT, expand=True, fill=tk.X)

        ttk.Button(left, text="RUN PIPELINE", command=self.run_pipeline).pack(fill=tk.X, pady=(8, 2))
        ttk.Button(left, text="Save result image...", command=self.save_result).pack(fill=tk.X)
        ttk.Button(left, text="Export all (images + CSV)...", command=self.export_all).pack(fill=tk.X, pady=2)

        self.status = tk.StringVar()
        ttk.Label(left, textvariable=self.status, wraplength=300, foreground="#555").pack(anchor="w", pady=8)

        self.nb = ttk.Notebook(right)
        self.nb.pack(fill=tk.BOTH, expand=True)
        self.fig_images = self._fig_tab("Images")
        self.fig_steps = self._fig_tab("Steps")
        self.fig_hist = self._fig_tab("Histograms")
        self._build_metrics_tab()
        self._build_params()

    def _fig_tab(self, title):
        frame = ttk.Frame(self.nb)
        self.nb.add(frame, text=title)
        fig = Figure(figsize=(9, 5), dpi=100)
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        return fig, canvas

    def _build_metrics_tab(self):
        frame = ttk.Frame(self.nb, padding=8)
        self.nb.add(frame, text="Metrics & Compare")
        ttk.Label(frame, text="Current run (vs. original image):").pack(anchor="w")
        self.tree = ttk.Treeview(frame, columns=("cmp", "mse", "psnr", "ssim"), show="headings", height=3)
        for c, t, w in (("cmp", "Comparison", 260), ("mse", "MSE", 110), ("psnr", "PSNR (dB)", 110), ("ssim", "SSIM", 110)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="center" if c != "cmp" else "w")
        self.tree.pack(fill=tk.X, pady=(2, 12))

        ttk.Label(frame, text="Compare restoration methods on the degraded image (same image, same params):").pack(anchor="w")
        box = ttk.Frame(frame)
        box.pack(fill=tk.X)
        self.cmp_vars = {}
        restores = [n for n in OPS if OPS[n]["kind"] == "restore"]
        for i, n in enumerate(restores):
            v = tk.BooleanVar(value=False)
            self.cmp_vars[n] = v
            ttk.Checkbutton(box, text=n.replace("[Restore] ", ""), variable=v).grid(row=i // 3, column=i % 3, sticky="w", padx=6)
        r = ttk.Frame(frame)
        r.pack(fill=tk.X, pady=6)
        ttk.Button(r, text="Run comparison", command=self.run_compare).pack(side=tk.LEFT)
        ttk.Button(r, text="Save table as CSV...", command=self.save_compare_csv).pack(side=tk.LEFT, padx=6)
        self.cmp_tree = ttk.Treeview(frame, columns=("m", "mse", "psnr", "ssim"), show="headings", height=10)
        for c, t, w in (("m", "Method", 260), ("mse", "MSE", 110), ("psnr", "PSNR (dB)", 110), ("ssim", "SSIM", 110)):
            self.cmp_tree.heading(c, text=t)
            self.cmp_tree.column(c, width=w, anchor="center" if c != "m" else "w")
        self.cmp_tree.pack(fill=tk.BOTH, expand=True)

    def _build_params(self):
        for w in self.param_frame.winfo_children():
            w.destroy()
        name = self.op_var.get()
        defaults = with_inherited_psf(name, self.pipeline)
        self.param_vars = {}
        for i, (key, label, _d, lo, hi, inc, _int) in enumerate(OPS[name]["params"]):
            ttk.Label(self.param_frame, text=label + ":").grid(row=i, column=0, sticky="w")
            var = tk.StringVar(value=str(defaults[key]))
            ttk.Spinbox(self.param_frame, from_=lo, to=hi, increment=inc, textvariable=var, width=10).grid(row=i, column=1, padx=6, pady=1)
            self.param_vars[key] = var
        if not OPS[name]["params"]:
            ttk.Label(self.param_frame, text="(no parameters)").grid(row=0, column=0)
        tag = "real" if all(REAL.get(f, True) for f in OPS[name]["funcs"]) else "MOCK (teammate code not found yet)"
        ttk.Label(self.param_frame, text=f"Implementation: {tag}", foreground="#888").grid(columnspan=2, sticky="w", pady=(4, 0))

    def _update_status(self, extra=""):
        n_real = sum(REAL.values())
        txt = f"Real functions: {n_real}/{len(REAL)}"
        if self.original is not None:
            txt += f"  |  image {self.original.shape[1]}x{self.original.shape[0]}"
        if extra:
            txt += "\n" + extra
        self.status.set(txt)

    # ---------------- image loading ----------------
    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All", "*.*")])
        if not path:
            return
        try:
            im = Image.open(path).convert("L")
        except Exception as e:
            messagebox.showerror("Error", f"Cannot open image:\n{e}")
            return
        note = ""
        if max(im.size) > 512:
            s = 512.0 / max(im.size)
            im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
            note = "Image resized to max side 512."
        self._set_original(np.array(im, dtype=np.uint8), note)

    def use_test_image(self):
        self._set_original(make_test_image(), "Using built-in test image.")

    def _set_original(self, arr, note=""):
        self.original = arr
        self.steps = [("Original", arr)]
        self.degraded = self.result = None
        self._update_status(note)
        self.draw_all()

    # ---------------- pipeline editing ----------------
    def _read_params(self):
        out = {}
        for (key, label, _d, lo, hi, _inc, is_int) in OPS[self.op_var.get()]["params"]:
            try:
                v = float(self.param_vars[key].get())
            except ValueError:
                raise ValueError(f"'{label}' must be a number")
            if not (lo <= v <= hi):
                raise ValueError(f"'{label}' must be between {lo} and {hi}")
            out[key] = int(round(v)) if is_int else v
        return out

    def add_step(self):
        try:
            params = self._read_params()
        except ValueError as e:
            messagebox.showwarning("Invalid parameter", str(e))
            return
        self.pipeline.append((self.op_var.get(), params))
        self._refresh_listbox()
        self._build_params()

    def remove_step(self):
        sel = self.listbox.curselection()
        if sel:
            self.pipeline.pop(sel[0])
            self._refresh_listbox()

    def clear_pipeline(self):
        self.pipeline = []
        self._refresh_listbox()

    def _refresh_listbox(self):
        self.listbox.delete(0, tk.END)
        for i, (n, p) in enumerate(self.pipeline, 1):
            ps = ", ".join(f"{k}={round(v, 4) if isinstance(v, float) else v}" for k, v in p.items())
            self.listbox.insert(tk.END, f"{i}. {n.split('] ')[-1]}  ({ps})" if ps else f"{i}. {n.split('] ')[-1]}")

    # ---------------- running ----------------
    def _apply(self, name, img, params, warnings):
        out = np.asarray(OPS[name]["run"](img, **params))
        if out.ndim != 2 or out.shape != img.shape:
            raise ValueError(f"{name}: output shape {out.shape}, expected {img.shape}")
        if out.dtype != np.uint8:
            warnings.append(f"{name.split('] ')[-1]} returned {out.dtype} (converted to uint8)")
            out = np.clip(np.round(out), 0, 255).astype(np.uint8)
        return out

    def run_pipeline(self):
        if self.original is None:
            messagebox.showinfo("No image", "Load an image (or use the test image) first.")
            return
        if not self.pipeline:
            messagebox.showinfo("Empty pipeline", "Add at least one step.")
            return
        try:
            np.random.seed(int(float(self.seed_var.get())))
        except ValueError:
            np.random.seed(0)
        img = self.original.copy()
        steps = [("Original", img)]
        last_deg = 0
        warnings = []
        for name, params in self.pipeline:
            try:
                img = self._apply(name, img, params, warnings)
            except Exception as e:
                messagebox.showerror("Step failed", f"{name}\n\n{type(e).__name__}: {e}")
                return
            steps.append((name.split("] ")[-1], img))
            if OPS[name]["kind"] == "degrade":
                last_deg = len(steps) - 1
        self.steps = steps
        self.degraded = steps[last_deg][1]
        self.result = img
        self._update_status("; ".join(warnings))
        self.draw_all()
        self.nb.select(0)

    def run_compare(self):
        if self.original is None or self.degraded is None:
            messagebox.showinfo("Run first", "Run a pipeline first so there is a degraded image to restore.")
            return
        chosen = [n for n, v in self.cmp_vars.items() if v.get()]
        if not chosen:
            messagebox.showinfo("Nothing selected", "Tick at least one method.")
            return
        degrade_only = [(n, p) for n, p in self.pipeline if OPS[n]["kind"] == "degrade"]
        self.compare_rows = []
        for r in self.cmp_tree.get_children():
            self.cmp_tree.delete(r)
        m = metrics.all_metrics(self.original, self.degraded)
        self.compare_rows.append(("Degraded (no restoration)", m))
        for n in chosen:
            try:
                np.random.seed(int(float(self.seed_var.get())))
                out = self._apply(n, self.degraded, with_inherited_psf(n, degrade_only), [])
            except Exception as e:
                messagebox.showerror("Method failed", f"{n}\n\n{type(e).__name__}: {e}")
                return
            self.compare_rows.append((n.replace("[Restore] ", ""), metrics.all_metrics(self.original, out)))
        for label, m in self.compare_rows:
            self.cmp_tree.insert("", tk.END, values=(label, fmt(m["MSE"]), fmt(m["PSNR"]), fmt(m["SSIM"], 4)))

    # ---------------- drawing ----------------
    @staticmethod
    def _show(ax, img, title):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    def draw_all(self):
        fig, canvas = self.fig_images
        fig.clear()
        if self.original is None:
            canvas.draw()
            return
        items = [("Original", self.original)]
        if self.degraded is not None:
            md = metrics.all_metrics(self.original, self.degraded)
            mr = metrics.all_metrics(self.original, self.result)
            items.append((f"Degraded\nPSNR {fmt(md['PSNR'])} dB | SSIM {fmt(md['SSIM'], 3)}", self.degraded))
            items.append((f"Processed\nPSNR {fmt(mr['PSNR'])} dB | SSIM {fmt(mr['SSIM'], 3)}", self.result))
            self._fill_summary(md, mr)
        for i, (t, im) in enumerate(items):
            self._show(fig.add_subplot(1, len(items), i + 1), im, t)
        fig.tight_layout()
        canvas.draw()

        fig, canvas = self.fig_steps
        fig.clear()
        n = len(self.steps)
        cols = min(4, n)
        rows = int(np.ceil(n / cols))
        for i, (t, im) in enumerate(self.steps):
            self._show(fig.add_subplot(rows, cols, i + 1), im, f"{i}. {t}")
        fig.tight_layout()
        canvas.draw()

        fig, canvas = self.fig_hist
        fig.clear()
        hist_items = [("Original", self.original)]
        if self.degraded is not None:
            hist_items += [("Degraded", self.degraded), ("Processed", self.result)]
        for i, (t, im) in enumerate(hist_items):
            ax = fig.add_subplot(1, len(hist_items), i + 1)
            ax.bar(np.arange(256), metrics.histogram(im), width=1.0, color="#444")
            ax.set_title(f"Histogram - {t}", fontsize=9)
            ax.set_xlim(0, 255)
            ax.set_xlabel("Gray level", fontsize=8)
        fig.tight_layout()
        canvas.draw()

    def _fill_summary(self, md, mr):
        for r in self.tree.get_children():
            self.tree.delete(r)
        self.tree.insert("", tk.END, values=("Original vs Degraded", fmt(md["MSE"]), fmt(md["PSNR"]), fmt(md["SSIM"], 4)))
        self.tree.insert("", tk.END, values=("Original vs Processed", fmt(mr["MSE"]), fmt(mr["PSNR"]), fmt(mr["SSIM"], 4)))
        gain = mr["PSNR"] - md["PSNR"] if np.isfinite(mr["PSNR"]) and np.isfinite(md["PSNR"]) else float("nan")
        self.tree.insert("", tk.END, values=("PSNR gain (Processed - Degraded)", "", f"{gain:+.2f}", f"{mr['SSIM'] - md['SSIM']:+.4f}"))

    # ---------------- saving / export ----------------
    @staticmethod
    def _save_img(arr, path):
        Image.fromarray(np.asarray(arr, dtype=np.uint8), "L").save(path)

    def save_result(self):
        if self.result is None:
            messagebox.showinfo("Nothing to save", "Run a pipeline first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp")])
        if path:
            self._save_img(self.result, path)

    def save_compare_csv(self):
        if not self.compare_rows:
            messagebox.showinfo("Nothing to save", "Run a comparison first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if path:
            self._write_compare(path)

    def _write_compare(self, path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Method", "MSE", "PSNR_dB", "SSIM"])
            for label, m in self.compare_rows:
                w.writerow([label, f"{m['MSE']:.4f}", fmt(m["PSNR"], 4), f"{m['SSIM']:.4f}"])

    def export_all(self):
        if self.result is None:
            messagebox.showinfo("Nothing to export", "Run a pipeline first.")
            return
        d = filedialog.askdirectory(title="Choose export folder")
        if not d:
            return
        self._save_img(self.original, os.path.join(d, "original.png"))
        self._save_img(self.degraded, os.path.join(d, "degraded.png"))
        self._save_img(self.result, os.path.join(d, "processed.png"))
        for i, (t, im) in enumerate(self.steps):
            safe = "".join(c if c.isalnum() else "_" for c in t)
            self._save_img(im, os.path.join(d, f"step_{i:02d}_{safe}.png"))
        md = metrics.all_metrics(self.original, self.degraded)
        mr = metrics.all_metrics(self.original, self.result)
        with open(os.path.join(d, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Comparison", "MSE", "PSNR_dB", "SSIM"])
            for lab, m in (("Original vs Degraded", md), ("Original vs Processed", mr)):
                w.writerow([lab, f"{m['MSE']:.4f}", fmt(m["PSNR"], 4), f"{m['SSIM']:.4f}"])
        with open(os.path.join(d, "pipeline.txt"), "w", encoding="utf-8") as f:
            f.write(f"seed={self.seed_var.get()}\n")
            for n, p in self.pipeline:
                f.write(f"{n}  {p}\n")
        if self.compare_rows:
            self._write_compare(os.path.join(d, "compare.csv"))
        self.fig_hist[0].savefig(os.path.join(d, "histograms.png"), dpi=120)
        self.fig_images[0].savefig(os.path.join(d, "side_by_side.png"), dpi=120)
        messagebox.showinfo("Exported", f"Saved to:\n{d}")


if __name__ == "__main__":
    if "--check" in sys.argv:
        print("All real project functions were loaded successfully.")
        for _module_name, _module in LOADED_MODULES.items():
            print(f"\n{_module_name}: {Path(_module.__file__).resolve()}")
            for _function_name in MODULES[_module_name]:
                print(f"  OK  {_function_name}()")
        print(f"\nReal functions available: {len(F)}/{sum(len(v) for v in MODULES.values())}")
    else:
        App().mainloop()
