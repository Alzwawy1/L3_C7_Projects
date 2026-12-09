# Project 06 - Part 4 (Mohamed): GUI + Metrics

## Files
- `metrics.py`: mse, psnr, ssim, histogram (pure numpy; SSIM/PSNR match scikit-image on a test)
- `gui.py`: tkinter GUI (run: `python gui.py`)
- `mocks.py`: placeholder functions (return the image unchanged)

## Setup
    pip install numpy pillow matplotlib
(tkinter ships with Python; on Linux: `sudo apt install python3-tk`)

## Integration
Put `noise.py`, `deblur.py`, `enhance.py` in the same folder as `gui.py`.
The GUI imports each function by its contract name. If a function is missing it uses
the mock, and the status line shows "Real functions: X/15".
Teammates' functions must return a 2D uint8 array with the same shape as the input.

## Using the GUI
1. Load an image (or the built-in test image).
2. Add steps: degradations first, then restorations. PSF params of the restoration
   are auto-filled from the blur you added.
3. Run pipeline: Images / Steps / Histograms / Metrics tabs update.
4. Metrics & Compare: tick several methods, run comparison, save CSV.
5. Export all: images, step images, metrics.csv, pipeline.txt, histograms.
Random seed keeps noise identical between runs (fair comparisons).
