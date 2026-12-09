IMAGE RESTORATION & ENHANCEMENT PROJECT - FIXED FILES

Included files:
  gui.py      Tkinter GUI and pipeline runner
  noise.py    Gaussian noise, salt-and-pepper noise, mean/median/Gaussian filters
  deblur.py   Original deblurring implementation (Gaussian/motion PSF, blur,
              inverse filter, Wiener filter)
  enhance.py  Histogram equalization, contrast stretching, gamma correction,
              Laplacian sharpening, and unsharp mask
  metrics.py  MSE, PSNR, SSIM, histogram, and all_metrics

IMPORTANT
1. Keep these five .py files in the SAME project folder.
2. The GUI does not use mocks.py. You may leave mocks.py in your folder; it is
   simply not imported or used by this gui.py.
3. Open a terminal in that folder and run:

       python gui.py --check

   This checks that all 15 GUI-required processing functions load correctly.
4. If the check passes, run:

       python gui.py

Notes:
- noise.py now provides the GUI-required median and Gaussian filters, plus
  aliases for the existing add_salt_pepper_noise and apply_mean_filter names.
- The GUI calls add_gaussian_noise with sigma as a keyword argument so it does
  not accidentally use sigma as the mean value.
- enhance.py retains the original teammate functions that return (image, steps)
  and adds image-only GUI wrappers gamma_correct and hist_equalize. The GUI also
  unwraps contrast_stretch's (image, steps) result correctly.
- Laplacian sharpening and unsharp masking are implemented in enhance.py.
- deblur.py and metrics.py are based on the submitted source code.

The automated check and operation tests passed in the development environment.
The actual Tkinter window still needs to be opened on your Windows computer.
