"""
deblur.py - Deblurring in the frequency domain.

Fundamentals of Multimedia - Project 6
Image Restoration and Enhancement System

Person 2: deblurring
    gaussian_psf, motion_psf, apply_blur, inverse_filter, wiener_filter

Contract
--------
Every function takes a 2-D grayscale image as a numpy array of dtype uint8 with
values in [0, 255], and returns an array of the same shape and dtype. The work
is done in float64 internally, then the result is clipped to [0, 255] and cast
back to uint8.

Only numpy is used. No OpenCV, no scikit-image and no ready-made restoration
routine. All the image work is done with FFTs on whole arrays, so there is no
per-pixel Python loop.

Notation
--------
    f       : the true image
    h       : the point spread function (PSF), the blur kernel
    n       : additive noise
    g       : the image we observe,  g = h * f + n      (* means convolution)
    H, F, G : their 2-D discrete Fourier transforms

Two ideas make the whole file work
----------------------------------
1. The convolution theorem.  A convolution in space is a multiplication in
   frequency:  G(u, v) = H(u, v) . F(u, v).  So blurring is one forward FFT,
   one multiplication and one inverse FFT, and deblurring is the same with a
   division instead of a multiplication.

2. Padding.  A DFT computes a *circular* convolution: what leaves one edge of
   the image comes back in at the opposite edge, and sharp edges wrap around as
   ringing. To get a *linear* convolution we mirror-pad the image by half the
   PSF, take the FFT on a grid large enough for the whole convolution, and crop
   the original window out afterwards.

   The PSF is also rolled so that its centre sits at pixel (0, 0) of the FFT
   grid. With that convention a convolution does not move the image, and the
   crop window is the same for blurring and for restoring, which is one less
   place to get an off-by-one error.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "gaussian_psf",
    "motion_psf",
    "apply_blur",
    "inverse_filter",
    "wiener_filter",
]


# ---------------------------------------------------------------------------
# Private helpers (not part of the agreed interface)
# ---------------------------------------------------------------------------

def _as_image(img: np.ndarray) -> np.ndarray:
    """Return the image as a 2-D float64 array, checking that the scale is 0..255."""
    a = np.asarray(img)
    if a.ndim != 2:
        raise ValueError(f"expected a 2-D grayscale image, got shape {a.shape}")
    if a.dtype == np.bool_:
        a = a.astype(np.uint8) * 255
    elif np.issubdtype(a.dtype, np.floating):
        # A float image in 0..1 would come back almost black, so say it clearly
        # instead of returning a wrong picture.
        if a.size and float(a.max()) <= 1.0:
            raise ValueError(
                "expected a uint8 image with values in 0..255, but this float image has "
                "values in 0..1: multiply by 255 and convert to uint8 first")
    return a.astype(np.float64)


def _to_uint8(a: np.ndarray) -> np.ndarray:
    """Clip to [0, 255] and convert back to uint8 (the output contract)."""
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def _normalize_psf(psf: np.ndarray) -> np.ndarray:
    """Return the PSF as float64 with unit sum, so the image keeps its brightness."""
    h = np.asarray(psf, dtype=np.float64)
    if h.ndim != 2:
        raise ValueError(f"expected a 2-D PSF, got shape {h.shape}")
    total = h.sum()
    if total <= 0:
        raise ValueError("the PSF must have a positive sum")
    return h / total


def _prepare(img: np.ndarray, psf: np.ndarray):
    """
    Mirror-pad the image and return:
        img_fft : FFT of the padded image
        psf_fft : FFT of the padded, centre-rolled PSF
        pad     : padding used on each side, (pad_y, pad_x)
        size    : (height, width) of the original image

    The FFT grid is large enough for the full linear convolution of the padded
    image with the PSF, so no energy wraps around the border.
    """
    h_img, w_img = img.shape
    h_psf, w_psf = psf.shape

    pad = (h_psf // 2, w_psf // 2)
    padded = np.pad(img, ((pad[0], pad[0]), (pad[1], pad[1])), mode="reflect")

    fft_shape = (padded.shape[0] + h_psf - 1, padded.shape[1] + w_psf - 1)
    img_fft = np.fft.fft2(padded, s=fft_shape)

    # Put the PSF in the corner of a grid the size of the FFT, then roll it so
    # that its centre sits at (0, 0). The pixels that roll off the top-left
    # come back at the far end of the grid, which is exactly where the circular
    # convolution expects the negative offsets.
    psf_grid = np.zeros(fft_shape, dtype=np.float64)
    psf_grid[:h_psf, :w_psf] = psf
    psf_grid = np.roll(psf_grid, (-pad[0], -pad[1]), axis=(0, 1))
    psf_fft = np.fft.fft2(psf_grid)
    return img_fft, psf_fft, pad, (h_img, w_img)


def _crop_center(a: np.ndarray, pad, size) -> np.ndarray:
    """Cut the original image window back out of the padded result."""
    y0, x0 = pad
    h, w = size
    return a[y0:y0 + h, x0:x0 + w]


def _restore(img: np.ndarray, psf: np.ndarray, gain) -> np.ndarray:
    """
    Shared body of the two filters.

    Both estimate the spectrum of the true image as F_hat = G . gain(H), then
    take one inverse FFT. They differ only in the gain they apply.
    """
    g = _as_image(img)
    h = _normalize_psf(psf)

    g_fft, h_fft, pad, size = _prepare(g, h)

    f_hat = np.real(np.fft.ifft2(g_fft * gain(h_fft)))
    return _to_uint8(_crop_center(f_hat, pad, size))


# ---------------------------------------------------------------------------
# 1. The two point spread functions
# ---------------------------------------------------------------------------

def gaussian_psf(size: int, sigma: float) -> np.ndarray:
    """
    Gaussian blur kernel (out-of-focus lens, atmospheric blur, smoothing).

        h(x, y) = exp( -(x^2 + y^2) / (2 . sigma^2) ),  normalised to sum 1

    Parameters
    ----------
    size  : side of the square kernel in pixels. An even size is rounded up to
            the next odd number so the kernel has a single centre pixel.
    sigma : standard deviation in pixels; this is the strength of the blur.
            A larger sigma spreads the light over more pixels, so more detail
            is lost and more of the spectrum is pushed towards zero.

    Returns
    -------
    (size x size) float64 array summing to 1.
    """
    size = int(size)
    sigma = float(sigma)
    if size < 1:
        raise ValueError("size must be >= 1")
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    if size % 2 == 0:
        size += 1

    axis = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    xx, yy = np.meshgrid(axis, axis)
    h = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))

    total = h.sum()
    return h / total if total > 0 else h


def motion_psf(length: float, angle: float) -> np.ndarray:
    """
    Motion blur kernel: a straight line of `length` pixels, rotated by `angle`.

    If the camera moves during the exposure, every point of the scene is
    smeared along one direction, so the PSF is a line. The line is drawn with
    sub-pixel accuracy: the segment is sampled many times and every sample is
    shared between its four nearest pixels (bilinear deposition). Without that,
    a line at 30 degrees would look like a staircase, and the staircase itself
    would show up in the restored image as a periodic pattern.

    Parameters
    ----------
    length : length of the motion in pixels (may be fractional).
    angle  : direction in degrees, counter-clockwise from the horizontal.
             0 = horizontal, 90 = vertical.

    Returns
    -------
    (size x size) float64 array summing to 1, with an odd size big enough to
    hold the line.
    """
    length = float(length)
    angle = float(angle)
    if length < 1:
        raise ValueError("length must be >= 1")

    size = int(np.ceil(length))
    if size % 2 == 0:
        size += 1
    size = max(size, 3)

    centre = (size - 1) / 2.0
    half = (length - 1.0) / 2.0
    n_samples = max(int(np.ceil(length * 40)), 400)

    t = np.linspace(-half, half, n_samples)
    theta = np.deg2rad(angle)
    # y grows downwards in an image, so the sine term is subtracted to make a
    # positive angle turn counter-clockwise on screen.
    xs = centre + t * np.cos(theta)
    ys = centre - t * np.sin(theta)

    x0 = np.clip(np.floor(xs).astype(int), 0, size - 2)
    y0 = np.clip(np.floor(ys).astype(int), 0, size - 2)
    fx = xs - x0
    fy = ys - y0

    kernel = np.zeros((size, size), dtype=np.float64)
    np.add.at(kernel, (y0, x0), (1.0 - fx) * (1.0 - fy))
    np.add.at(kernel, (y0, x0 + 1), fx * (1.0 - fy))
    np.add.at(kernel, (y0 + 1, x0), (1.0 - fx) * fy)
    np.add.at(kernel, (y0 + 1, x0 + 1), fx * fy)

    total = kernel.sum()
    return kernel / total if total > 0 else kernel


# ---------------------------------------------------------------------------
# 2. Blurring (the forward model)
# ---------------------------------------------------------------------------

def apply_blur(img: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """
    Blur a grayscale image with a PSF, using the FFT.

    Blurring is the convolution g = h * f. The convolution theorem turns it into
    a multiplication of spectra, G = H . F, so one forward FFT, one
    multiplication and one inverse FFT give the blurred image. That is
    O(N log N) for N pixels, against O(N . K) for a direct convolution with a
    K-pixel kernel.

    Parameters
    ----------
    img : 2-D uint8 grayscale image.
    psf : 2-D PSF, for example from gaussian_psf or motion_psf.

    Returns
    -------
    2-D uint8 image, same shape as `img`.
    """
    f = _as_image(img)
    h = _normalize_psf(psf)

    f_fft, h_fft, pad, size = _prepare(f, h)

    blurred = np.real(np.fft.ifft2(f_fft * h_fft))
    return _to_uint8(_crop_center(blurred, pad, size))


# ---------------------------------------------------------------------------
# 3. Restoration: the inverse filter and the Wiener filter
# ---------------------------------------------------------------------------

def inverse_filter(img: np.ndarray, psf: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """
    Inverse filter: divide the blurred spectrum by the PSF spectrum.

    From G = H . F we get F_hat = G / H. On paper this undoes the blur
    perfectly. In practice it fails, for two reasons:

      * H(u, v) goes to zero at high frequencies, so 1 / H goes to infinity.
        The division multiplies the noise and the 8-bit rounding error by a
        huge factor, and the result is dominated by garbage.
      * where H is exactly zero the information is gone; no filter can bring
        it back, and dividing only creates noise.

    `eps` is the guard. Where |H(u, v)| <= eps the gain is set to 0 instead of
    1/H: those frequencies are dropped rather than amplified. A larger eps
    drops more of the spectrum, which means less noise but a softer image.

    Parameters
    ----------
    img : 2-D uint8 blurred image.
    psf : the PSF that produced the blur.
    eps : magnitude threshold on |H|. The normalised PSF spectrum has |H| <= 1,
          so useful values are 1e-1 .. 1e-4. Default 1e-3.

    Returns
    -------
    2-D uint8 image, same shape as `img`.
    """
    eps = float(eps)
    if eps < 0:
        raise ValueError("eps must be >= 0")

    def gain(h_fft: np.ndarray) -> np.ndarray:
        inv = np.zeros_like(h_fft)
        usable = np.abs(h_fft) > eps
        inv[usable] = 1.0 / h_fft[usable]
        return inv

    return _restore(img, psf, gain)


def wiener_filter(img: np.ndarray, psf: np.ndarray, K: float = 1e-2) -> np.ndarray:
    """
    Wiener filter: the compromise between undoing the blur and keeping the
    noise down.

        W(u, v) = H*(u, v) / ( |H(u, v)|^2 + K )

    H* is the complex conjugate of H, and K estimates the noise-to-signal power
    ratio S_nn / S_ff of the image.

    How to read it:
      * where |H| is large (low frequencies) |H|^2 dominates K, so W ~ 1/H: the
        filter behaves like the inverse filter and really undoes the blur;
      * where |H| is small (high frequencies) K dominates, so W ~ H*/K ~ 0: the
        filter switches the noisy frequencies off instead of amplifying them.

    Wiener is therefore a noise-aware, regularised inverse filter. K controls
    where the switch happens: small K keeps more detail and more noise, large K
    gives a cleaner but softer image, and K = 0 gives the inverse filter back
    with all of its problems.

    Parameters
    ----------
    img : 2-D uint8 blurred (and possibly noisy) image.
    psf : the PSF that produced the blur.
    K   : noise-to-signal power ratio, > 0. Default 1e-2.

    Returns
    -------
    2-D uint8 image, same shape as `img`.
    """
    K = float(K)
    if K <= 0:
        raise ValueError("K must be > 0 (K = 0 is the inverse filter; use inverse_filter)")

    def gain(h_fft: np.ndarray) -> np.ndarray:
        return np.conj(h_fft) / (np.abs(h_fft) ** 2 + K)

    return _restore(img, psf, gain)


# ---------------------------------------------------------------------------
# Quick manual check:  python deblur.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # The two PSFs.
    for name, kernel in (
        ("gaussian_psf(31, 4)", gaussian_psf(31, 4)),
        ("motion_psf(21, 30)", motion_psf(21, 30)),
    ):
        print(f"{name}: shape={kernel.shape}, sum={kernel.sum():.6f}, max={kernel.max():.6f}")

    # A 256 x 256 test image with a 1/f spectrum. A photograph has most of its
    # energy at low frequencies, so this behaves like a real picture and not
    # like a flat drawing.
    n = 256
    rng = np.random.default_rng(0)
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.fftfreq(n)[None, :]
    radius = np.sqrt(fx ** 2 + fy ** 2)
    radius[0, 0] = 1.0
    spectrum = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / radius
    test = np.real(np.fft.ifft2(spectrum))
    test = (test - test.min()) / (test.max() - test.min()) * 255.0
    test = np.clip(test, 0, 255).astype(np.uint8)

    def mse(a, b):
        return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))

    def psnr(a, b):
        m = mse(a, b)
        return float("inf") if m == 0 else float(10 * np.log10(255.0 ** 2 / m))

    psf = gaussian_psf(15, 3)
    blurred = apply_blur(test, psf)
    inverse = inverse_filter(blurred, psf, eps=1e-2)
    wiener = wiener_filter(blurred, psf, K=1e-2)

    print()
    print(f"{'':10s} {'MSE':>10s} {'PSNR':>10s}")
    for label, image in (("blurred", blurred), ("inverse", inverse), ("wiener", wiener)):
        print(f"{label:10s} {mse(test, image):10.2f} {psnr(test, image):8.2f} dB")
    print()
    print("The inverse filter lands below the blurred image: that is the noise")
    print("amplification this module is about. The Wiener filter is the fix.")


