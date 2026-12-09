"""Image enhancement operations for Project 6.

The original project functions that return (image, steps) are kept for the
teammate's workflow. GUI-compatible functions are also provided and return an
image array directly, as gui.py expects.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _gray_uint8(img):
    arr = np.asarray(img)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D grayscale image, got shape {arr.shape}")
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def histogram(img):
    """Count pixels for each gray level from 0 to 255."""
    gray = _gray_uint8(img)
    return np.bincount(gray.ravel(), minlength=256)


def rgb_to_ycbcr(img):
    img = np.asarray(img).astype(float)
    if img.ndim != 3 or img.shape[2] < 3:
        raise ValueError("rgb_to_ycbcr expects an RGB image")
    R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cb = 128 - 0.168736 * R - 0.331264 * G + 0.5 * B
    Cr = 128 + 0.5 * R - 0.418688 * G - 0.081312 * B
    return Y, Cb, Cr


def ycbcr_to_rgb(Y, Cb, Cr):
    R = Y + 1.402 * (Cr - 128)
    G = Y - 0.344136 * (Cb - 128) - 0.714136 * (Cr - 128)
    B = Y + 1.772 * (Cb - 128)
    out = np.stack([R, G, B], axis=2)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _equalize_gray(gray):
    """Return equalized image, histogram, cumulative count, and mapping table."""
    gray = _gray_uint8(gray)
    hist = histogram(gray)
    cdf = np.cumsum(hist)
    nonzero = cdf[cdf > 0]
    if nonzero.size == 0:
        mapping = np.arange(256, dtype=np.uint8)
        return gray.copy(), hist, cdf, mapping
    cdf_min = int(nonzero[0])
    denominator = gray.size - cdf_min
    if denominator <= 0:
        # A constant image has no contrast to equalize; leave it unchanged.
        mapping = np.arange(256, dtype=np.uint8)
        return gray.copy(), hist, cdf, mapping
    mapping = np.round(255 * (cdf - cdf_min) / denominator)
    mapping = np.clip(mapping, 0, 255).astype(np.uint8)
    result = mapping[gray]
    return result, hist, cdf, mapping


def equalize(img):
    """Histogram equalization; returns (result, diagnostic_steps)."""
    img = np.asarray(img)
    steps = [("Original", img)]
    if img.ndim == 3:
        Y, Cb, Cr = rgb_to_ycbcr(img)
        Y = np.clip(np.rint(Y), 0, 255).astype(np.uint8)
        new_Y, hist, cdf, mapping = _equalize_gray(Y)
        result = ycbcr_to_rgb(new_Y.astype(float), Cb, Cr)
        steps.append(("Y channel", Y))
        result_hist = histogram(new_Y)
    elif img.ndim == 2:
        result, hist, cdf, mapping = _equalize_gray(img)
        result_hist = histogram(result)
    else:
        raise ValueError("equalize expects a grayscale or RGB image")
    steps.extend([
        ("Original histogram", hist),
        ("CDF", cdf),
        ("Mapping table", mapping),
        ("Result histogram", result_hist),
        ("Result", result),
    ])
    return result, steps


def contrast_stretch(img, low_pct=2, high_pct=98):
    """Stretch the selected intensity percentiles to the full 0..255 range."""
    arr = np.asarray(img)
    if arr.ndim not in (2, 3):
        raise ValueError("contrast_stretch expects a grayscale or color image")
    if not 0 <= low_pct < high_pct <= 100:
        raise ValueError("percentiles must satisfy 0 <= low_pct < high_pct <= 100")
    f = arr.astype(float)
    lo = np.percentile(f, low_pct)
    hi = np.percentile(f, high_pct)
    if hi <= lo:
        result = np.clip(np.rint(f), 0, 255).astype(np.uint8)
        return result, [("Original", arr), ("Result", result)]
    f = np.clip(f, lo, hi)
    result = np.clip(np.rint((f - lo) / (hi - lo) * 255), 0, 255).astype(np.uint8)
    steps = [("Original", arr), ("Low/High values", (lo, hi)), ("Result", result)]
    return result, steps


def gamma_correction(img, gamma=0.5):
    """Apply power-law (gamma) intensity correction."""
    arr = np.asarray(img)
    gamma = float(gamma)
    if gamma <= 0:
        raise ValueError("gamma must be greater than 0")
    f = np.clip(arr.astype(float), 0, 255) / 255.0
    result = np.clip(np.rint(255 * f ** gamma), 0, 255).astype(np.uint8)
    return result, [("Original", arr), ("Gamma", gamma), ("Result", result)]


def brightness(img, value=40):
    arr = np.asarray(img)
    result = np.clip(arr.astype(np.int16) + int(value), 0, 255).astype(np.uint8)
    return result, [("Original", arr), ("Added value", value), ("Result", result)]


def _convolve_float(img, kernel):
    """2-D convolution that preserves negative values for sharpening filters."""
    arr = np.asarray(img, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    if arr.ndim != 2 or kernel.ndim != 2:
        raise ValueError("Sharpening filters expect 2-D grayscale images and kernels")
    if kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError("kernel dimensions must be odd")
    ph, pw = kernel.shape[0] // 2, kernel.shape[1] // 2
    padded = np.pad(arr, ((ph, ph), (pw, pw)), mode="edge")
    windows = sliding_window_view(padded, kernel.shape)
    return np.einsum("hwkl,kl->hw", windows, kernel, optimize=True)


def _gaussian_kernel(size, sigma):
    size = int(size)
    sigma = float(sigma)
    if size < 1:
        raise ValueError("size must be at least 1")
    if size % 2 == 0:
        size += 1
    if sigma <= 0:
        raise ValueError("sigma must be greater than 0")
    axis = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    xx, yy = np.meshgrid(axis, axis)
    kernel = np.exp(-(xx * xx + yy * yy) / (2 * sigma * sigma))
    return kernel / kernel.sum()


def sharpen_laplacian(img, strength=1.0):
    """Sharpen grayscale image using the 4-neighbour Laplacian operator."""
    arr = _gray_uint8(img).astype(np.float64)
    strength = float(strength)
    if strength < 0:
        raise ValueError("strength must be >= 0")
    laplacian_kernel = np.array([
        [0, 1, 0],
        [1, -4, 1],
        [0, 1, 0],
    ], dtype=np.float64)
    laplacian = _convolve_float(arr, laplacian_kernel)
    result = np.clip(np.rint(arr - strength * laplacian), 0, 255).astype(np.uint8)
    return result


def unsharp_mask(img, size=5, sigma=1.0, amount=1.5):
    """Enhance edges by adding a scaled high-frequency mask to the image."""
    arr = _gray_uint8(img).astype(np.float64)
    amount = float(amount)
    if amount < 0:
        raise ValueError("amount must be >= 0")
    blurred = _convolve_float(arr, _gaussian_kernel(size, sigma))
    mask = arr - blurred
    result = np.clip(np.rint(arr + amount * mask), 0, 255).astype(np.uint8)
    return result


# GUI compatibility wrappers: these deliberately return only the processed
# image, while the original teammate functions above keep their diagnostic steps.
def gamma_correct(img, gamma=0.5):
    return gamma_correction(img, gamma)[0]


def hist_equalize(img):
    return equalize(img)[0]


__all__ = [
    "histogram", "rgb_to_ycbcr", "ycbcr_to_rgb", "equalize",
    "contrast_stretch", "gamma_correction", "brightness", "gamma_correct",
    "hist_equalize", "sharpen_laplacian", "unsharp_mask",
]


if __name__ == "__main__":
    # Small self-test that does not require a sample photo or metrics.compute_all.
    test = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
    checks = {
        "equalize": equalize(test)[0],
        "stretch": contrast_stretch(test)[0],
        "gamma": gamma_correction(test)[0],
        "laplacian": sharpen_laplacian(test),
        "unsharp": unsharp_mask(test),
    }
    for name, output in checks.items():
        print(f"{name}: shape={output.shape}, dtype={output.dtype}, range={output.min()}..{output.max()}")
