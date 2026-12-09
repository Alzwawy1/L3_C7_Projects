"""Noise generation and spatial filtering for Project 6.

All image-processing functions accept NumPy grayscale images (2-D) and also
support RGB images for the general convolution helper. GUI-facing restoration
functions return uint8 arrays with the same shape as the input.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _as_uint8_image(image):
    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected a 2-D grayscale or 3-D color image, got {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] not in (3, 4):
        raise ValueError("Color images must have 3 (RGB) or 4 (RGBA) channels")
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def _odd_kernel_size(size):
    size = int(size)
    if size < 1:
        raise ValueError("kernel_size must be at least 1")
    if size % 2 == 0:
        size += 1
    return size


def add_gaussian_noise(image, mean=0, sigma=25):
    """Add normally distributed noise; `mean` and `sigma` are in gray levels."""
    image = _as_uint8_image(image).astype(np.float32)
    sigma = float(sigma)
    mean = float(mean)
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    noise = np.random.normal(mean, sigma, image.shape)
    return np.clip(np.rint(image + noise), 0, 255).astype(np.uint8)


def add_salt_pepper_noise(image, amount=0.05):
    """Add salt-and-pepper noise. `amount` is the fraction per salt/pepper type."""
    out = _as_uint8_image(image).copy()
    amount = float(amount)
    if not 0 <= amount <= 0.5:
        raise ValueError("amount must be between 0 and 0.5")
    height, width = out.shape[:2]
    count = int(height * width * amount)
    salt_y = np.random.randint(0, height, count)
    salt_x = np.random.randint(0, width, count)
    pepper_y = np.random.randint(0, height, count)
    pepper_x = np.random.randint(0, width, count)
    out[salt_y, salt_x] = 255
    out[pepper_y, pepper_x] = 0
    return out


def convolution(image, kernel):
    """Apply a 2-D kernel with edge padding, preserving image dimensions."""
    image = np.asarray(image, dtype=np.float32)
    kernel = np.asarray(kernel, dtype=np.float32)
    if image.ndim not in (2, 3):
        raise ValueError("image must be 2-D grayscale or 3-D color")
    if kernel.ndim != 2 or not kernel.size:
        raise ValueError("kernel must be a non-empty 2-D array")
    kh, kw = kernel.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("kernel dimensions must be odd")
    pad_h, pad_w = kh // 2, kw // 2
    if image.ndim == 2:
        padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")
        windows = sliding_window_view(padded, (kh, kw))
        output = np.einsum("hwkl,kl->hw", windows, kernel, optimize=True)
    else:
        padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode="edge")
        windows = sliding_window_view(padded, (kh, kw), axis=(0, 1))
        output = np.einsum("hwckl,kl->hwc", windows, kernel, optimize=True)
    return np.clip(np.rint(output), 0, 255).astype(np.uint8)


def apply_mean_filter(image, kernel_size=3):
    """Remove noise using a normalized box/mean kernel."""
    size = _odd_kernel_size(kernel_size)
    kernel = np.full((size, size), 1.0 / (size * size), dtype=np.float32)
    return convolution(image, kernel)


def median_filter(image, kernel_size=3):
    """Remove impulse noise using a spatial median filter."""
    arr = _as_uint8_image(image)
    size = _odd_kernel_size(kernel_size)
    pad = size // 2
    if arr.ndim == 2:
        padded = np.pad(arr, ((pad, pad), (pad, pad)), mode="edge")
        windows = sliding_window_view(padded, (size, size))
        result = np.empty(arr.shape, dtype=np.uint8)
        # Process one image row at a time to keep memory use modest for large kernels.
        for row in range(arr.shape[0]):
            result[row] = np.median(windows[row], axis=(-1, -2)).astype(np.uint8)
        return result

    channels = [median_filter(arr[:, :, c], size) for c in range(arr.shape[2])]
    return np.stack(channels, axis=2)


def gaussian_filter(image, kernel_size=5, sigma=1.0):
    """Smooth an image with a normalized 2-D Gaussian kernel."""
    size = _odd_kernel_size(kernel_size)
    sigma = float(sigma)
    if sigma <= 0:
        raise ValueError("sigma must be greater than 0")
    axis = np.arange(size, dtype=np.float32) - (size - 1) / 2.0
    xx, yy = np.meshgrid(axis, axis)
    kernel = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    kernel /= kernel.sum()
    return convolution(image, kernel)


# Compatibility names expected by gui.py. These are aliases to real functions,
# not mock implementations.
add_salt_pepper = add_salt_pepper_noise
mean_filter = apply_mean_filter


__all__ = [
    "add_gaussian_noise", "add_salt_pepper_noise", "add_salt_pepper",
    "convolution", "apply_mean_filter", "mean_filter", "median_filter",
    "gaussian_filter",
]
