"""metrics.py - Image quality metrics (Person 4: Mohamed).

Pure numpy implementations (no OpenCV / scikit-image / SciPy).
All functions take 2D arrays (grayscale, values 0..255).
"""
import numpy as np


def _prep(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return a, b


def mse(a, b):
    """Mean Squared Error."""
    a, b = _prep(a, b)
    return float(np.mean((a - b) ** 2))


def psnr(a, b, max_val=255.0):
    """Peak Signal-to-Noise Ratio in dB (inf if images are identical)."""
    m = mse(a, b)
    if m == 0:
        return float("inf")
    return float(10.0 * np.log10((max_val ** 2) / m))


def _gauss1d(size, sigma):
    x = np.arange(size) - (size - 1) / 2.0
    k = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


def _sep_filter_valid(img, k):
    """Separable 'valid' filtering using shifted slices (no pixel loops)."""
    n = len(k)
    h = img.shape[0] - n + 1
    w = img.shape[1] - n + 1
    tmp = np.zeros((h, img.shape[1]))
    for i in range(n):
        tmp += k[i] * img[i:i + h, :]
    out = np.zeros((h, w))
    for j in range(n):
        out += k[j] * tmp[:, j:j + w]
    return out


def ssim(a, b, win_size=11, sigma=1.5, L=255.0):
    """Structural Similarity Index (mean SSIM, gaussian window 11x11, sigma 1.5)."""
    a, b = _prep(a, b)
    if a.ndim != 2:
        raise ValueError("ssim expects 2D grayscale images")
    win = min(win_size, a.shape[0], a.shape[1])
    if win % 2 == 0:
        win -= 1
    if win < 3:
        return 1.0 if np.array_equal(a, b) else 0.0
    k = _gauss1d(win, sigma)
    c1 = (0.01 * L) ** 2
    c2 = (0.03 * L) ** 2

    mu_a = _sep_filter_valid(a, k)
    mu_b = _sep_filter_valid(b, k)
    s_aa = _sep_filter_valid(a * a, k) - mu_a ** 2
    s_bb = _sep_filter_valid(b * b, k) - mu_b ** 2
    s_ab = _sep_filter_valid(a * b, k) - mu_a * mu_b

    num = (2 * mu_a * mu_b + c1) * (2 * s_ab + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2)
    return float(np.mean(num / den))


def histogram(img):
    """256-bin histogram (counts per gray level 0..255)."""
    img = np.clip(np.asarray(img), 0, 255).astype(np.uint8)
    return np.bincount(img.ravel(), minlength=256).astype(np.int64)


def all_metrics(ref, img):
    """Convenience: dict with MSE / PSNR / SSIM of img against ref."""
    return {"MSE": mse(ref, img), "PSNR": psnr(ref, img), "SSIM": ssim(ref, img)}



