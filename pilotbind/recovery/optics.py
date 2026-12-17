"""Fixed regularized inverse for the verification encoder only."""

import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn


def restore(image, width=2.5, regularization=0.01):
    """A bounded, DC-preserving Wiener inverse with reflecting image boundaries.

    The verifier uses the original RGB image for content and consistency checks.
    This internal input to the VAE is never released as an edited image.
    """
    if not np.isfinite([width, regularization]).all() or width <= 0 or regularization <= 0:
        raise ValueError("Expected positive finite filter parameters")
    pixels = np.asarray(image.convert("RGB"), np.float32)
    h, w = pixels.shape[:2]
    freq2 = (np.arange(h)[:, None] / h) ** 2 + (np.arange(w)[None, :] / w) ** 2
    response = np.exp(-0.5 * (np.pi * width) ** 2 * freq2)
    gain = response * (1 + regularization) / (response**2 + regularization)
    spectrum = dctn(pixels, axes=(0, 1), norm="ortho")
    out = idctn(spectrum * gain.astype(np.float32)[:, :, None], axes=(0, 1), norm="ortho")
    return Image.fromarray(np.rint(np.clip(out, 0, 255)).astype(np.uint8))
