"""Turn a vorticity field into an RGB image without needing matplotlib."""
import numpy as np


def vorticity_rgb(w, solid, scale=None):
    """Blue for clockwise, red for anticlockwise, white for still fluid, grey for the body."""
    w = np.nan_to_num(w, nan=0.0)
    if scale is None:
        scale = np.percentile(np.abs(w), 99) or 1.0
    s = np.clip(w / scale, -1, 1)
    r = np.where(s > 0, 1.0, 1.0 + s)
    b = np.where(s < 0, 1.0, 1.0 - s)
    g = 1.0 - np.abs(s)
    img = np.stack([r, g, b], axis=-1)
    img[solid] = 0.35
    # (nx, ny) -> image rows are y, flipped so y points up
    return (np.transpose(img, (1, 0, 2))[::-1] * 255).astype(np.uint8)
