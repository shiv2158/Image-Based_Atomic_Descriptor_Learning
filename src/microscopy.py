"""Fast vectorized STM microscopy rendering, global drift-subtracted preprocessing, and windowing."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import gaussian_filter, map_coordinates, rotate

from src.ising_extended import spins_to_binary


def statistical_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Fisher-Rao / Bhattacharyya geodesic distance on the probability simplex."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = np.clip(p, 0.0, None)
    q = np.clip(q, 0.0, None)
    ps, qs = p.sum(), q.sum()
    if ps <= 0 or qs <= 0:
        return float(np.pi / 2.0)
    p = p / ps
    q = q / qs
    bc = float(np.sqrt(p * q).sum())
    return float(np.arccos(np.clip(bc, 0.0, 1.0)))


def render_stm_square(
    spins: np.ndarray,
    pitch: int = 8,
    sigma: float = 1.25,
    noise: float = 0.12,
    background: float = 0.12,
    amp_bright: float = 1.25,
    amp_dark: float = 0.70,
    amp_jitter: float = 0.04,
    angle_deg: float = 0.0,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized STM-like image renderer matching Notebook 1's physics, ~100x faster.

    Supports optional continuous crystal scan rotation (`angle_deg`) so we can test
    non-axis-aligned scans without hardcoded grid priors.
    """
    rng = np.random.default_rng(seed) if rng is None else rng
    b = spins_to_binary(spins)
    ny, nx = b.shape
    h, w = ny * pitch, nx * pitch

    # Place jittered atomic amplitudes at exact half-integer centers r*pitch + (pitch-1)/2
    # (e.g. 3.5, 11.5, 19.5 for pitch=8) so every 24x24 window [0:24] has its center atom
    # at exact geometric center (11.5, 11.5) with zero rotation/reflection offset!
    amps = np.where(b == 1, amp_bright, amp_dark).astype(np.float64)
    if amp_jitter > 0.0:
        amps = amps * rng.normal(1.0, amp_jitter, size=amps.shape)

    impulse = np.zeros((h, w), dtype=np.float64)
    off = pitch // 2 - 1  # 3 for pitch=8; splitting across {3,4}x{3,4} centers exactly at 3.5!
    impulse[off::pitch, off::pitch] += 0.25 * amps
    impulse[off::pitch, (off + 1)::pitch] += 0.25 * amps
    impulse[(off + 1)::pitch, off::pitch] += 0.25 * amps
    impulse[(off + 1)::pitch, (off + 1)::pitch] += 0.25 * amps

    # Account for variance of 2-pixel box (1/4 -> 0.25 in 1D? Actually variance of {-0.5,+0.5} is 0.25)
    sigma_eff = float(np.sqrt(max(sigma * sigma - 0.25, 0.25)))
    img = gaussian_filter(impulse, sigma=sigma_eff, mode="constant") * (2.0 * np.pi * sigma * sigma)

    yy, xx = np.mgrid[0:h, 0:w]
    if background > 0.0:
        slow = background * (
            np.sin(2.0 * np.pi * xx / w * 1.1) + 0.7 * np.cos(2.0 * np.pi * yy / h * 0.8)
        )
        img = img + slow

    # Atom center coordinates (ny, nx, 2) as (y, x)
    cy = np.arange(ny, dtype=np.float64) * pitch + (pitch - 1) / 2.0
    cx = np.arange(nx, dtype=np.float64) * pitch + (pitch - 1) / 2.0
    gy, gx = np.meshgrid(cy, cx, indexing="ij")
    centers = np.stack([gy, gx], axis=-1)

    if abs(angle_deg) > 1e-6:
        # Rotate clean+background image continuously around center, then add sensor noise
        img = rotate(img, angle=angle_deg, reshape=False, order=3, mode="reflect")
        # Rotate center coordinates consistently (scipy.ndimage.rotate is CCW in (y,x)?)
        # Check convention: scipy rotate(axes=(1,0)) rotates CCW in image plane (x right, y down -> y' = y cos - x sin? Let's match exactly!)
        cy0, cx0 = (h - 1) / 2.0, (w - 1) / 2.0
        rad = np.deg2rad(angle_deg)
        dy = centers[..., 0] - cy0
        dx = centers[..., 1] - cx0
        # For scipy.ndimage.rotate with default axes=(1, 0), positive angle rotates
        # from axis 1 (x) toward axis 0 (y) -> wait: positive angle is CCW visually
        # where y points down, so new_y = cy0 + dy*cos - dx*sin, new_x = cx0 + dy*sin + dx*cos
        new_y = cy0 + dy * np.cos(rad) - dx * np.sin(rad)
        new_x = cx0 + dy * np.sin(rad) + dx * np.cos(rad)
        centers = np.stack([new_y, new_x], axis=-1)

    if noise > 0.0:
        img = img + rng.normal(0.0, noise, size=img.shape)

    # Robust [0, 1] range scaling matching Notebook 1
    vmin, vmax = float(img.min()), float(img.max())
    if vmax > vmin:
        img = (img - vmin) / (vmax - vmin)
    return img.astype(np.float32), centers


def render_stm_triangular(
    spins: np.ndarray,
    pitch: float = 8.0,
    sigma: float = 1.25,
    noise: float = 0.12,
    background: float = 0.12,
    amp_bright: float = 1.25,
    amp_dark: float = 0.70,
    amp_jitter: float = 0.04,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a 2D triangular lattice (exact 60-degree C6 geometry) as an STM image.

    Returns (img, interior_centers) where interior_centers has shape (M, 2) of (y, x)
    coordinates well inside the rendered crop so every extracted patch is valid.
    """
    rng = np.random.default_rng(seed) if rng is None else rng
    b = spins_to_binary(spins)
    ny, nx = b.shape
    dy_row = pitch * np.sqrt(3.0) / 2.0

    # Render a centered rectangular crop of the tiled triangular lattice
    h = int(round(ny * dy_row))
    w = int(round(nx * pitch))
    img = np.zeros((h, w), dtype=np.float64)

    amps = np.where(b == 1, amp_bright, amp_dark).astype(np.float64)
    if amp_jitter > 0.0:
        amps = amps * rng.normal(1.0, amp_jitter, size=amps.shape)

    # Stamp small 9x9 Gaussian kernel per atom (fast & exact sub-pixel centers!)
    rad = int(np.ceil(4.0 * sigma))
    offsets = np.arange(-rad, rad + 1, dtype=np.float64)
    oy, ox = np.meshgrid(offsets, offsets, indexing="ij")

    centers_list = []
    margin = int(np.ceil(2.0 * pitch))

    # Tile horizontally by wrapping x modulo w so the rectangle is completely filled
    for r in range(ny):
        y0 = (r + 0.5) * dy_row
        iy = int(round(y0))
        fy = y0 - iy
        ky = np.exp(-((oy - fy) ** 2) / (2.0 * sigma * sigma))
        for c in range(nx):
            x0 = ((c + 0.5 * r) * pitch) % w
            ix = int(round(x0))
            fx = x0 - ix
            kernel = amps[r, c] * ky * np.exp(-((ox - fx) ** 2) / (2.0 * sigma * sigma))

            # Add with periodic wrap at edges
            ys = (iy + offsets.astype(int)) % h
            xs = (ix + offsets.astype(int)) % w
            img[np.ix_(ys, xs)] += kernel

            if margin <= y0 < h - margin and margin <= x0 < w - margin:
                centers_list.append((y0, x0))

    yy, xx = np.mgrid[0:h, 0:w]
    if background > 0.0:
        slow = background * (
            np.sin(2.0 * np.pi * xx / w * 1.1) + 0.7 * np.cos(2.0 * np.pi * yy / h * 0.8)
        )
        img = img + slow
    if noise > 0.0:
        img = img + rng.normal(0.0, noise, size=img.shape)

    vmin, vmax = float(img.min()), float(img.max())
    if vmax > vmin:
        img = (img - vmin) / (vmax - vmin)
    return img.astype(np.float32), np.asarray(centers_list, dtype=np.float64)


# ---------------------------------------------------------------------------
# 2. Preprocessing & Zero-Dependency Sliding-Window Patch Extraction
# ---------------------------------------------------------------------------

def preprocess_stm_global(image: np.ndarray, drift_sigma: float = 24.0) -> np.ndarray:
    """Remove slow background drift and normalize globally (fixes per-patch z-score bug).

    Unlike Notebook 1's per-patch z-scoring (which blows up pure noise on uniform
    ferromagnetic patches), global normalization preserves the contrast between
    uniform bright domains, uniform dark domains, and mixed interfaces.
    """
    img = np.asarray(image, dtype=np.float32)
    if drift_sigma > 0.0:
        bg = gaussian_filter(img, sigma=drift_sigma, mode="reflect")
        img = img - bg
    med = float(np.median(img))
    q75, q25 = np.percentile(img, [75.0, 25.0])
    scale = float(q75 - q25) / 1.349  # robust std estimate
    if scale < 1e-6:
        scale = float(img.std()) + 1e-6
    return ((img - med) / scale).astype(np.float32)


def extract_windows_grid(
    image: np.ndarray,
    pitch: int = 8,
    neighborhood_atoms: int = 3,
) -> np.ndarray:
    """Exact NumPy equivalent of pycroscopy.ImageWindowing on a regular square grid.

    Returns shape (ny - neighborhood_atoms + 1, nx - neighborhood_atoms + 1, win, win).
    """
    win = neighborhood_atoms * pitch
    all_wins = sliding_window_view(np.asarray(image, dtype=np.float32), (win, win))
    return np.ascontiguousarray(all_wins[::pitch, ::pitch])


def extract_windows_at_centers(
    image: np.ndarray,
    centers: np.ndarray,
    patch_size: int = 24,
) -> np.ndarray:
    """Extract (N, patch_size, patch_size) patches centered at arbitrary (y, x) coordinates.

    Drops centers too close to image borders so no zero-padding artifacts leak in.
    """
    img = np.asarray(image, dtype=np.float32)
    h, w = img.shape
    pts = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    half = patch_size / 2.0
    valid = (
        (pts[:, 0] >= half + 1.0)
        & (pts[:, 0] <= h - half - 1.0)
        & (pts[:, 1] >= half + 1.0)
        & (pts[:, 1] <= w - half - 1.0)
    )
    pts = pts[valid]
    offs = np.arange(patch_size, dtype=np.float64) - (patch_size - 1) / 2.0
    oy, ox = np.meshgrid(offs, offs, indexing="ij")  # (P, P)
    if len(pts) == 0:
        return np.empty((0, patch_size, patch_size), dtype=np.float32)

    all_y = (pts[:, 0:1, None] + oy[None, :, :]).ravel()
    all_x = (pts[:, 1:2, None] + ox[None, :, :]).ravel()
    patches = map_coordinates(img, [all_y, all_x], order=1, mode="reflect").reshape(
        len(pts), patch_size, patch_size
    )
    return patches.astype(np.float32)


def patches_to_notebook1_matrix(windows: np.ndarray) -> np.ndarray:
    """Exact Notebook 1 per-patch z-scoring (for faithful baseline reproduction)."""
    X = windows.reshape(-1, windows.shape[-2] * windows.shape[-1]).astype(np.float64)
    X = X - X.mean(axis=1, keepdims=True)
    X = X / (X.std(axis=1, keepdims=True) + 1e-9)
    return X


def detect_atom_centers_auto(
    image: np.ndarray,
    min_distance: int = 5,
    smooth_sigma: float = 1.4,
    border_margin: int = 13,
) -> np.ndarray:
    """Coordinate-free atomic peak detection from raw noisy STM images (zero lattice priors!).

    Removes slow background drift, suppresses pixel noise with a matched isotropic Gaussian
    filter, and detects local atomic column maxima using skimage.feature.peak_local_max.
    Returns (M, 2) array of (y, x) coordinates well inside the image border.
    """
    from skimage.feature import peak_local_max

    norm = preprocess_stm_global(image, drift_sigma=24.0)
    # Matched isotropic smoothing suppresses high-frequency sensor noise while preserving atom peaks
    smooth = gaussian_filter(norm, sigma=smooth_sigma, mode="reflect")
    # Keep peaks above adaptive threshold (both bright Se and dark Te atoms sit well above inter-atom valleys)
    thresh = float(np.percentile(smooth, 42.0))
    coords = peak_local_max(
        smooth,
        min_distance=min_distance,
        threshold_abs=thresh,
        exclude_border=border_margin,
    )
    return coords.astype(np.float64)
