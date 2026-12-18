"""Data-driven continuous angular, reflection, and Z2 symmetry discovery & invariance metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import torch
import torch.nn.functional as F


def get_device() -> torch.device:
    """Return best available torch device (CUDA -> MPS -> CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_circular_mask(size: int, margin: float = 1.0) -> np.ndarray:
    """Smooth circular window (size, size) that eliminates square-corner rotation artifacts."""
    coords = np.arange(size, dtype=np.float32) - (size - 1) / 2.0
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy)
    r_max = (size - 1) / 2.0 - margin
    r_inner = max(0.0, r_max - 2.0)
    mask = np.ones_like(rr, dtype=np.float32)
    taper = (rr > r_inner) & (rr < r_max)
    mask[taper] = 0.5 * (1.0 + np.cos(np.pi * (rr[taper] - r_inner) / max(r_max - r_inner, 1e-6)))
    mask[rr >= r_max] = 0.0
    return mask


def rotate_patches_torch(
    x: torch.Tensor,
    angle_deg: float,
    reflect: bool = False,
    flip_z2: bool = False,
    mean_template: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply continuous rotation (deg), optional reflection, and optional chemical Z2 flip to (B, C, H, W).

    Under physical spin-flip Z2 in an STM image, the underlying periodic lattice template stays
    fixed while chemical contrast around the mean template reverses: x -> 2*mean_template - x.
    """
    out = x
    if flip_z2:
        if mean_template is not None:
            out = 2.0 * mean_template.to(device=out.device, dtype=out.dtype) - out
        else:
            out = -out
    if reflect:
        out = torch.flip(out, dims=[-1])
    if abs(angle_deg) > 1e-5:
        # Exact fast path for multiples of 90 deg
        rem = angle_deg % 360.0
        if abs(rem - 90.0) < 1e-4:
            out = torch.rot90(out, k=1, dims=[-2, -1])
        elif abs(rem - 180.0) < 1e-4:
            out = torch.rot90(out, k=2, dims=[-2, -1])
        elif abs(rem - 270.0) < 1e-4:
            out = torch.rot90(out, k=3, dims=[-2, -1])
        elif abs(rem) > 1e-4:
            rad = np.deg2rad(angle_deg)
            c, s = float(np.cos(rad)), float(np.sin(rad))
            theta = torch.tensor([[c, -s, 0.0], [s, c, 0.0]], dtype=out.dtype, device=out.device)
            theta = theta.unsqueeze(0).expand(out.shape[0], -1, -1)
            grid = F.affine_grid(theta, out.size(), align_corners=False)
            out = F.grid_sample(out, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    return out


def _distribution_discrepancy(A: np.ndarray, B: np.ndarray) -> float:
    """Fast, sensitive distribution discrepancy combining mean shift + covariance shift (Frobenius).

    In standardized PCA coordinates of local patches, two identical distributions have
    equal mean (~0) and equal covariance (~I). Rotating an anisotropic or mismatched-angle
    lattice changes both mean-of-motifs and pairwise spatial covariance dramatically.
    """
    ma, mb = A.mean(axis=0), B.mean(axis=0)
    ca = np.cov(A, rowvar=False)
    cb = np.cov(B, rowvar=False)
    mean_term = float(np.linalg.norm(ma - mb))
    cov_term = float(np.linalg.norm(ca - cb, ord="fro")) / np.sqrt(A.shape[1])
    return mean_term + cov_term


@dataclass
class DiscoveredSymmetry:
    """Represents a data-discovered symmetry subgroup H <= O(2) x Z2."""

    name: str
    rot_order: int
    angles_deg: list[float]
    has_reflection: bool
    mirror_axis_deg: float
    has_z2: bool
    null_threshold: float
    angular_grid_deg: list[float] = field(default_factory=list)
    angular_discrepancies: list[float] = field(default_factory=list)
    reflection_discrepancy: float = 0.0
    z2_discrepancy: float = 0.0
    mean_template: np.ndarray | None = None

    @property
    def group_elements(self) -> list[tuple[float, bool, bool]]:
        """List of (angle_deg, reflect, flip_z2) tuples enumerating H."""
        elems: list[tuple[float, bool, bool]] = []
        refls = [False, True] if self.has_reflection else [False]
        z2s = [False, True] if self.has_z2 else [False]
        for z2 in z2s:
            for rf in refls:
                for ang in self.angles_deg:
                    eff_ang = (ang + (2.0 * self.mirror_axis_deg if rf else 0.0)) % 360.0
                    elems.append((eff_ang, rf, z2))
        return elems

    @property
    def group_size(self) -> int:
        return len(self.group_elements)

    def orbit_views(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Generate all |H| transformed views of patch batch x: (B, C, H, W)."""
        mt = None
        if self.mean_template is not None:
            mt = torch.from_numpy(self.mean_template).to(device=x.device, dtype=x.dtype).view(1, 1, x.shape[-2], x.shape[-1])
        return [rotate_patches_torch(x, ang, reflect=rf, flip_z2=z2, mean_template=mt) for ang, rf, z2 in self.group_elements]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "rot_order": self.rot_order,
            "angles_deg": [round(float(a), 1) for a in self.angles_deg],
            "has_reflection": bool(self.has_reflection),
            "mirror_axis_deg": round(float(self.mirror_axis_deg), 1),
            "has_z2": bool(self.has_z2),
            "group_size": self.group_size,
            "null_threshold": round(float(self.null_threshold), 4),
            "angular_grid_deg": [round(float(a), 1) for a in self.angular_grid_deg],
            "angular_discrepancies": [round(float(d), 4) for d in self.angular_discrepancies],
            "reflection_discrepancy": round(float(self.reflection_discrepancy), 4),
            "z2_discrepancy": round(float(self.z2_discrepancy), 4),
        }


def fixed_symmetry(name: str = "D4") -> DiscoveredSymmetry:
    """Construct a fixed reference symmetry group (used for ablations)."""
    key = name.upper().replace(" ", "")
    if key == "C1":
        return DiscoveredSymmetry("C1", 1, [0.0], False, 0.0, False, 0.0)
    if key == "D4":
        return DiscoveredSymmetry("D4 (fixed)", 4, [0.0, 90.0, 180.0, 270.0], True, 0.0, False, 0.0)
    if key in ("D4XZ2", "D4_Z2"):
        return DiscoveredSymmetry("D4 x Z2 (fixed)", 4, [0.0, 90.0, 180.0, 270.0], True, 0.0, True, 0.0)
    if key == "D6":
        return DiscoveredSymmetry("D6 (fixed)", 6, [0.0, 60.0, 120.0, 180.0, 240.0, 300.0], True, 0.0, False, 0.0)
    raise ValueError(f"Unknown fixed symmetry: {name}")


def discover_symmetry(
    patches: np.ndarray,
    n_components: int = 16,
    max_patches: int = 2000,
    angle_step_deg: float = 15.0,
    seed: int = 0,
) -> DiscoveredSymmetry:
    """Discover the unbroken symmetry subgroup H <= O(2) x Z2 directly from raw patches.

    Evaluates distribution discrepancy D(g) across continuous rotations (0..345 deg),
    mirror axes (0..165 deg), and intensity inversion (Z2), calibrated against a
    split-half empirical null distribution. Works for arbitrary crystal scan angles,
    square (C4/D4), anisotropic (C2/D2), and triangular/hexagonal (C6/D6) lattices.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(patches, dtype=np.float32)
    if X.ndim == 4:
        X = X.reshape(-1, X.shape[-2], X.shape[-1])
    if len(X) > max_patches:
        idx = rng.choice(len(X), max_patches, replace=False)
        X = X[idx]

    N, H, W = X.shape
    mask = make_circular_mask(H, margin=1.0)
    # Apply circular mask; subtract global mean over masked pixels so Z2 sign flip is centered
    Xm = X * mask[None, :, :]
    mask_t = torch.from_numpy(mask).view(1, 1, H, W)
    Xt = torch.from_numpy(X).unsqueeze(1)  # (N, 1, H, W)

    # Fit PCA on the circularly-masked raw patches + small random rotated subset for neutral basis
    flat0 = Xm.reshape(N, -1)
    basis_views = [flat0]
    for ang in (30.0, 45.0, 90.0, 120.0):
        v = (rotate_patches_torch(Xt[: min(N, 400)], ang) * mask_t).numpy().reshape(-1, H * W)
        basis_views.append(v)
    pool = np.concatenate(basis_views, axis=0)
    mean_vec = pool.mean(axis=0, keepdims=True)
    centered = pool - mean_vec
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    k = min(n_components, Vt.shape[0], N // 4)
    W_pca = Vt[:k].T  # (H*W, k)
    proj0 = (flat0 - mean_vec) @ W_pca
    std_scale = proj0.std(axis=0, keepdims=True) + 1e-6
    Z0 = proj0 / std_scale

    def project(tensor_batch: torch.Tensor) -> np.ndarray:
        arr = (tensor_batch * mask_t).numpy().reshape(len(tensor_batch), -1)
        return ((arr - mean_vec) @ W_pca) / std_scale

    # Also build a dedicated chemical-contrast basis on delta_X = X - mean_template
    # so lattice-peak energy doesn't mask spin-correlation anisotropy (e.g. Jx != Jy)!
    mean_template = X.mean(axis=0).astype(np.float32)  # (H, W)
    dXt = Xt - torch.from_numpy(mean_template).view(1, 1, H, W)
    dflat0 = ((X - mean_template[None, :, :]) * mask[None, :, :]).reshape(N, -1)
    dbasis = [dflat0]
    for ang in (45.0, 90.0, 120.0):
        v = (rotate_patches_torch(dXt[: min(N, 400)], ang) * mask_t).numpy().reshape(-1, H * W)
        dbasis.append(v)
    dpool = np.concatenate(dbasis, axis=0)
    _, _, Vt_c = np.linalg.svd(dpool - dpool.mean(axis=0, keepdims=True), full_matrices=False)
    k_c = min(10, Vt_c.shape[0], N // 4)
    W_chem = Vt_c[:k_c].T
    cproj0 = dflat0 @ W_chem
    cstd = cproj0.std(axis=0, keepdims=True) + 1e-6
    Zc0 = cproj0 / cstd

    def project_chem(tensor_batch: torch.Tensor) -> np.ndarray:
        arr = (tensor_batch * mask_t).numpy().reshape(len(tensor_batch), -1)
        return (arr @ W_chem) / cstd

    # Split-half null calibrations (separate for exact 90-deg vs bilinear continuous rotations)
    null_vals, cnull_vals = [], []
    half = N // 2
    for _ in range(16):
        perm = rng.permutation(N)
        null_vals.append(_distribution_discrepancy(Z0[perm[:half]], Z0[perm[half : 2 * half]]))
        cnull_vals.append(_distribution_discrepancy(Zc0[perm[:half]], Zc0[perm[half : 2 * half]]))
    null_p95 = float(np.percentile(null_vals, 95))
    cnull_p95 = float(np.percentile(cnull_vals, 95))
    # Continuous interpolation floor (for non-90 deg angles like 60 deg on triangular lattice)
    x_roundtrip = rotate_patches_torch(rotate_patches_torch(Xt, 15.0), -15.0)
    interp_floor = _distribution_discrepancy(Z0, project(x_roundtrip))
    thresh_cont = max(null_p95 * 1.6, interp_floor * 1.6) + 0.08
    thresh_exact = null_p95 * 1.8 + 0.05
    cthresh_exact = cnull_p95 * 1.6 + 0.04
    cthresh_cont = max(cnull_p95 * 1.8, _distribution_discrepancy(Zc0, project_chem(rotate_patches_torch(rotate_patches_torch(dXt, 15.0), -15.0))) * 1.5) + 0.08

    # 1. Scan continuous rotations on [0, 360) for BOTH geometry (X) and chemical contrast (delta_X)
    angles_grid = list(np.arange(0.0, 360.0, angle_step_deg))
    ang_disc: list[float] = []
    chem_ang_disc: list[float] = []
    for ang in angles_grid:
        if abs(ang) < 1e-6:
            ang_disc.append(0.0)
            chem_ang_disc.append(0.0)
        else:
            ang_disc.append(_distribution_discrepancy(Z0, project(rotate_patches_torch(Xt, ang))))
            chem_ang_disc.append(_distribution_discrepancy(Zc0, project_chem(rotate_patches_torch(dXt, ang))))

    disc_map = {int(round(a)): d for a, d in zip(angles_grid, ang_disc)}
    cdisc_map = {int(round(a)): d for a, d in zip(angles_grid, chem_ang_disc)}
    non_zero_discs = [d for a, d in zip(angles_grid, ang_disc) if a > 0]
    max_disc = max(non_zero_discs) if non_zero_discs else 0.0

    # Test candidate cyclic orders m in {6, 4, 3, 2, 1}: BOTH lattice geometry AND chemical correlations must pass!
    rot_order = 1
    for m in (6, 4, 3, 2):
        step = 360 // m
        subgroup_angles = [k_i * step for k_i in range(1, m)]
        is_exact_grid = all((a % 90 == 0) for a in subgroup_angles)
        g_thr = thresh_exact if is_exact_grid else thresh_cont
        c_thr = cthresh_exact if is_exact_grid else cthresh_cont

        sub_max_g = max(disc_map[a] for a in subgroup_angles)
        sub_max_c = max(cdisc_map[a] for a in subgroup_angles)

        off_angles = [(k_i * step + step // 2) % 360 for k_i in range(m)]
        off_angles = [a for a in off_angles if a in disc_map]
        off_med = float(np.median([disc_map[a] for a in off_angles])) if off_angles else max_disc

        geom_ok = (sub_max_g <= g_thr) and (max_disc < g_thr or sub_max_g < 0.65 * off_med)
        chem_ok = sub_max_c <= c_thr
        if geom_ok and chem_ok:
            rot_order = m
            break

    chosen_angles = [float(k_i * (360 // rot_order)) for k_i in range(rot_order)]

    # 2. Scan mirror reflection axes in [0, 180) at fine 5-deg resolution (catches off-axis scans!)
    mirror_axes = list(np.arange(0.0, 180.0, 5.0))
    best_mirror_axis = 0.0
    best_mirror_disc = float("inf")
    best_mirror_cdisc = float("inf")
    for ax in mirror_axes:
        d_g = _distribution_discrepancy(Z0, project(rotate_patches_torch(Xt, 2.0 * ax, reflect=True)))
        d_c = _distribution_discrepancy(Zc0, project_chem(rotate_patches_torch(dXt, 2.0 * ax, reflect=True)))
        if d_g + d_c < best_mirror_disc + best_mirror_cdisc:
            best_mirror_disc = d_g
            best_mirror_cdisc = d_c
            best_mirror_axis = float(ax)
    is_exact_refl = (int(round(best_mirror_axis)) % 45 == 0)
    has_reflection = (
        best_mirror_disc <= (thresh_exact if is_exact_refl else thresh_cont)
        and best_mirror_cdisc <= (cthresh_exact if is_exact_refl else cthresh_cont)
    )

    # 3. Test Z2 chemical spin-flip symmetry (delta_X -> -delta_X) via central-atom skewness
    #    The center atom's contrast around the mean template directly measures up/down asymmetry
    #    (x_Se = 0.45 vs 0.50, or external field h != 0) without noise dilution across 24x24 pixels!
    c0 = H // 2
    center_delta = (X - mean_template[None, :, :])[:, c0 - 2 : c0 + 2, c0 - 2 : c0 + 2].mean(axis=(1, 2))
    center_std = float(center_delta.std()) + 1e-6
    cn = center_delta / center_std
    z2_skew = abs(float(np.mean(cn ** 3)))
    # Multi-mode skewness across top 3 chemical contrast PCA modes
    pca_skew = float(np.linalg.norm(np.mean(Zc0[:, :3] ** 3, axis=0)) / np.sqrt(3.0))
    z2_disc = 0.7 * z2_skew + 0.3 * pca_skew
    z2_nulls = []
    for _ in range(32):
        signs = rng.choice(np.array([-1.0, 1.0]), size=N)
        sk_c = abs(float(np.mean((cn * signs) ** 3)))
        sk_p = float(np.linalg.norm(np.mean((Zc0[:, :3] * signs[:, None]) ** 3, axis=0)) / np.sqrt(3.0))
        z2_nulls.append(0.7 * sk_c + 0.3 * sk_p)
    z2_thresh = float(np.percentile(z2_nulls, 95)) * 1.4 + 0.02
    has_z2 = z2_disc <= z2_thresh

    base = f"D{rot_order}" if has_reflection else f"C{rot_order}"
    name = f"{base} x Z2" if has_z2 else base

    # Store combined discrepancy curve (geometry + chemical) for clear UI visualization
    combined_curve = [float(g + c) for g, c in zip(ang_disc, chem_ang_disc)]

    return DiscoveredSymmetry(
        name=name,
        rot_order=rot_order,
        angles_deg=chosen_angles,
        has_reflection=has_reflection,
        mirror_axis_deg=best_mirror_axis,
        has_z2=has_z2,
        null_threshold=float(thresh_exact + cthresh_exact),
        angular_grid_deg=angles_grid,
        angular_discrepancies=combined_curve,
        reflection_discrepancy=float(best_mirror_disc + best_mirror_cdisc),
        z2_discrepancy=z2_disc,
        mean_template=mean_template,
    )


def measure_symmetry_invariance_error(
    embed_patches_fn,
    patches: np.ndarray,
    max_patches: int = 400,
    seed: int = 0,
) -> dict[str, float]:
    """Measure normalized representation sensitivity ||f(g*x) - f(x)|| / std(f(x)) for canonical transforms.

    0.0 = exact invariance; ~1.0 = completely non-invariant (random orientation drift).
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(patches, dtype=np.float32)
    if X.ndim == 4:
        X = X.reshape(-1, X.shape[-2], X.shape[-1])
    if len(X) > max_patches:
        X = X[rng.choice(len(X), max_patches, replace=False)]

    Xt = torch.from_numpy(X).unsqueeze(1)
    mt = torch.from_numpy(X.mean(axis=0)).view(1, 1, X.shape[-2], X.shape[-1])
    Z0 = np.asarray(embed_patches_fn(X), dtype=np.float64)
    denom = float(np.sqrt(np.mean(np.sum((Z0 - Z0.mean(axis=0, keepdims=True)) ** 2, axis=1)))) + 1e-8

    tests = {
        "rot90": (90.0, False, False),
        "rot180": (180.0, False, False),
        "rot60": (60.0, False, False),
        "mirror_x": (0.0, True, False),
        "spin_flip_Z2": (0.0, False, True),
    }
    errors: dict[str, float] = {}
    for label, (ang, rf, z2) in tests.items():
        Xg = rotate_patches_torch(Xt, ang, reflect=rf, flip_z2=z2, mean_template=mt).squeeze(1).numpy()
        Zg = np.asarray(embed_patches_fn(Xg), dtype=np.float64)
        diff = float(np.sqrt(np.mean(np.sum((Zg - Z0) ** 2, axis=1))))
        errors[label] = round(diff / denom, 4)
    return errors
