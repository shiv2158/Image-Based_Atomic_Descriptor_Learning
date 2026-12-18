"""Vectorized 2D Ising, J1-J2 frustrated, anisotropic, Kawasaki, and triangular C6 simulators."""

from __future__ import annotations

import itertools
import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact Physics Codebook from Notebook 1 (12 D4-distinct NN configurations)
# ---------------------------------------------------------------------------

def _transforms_4(v: tuple[int, ...]) -> list[tuple[int, ...]]:
    v = tuple(v)
    rots = [v[i:] + v[:i] for i in range(4)]
    refl = (v[0], v[3], v[2], v[1])
    rots += [refl[i:] + refl[:i] for i in range(4)]
    return rots


def _canonical_nn_config(center: int, neighbors: tuple[int, int, int, int]) -> tuple[int, tuple[int, ...]]:
    return (int(center), min(_transforms_4(tuple(int(x) for x in neighbors))))


def build_physics_nn_codebook() -> tuple[list[tuple[int, tuple[int, ...]]], dict[tuple[int, tuple[int, ...]], int]]:
    """Build the 12 symmetry-distinct nearest-neighbor binary configurations."""
    codebook = []
    for center in (0, 1):
        reps = sorted(
            {_canonical_nn_config(center, nbs) for nbs in itertools.product((0, 1), repeat=4)}
        )
        codebook.extend(reps)
    code_to_idx = {cfg: i for i, cfg in enumerate(codebook)}
    return codebook, code_to_idx


PHYSICS_NN_CODEBOOK, PHYSICS_NN_TO_IDX = build_physics_nn_codebook()

# Lookup table over all 32 5-bit NN states: bit4=center, bits3..0=(N,E,S,W)
_NN_LUT = np.zeros(32, dtype=np.int32)
for _c in (0, 1):
    for _n, _e, _s, _w in itertools.product((0, 1), repeat=4):
        _key = (_c << 4) | (_n << 3) | (_e << 2) | (_s << 1) | _w
        _NN_LUT[_key] = PHYSICS_NN_TO_IDX[_canonical_nn_config(_c, (_n, _e, _s, _w))]


def spins_to_binary(spins: np.ndarray) -> np.ndarray:
    """Convert spins in {-1, +1} or {0, 1} into {0, 1} int8 array."""
    arr = np.asarray(spins)
    if arr.min() < 0:
        return (arr > 0).astype(np.int8)
    return arr.astype(np.int8)


def physics_nn_indices(spins: np.ndarray, interior_only: bool = False) -> np.ndarray:
    """Fast vectorized 12-motif NN physics codebook indices for a 2D binary lattice."""
    b = spins_to_binary(spins)
    n = np.roll(b, 1, axis=0)
    e = np.roll(b, -1, axis=1)
    s = np.roll(b, -1, axis=0)
    w = np.roll(b, 1, axis=1)
    key = (b.astype(np.int32) << 4) | (n.astype(np.int32) << 3) | (e.astype(np.int32) << 2) | (s.astype(np.int32) << 1) | w.astype(np.int32)
    idx = _NN_LUT[key]
    if interior_only:
        idx = idx[1:-1, 1:-1]
    return idx


def physics_nn_histogram(spins: np.ndarray, interior_only: bool = False) -> np.ndarray:
    """Normalized 12-bin NN physics histogram."""
    idx = physics_nn_indices(spins, interior_only=interior_only).ravel()
    counts = np.bincount(idx, minlength=12).astype(float)
    return counts / counts.sum()


def physics_nn_energy_per_site(spins: np.ndarray, w0: float = 0.55) -> float:
    """Unlike nearest-neighbor pair energy per site (matches Notebook 1)."""
    b = spins_to_binary(spins)
    unlike = (b != np.roll(b, 1, axis=0)).sum() + (b != np.roll(b, 1, axis=1)).sum()
    return float(w0 * unlike / b.size)


# ---------------------------------------------------------------------------
# 2. Vectorized Conserved-Composition Kawasaki MC (FeSeTe, optional w2 NNN)
# ---------------------------------------------------------------------------

def make_random_binary_lattice(n: int = 48, x_se: float = 0.45, rng: np.random.Generator | None = None) -> np.ndarray:
    """Binary lattice: 1 = Se (bright), 0 = Te (dark), fixed composition."""
    rng = np.random.default_rng() if rng is None else rng
    flat = np.zeros(n * n, dtype=np.int8)
    flat[: int(round(x_se * n * n))] = 1
    rng.shuffle(flat)
    return flat.reshape(n, n)


def _unlike_energy_at_sites(spins: np.ndarray, r: np.ndarray, c: np.ndarray, w0: float, w2: float) -> np.ndarray:
    """Local unlike-pair energy for vectorized coordinate arrays (r, c)."""
    n_r, n_c = spins.shape
    val = spins[r, c]
    nn = (
        (val != spins[(r - 1) % n_r, c]).astype(np.float64)
        + (val != spins[(r + 1) % n_r, c]).astype(np.float64)
        + (val != spins[r, (c - 1) % n_c]).astype(np.float64)
        + (val != spins[r, (c + 1) % n_c]).astype(np.float64)
    )
    e = w0 * nn
    if w2 != 0.0:
        nnn = (
            (val != spins[(r - 1) % n_r, (c - 1) % n_c]).astype(np.float64)
            + (val != spins[(r - 1) % n_r, (c + 1) % n_c]).astype(np.float64)
            + (val != spins[(r + 1) % n_r, (c - 1) % n_c]).astype(np.float64)
            + (val != spins[(r + 1) % n_r, (c + 1) % n_c]).astype(np.float64)
        )
        e = e + w2 * nnn
    return e


def simulate_kawasaki(
    n: int = 48,
    x_se: float = 0.45,
    w0: float = 0.55,
    w2: float = 0.0,
    sweeps: int = 400,
    burn: int = 150,
    sample_every: int = 25,
    seed: int = 0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Fast exact vectorized Kawasaki MC using non-interacting strided subgrids.

    With stride s >= 3 (dividing n, e.g. s=3 for n=48), any two distinct sites in
    the shifted subgrid have Chebyshev distance >= 3 on the periodic torus, so they
    share neither NN nor NNN bonds nor common neighbors. Simultaneous random-pair
    swaps among subgrid sites therefore obey exact detailed balance, and random
    subgrid shifts per sub-step ensure full ergodicity.
    """
    rng = np.random.default_rng(seed) if rng is None else rng
    spins = make_random_binary_lattice(n, x_se, rng)

    # Choose stride >= 3 that cleanly divides n (fallback to 3 with safe interior)
    stride = 3 if (n % 3 == 0 and n >= 6) else (4 if (n % 4 == 0 and n >= 8) else 3)
    k_r = n // stride
    k_c = n // stride
    n_sub = k_r * k_c
    n_pairs = n_sub // 2
    substeps_per_sweep = max(1, int(round((n * n) / max(n_pairs, 1))))

    base_r = (np.arange(k_r) * stride)[:, None]
    base_c = (np.arange(k_c) * stride)[None, :]
    grid_r = np.broadcast_to(base_r, (k_r, k_c)).ravel()
    grid_c = np.broadcast_to(base_c, (k_r, k_c)).ravel()

    samples: list[np.ndarray] = []
    for sweep in range(sweeps):
        for _ in range(substeps_per_sweep):
            r0 = int(rng.integers(0, stride))
            c0 = int(rng.integers(0, stride))
            rs = (grid_r + r0) % n
            cs = (grid_c + c0) % n

            perm = rng.permutation(n_sub)
            i1 = perm[:n_pairs]
            i2 = perm[n_pairs : 2 * n_pairs]

            r1, c1 = rs[i1], cs[i1]
            r2, c2 = rs[i2], cs[i2]

            # Keep only unlike-spin pairs (like swaps are no-ops)
            s1 = spins[r1, c1]
            s2 = spins[r2, c2]
            diff = s1 != s2
            if not np.any(diff):
                continue

            r1, c1 = r1[diff], c1[diff]
            r2, c2 = r2[diff], c2[diff]

            e_before = _unlike_energy_at_sites(spins, r1, c1, w0, w2) + _unlike_energy_at_sites(spins, r2, c2, w0, w2)
            # Tentatively swap all unlike pairs (mutually non-interacting)
            spins[r1, c1], spins[r2, c2] = spins[r2, c2].copy(), spins[r1, c1].copy()
            e_after = _unlike_energy_at_sites(spins, r1, c1, w0, w2) + _unlike_energy_at_sites(spins, r2, c2, w0, w2)

            dE = e_after - e_before
            reject = (dE > 0.0) & (rng.random(dE.shape) >= np.exp(-np.maximum(dE, 0.0)))
            if np.any(reject):
                rr1, cc1 = r1[reject], c1[reject]
                rr2, cc2 = r2[reject], c2[reject]
                spins[rr1, cc1], spins[rr2, cc2] = spins[rr2, cc2].copy(), spins[rr1, cc1].copy()

        if sweep >= burn and (sweep - burn) % sample_every == 0:
            samples.append(spins.copy())

    if not samples:
        samples.append(spins.copy())
    return spins, samples


# ---------------------------------------------------------------------------
# 3. Vectorized 4-Color 2D Ising (Supports J1, J2, Anisotropic Jx/Jy, Field h)
# ---------------------------------------------------------------------------

def simulate_ising_2d_extended(
    length: int = 48,
    temperature: float = 2.27,
    J1: float = 1.0,
    J2: float = 0.0,
    Jx: float | None = None,
    Jy: float | None = None,
    h: float = 0.0,
    n_replicas: int = 4,
    n_burnin: int = 500,
    n_sweeps: int = 200,
    sample_every: int = 25,
    seed: int = 42,
    return_binary: bool = True,
) -> np.ndarray:
    """4-color vectorized Metropolis-Hastings for general 2D J1-J2 anisotropic Ising.

    Hamiltonian:
        H = -Jx sum_horiz s_i s_j - Jy sum_vert s_i s_j - J2 sum_diag s_i s_j - h sum_i s_i

    Returns snapshots of shape (n_snapshots, length, length) in {0, 1} (if return_binary)
    or {-1, +1} int8.
    """
    if length % 2 != 0:
        raise ValueError("length must be even for 4-color periodic checkerboard updates.")
    jx = J1 if Jx is None else Jx
    jy = J1 if Jy is None else Jy
    beta = 1.0 / max(temperature, 1e-6)
    rng = np.random.default_rng(seed)

    spins = rng.choice(np.array([-1, 1], dtype=np.int8), size=(n_replicas, length, length))
    # 4 sublattices: (r%2, c%2) -> mutually non-interacting under BOTH NN and NNN!
    slices = [
        (slice(0, None, 2), slice(0, None, 2)),
        (slice(0, None, 2), slice(1, None, 2)),
        (slice(1, None, 2), slice(0, None, 2)),
        (slice(1, None, 2), slice(1, None, 2)),
    ]

    snapshots: list[np.ndarray] = []
    for step in range(n_burnin + n_sweeps):
        order = rng.permutation(4)
        for idx in order:
            rs, cs = slices[int(idx)]
            # Local effective field on the whole lattice, sliced to this sublattice
            field_nn = (
                jy * (np.roll(spins, 1, axis=1) + np.roll(spins, -1, axis=1))
                + jx * (np.roll(spins, 1, axis=2) + np.roll(spins, -1, axis=2))
            )
            if J2 != 0.0:
                field_nnn = J2 * (
                    np.roll(np.roll(spins, 1, axis=1), 1, axis=2)
                    + np.roll(np.roll(spins, 1, axis=1), -1, axis=2)
                    + np.roll(np.roll(spins, -1, axis=1), 1, axis=2)
                    + np.roll(np.roll(spins, -1, axis=1), -1, axis=2)
                )
                local_field = field_nn[:, rs, cs] + field_nnn[:, rs, cs] + h
            else:
                local_field = field_nn[:, rs, cs] + h

            s_sub = spins[:, rs, cs]
            dE = 2.0 * s_sub * local_field
            flip = (dE <= 0.0) | (rng.random(s_sub.shape) < np.exp(-beta * np.maximum(dE, 0.0)))
            spins[:, rs, cs] = np.where(flip, -s_sub, s_sub)

        if step >= n_burnin and (step - n_burnin) % sample_every == 0:
            snapshots.append(spins.copy())

    out = np.concatenate(snapshots, axis=0) if snapshots else spins.copy()
    if return_binary:
        return (out > 0).astype(np.int8)
    return out


# ---------------------------------------------------------------------------
# 4. Vectorized 3-Color 2D Triangular-Lattice Ising (Exact C6 Symmetry)
# ---------------------------------------------------------------------------

def simulate_ising_triangular(
    length: int = 48,
    temperature: float = 3.64,
    J: float = 1.0,
    h: float = 0.0,
    n_replicas: int = 4,
    n_burnin: int = 500,
    n_sweeps: int = 200,
    sample_every: int = 25,
    seed: int = 42,
    return_binary: bool = True,
) -> np.ndarray:
    """3-color vectorized Metropolis-Hastings on an L x L triangular lattice (C6 symmetry).

    Basis vectors: a1 = (1, 0), a2 = (1/2, sqrt(3)/2).
    Each site (r, c) has 6 equidistant neighbors:
        (r, c+/-1), (r+/-1, c), (r+1, c-1), (r-1, c+1).
    Coloring (r + 2*c) % 3 guarantees all 6 neighbors have different colors when 3 | L.
    Critical temperature of ferromagnetic triangular Ising is Tc = 4 / ln(3) ~ 3.641.
    """
    if length % 3 != 0:
        raise ValueError("length must be divisible by 3 for 3-color periodic triangular updates.")
    beta = 1.0 / max(temperature, 1e-6)
    rng = np.random.default_rng(seed)

    spins = rng.choice(np.array([-1, 1], dtype=np.int8), size=(n_replicas, length, length))
    rr, cc = np.indices((length, length))
    masks = [((rr + 2 * cc) % 3) == k for k in range(3)]

    snapshots: list[np.ndarray] = []
    for step in range(n_burnin + n_sweeps):
        for k in rng.permutation(3):
            mask = masks[int(k)]
            nb_sum = (
                np.roll(spins, 1, axis=2)
                + np.roll(spins, -1, axis=2)
                + np.roll(spins, 1, axis=1)
                + np.roll(spins, -1, axis=1)
                + np.roll(np.roll(spins, -1, axis=1), 1, axis=2)
                + np.roll(np.roll(spins, 1, axis=1), -1, axis=2)
            )
            s_sub = spins[:, mask]
            dE = 2.0 * s_sub * (J * nb_sum[:, mask] + h)
            flip = (dE <= 0.0) | (rng.random(s_sub.shape) < np.exp(-beta * np.maximum(dE, 0.0)))
            spins[:, mask] = np.where(flip, -s_sub, s_sub)

        if step >= n_burnin and (step - n_burnin) % sample_every == 0:
            snapshots.append(spins.copy())

    out = np.concatenate(snapshots, axis=0) if snapshots else spins.copy()
    if return_binary:
        return (out > 0).astype(np.int8)
    return out
