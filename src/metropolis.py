"""Vectorized Metropolis-Hastings Monte Carlo samplers for 1D, 2D, and general Ising graphs."""

from __future__ import annotations

import numpy as np


def _replica_stats(
    e_samples: np.ndarray,
    m_samples: np.ndarray,
    n_spins: int,
    temperature: float,
) -> dict[str, float]:
    """Compute thermodynamic observables and replica-based standard errors.

    Inputs have shape (n_replicas, n_samples).
    """
    n_rep = e_samples.shape[0]
    e_mean_rep = np.mean(e_samples, axis=1) / n_spins
    e_var_rep = np.var(e_samples, axis=1)

    abs_m_rep = np.mean(np.abs(m_samples), axis=1) / n_spins
    m_signed_rep = np.mean(m_samples, axis=1) / n_spins
    m_norm = np.divide(m_samples, float(n_spins))
    m_sq = np.multiply(m_norm, m_norm)
    m_q = np.multiply(m_sq, m_sq)
    m2_rep = np.mean(m_sq, axis=1)
    m4_rep = np.mean(m_q, axis=1)

    cv_rep = e_var_rep / (n_spins * temperature**2)
    chi_rep = n_spins * (m2_rep - np.multiply(abs_m_rep, abs_m_rep)) / temperature
    m2_safe = np.where(m2_rep > 0, m2_rep, 1.0)
    binder_rep = np.where(m2_rep > 0, 1.0 - m4_rep / (3.0 * np.multiply(m2_safe, m2_safe)), 0.0)

    def sem(arr: np.ndarray) -> float:
        return float(np.std(arr, ddof=1) / np.sqrt(n_rep)) if n_rep > 1 else 0.0

    return {
        "energy_per_spin": float(np.mean(e_mean_rep)),
        "energy_err": sem(e_mean_rep),
        "magnetization": float(np.mean(m_signed_rep)),
        "magnetization_err": sem(m_signed_rep),
        "abs_magnetization": float(np.mean(abs_m_rep)),
        "abs_magnetization_err": sem(abs_m_rep),
        "specific_heat": float(np.mean(cv_rep)),
        "specific_heat_err": sem(cv_rep),
        "susceptibility": float(np.mean(chi_rep)),
        "susceptibility_err": sem(chi_rep),
        "binder_cumulant": float(np.mean(binder_rep)),
        "binder_err": sem(binder_rep),
    }


def simulate_1d_ring(
    n_sites: int,
    betas: np.ndarray,
    h: float = 0.0,
    n_burnin: int = 1000,
    n_sweeps: int = 4000,
    n_replicas: int = 16,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Random-site Metropolis-Hastings on a 1D periodic ring (Martin's model).

    Hamiltonian: H_n(w) = -beta * sum w_i w_{i+1} - h * sum w_i.
    Uses random single-spin proposals to guarantee ergodicity on 1D rings.
    """
    rng = np.random.default_rng(seed)
    betas_arr = np.asarray(betas, dtype=float)
    n_b = betas_arr.size

    out = {
        k: np.empty(n_b, dtype=float)
        for k in (
            "betas",
            "energy_per_spin",
            "energy_err",
            "magnetization",
            "magnetization_err",
            "abs_magnetization",
            "abs_magnetization_err",
            "specific_heat",
            "specific_heat_err",
        )
    }
    out["betas"] = betas_arr
    rep_idx = np.arange(n_replicas)

    for bi, beta in enumerate(betas_arr):
        spins = rng.choice(np.array([-1, 1], dtype=np.int8), size=(n_replicas, n_sites))
        e_samples = np.empty((n_replicas, n_sweeps), dtype=float)
        m_samples = np.empty((n_replicas, n_sweeps), dtype=float)

        for step in range(n_burnin + n_sweeps):
            for _ in range(n_sites):
                sites = rng.integers(0, n_sites, size=n_replicas)
                left = spins[rep_idx, (sites - 1) % n_sites]
                right = spins[rep_idx, (sites + 1) % n_sites]
                cur = spins[rep_idx, sites]
                dh = 2.0 * cur * (beta * (left + right) + h)
                accept = (dh <= 0.0) | (rng.random(n_replicas) < np.exp(-np.maximum(dh, 0.0)))
                spins[rep_idx[accept], sites[accept]] *= -1

            if step >= n_burnin:
                k = step - n_burnin
                e_exch = -np.sum(spins * np.roll(spins, -1, axis=1), axis=1).astype(float)
                m_tot = np.sum(spins, axis=1).astype(float)
                e_samples[:, k] = e_exch - (h / beta if beta > 0 else 0.0) * m_tot
                m_samples[:, k] = m_tot

        temp = 1.0 / beta if beta > 0 else np.inf
        stats = _replica_stats(e_samples, m_samples, n_sites, temp)
        for key in (
            "energy_per_spin",
            "energy_err",
            "magnetization",
            "magnetization_err",
            "abs_magnetization",
            "abs_magnetization_err",
            "specific_heat",
            "specific_heat_err",
        ):
            out[key][bi] = stats[key]

    return out


def _neighbor_sum_2d(spins: np.ndarray, boundary: str) -> np.ndarray:
    """Compute sum of 4 nearest neighbors for shape (n_replicas, L, L)."""
    if boundary == "periodic":
        return (
            np.roll(spins, 1, axis=1)
            + np.roll(spins, -1, axis=1)
            + np.roll(spins, 1, axis=2)
            + np.roll(spins, -1, axis=2)
        )
    if boundary == "open":
        nb = np.zeros_like(spins, dtype=np.int16)
        nb[:, 1:, :] += spins[:, :-1, :]
        nb[:, :-1, :] += spins[:, 1:, :]
        nb[:, :, 1:] += spins[:, :, :-1]
        nb[:, :, :-1] += spins[:, :, 1:]
        return nb
    raise ValueError(f"Unknown boundary condition: {boundary}")


def _total_energy_2d(spins: np.ndarray, boundary: str) -> np.ndarray:
    """Total Ising energy E = -sum_{<i,j>} s_i s_j for shape (n_replicas, L, L)."""
    if boundary == "periodic":
        horiz = np.sum(spins * np.roll(spins, -1, axis=2), axis=(1, 2))
        vert = np.sum(spins * np.roll(spins, -1, axis=1), axis=(1, 2))
        return -(horiz + vert).astype(float)
    if boundary == "open":
        horiz = np.sum(spins[:, :, :-1] * spins[:, :, 1:], axis=(1, 2))
        vert = np.sum(spins[:, :-1, :] * spins[:, 1:, :], axis=(1, 2))
        return -(horiz + vert).astype(float)
    raise ValueError(f"Unknown boundary condition: {boundary}")


def simulate_2d_lattice(
    length: int,
    temperatures: np.ndarray,
    boundary: str = "periodic",
    n_burnin: int = 3000,
    n_sweeps: int = 12000,
    measure_stride: int = 1,
    n_replicas: int = 16,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Vectorized checkerboard Metropolis-Hastings on an L x L 2D Ising lattice.

    Sweeps temperatures from highest to lowest (warm-starting replicas) so low-T
    states equilibrate without getting trapped in metastable domain walls.
    """
    rng = np.random.default_rng(seed)
    temps_in = np.asarray(temperatures, dtype=float)
    order = np.argsort(temps_in)[::-1]  # cool from high T to low T
    temps_sorted = temps_in[order]

    n_spins = length * length
    rows, cols = np.indices((length, length))
    red_mask = ((rows + cols) % 2) == 0
    black_mask = ~red_mask
    n_red = int(np.sum(red_mask))
    n_black = int(np.sum(black_mask))

    spins = rng.choice(
        np.array([-1, 1], dtype=np.int8), size=(n_replicas, length, length)
    )

    n_samples = n_sweeps // measure_stride
    keys = (
        "energy_per_spin",
        "energy_err",
        "magnetization",
        "magnetization_err",
        "abs_magnetization",
        "abs_magnetization_err",
        "specific_heat",
        "specific_heat_err",
        "susceptibility",
        "susceptibility_err",
        "binder_cumulant",
        "binder_err",
    )
    sorted_out = {k: np.empty(temps_sorted.size, dtype=float) for k in keys}

    for ti, temp in enumerate(temps_sorted):
        beta = 1.0 / temp
        # Precompute acceptance probabilities for dE in [-8, 8]
        # dE = 2 * s * nb_sum in {-8, -6, -4, -2, 0, 2, 4, 6, 8}
        exp_table = {de: float(np.exp(-beta * de)) for de in (2, 4, 6, 8)}

        e_samples = np.empty((n_replicas, n_samples), dtype=float)
        m_samples = np.empty((n_replicas, n_samples), dtype=float)
        sample_idx = 0

        for step in range(n_burnin + n_sweeps):
            if length <= 2:
                # Single-site random proposals prevent parity trapping on 2x2 torus
                rep_idx = np.arange(n_replicas)
                for _ in range(n_spins):
                    r = rng.integers(0, length, size=n_replicas)
                    c = rng.integers(0, length, size=n_replicas)
                    if boundary == "periodic":
                        nb = (
                            spins[rep_idx, (r - 1) % length, c]
                            + spins[rep_idx, (r + 1) % length, c]
                            + spins[rep_idx, r, (c - 1) % length]
                            + spins[rep_idx, r, (c + 1) % length]
                        )
                    else:
                        nb = np.zeros(n_replicas, dtype=np.int16)
                        nb += np.where(r > 0, spins[rep_idx, np.maximum(r - 1, 0), c], 0)
                        nb += np.where(r < length - 1, spins[rep_idx, np.minimum(r + 1, length - 1), c], 0)
                        nb += np.where(c > 0, spins[rep_idx, r, np.maximum(c - 1, 0)], 0)
                        nb += np.where(c < length - 1, spins[rep_idx, r, np.minimum(c + 1, length - 1)], 0)
                    s_cur = spins[rep_idx, r, c]
                    de = 2 * s_cur * nb
                    acc = (de <= 0) | (rng.random(n_replicas) < np.exp(-beta * np.maximum(de, 0)))
                    spins[rep_idx[acc], r[acc], c[acc]] *= -1
            else:
                sublattices = (
                    ((red_mask, n_red), (black_mask, n_black))
                    if rng.random() < 0.5
                    else ((black_mask, n_black), (red_mask, n_red))
                )
                for mask, n_sub in sublattices:
                    nb_sum = _neighbor_sum_2d(spins, boundary)
                    s_sub = spins[:, mask]
                    de = 2 * s_sub * nb_sum[:, mask]

                    prob = np.ones((n_replicas, n_sub), dtype=float)
                    for pos_de, p_val in exp_table.items():
                        prob[de == pos_de] = p_val

                    flip = (de <= 0) | (rng.random((n_replicas, n_sub)) < prob)
                    spins[:, mask] = np.where(flip, -s_sub, s_sub)

            if step >= n_burnin and (step - n_burnin) % measure_stride == 0:
                if sample_idx < n_samples:
                    e_samples[:, sample_idx] = _total_energy_2d(spins, boundary)
                    m_samples[:, sample_idx] = np.sum(spins, axis=(1, 2)).astype(float)
                    sample_idx += 1

        stats = _replica_stats(e_samples[:, :sample_idx], m_samples[:, :sample_idx], n_spins, temp)
        for k in keys:
            sorted_out[k][ti] = stats[k]

    # Restore original input temperature order
    inv_order = np.argsort(order)
    result: dict[str, np.ndarray] = {"temperatures": temps_in}
    for k in keys:
        result[k] = sorted_out[k][inv_order]
    return result


def _neighbor_sum_3d(spins: np.ndarray, boundary: str) -> np.ndarray:
    """Compute sum of 6 nearest neighbors for shape (n_replicas, L, L, L)."""
    if boundary == "periodic":
        return (
            np.roll(spins, 1, axis=1)
            + np.roll(spins, -1, axis=1)
            + np.roll(spins, 1, axis=2)
            + np.roll(spins, -1, axis=2)
            + np.roll(spins, 1, axis=3)
            + np.roll(spins, -1, axis=3)
        )
    if boundary == "open":
        nb = np.zeros_like(spins, dtype=np.int16)
        nb[:, 1:, :, :] += spins[:, :-1, :, :]
        nb[:, :-1, :, :] += spins[:, 1:, :, :]
        nb[:, :, 1:, :] += spins[:, :, :-1, :]
        nb[:, :, :-1, :] += spins[:, :, 1:, :]
        nb[:, :, :, 1:] += spins[:, :, :, :-1]
        nb[:, :, :, :-1] += spins[:, :, :, 1:]
        return nb
    raise ValueError(f"Unknown boundary condition: {boundary}")


def _total_energy_3d(spins: np.ndarray, boundary: str) -> np.ndarray:
    """Total Ising energy E = -sum_{<i,j>} s_i s_j for shape (n_replicas, L, L, L)."""
    if boundary == "periodic":
        ex = np.sum(spins * np.roll(spins, -1, axis=3), axis=(1, 2, 3))
        ey = np.sum(spins * np.roll(spins, -1, axis=2), axis=(1, 2, 3))
        ez = np.sum(spins * np.roll(spins, -1, axis=1), axis=(1, 2, 3))
        return -(ex + ey + ez).astype(float)
    if boundary == "open":
        ex = np.sum(spins[:, :, :, :-1] * spins[:, :, :, 1:], axis=(1, 2, 3))
        ey = np.sum(spins[:, :, :-1, :] * spins[:, :, 1:, :], axis=(1, 2, 3))
        ez = np.sum(spins[:, :-1, :, :] * spins[:, 1:, :, :], axis=(1, 2, 3))
        return -(ex + ey + ez).astype(float)
    raise ValueError(f"Unknown boundary condition: {boundary}")


def simulate_3d_lattice(
    length: int,
    temperatures: np.ndarray,
    boundary: str = "periodic",
    n_burnin: int = 2000,
    n_sweeps: int = 6000,
    measure_stride: int = 1,
    n_replicas: int = 8,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Vectorized 3D checkerboard Metropolis-Hastings on an L x L x L cubic lattice."""
    rng = np.random.default_rng(seed)
    temps_in = np.asarray(temperatures, dtype=float)
    order = np.argsort(temps_in)[::-1]
    temps_sorted = temps_in[order]

    n_spins = length**3
    zz, yy, xx = np.indices((length, length, length))
    red_mask = ((zz + yy + xx) % 2) == 0
    black_mask = ~red_mask
    n_red = int(np.sum(red_mask))
    n_black = int(np.sum(black_mask))

    spins = rng.choice(
        np.array([-1, 1], dtype=np.int8), size=(n_replicas, length, length, length)
    )

    n_samples = n_sweeps // measure_stride
    keys = (
        "energy_per_spin",
        "energy_err",
        "magnetization",
        "magnetization_err",
        "abs_magnetization",
        "abs_magnetization_err",
        "specific_heat",
        "specific_heat_err",
        "susceptibility",
        "susceptibility_err",
        "binder_cumulant",
        "binder_err",
    )
    sorted_out = {k: np.empty(temps_sorted.size, dtype=float) for k in keys}
    rep_idx = np.arange(n_replicas)

    for ti, temp in enumerate(temps_sorted):
        beta = 1.0 / temp
        exp_table = {de: float(np.exp(-beta * de)) for de in (2, 4, 6, 8, 10, 12)}

        e_samples = np.empty((n_replicas, n_samples), dtype=float)
        m_samples = np.empty((n_replicas, n_samples), dtype=float)
        sample_idx = 0

        for step in range(n_burnin + n_sweeps):
            if length <= 2:
                for _ in range(n_spins):
                    z = rng.integers(0, length, size=n_replicas)
                    y = rng.integers(0, length, size=n_replicas)
                    x = rng.integers(0, length, size=n_replicas)
                    if boundary == "periodic":
                        nb = (
                            spins[rep_idx, (z - 1) % length, y, x]
                            + spins[rep_idx, (z + 1) % length, y, x]
                            + spins[rep_idx, z, (y - 1) % length, x]
                            + spins[rep_idx, z, (y + 1) % length, x]
                            + spins[rep_idx, z, y, (x - 1) % length]
                            + spins[rep_idx, z, y, (x + 1) % length]
                        )
                    else:
                        nb = np.zeros(n_replicas, dtype=np.int16)
                        nb += np.where(z > 0, spins[rep_idx, np.maximum(z - 1, 0), y, x], 0)
                        nb += np.where(z < length - 1, spins[rep_idx, np.minimum(z + 1, length - 1), y, x], 0)
                        nb += np.where(y > 0, spins[rep_idx, z, np.maximum(y - 1, 0), x], 0)
                        nb += np.where(y < length - 1, spins[rep_idx, z, np.minimum(y + 1, length - 1), x], 0)
                        nb += np.where(x > 0, spins[rep_idx, z, y, np.maximum(x - 1, 0)], 0)
                        nb += np.where(x < length - 1, spins[rep_idx, z, y, np.minimum(x + 1, length - 1)], 0)
                    s_cur = spins[rep_idx, z, y, x]
                    de = 2 * s_cur * nb
                    acc = (de <= 0) | (rng.random(n_replicas) < np.exp(-beta * np.maximum(de, 0)))
                    spins[rep_idx[acc], z[acc], y[acc], x[acc]] *= -1
            else:
                sublattices = (
                    ((red_mask, n_red), (black_mask, n_black))
                    if rng.random() < 0.5
                    else ((black_mask, n_black), (red_mask, n_red))
                )
                for mask, n_sub in sublattices:
                    nb_sum = _neighbor_sum_3d(spins, boundary)
                    s_sub = spins[:, mask]
                    de = 2 * s_sub * nb_sum[:, mask]

                    prob = np.ones((n_replicas, n_sub), dtype=float)
                    for pos_de, p_val in exp_table.items():
                        prob[de == pos_de] = p_val

                    flip = (de <= 0) | (rng.random((n_replicas, n_sub)) < prob)
                    spins[:, mask] = np.where(flip, -s_sub, s_sub)

            if step >= n_burnin and (step - n_burnin) % measure_stride == 0:
                if sample_idx < n_samples:
                    e_samples[:, sample_idx] = _total_energy_3d(spins, boundary)
                    m_samples[:, sample_idx] = np.sum(spins, axis=(1, 2, 3)).astype(float)
                    sample_idx += 1

        stats = _replica_stats(e_samples[:, :sample_idx], m_samples[:, :sample_idx], n_spins, temp)
        for k in keys:
            sorted_out[k][ti] = stats[k]

    inv_order = np.argsort(order)
    result: dict[str, np.ndarray] = {"temperatures": temps_in}
    for k in keys:
        result[k] = sorted_out[k][inv_order]
    return result


def simulate_graph_mcmc(
    coupling_matrix: np.ndarray,
    temperatures: np.ndarray,
    n_burnin: int = 2000,
    n_sweeps: int = 10000,
    n_replicas: int = 16,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Random-site single-spin Metropolis-Hastings for an arbitrary coupling matrix J_ij."""
    rng = np.random.default_rng(seed)
    n_spins = coupling_matrix.shape[0]
    temps = np.asarray(temperatures, dtype=float)
    rep_idx = np.arange(n_replicas)

    keys = (
        "energy_per_spin",
        "energy_err",
        "abs_magnetization",
        "abs_magnetization_err",
        "specific_heat",
        "specific_heat_err",
        "susceptibility",
        "susceptibility_err",
        "binder_cumulant",
        "binder_err",
    )
    out = {k: np.empty(temps.size, dtype=float) for k in keys}
    out["temperatures"] = temps

    for ti, temp in enumerate(temps):
        beta = 1.0 / temp
        spins = rng.choice(np.array([-1.0, 1.0]), size=(n_replicas, n_spins))
        e_samples = np.empty((n_replicas, n_sweeps), dtype=float)
        m_samples = np.empty((n_replicas, n_sweeps), dtype=float)

        for step in range(n_burnin + n_sweeps):
            for _ in range(n_spins):
                sites = rng.integers(0, n_spins, size=n_replicas)
                local_field = np.sum(spins * coupling_matrix[sites], axis=1)
                de = 2.0 * spins[rep_idx, sites] * local_field
                accept = (de <= 0.0) | (rng.random(n_replicas) < np.exp(-beta * np.maximum(de, 0.0)))
                spins[rep_idx[accept], sites[accept]] *= -1.0

            if step >= n_burnin:
                k = step - n_burnin
                e_samples[:, k] = -0.5 * np.einsum("ri,ij,rj->r", spins, coupling_matrix, spins)
                m_samples[:, k] = np.sum(spins, axis=1)

        stats = _replica_stats(e_samples, m_samples, n_spins, temp)
        for k in keys:
            out[k][ti] = stats[k]

    return out


def extract_peak_temperature(
    temperatures: np.ndarray,
    values: np.ndarray,
    errors: np.ndarray | None = None,
    window_half_width: int = 3,
    n_bootstrap: int = 300,
    seed: int = 123,
) -> tuple[float, float]:
    """Estimate smooth peak temperature via local quadratic fit around maximum.

    Returns (t_peak, t_peak_err).
    """
    order = np.argsort(temperatures)
    t = temperatures[order]
    y = values[order]
    y_err = errors[order] if errors is not None else np.zeros_like(y)

    max_idx = int(np.argmax(y))
    lo = max(0, max_idx - window_half_width)
    hi = min(len(t), max_idx + window_half_width + 1)
    if hi - lo < 3:
        return float(t[max_idx]), 0.0

    t_win = t[lo:hi]
    y_win = y[lo:hi]
    err_win = y_err[lo:hi]

    def fit_vertex(y_pts: np.ndarray) -> float:
        coeffs = np.polyfit(t_win, y_pts, 2)
        a, b, _ = coeffs
        if a >= 0:
            return float(t_win[int(np.argmax(y_pts))])
        t_v = -b / (2.0 * a)
        return float(np.clip(t_v, t_win[0], t_win[-1]))

    t_peak = fit_vertex(y_win)
    if errors is None or np.all(err_win == 0):
        return t_peak, 0.0

    rng = np.random.default_rng(seed)
    boot_peaks = np.empty(n_bootstrap, dtype=float)
    for b_idx in range(n_bootstrap):
        y_pert = y_win + rng.normal(0.0, err_win)
        boot_peaks[b_idx] = fit_vertex(y_pert)

    return t_peak, float(np.std(boot_peaks, ddof=1))
