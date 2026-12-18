"""Exact analytical and enumeration solvers for 1D, 2D Onsager, and small finite graphs."""

from __future__ import annotations

import numpy as np

# Exact Onsager critical temperature for the 2D square lattice (J = k_B = 1)
ONSAGER_TC: float = 2.0 / np.log(1.0 + np.sqrt(2.0))
# High-precision Monte Carlo critical temperature for the 3D simple cubic lattice (Talapov & Blote 1996)
TALAPOV_3D_TC: float = 4.5115


def build_coupling_matrix(topology: str, coupling_j: float = 1.0) -> np.ndarray:
    """Return symmetric coupling matrix J_ij for small benchmark graphs.

    Convention: H(s) = -0.5 * sum_{i,j} J_ij s_i s_j - sum_i h_i s_i.
    Positive coupling_j gives ferromagnetic coupling; negative gives antiferromagnetic.
    """
    if topology == "2x2_ring":
        # 4-node cycle C4 (2x2 open square lattice)
        adj = np.array(
            [
                [0, 1, 0, 1],
                [1, 0, 1, 0],
                [0, 1, 0, 1],
                [1, 0, 1, 0],
            ],
            dtype=float,
        )
    elif topology == "k4":
        # 4-node all-to-all graph
        adj = np.ones((4, 4), dtype=float) - np.eye(4, dtype=float)
    elif topology == "2x2_pbc":
        # 2x2 periodic torus: each node has 2 horizontal + 2 vertical wrapped bonds
        adj = np.array(
            [
                [0, 2, 2, 0],
                [2, 0, 0, 2],
                [2, 0, 0, 2],
                [0, 2, 2, 0],
            ],
            dtype=float,
        )
    elif topology == "2x2x2_pbc":
        # 2x2x2 periodic 3D cubic torus: each node wraps along x, y, and z (weight 2 per neighbor)
        adj = np.zeros((8, 8), dtype=float)
        for z in range(2):
            for y in range(2):
                for x in range(2):
                    idx = 4 * z + 2 * y + x
                    for nx, ny, nz in (
                        ((x + 1) % 2, y, z),
                        ((x - 1) % 2, y, z),
                        (x, (y + 1) % 2, z),
                        (x, (y - 1) % 2, z),
                        (x, y, (z + 1) % 2),
                        (x, y, (z - 1) % 2),
                    ):
                        j = 4 * nz + 2 * ny + nx
                        adj[idx, j] += 1.0
    elif topology == "2x4_open":
        adj = np.zeros((8, 8), dtype=float)
        for r in range(2):
            for c in range(4):
                idx = 4 * r + c
                if c + 1 < 4:
                    j = 4 * r + (c + 1)
                    adj[idx, j] = adj[j, idx] = 1.0
                if r + 1 < 2:
                    j = 4 * (r + 1) + c
                    adj[idx, j] = adj[j, idx] = 1.0
    else:
        raise ValueError(f"Unknown topology: {topology}")

    return coupling_j * adj


def exact_1d_transfer_matrix(
    beta: np.ndarray | float,
    h: np.ndarray | float = 0.0,
    n_sites: int | None = None,
) -> dict[str, np.ndarray]:
    """Exact 1D periodic ring observables from Martin Oman's transfer matrix derivation.

    Hamiltonian (dimensionless): H_n(w) = -beta * sum w_i w_{i+1} - h * sum w_i.
    If n_sites is None, returns the thermodynamic limit (n -> infinity) values.
    """
    beta_arr = np.asarray(beta, dtype=float)
    h_arr = np.asarray(h, dtype=float)
    beta_b, h_b = np.broadcast_arrays(beta_arr, h_arr)

    exp_b = np.exp(beta_b)
    exp_neg_2b = np.exp(-2.0 * beta_b)
    q_term = np.sqrt(np.exp(2.0 * beta_b) * np.sinh(h_b) ** 2 + exp_neg_2b)

    lam1 = exp_b * np.cosh(h_b) + q_term
    lam2 = exp_b * np.cosh(h_b) - q_term

    # Thermodynamic limit magnetization: d(log lam1)/dh
    dlam1_dh = exp_b * np.sinh(h_b) + (
        np.exp(2.0 * beta_b) * np.sinh(h_b) * np.cosh(h_b) / q_term
    )
    m_thermo = dlam1_dh / lam1

    # Zero-field exact energy per spin & specific heat (with k_B = J = 1, T = 1/beta)
    # Valid for all beta when h == 0; finite-difference for general h
    eps = 1e-6
    def log_z_per_site(b_val: np.ndarray, h_val: np.ndarray) -> np.ndarray:
        eb = np.exp(b_val)
        q = np.sqrt(np.exp(2.0 * b_val) * np.sinh(h_val) ** 2 + np.exp(-2.0 * b_val))
        l1 = eb * np.cosh(h_val) + q
        l2 = eb * np.cosh(h_val) - q
        if n_sites is None:
            return np.log(l1)
        ratio = np.where(l1 > 0, l2 / l1, 0.0)
        return np.log(l1) + np.log1p(ratio**n_sites) / n_sites

    # Numerical derivatives of pressure psi = (1/n) log Z_n give exact finite-n values cleanly
    psi_hp = log_z_per_site(beta_b, h_b + eps)
    psi_hm = log_z_per_site(beta_b, h_b - eps)
    magnetization = (psi_hp - psi_hm) / (2.0 * eps) if n_sites is not None else m_thermo

    psi_bp = log_z_per_site(beta_b + eps, h_b)
    psi_b0 = log_z_per_site(beta_b, h_b)
    psi_bm = log_z_per_site(beta_b - eps, h_b)

    # d(psi)/dbeta = -<E>/n (when h is fixed dimensionless, <E_J>/n = -d(psi)/dbeta at h=0)
    energy_per_spin = -(psi_bp - psi_bm) / (2.0 * eps)
    d2psi_db2 = (psi_bp - 2.0 * psi_b0 + psi_bm) / (eps**2)
    cv_per_spin = (beta_b**2) * d2psi_db2

    return {
        "lambda1": lam1,
        "lambda2": lam2,
        "magnetization": magnetization,
        "energy_per_spin": energy_per_spin,
        "specific_heat": cv_per_spin,
    }


def onsager_spontaneous_magnetization(temperatures: np.ndarray | float) -> np.ndarray:
    """Exact Onsager-Yang spontaneous magnetization m(T) for the infinite 2D square lattice."""
    t_arr = np.asarray(temperatures, dtype=float)
    m = np.zeros_like(t_arr)
    below = (t_arr > 0) & (t_arr < ONSAGER_TC)
    sinh_term = np.sinh(2.0 / t_arr[below])
    m[below] = np.maximum(0.0, 1.0 - sinh_term**-4) ** 0.125
    return m


def exact_graph_observables(
    coupling_matrix: np.ndarray,
    temperatures: np.ndarray,
    external_field: np.ndarray | float = 0.0,
) -> dict[str, np.ndarray]:
    """Exact enumeration over all 2^N spin configurations for small N <= 16."""
    n_spins = coupling_matrix.shape[0]
    if n_spins > 16:
        raise ValueError(f"Exact enumeration requires N <= 16, got N={n_spins}")

    h_vec = np.broadcast_to(np.asarray(external_field, dtype=float), (n_spins,))
    n_states = 1 << n_spins
    indices = np.arange(n_states, dtype=np.uint32)[:, None]
    bits = (indices >> np.arange(n_spins, dtype=np.uint32)[None, :]) & 1
    spins = 2.0 * bits - 1.0  # shape (2^N, N), values in {-1, +1}

    # H(s) = -0.5 * s^T J s - h^T s
    energies = -0.5 * np.einsum("si,ij,sj->s", spins, coupling_matrix, spins) - spins @ h_vec
    energies_sq = np.multiply(energies, energies)
    mag = np.sum(spins, axis=1) / n_spins
    abs_mag = np.abs(mag)
    mag2 = np.multiply(mag, mag)
    mag4 = np.multiply(mag2, mag2)

    temps = np.asarray(temperatures, dtype=float)
    e_min = np.min(energies)

    mean_e = np.empty_like(temps)
    mean_abs_m = np.empty_like(temps)
    mean_m2 = np.empty_like(temps)
    cv = np.empty_like(temps)
    chi = np.empty_like(temps)
    binder = np.empty_like(temps)
    probs = np.empty((temps.size, n_states), dtype=float)

    for k, temp in enumerate(temps):
        beta = 1.0 / temp
        weights = np.exp(-beta * (energies - e_min))
        p = weights / np.sum(weights)
        probs[k] = p

        e1 = float(np.dot(p, energies))
        e2 = float(np.dot(p, energies_sq))
        m1_abs = float(np.dot(p, abs_mag))
        m2 = float(np.dot(p, mag2))
        m4 = float(np.dot(p, mag4))

        mean_e[k] = e1 / n_spins
        mean_abs_m[k] = m1_abs
        mean_m2[k] = m2
        cv[k] = (e2 - e1**2) / (n_spins * temp**2)
        chi[k] = n_spins * (m2 - m1_abs**2) / temp
        binder[k] = 1.0 - m4 / (3.0 * m2**2) if m2 > 0 else 0.0

    return {
        "temperatures": temps,
        "energies_all": energies,
        "probs_all": probs,
        "energy_per_spin": mean_e,
        "abs_magnetization": mean_abs_m,
        "magnetization_sq": mean_m2,
        "specific_heat": cv,
        "susceptibility": chi,
        "binder_cumulant": binder,
    }
