"""Publication-ready matplotlib styling and figure helpers."""

from __future__ import annotations

import os

# Keep matplotlib cache in a writable temp folder to avoid home-dir permission issues
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_ising")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def configure_style() -> None:
    """Apply clean scientific plotting defaults."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_1d_validation(
    betas: np.ndarray,
    exact_zero_h: dict[str, np.ndarray],
    mc_zero_h: dict[str, np.ndarray],
    h_values: list[float],
    exact_by_h: dict[float, dict[str, np.ndarray]],
    mc_by_h: dict[float, dict[str, np.ndarray]],
    out_path: str,
) -> None:
    """Plot 1D periodic ring validation against Martin's transfer matrix equations."""
    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # Panel A: Energy per spin at h=0
    ax = axes[0]
    ax.plot(betas, exact_zero_h["energy_per_spin"], "k-", lw=2, label="Exact Transfer Matrix")
    ax.errorbar(
        betas,
        mc_zero_h["energy_per_spin"],
        yerr=mc_zero_h["energy_err"],
        fmt="o",
        ms=5,
        capsize=2.5,
        color="#1f77b4",
        label="Metropolis-Hastings",
    )
    ax.set_xlabel(r"Inverse Temperature $\beta = J / (k_B T)$")
    ax.set_ylabel(r"Energy per Spin $\langle E \rangle / n$")
    ax.set_title("1D Ring Energy ($h = 0$)")
    ax.legend()

    # Panel B: Specific Heat at h=0
    ax = axes[1]
    ax.plot(betas, exact_zero_h["specific_heat"], "k-", lw=2, label="Exact Transfer Matrix")
    ax.errorbar(
        betas,
        mc_zero_h["specific_heat"],
        yerr=mc_zero_h["specific_heat_err"],
        fmt="s",
        ms=5,
        capsize=2.5,
        color="#d62728",
        label="Metropolis-Hastings",
    )
    ax.set_xlabel(r"Inverse Temperature $\beta = J / (k_B T)$")
    ax.set_ylabel(r"Specific Heat $C_v / k_B$")
    ax.set_title("1D Ring Specific Heat (Smooth Schottky Peak)")
    ax.legend()

    # Panel C: Magnetization density m(beta, h) -> 0 as h -> 0+
    ax = axes[2]
    colors = ["#2ca02c", "#ff7f0e", "#9467bd", "#1f77b4"]
    for idx, h_val in enumerate(h_values):
        col = colors[idx % len(colors)]
        ax.plot(
            betas,
            exact_by_h[h_val]["magnetization"],
            "-",
            lw=1.8,
            color=col,
            label=f"Exact $h={h_val:g}$",
        )
        ax.errorbar(
            betas,
            mc_by_h[h_val]["magnetization"],
            yerr=mc_by_h[h_val]["magnetization_err"],
            fmt="o",
            ms=4,
            capsize=2,
            color=col,
            alpha=0.85,
        )
    ax.axhline(0.0, color="black", ls="--", lw=1.2, label=r"$h \to 0^+$ limit ($m^* = 0$)")
    ax.set_xlabel(r"Inverse Temperature $\beta = J / (k_B T)$")
    ax.set_ylabel(r"Magnetization Density $m(\beta, h)$")
    ax.set_title(r"1D Magnetization Vanishes as $h \to 0^+$ ($T_c = 0$)")
    ax.legend(ncol=2, fontsize=8)

    fig.suptitle("Track 1: 1D Periodic Ising Ring — Transfer Matrix Theory vs. Monte Carlo", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_2d_observables(
    results_by_l: dict[int, dict[str, np.ndarray]],
    onsager_tc: float,
    onsager_t: np.ndarray,
    onsager_m: np.ndarray,
    exact_2x2: dict[str, np.ndarray],
    out_path: str,
) -> None:
    """Plot <|M|>, C_v, chi, and Binder cumulant U_4 across lattice sizes L."""
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2))
    lengths = sorted(results_by_l.keys())
    cmap = plt.cm.viridis(np.linspace(0.08, 0.92, len(lengths)))

    # 1. <|M|> / N
    ax = axes[0, 0]
    ax.plot(onsager_t, onsager_m, "k--", lw=2, label=r"Onsager $L\to\infty$")
    ax.plot(exact_2x2["temperatures"], exact_2x2["abs_magnetization"], "r:", lw=1.8, label="Exact $2\\times2$")
    for col, length in zip(cmap, lengths):
        res = results_by_l[length]
        ax.errorbar(
            res["temperatures"],
            res["abs_magnetization"],
            yerr=res["abs_magnetization_err"],
            fmt="-o",
            ms=3,
            lw=1.3,
            color=col,
            label=f"$L={length}$",
        )
    ax.axvline(onsager_tc, color="crimson", ls="--", lw=1.2, alpha=0.7)
    ax.set_xlabel(r"Temperature $T$ ($J/k_B$)")
    ax.set_ylabel(r"$\langle |M| \rangle / N$")
    ax.set_title("Absolute Magnetization per Spin")
    ax.legend(ncol=2, fontsize=8)

    # 2. Specific Heat C_v
    ax = axes[0, 1]
    ax.plot(exact_2x2["temperatures"], exact_2x2["specific_heat"], "r:", lw=1.8, label="Exact $2\\times2$")
    for col, length in zip(cmap, lengths):
        res = results_by_l[length]
        ax.errorbar(
            res["temperatures"],
            res["specific_heat"],
            yerr=res["specific_heat_err"],
            fmt="-o",
            ms=3,
            lw=1.3,
            color=col,
            label=f"$L={length}$",
        )
    ax.axvline(onsager_tc, color="crimson", ls="--", lw=1.3, label=f"$T_c = {onsager_tc:.3f}$")
    ax.set_xlabel(r"Temperature $T$ ($J/k_B$)")
    ax.set_ylabel(r"Specific Heat $C_v$")
    ax.set_title("Specific Heat Peak Sharpens Toward $T_c$")
    ax.legend(ncol=2, fontsize=8)

    # 3. Magnetic Susceptibility chi
    ax = axes[1, 0]
    for col, length in zip(cmap, lengths):
        res = results_by_l[length]
        ax.errorbar(
            res["temperatures"],
            res["susceptibility"],
            yerr=res["susceptibility_err"],
            fmt="-o",
            ms=3,
            lw=1.3,
            color=col,
            label=f"$L={length}$",
        )
    ax.axvline(onsager_tc, color="crimson", ls="--", lw=1.3, label=f"$T_c = {onsager_tc:.3f}$")
    ax.set_xlabel(r"Temperature $T$ ($J/k_B$)")
    ax.set_ylabel(r"Susceptibility $\chi$")
    ax.set_title("Magnetic Susceptibility Diverges at $T_c$")
    ax.legend(ncol=2, fontsize=8)

    # 4. Binder Cumulant U_4
    ax = axes[1, 1]
    for col, length in zip(cmap, lengths):
        res = results_by_l[length]
        ax.errorbar(
            res["temperatures"],
            res["binder_cumulant"],
            yerr=res["binder_err"],
            fmt="-o",
            ms=3,
            lw=1.3,
            color=col,
            label=f"$L={length}$",
        )
    ax.axvline(onsager_tc, color="crimson", ls="--", lw=1.3, label=f"$T_c = {onsager_tc:.3f}$")
    ax.set_xlabel(r"Temperature $T$ ($J/k_B$)")
    ax.set_ylabel(r"Binder Cumulant $U_4$")
    ax.set_title("Binder Cumulant Crossing Pinpoints $T_c$")
    ax.legend(ncol=2, fontsize=8)

    fig.suptitle("Track 2: 2D Periodic Ising Model — Finite-Size Scaling ($L \\times L$)", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_finite_size_peaks(
    lengths: np.ndarray,
    t_peak_cv: np.ndarray,
    t_peak_cv_err: np.ndarray,
    t_peak_chi: np.ndarray,
    t_peak_chi_err: np.ndarray,
    onsager_tc: float,
    fit_cv: tuple[float, float],
    fit_chi: tuple[float, float],
    out_path: str,
) -> None:
    """Plot T_peak(L) vs L and vs 1/L extrapolating to Onsager T_c = 2.269."""
    configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: T_peak vs L (Martin's requested plot)
    ax = axes[0]
    ax.errorbar(
        lengths,
        t_peak_cv,
        yerr=t_peak_cv_err,
        fmt="o-",
        capsize=3,
        color="#1f77b4",
        label=r"$C_v$ peak $T_{\mathrm{peak}}(L)$",
    )
    ax.errorbar(
        lengths,
        t_peak_chi,
        yerr=t_peak_chi_err,
        fmt="s-",
        capsize=3,
        color="#ff7f0e",
        label=r"$\chi$ peak $T_{\mathrm{peak}}(L)$",
    )
    ax.axhline(
        onsager_tc,
        color="crimson",
        ls="--",
        lw=1.8,
        label=f"Onsager Exact $T_c = {onsager_tc:.4f}$",
    )
    ax.set_xlabel(r"Lattice Side Length $L$")
    ax.set_ylabel(r"Peak Temperature $T_{\mathrm{peak}}$ ($J/k_B$)")
    ax.set_title(r"Peak Temperature vs. Lattice Size $L$")
    ax.set_xticks(lengths)
    ax.legend()

    # Right: T_peak vs 1/L linear scaling (since nu = 1 in 2D Ising)
    ax = axes[1]
    inv_l = 1.0 / lengths
    ax.errorbar(
        inv_l,
        t_peak_cv,
        yerr=t_peak_cv_err,
        fmt="o",
        capsize=3,
        color="#1f77b4",
        label=r"$C_v$ peaks ($L \geq 4$ fit)",
    )
    ax.errorbar(
        inv_l,
        t_peak_chi,
        yerr=t_peak_chi_err,
        fmt="s",
        capsize=3,
        color="#ff7f0e",
        label=r"$\chi$ peaks ($L \geq 4$ fit)",
    )
    x_line = np.linspace(0.0, max(inv_l[lengths >= 4]) * 1.05, 100)
    slope_cv, tc_cv = fit_cv
    slope_chi, tc_chi = fit_chi
    ax.plot(
        x_line,
        tc_cv + slope_cv * x_line,
        "--",
        color="#1f77b4",
        label=f"$C_v$ extrap. $T_c = {tc_cv:.3f}$",
    )
    ax.plot(
        x_line,
        tc_chi + slope_chi * x_line,
        "--",
        color="#ff7f0e",
        label=f"$\\chi$ extrap. $T_c = {tc_chi:.3f}$",
    )
    ax.plot(0.0, onsager_tc, "r*", ms=13, zorder=5, label=f"Exact $T_c = {onsager_tc:.3f}$")
    ax.set_xlabel(r"Inverse Lattice Size $1/L$ ($\to 0$ is $L \to \infty$)")
    ax.set_ylabel(r"Peak Temperature $T_{\mathrm{peak}}$ ($J/k_B$)")
    ax.set_title(r"Finite-Size Extrapolation ($T_{\mathrm{peak}}(L) - T_c \propto L^{-1/\nu}$, $\nu=1$)")
    ax.set_xlim(-0.015, None)
    ax.legend(fontsize=8.5)

    fig.suptitle("2D Ising Finite-Size Scaling: Approach to Onsager Transition Temperature", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_oim_waveforms(
    times_ms: np.ndarray,
    phases: np.ndarray,
    waveforms: np.ndarray,
    energies: np.ndarray,
    out_path: str,
) -> None:
    """Plot 4-node OIM phase locking and reconstructed oscilloscope traces."""
    configure_style()
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 8.2), sharex=False)
    node_colors = ["#d4a017", "#2ca02c", "#1f77b4", "#d62728"]  # Scope-like Ch1..Ch4

    # 1. Phase evolution mod 2pi wrapped to [-pi/2, 3pi/2]
    ax = axes[0]
    wrapped_deg = np.degrees((phases + np.pi / 2.0) % (2.0 * np.pi) - np.pi / 2.0)
    for idx in range(4):
        trace = wrapped_deg[:, idx].copy()
        jumps = np.abs(np.diff(trace)) > 180.0
        trace[1:][jumps] = np.nan
        ax.plot(times_ms, trace, lw=1.8, color=node_colors[idx], label=f"Oscillator {idx+1}")
    ax.axhline(0.0, color="gray", ls="--", lw=1.0, alpha=0.7)
    ax.axhline(180.0, color="gray", ls="--", lw=1.0, alpha=0.7)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Phase (deg)")
    ax.set_title("Simulated 4-Node OIM Phase Synchronization (Locks to $0^\\circ$ / $180^\\circ$)")
    ax.set_yticks([0, 90, 180])
    ax.legend(ncol=4, loc="upper right")

    # 2. Reconstructed oscilloscope traces over last 0.6 ms (steady state)
    ax = axes[1]
    mask = times_ms >= (times_ms[-1] - 0.6)
    t_zoom = times_ms[mask] - times_ms[mask][0]
    offsets = [5.4, 1.8, -1.8, -5.4]  # stacked like Keysight channels
    for idx in range(4):
        ax.plot(
            t_zoom * 1000.0,
            waveforms[mask, idx] + offsets[idx],
            lw=1.7,
            color=node_colors[idx],
            label=f"Ch{idx+1}",
        )
    ax.set_xlabel("Scope Time Window ($\\mu$s)")
    ax.set_ylabel("Stacked Voltage (V)")
    ax.set_title("Simulated 4.18 kHz Oscilloscope Traces (3.3 Vpp, Antiferromagnetic Lock)")
    ax.set_yticks(offsets)
    ax.set_yticklabels(["Ch1", "Ch2", "Ch3", "Ch4"])

    # 3. Ising Energy minimization over time
    ax = axes[2]
    ax.plot(times_ms, energies, color="#1f77b4", lw=2.0)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Effective Ising Energy $H(s)$")
    ax.set_title("Rapid Relaxation to Antiferromagnetic Ground State ($H = -4J$)")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_oim_noise_sweep(
    sweep: dict[str, np.ndarray],
    exact_4node: dict[str, np.ndarray],
    t_eff_fit: np.ndarray,
    kl_divs: np.ndarray,
    out_path: str,
) -> None:
    """Compare 4-node OIM SDE noise sweep against exact 16-state Boltzmann curves."""
    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    t_exact = exact_4node["temperatures"]
    t_theory = sweep["t_eff_theory"]

    # Panel A: Energy vs Effective Temperature
    ax = axes[0]
    ax.plot(t_exact, exact_4node["energy_per_spin"], "k-", lw=2, label="Exact 16-State Boltzmann")
    ax.errorbar(
        t_theory,
        sweep["energy_per_spin"],
        yerr=sweep["energy_err"],
        fmt="o",
        ms=5,
        capsize=2.5,
        color="#1f77b4",
        label=r"OIM SDE ($T_{\mathrm{eff}} = \sigma^2 / 2K$)",
    )
    ax.errorbar(
        t_eff_fit,
        sweep["energy_per_spin"],
        yerr=sweep["energy_err"],
        fmt="x",
        ms=6,
        color="#d62728",
        label=r"OIM SDE (KL-fitted $T_{\mathrm{eff}}$)",
    )
    ax.set_xlabel(r"Effective Temperature $T_{\mathrm{eff}}$ ($J/k_B$)")
    ax.set_ylabel(r"Mean Energy per Spin $\langle E \rangle / 4$")
    ax.set_title("4-Node OIM Thermal Crossover vs. Exact Theory")
    ax.legend(fontsize=8)

    # Panel B: Ground state probability & phase-lock purity
    ax = axes[1]
    sigmas = sweep["noise_sigmas"]
    ax.plot(sigmas, sweep["ground_prob"], "o-", color="#2ca02c", lw=1.8, label="Ground-State Prob.")
    ax.plot(sigmas, sweep["lock_purity"], "s--", color="#9467bd", lw=1.8, label=r"Phase Purity $\langle \cos^2 \phi \rangle$")
    ax.set_xlabel(r"Injected Noise Amplitude $\sigma$ ($\mathrm{rad}/\sqrt{\mathrm{s}}$)")
    ax.set_ylabel("Probability / Purity")
    ax.set_title("Noise Effect on Ground-State Yield & Locking")
    ax.set_ylim(-0.02, 1.05)
    ax.legend()

    # Panel C: Fitted T_eff vs theoretical sigma^2 / (2K)
    ax = axes[2]
    ax.plot(t_theory, t_theory, "k--", lw=1.6, label=r"Ideal $T_{\mathrm{eff}} = \sigma^2 / (2K)$")
    sc = ax.scatter(t_theory, t_eff_fit, c=kl_divs, cmap="plasma", s=45, zorder=4, label="Fitted $T_{\\mathrm{eff}}$")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(r"$D_{\mathrm{KL}}(P_{\mathrm{OIM}} \parallel P_{\mathrm{Boltzmann}})$")
    ax.set_xlabel(r"Theoretical $T_{\mathrm{eff}} = \sigma^2 / (2K)$")
    ax.set_ylabel(r"KL-Fitted $T_{\mathrm{eff}}$")
    ax.set_title("Boltzmann Calibration & Non-Equilibrium Deviation")
    ax.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("Track 3: 4-Node Analog OIM Noise Sweep vs. Exact Statistical Mechanics", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_1d_2d_3d_comparison(
    temps_cmp: np.ndarray,
    m_1d: np.ndarray,
    res_2d: dict[str, np.ndarray],
    results_3d_by_l: dict[int, dict[str, np.ndarray]],
    onsager_tc: float,
    talapov_tc: float,
    out_path: str,
) -> None:
    """Compare 1D (Tc=0), 2D (Tc=2.269), and 3D (Tc=4.5115) phase transitions."""
    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # Panel A: 1D vs 2D vs 3D Order Parameter <|M|>/N
    ax = axes[0]
    ax.plot(temps_cmp, m_1d, "--", color="#64748b", lw=2, label="1D Exact ($T_c = 0$)")
    ax.errorbar(
        res_2d["temperatures"],
        res_2d["abs_magnetization"],
        yerr=res_2d["abs_magnetization_err"],
        fmt="-o",
        ms=3.5,
        lw=1.8,
        color="#1f77b4",
        label=f"2D $16\\times 16$ ($T_c \\approx {onsager_tc:.3f}$)",
    )
    res_3d_ref = results_3d_by_l[max(results_3d_by_l.keys())]
    ax.errorbar(
        res_3d_ref["temperatures"],
        res_3d_ref["abs_magnetization"],
        yerr=res_3d_ref["abs_magnetization_err"],
        fmt="-s",
        ms=3.5,
        lw=1.8,
        color="#d97706",
        label=f"3D ${max(results_3d_by_l.keys())}^3$ ($T_c \\approx {talapov_tc:.3f}$)",
    )
    ax.axvline(onsager_tc, color="#1f77b4", ls=":", lw=1.3, alpha=0.8)
    ax.axvline(talapov_tc, color="#d97706", ls=":", lw=1.3, alpha=0.8)
    ax.set_xlabel(r"Temperature $T$ ($J/k_B$)")
    ax.set_ylabel(r"Order Parameter $\langle |M| \rangle / N$")
    ax.set_title("Dimensionality Controls Transition Temperature")
    ax.legend(fontsize=8.5)

    # Panel B: 3D Specific Heat C_v(T) across L
    ax = axes[1]
    lengths = sorted(results_3d_by_l.keys())
    cmap = plt.cm.plasma(np.linspace(0.15, 0.88, len(lengths)))
    for col, length in zip(cmap, lengths):
        r = results_3d_by_l[length]
        ax.errorbar(
            r["temperatures"],
            r["specific_heat"],
            yerr=r["specific_heat_err"],
            fmt="-o",
            ms=3,
            lw=1.5,
            color=col,
            label=f"3D $L={length}$ (${length**3}$)",
        )
    ax.axvline(talapov_tc, color="crimson", ls="--", lw=1.4, label=f"3D $T_c \\approx {talapov_tc:.3f}$")
    ax.set_xlabel(r"Temperature $T$ ($J/k_B$)")
    ax.set_ylabel(r"Specific Heat $C_v$")
    ax.set_title("3D Cubic Specific Heat Sharpens at $T_c \\approx 4.51$")
    ax.legend(fontsize=8)

    # Panel C: 3D Susceptibility chi(T) across L
    ax = axes[2]
    for col, length in zip(cmap, lengths):
        r = results_3d_by_l[length]
        ax.errorbar(
            r["temperatures"],
            r["susceptibility"],
            yerr=r["susceptibility_err"],
            fmt="-s",
            ms=3,
            lw=1.5,
            color=col,
            label=f"3D $L={length}$",
        )
    ax.axvline(talapov_tc, color="crimson", ls="--", lw=1.4, label=f"3D $T_c \\approx {talapov_tc:.3f}$")
    ax.set_xlabel(r"Temperature $T$ ($J/k_B$)")
    ax.set_ylabel(r"Susceptibility $\chi$")
    ax.set_title("3D Cubic Susceptibility Diverges at $T_c \\approx 4.51$")
    ax.legend(fontsize=8)

    fig.suptitle("Dimensional Comparison: 1D ($T_c=0$) vs. 2D ($T_c=2.269$) vs. 3D ($T_c\\approx 4.51$)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_magnetization_density_1d_2d_3d(
    temps_1d: np.ndarray,
    results_1d_by_l: dict[int, np.ndarray],
    temps_2d: np.ndarray,
    results_2d_by_l: dict[int, np.ndarray],
    onsager_t: np.ndarray,
    onsager_m: np.ndarray,
    onsager_tc: float,
    temps_3d: np.ndarray,
    results_3d_by_l: dict[int, np.ndarray],
    talapov_tc: float,
    out_path: str,
) -> None:
    """Plot 3-panel finite-size magnetization density vs. temperature (K) for 1D, 2D, and 3D."""
    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)

    # Panel 1: 1D Ising Ring
    ax = axes[0]
    lengths_1d = sorted(results_1d_by_l.keys())
    cmap_1d = plt.cm.viridis(np.linspace(0.08, 0.92, len(lengths_1d)))
    ax.plot(temps_1d, np.zeros_like(temps_1d), "k--", lw=2, label=r"Exact $L \to \infty$ ($0$)")
    for col, n_sites in zip(cmap_1d, lengths_1d):
        ax.plot(temps_1d, results_1d_by_l[n_sites], "-o", ms=3, lw=1.4, color=col, label=f"$n={n_sites}$")
    ax.axvline(0.0, color="crimson", ls="--", lw=1.3, alpha=0.85, label=r"$T_c = 0\ \mathrm{K}$")
    ax.set_xlabel(r"Temperature $T$ ($\mathrm{K}$)")
    ax.set_ylabel(r"Magnetization Density $\langle |M| \rangle / N$")
    ax.set_title(r"1D Ising Ring ($T_c = 0\ \mathrm{K}$)")
    ax.set_ylim(-0.04, 1.06)
    ax.legend(ncol=2, fontsize=8, loc="upper right")

    # Panel 2: 2D Ising Lattice
    ax = axes[1]
    lengths_2d = sorted(results_2d_by_l.keys())
    cmap_2d = plt.cm.viridis(np.linspace(0.08, 0.92, len(lengths_2d)))
    ax.plot(onsager_t, onsager_m, "k--", lw=2, label=r"Onsager $L \to \infty$")
    for col, length in zip(cmap_2d, lengths_2d):
        ax.plot(temps_2d, results_2d_by_l[length], "-o", ms=3, lw=1.4, color=col, label=f"$L={length}$")
    ax.axvline(onsager_tc, color="crimson", ls="--", lw=1.3, alpha=0.85, label=f"$T_c = {onsager_tc:.3f}\\ \\mathrm{{K}}$")
    ax.set_xlabel(r"Temperature $T$ ($\mathrm{K}$)")
    ax.set_title(rf"2D Square Lattice ($T_c = {onsager_tc:.3f}\ \mathrm{{K}}$)")
    ax.legend(ncol=2, fontsize=7.6, loc="lower left", handlelength=1.4, columnspacing=0.8, borderpad=0.35)

    # Panel 3: 3D Ising Lattice
    ax = axes[2]
    lengths_3d = sorted(results_3d_by_l.keys())
    cmap_3d = plt.cm.viridis(np.linspace(0.08, 0.92, len(lengths_3d)))
    for col, length in zip(cmap_3d, lengths_3d):
        ax.plot(temps_3d, results_3d_by_l[length], "-o", ms=3, lw=1.4, color=col, label=f"$L={length}$")
    ax.axvline(talapov_tc, color="crimson", ls="--", lw=1.3, alpha=0.85, label=f"$T_c \\approx {talapov_tc:.4f}\\ \\mathrm{{K}}$")
    ax.set_xlabel(r"Temperature $T$ ($\mathrm{K}$)")
    ax.set_title(rf"3D Cubic Lattice ($T_c \approx {talapov_tc:.4f}\ \mathrm{{K}}$)")
    ax.legend(ncol=2, fontsize=7.8, loc="lower left", handlelength=1.4, columnspacing=0.8, borderpad=0.35)

    fig.suptitle(r"Magnetization Density vs. Temperature Across Dimensions ($J / k_B = 1\ \mathrm{K}$)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
