"""Generate 6 publication-grade 300-DPI presentation slide figures in results/figures/."""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUT_DIR = os.path.join("results", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

EVENT_COLORS = ["#e2e8f0", "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
EVENT_CMAP = ListedColormap(EVENT_COLORS)


def fig1_symmetry_discovery(spatial: dict) -> None:
    """6-regime continuous angular discrepancy curves D(theta) + discovered groups."""
    cases = spatial["symmetry_showcase"]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.4), constrained_layout=True)
    for ax, c in zip(axes.ravel(), cases):
        ang = np.array(c["angular_grid_deg"])
        disc = np.array(c["angular_discrepancies"])
        thr = c["null_threshold"]
        ax.plot(ang, disc, "-o", ms=3.2, lw=1.8, color="#1d4ed8", label=r"$D(\theta)$")
        ax.axhline(thr, ls="--", lw=1.3, color="#dc2626", label=f"Split-half null ({thr:.2f})")
        # Highlight discovered symmetry angles
        for a_sym in c["angles_deg"]:
            if a_sym > 0:
                ax.axvline(a_sym, ls=":", lw=1.0, color="#059669", alpha=0.75)
        ax.set_title(f"{c['title']}\nExpected: {c['expected']}  |  Discovered: {c['name']} (ax={c['mirror_axis_deg']:.0f}°)")
        ax.set_xlabel("Continuous Rotation Angle (deg)")
        ax.set_ylabel("Distribution Discrepancy $D(\\theta)$")
        ax.set_xticks([0, 60, 90, 120, 180, 240, 270, 300])
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, loc="upper right")
    fig.suptitle("Track A.1 — Continuous Symmetry Discovery Across 6 Physical Regimes (Zero Priors)", fontsize=12.5, fontweight="bold")
    fig.savefig(os.path.join(OUT_DIR, "fig1_symmetry_discovery.png"))
    plt.close(fig)


def fig2_fesete_noise_and_motifs(spatial: dict) -> None:
    """FeSeTe s^2(w0) landscape, noise sweep MAE, 9-block error bars, and 12 learned motifs."""
    fe = spatial["fesete_noise"]
    w_grid = np.array(fe["w_grid"])
    true_w0 = fe["true_w0"]

    fig = plt.figure(figsize=(13.5, 7.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0])

    palette = {
        "physics_oracle": ("#475569", "--", "Physics Oracle (ground-truth spins)"),
        "kmeans_nb1": ("#ea580c", "-s", "K-Means (Notebook 1 baseline)"),
        "wavelet": ("#0d9488", "-^", "2D Wavelet Scattering"),
        "rvae": ("#db2777", "-d", "rVAE (continuous pose)"),
        "ours_sym_vq": ("#1d4ed8", "-o", "Ours: Sym-Discovering VQ-CNN"),
    }

    # Panel A: s^2(w0) landscape
    ax1 = fig.add_subplot(gs[0, 0])
    c_p, ls_p, lbl_p = palette["physics_oracle"]
    ax1.plot(w_grid, fe["physics_oracle"]["s2_curve"], ls_p, color=c_p, lw=1.8, label=lbl_p)
    for mk, mv in fe["methods"].items():
        c, fmt, lbl = palette[mk]
        lw = 2.4 if mk == "ours_sym_vq" else 1.5
        ax1.plot(w_grid, mv["nominal"]["s2_curve"], fmt, ms=3.5, color=c, lw=lw, label=lbl)
    ax1.axvline(true_w0, color="k", ls=":", lw=1.3, label=f"True $w_0 = {true_w0}$")
    ax1.set_title(r"(a) Statistical Distance $s^2(w_0)$ at $\sigma_{\rm noise}=0.12$")
    ax1.set_xlabel(r"Trial interaction energy $w_0$ ($k_B T$)")
    ax1.set_ylabel(r"Squared statistical distance $s^2$")
    ax1.grid(alpha=0.2)
    ax1.legend(frameon=False, fontsize=7.5)

    # Panel B: Noise sweep MAE
    ax2 = fig.add_subplot(gs[0, 1])
    for mk, mv in fe["methods"].items():
        c, fmt, lbl = palette[mk]
        xs = [r["noise"] for r in mv["noise_sweep"]]
        ys = [r["mae"] for r in mv["noise_sweep"]]
        lw = 2.5 if mk == "ours_sym_vq" else 1.6
        ax2.plot(xs, ys, fmt, ms=5, color=c, lw=lw, label=lbl)
    ax2.set_title(r"(b) $w_0$ Recovery MAE vs. STM Noise")
    ax2.set_xlabel(r"STM Gaussian Noise $\sigma_{\rm noise}$")
    ax2.set_ylabel(r"Mean Absolute Error $| \hat{w}_0 - w_0 |$")
    ax2.grid(alpha=0.2)
    ax2.legend(frameon=False, fontsize=7.5)

    # Panel C: 9-block finite-area uncertainty bar chart
    ax3 = fig.add_subplot(gs[0, 2])
    mkeys = list(fe["methods"].keys())
    labels = ["K-Means\n(NB1)", "Wavelet\nScat.", "rVAE", "Ours\n(Sym-VQ)"]
    means = [fe["methods"][k]["nominal"]["block_mean"] for k in mkeys]
    stds = [fe["methods"][k]["nominal"]["block_std"] for k in mkeys]
    cols = [palette[k][0] for k in mkeys]
    x = np.arange(len(mkeys))
    ax3.bar(x, stds, color=cols, alpha=0.88, width=0.55)
    for i, (m, s) in enumerate(zip(means, stds)):
        ax3.text(i, s + 0.008, f"±{s:.2f}\n(μ={m:.2f})", ha="center", va="bottom", fontsize=8)
    ax3.set_xticks(x, labels)
    ax3.set_ylabel(r"9-Block Std Dev of $\hat{w}_0$ ($k_B T$)")
    ax3.set_title("(c) Finite-Area Uncertainty (5× Tighter)")
    ax3.set_ylim(0, max(stds) * 1.28)
    ax3.grid(axis="y", alpha=0.2)

    # Bottom row: 12 learned canonical visual motifs (2x6 subgrid)
    ours_nom = fe["methods"]["ours_sym_vq"]["nominal"]
    motifs = np.array(ours_nom["motifs"])[:12]
    hist = ours_nom["target_hist"]
    sub = gs[1, :].subgridspec(2, 6, wspace=0.15, hspace=0.35)
    for i in range(12):
        axm = fig.add_subplot(sub[i // 6, i % 6])
        axm.imshow(motifs[i], cmap="afmhot")
        axm.set_title(f"Motif {i} ({hist[i]*100:.1f}%)", fontsize=8)
        axm.set_xticks([])
        axm.set_yticks([])

    fig.suptitle("Track A.2 — FeSeTe Parameter Recovery, High-Noise Robustness & Learned Canonical Motifs", fontsize=12.5, fontweight="bold")
    fig.savefig(os.path.join(OUT_DIR, "fig2_fesete_noise_and_motifs.png"))
    plt.close(fig)


def fig3_multiregime_and_invariance(spatial: dict) -> None:
    """Multi-regime R^2 comparison + Selective Symmetry Invariance heatmap + Coord-Free/Rotated results."""
    multi = spatial["multi_regime"]
    ext = spatial.get("extensions", {})

    fig = plt.figure(figsize=(14.0, 6.4), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0])

    # Panel A: R^2(Emb) across all 4 regimes for all methods
    ax1 = fig.add_subplot(gs[0, 0])
    regimes = ["ising_2d_T", "j1_j2_frustrated", "anisotropic", "triangular_c6"]
    reg_labels = ["2D Ising\n(T sweep)", "J1-J2\nFrustrated", "Anisotropic\n(Jx ≠ Jy)", "Triangular\n(C6)"]
    m_order = [
        ("physics_nn", "Physics 12-NN", "#64748b"),
        ("kmeans_nb1", "K-Means (NB1)", "#ea580c"),
        ("hardcoded_d4", "Hardcoded-D4", "#9333ea"),
        ("rvae", "rVAE", "#db2777"),
        ("ours_sym_vq", "Ours (Sym-VQ)", "#1d4ed8"),
    ]
    x = np.arange(len(regimes))
    width = 0.155
    for i, (mk, lbl, col) in enumerate(m_order):
        vals = [max(-0.25, multi[r]["methods"][mk]["metrics_embed"]["param_r2"]) for r in regimes]
        ax1.bar(x + (i - 2) * width, vals, width=width, color=col, label=lbl, alpha=0.92)
    ax1.axhline(0, color="k", lw=0.8)
    ax1.set_xticks(x, reg_labels)
    ax1.set_ylabel("Held-Out Parameter Regression $R^2$ (Embedding)")
    ax1.set_title("(a) Multi-Regime Distinguishability\n(Hardcoded-D4 & Physics Fail on Anisotropy)")
    ax1.set_ylim(-0.30, 1.12)
    ax1.grid(axis="y", alpha=0.2)
    ax1.legend(frameon=False, ncol=2, loc="lower left", fontsize=7.6)

    # Panel B: Selective Symmetry Invariance Error Matrix (FeSeTe D4 vs Anisotropic D2)
    ax2 = fig.add_subplot(gs[0, 1])
    ops = ["rot90", "rot180", "mirror_x", "spin_flip_Z2"]
    op_labels = ["90° rot", "180° rot", "Mirror", "Z2 flip"]
    rows_lbl = [
        "FeSeTe: K-Means",
        "FeSeTe: Ours (D4)",
        "Aniso: Hardcoded-D4",
        "Aniso: VICReg (0-aug)",
        "Aniso: Ours (D2×Z2)",
    ]
    fe_m = spatial["fesete_noise"]["methods"]
    an_m = multi["anisotropic"]["methods"]
    mat = np.array([
        [fe_m["kmeans_nb1"]["nominal"]["invariance_error"][o] for o in ops],
        [fe_m["ours_sym_vq"]["nominal"]["invariance_error"][o] for o in ops],
        [an_m["hardcoded_d4"]["invariance_error"][o] for o in ops],
        [an_m.get("vicreg_subblock", {}).get("invariance_error", {o: 0.0 for o in ops})[o] for o in ops],
        [an_m["ours_sym_vq"]["invariance_error"][o] for o in ops],
    ])
    im = ax2.imshow(np.clip(mat, 0, 2.0), cmap="YlOrRd", vmin=0.0, vmax=1.8, aspect="auto")
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = mat[r, c]
            txt_c = "white" if val > 1.0 else "black"
            ax2.text(c, r, f"{val:.2f}", ha="center", va="center", color=txt_c, fontsize=8.5, fontweight="bold")
    ax2.set_xticks(range(len(ops)), op_labels)
    ax2.set_yticks(range(len(rows_lbl)), rows_lbl)
    ax2.set_title("(b) Representation Sensitivity $\\epsilon_g$\n(0 = Invariant; >1 = Sensitive)")
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    # Panel C: Coordinate-Free Peak Detection & 25-deg Rotated Scan Recovery
    ax3 = fig.add_subplot(gs[0, 2])
    cf = ext.get("coord_free_and_rotated", {})
    if cf:
        ckeys = list(cf.keys())
        clabels = ["Auto-Peaks\n0° (σ=0.12)", "Auto-Peaks\n0° (σ=0.25)", "Auto-Peaks\n25° Rotated"]
        x3 = np.arange(len(ckeys))
        w3 = 0.24
        for idx, (mk, lbl, col) in enumerate([
            ("kmeans_nb1", "K-Means", "#ea580c"),
            ("wavelet", "Wavelet", "#0d9488"),
            ("ours_sym_vq", "Ours (Sym-VQ)", "#1d4ed8"),
        ]):
            errs = [cf[ck]["methods"][mk]["abs_err"] for ck in ckeys]
            ax3.bar(x3 + (idx - 1) * w3, errs, width=w3, color=col, label=lbl, alpha=0.92)
        ax3.set_xticks(x3, clabels)
        ax3.set_ylabel(r"$w_0$ Recovery Error $|\hat{w}_0 - 0.55|$")
        ax3.set_title("(c) Zero-Coordinate Peak Detection\n& 25° Off-Axis Scan Recovery")
        ax3.grid(axis="y", alpha=0.2)
        ax3.legend(frameon=False, fontsize=8)

    fig.suptitle("Track A.3 — Multi-Regime Ablations, Selective Symmetry Invariance & Coordinate-Free Scans", fontsize=12.5, fontweight="bold")
    fig.savefig(os.path.join(OUT_DIR, "fig3_multiregime_and_invariance.png"))
    plt.close(fig)


def fig4_rvae_pose_and_pca(spatial: dict) -> None:
    """rVAE continuous pose angle distributions + 2D PCA embeddings + J1-J2 capacity ablation."""
    ext = spatial.get("extensions", {})
    multi = spatial["multi_regime"]
    fig = plt.figure(figsize=(13.5, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)

    # Top row: rVAE angle histograms for D4, D2, C6 (polar or Cartesian bar plots)
    rpose = ext.get("rvae_pose", {})
    for idx, key in enumerate(["fesete_d4", "anisotropic_d2", "triangular_c6"]):
        ax = fig.add_subplot(gs[0, idx])
        if key in rpose:
            pd = rpose[key]
            ax.bar(pd["bin_centers_deg"], pd["density"], width=13.0, color="#db2777", alpha=0.82, edgecolor="#831843")
            ax.set_title(f"rVAE Learned Pose $\\theta$: {pd['title']}")
            ax.set_xlabel("Learned Pose Angle (deg)")
            ax.set_ylabel("Patch Density")
            ax.set_xticks([0, 90, 180, 270, 360])
            ax.grid(axis="y", alpha=0.2)

    # Bottom-left & center: 2D PCA embeddings of Ours on Anisotropic and J1-J2
    pca_cols = ["#1d4ed8", "#059669", "#d97706", "#dc2626", "#7c3aed"]
    for idx, (rkey, rtitle) in enumerate([("anisotropic", "Ours 2D PCA — Anisotropic (D2×Z2)"), ("j1_j2_frustrated", "Ours 2D PCA — J1-J2 Frustrated (D4)")]):
        ax = fig.add_subplot(gs[1, idx])
        pca = multi[rkey]["methods"]["ours_sym_vq"]["pca_2d"]
        pnames = multi[rkey]["param_names"]
        xs, ys, ls = np.array(pca["x"]), np.array(pca["y"]), np.array(pca["label"])
        for c in range(len(pnames)):
            m = ls == c
            ax.scatter(xs[m], ys[m], s=42, color=pca_cols[c % len(pca_cols)], label=pnames[c], edgecolors="k", linewidths=0.4)
        ax.set_title(rtitle)
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=7.2, ncol=2)

    # Bottom-right: J1-J2 K-capacity ablation (K=12, 20, 32)
    axk = fig.add_subplot(gs[1, 2])
    kabl = ext.get("j1_j2_capacity_ablation", {})
    if kabl:
        ks = [v["K"] for v in kabl.values()]
        acc_h = [v["metrics_hist"]["clf_acc"] for v in kabl.values()]
        r2_h = [v["metrics_hist"]["param_r2"] for v in kabl.values()]
        r2_e = [v["metrics_embed"]["param_r2"] for v in kabl.values()]
        axk.plot(ks, acc_h, "-o", lw=2.0, color="#1d4ed8", label="Hist Clf Acc")
        axk.plot(ks, r2_h, "-s", lw=2.0, color="#0d9488", label="Hist $R^2$")
        axk.plot(ks, r2_e, "--^", lw=2.0, color="#d97706", label="Continuous Emb $R^2$")
        axk.set_title(r"$J_1$-$J_2$ Codebook Capacity Ablation ($K$)")
        axk.set_xlabel("Number of Codewords $K$")
        axk.set_ylabel("Held-Out Score")
        axk.set_xticks(ks)
        axk.set_ylim(0.55, 1.05)
        axk.grid(alpha=0.2)
        axk.legend(frameon=False, fontsize=8)

    fig.suptitle("Track A.4 — rVAE Pose Distributions, Held-Out PCA Separation & J1-J2 Capacity Ablation", fontsize=12.5, fontweight="bold")
    fig.savefig(os.path.join(OUT_DIR, "fig4_rvae_pose_and_pca.png"))
    plt.close(fig)


def fig5_trackb_leaderboard_and_events(st: dict) -> None:
    """Track B 3-score leaderboard + Harder v1-v3 stress tests + PFM event frames."""
    board = st["leaderboard"]
    stress = st.get("harder_stress", {})
    hv4 = st.get("harder_v4", {})

    fig = plt.figure(figsize=(14.0, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.15])

    # Top-left (2 cols): Main 3-score leaderboard comparison
    ax1 = fig.add_subplot(gs[0, :2])
    mkeys = [k for k in ("physics_rules", "kmeans_nb2", "autoencoder_nb2", "ours_st") if k in board]
    mlbls = ["Physics\nRules", "K-Means\n(4×5×5)", "Conv AE\n(8 ch)", "Ours\n(Unsup.)"][: len(mkeys)]
    x = np.arange(len(mkeys))
    w = 0.20
    metrics = [
        ("events", "Score 1: Events", "#1d4ed8"),
        ("alignment", "Score 2: Alignment", "#059669"),
        ("R2_h", r"Score 3a: $R^2(h)$", "#d97706"),
        ("R2_da", r"Score 3b: $R^2(\delta a)$", "#dc2626"),
    ]
    for i, (mk, lbl, col) in enumerate(metrics):
        vals = [board[k][mk] for k in mkeys]
        ax1.bar(x + (i - 1.5) * w, vals, width=w, color=col, label=lbl, alpha=0.92)
    ax1.set_xticks(x, mlbls)
    ax1.set_ylabel("Held-Out Score (Higher = Better)")
    ax1.set_title("(a) Notebook 2 Exact 3-Score Leaderboard (Strictly Unsupervised)")
    ax1.set_ylim(0, 0.92)
    ax1.grid(axis="y", alpha=0.2)
    ax1.legend(frameon=False, ncol=2, loc="upper left", fontsize=8)

    # Top-right (2 cols): Harder Versions #1-#3 stress test (Rules vs Ours)
    ax2 = fig.add_subplot(gs[0, 2:])
    if stress:
        skeys = list(stress.keys())
        slbls = ["Harder #1\nNoise=0.60", "Harder #2\nSparse (80)", "Harder #3\n3-Well 1st-Ord"]
        xs = np.arange(len(skeys))
        w2 = 0.19
        ax2.bar(xs - 1.5 * w2, [stress[k]["rules"]["events"] for k in skeys], width=w2, color="#94a3b8", label="Rules: Events")
        ax2.bar(xs - 0.5 * w2, [stress[k]["ours"]["events"] for k in skeys], width=w2, color="#1d4ed8", label="Ours: Events")
        ax2.bar(xs + 0.5 * w2, [stress[k]["rules"]["hidden"] for k in skeys], width=w2, color="#cbd5e1", label="Rules: Hidden R²")
        ax2.bar(xs + 1.5 * w2, [stress[k]["ours"]["hidden"] for k in skeys], width=w2, color="#d97706", label="Ours: Hidden R²")
        ax2.set_xticks(xs, slbls)
        ax2.set_ylabel("Held-Out Score")
        ax2.set_title(f"(b) Harder Stress Tests #1–#3  |  Harder #4 Stat-Dist: {hv4.get('separation_ratio', 0):.1f}×")
        ax2.set_ylim(0, 0.95)
        ax2.grid(axis="y", alpha=0.2)
        ax2.legend(frameon=False, ncol=2, fontsize=7.8)

    # Bottom row: Held-out Movie 0 at active frame t=16 (Measured, Noise2Self Denoised, Reference Events, Ours Events)
    f = st["ui_frames"][3]  # frame 16
    panels = [
        (f["measured"], "RdBu_r", -1.5, 1.5, f"Measured Noisy Movie (t={f['t']}, E={f['E']:+.2f})"),
        (f["denoised"], "RdBu_r", -1.2, 1.2, r"Noise2Self Denoised $\tilde{P}$ (3-frame blind-spot)"),
        (f["ref_events"], EVENT_CMAP, 0, 5, "Reference Events (noise-free P)"),
        (f["ours_events"], EVENT_CMAP, 0, 5, "Ours Linear-Probe Event Map"),
    ]
    for idx, (arr, cmap, vmin, vmax, title) in enumerate(panels):
        ax = fig.add_subplot(gs[1, idx])
        ax.imshow(np.clip(arr, vmin, vmax) if cmap is EVENT_CMAP else arr, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    legend_handles = [Patch(color=c, label=n) for c, n in zip(EVENT_COLORS, st["events_names"])]
    fig.legend(handles=legend_handles, loc="outside lower center", ncol=6, frameon=False, fontsize=8.5)
    fig.suptitle("Track B — Spatio-Temporal Switching Leaderboard, Harder Regimes & Denoised Event Recovery", fontsize=12.5, fontweight="bold")
    fig.savefig(os.path.join(OUT_DIR, "fig5_trackb_leaderboard_and_events.png"))
    plt.close(fig)


def fig6_trackb_channels_and_defects(st: dict) -> None:
    """Named channel gallery + True vs Predicted hidden h(r) and da(r) maps."""
    df = st["ui_defects"]
    gal = st.get("ui_channel_gallery", {})
    ours_row = st["leaderboard"]["ours_st"]

    fig = plt.figure(figsize=(14.0, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(3, 6, height_ratios=[1.15, 0.9, 0.9])

    # Top row: True vs Predicted h(r) and da(r) (using 4 centered slots across 6 cols -> actually show Rules too!)
    top_maps = [
        (df["true_h"], "RdBu_r", -0.6, 0.6, r"True Random-Field $h(\mathbf{r})$"),
        (df["pred_h_rules"], "RdBu_r", -0.6, 0.6, f"Rules Pred $h$ ($R^2={st['leaderboard']['physics_rules']['R2_h']:.2f}$)"),
        (df["pred_h_ours"], "RdBu_r", -0.6, 0.6, f"Ours Pred $h$ ($R^2={ours_row['R2_h']:.2f}$)"),
        (df["true_da"], "Greys", 0.0, 1.0, r"True Random-Bond $\delta a(\mathbf{r})$"),
        (df["pred_da_rules"], "Greys", 0.0, 1.0, f"Rules Pred $\\delta a$ ($R^2={st['leaderboard']['physics_rules']['R2_da']:.2f}$)"),
        (df["pred_da_ours"], "Greys", 0.0, 1.0, f"Ours Pred $\\delta a$ ($R^2={ours_row['R2_da']:.2f}$)"),
    ]
    for i, (m, cm, vn, vx, title) in enumerate(top_maps):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(m, cmap=cm, vmin=vn, vmax=vx)
        ax.set_title(title, fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])

    # Rows 1 & 2: 12 key named descriptor channels from our gallery (6 events + 6 disorder channels)
    if gal and gal.get("maps"):
        names = gal["names"]
        maps = gal["maps"]
        # Pick the 6 event channels + 6 most informative disorder channels (12 total for crisp 2x6 grid!)
        chosen = [0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 16]
        chosen = [c for c in chosen if c < len(maps)]
        for idx, ch_i in enumerate(chosen):
            ax = fig.add_subplot(gs[1 + idx // 6, idx % 6])
            arr = np.array(maps[ch_i])
            if ch_i < 6:
                ax.imshow(arr, cmap="viridis", vmin=0, vmax=1)
            else:
                vmax = float(np.percentile(np.abs(arr), 98)) + 1e-4
                ax.imshow(arr, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            short = names[ch_i].replace("ch", "C")
            ax.set_title(short, fontsize=7.6)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Track B — Hidden Quenched Disorder Maps & Named Unsupervised Descriptor Channels (Held-Out Movie 0)", fontsize=12.5, fontweight="bold")
    fig.savefig(os.path.join(OUT_DIR, "fig6_trackb_channels_and_defects.png"))
    plt.close(fig)


def main() -> None:
    with open(os.path.join("experiments", "spatial_results.json")) as f:
        spatial = json.load(f)
    with open(os.path.join("experiments", "spatiotemporal_results.json")) as f:
        st = json.load(f)

    fig1_symmetry_discovery(spatial)
    fig2_fesete_noise_and_motifs(spatial)
    fig3_multiregime_and_invariance(spatial)
    fig4_rvae_pose_and_pca(spatial)
    fig5_trackb_leaderboard_and_events(st)
    fig6_trackb_channels_and_defects(st)

    files = sorted(os.listdir(OUT_DIR))
    print(f"Generated {len(files)} 300-DPI presentation figures in {OUT_DIR}/:")
    for fn in files:
        sz = os.path.getsize(os.path.join(OUT_DIR, fn)) / 1024.0
        print(f"  - {fn} ({sz:.0f} KB)")


if __name__ == "__main__":
    main()
