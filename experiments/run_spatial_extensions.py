"""Track A CPU-friendly extensions:
  1. SubBlockVICRegDescriptor (purely prior-free mesoscale sub-block contrastive control)
  2. Coordinate-free automatic peak-detection FeSeTe recovery benchmark
  3. Off-axis 25-deg rotated STM recovery benchmark
  4. rVAE continuous pose angle distributions across D4, D2, and C6
  5. Higher-K (K=32) J1-J2 codebook ablation
Merges all extension results cleanly into experiments/spatial_results.json.
"""

from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.descriptors import (
    KMeansNotebook1Descriptor,
    RVAEContinuousDescriptor,
    SymmetryVQCNNDescriptor,
    WaveletScatteringDescriptor,
    extract_patches_for_image,
)
from src.evaluate_spatial import _build_regime_dataset, evaluate_representation
from src.ising_extended import (
    physics_nn_histogram,
    simulate_ising_2d_extended,
    simulate_ising_triangular,
    simulate_kawasaki,
)
from src.microscopy import (
    detect_atom_centers_auto,
    preprocess_stm_global,
    render_stm_square,
    render_stm_triangular,
    statistical_distance,
)
from src.symmetry import (
    discover_symmetry,
    get_device,
    make_circular_mask,
    measure_symmetry_invariance_error,
)


# ---------------------------------------------------------------------------
# 1. Purely Prior-Free Sub-Block Macrostate Contrastive Control (VICReg)
# ---------------------------------------------------------------------------

class _SubBlockPatchEncoder(nn.Module):
    """Lightweight patch CNN + VICReg projector with ZERO hardcoded geometric priors."""

    def __init__(self, patch_size: int = 24, embed_dim: int = 16, proj_dim: int = 32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1),
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv2d(24, 24, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(24 * (patch_size // 8) * (patch_size // 8), embed_dim),
        )
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(x)


class SubBlockVICRegDescriptor:
    """Strictly prior-free contrastive control: positive pairs are two disjoint spatial
    sub-blocks from the SAME equilibrium snapshot (zero geometric augmentations!).
    Tests whether thermodynamic stationarity alone spontaneously induces symmetry invariance.
    """

    name = "Sub-Block VICReg (Zero-Aug Control)"

    def __init__(self, n_codewords: int = 20, embed_dim: int = 16, epochs: int = 28, seed: int = 0):
        self.n_codewords = n_codewords
        self.embed_dim = embed_dim
        self.epochs = epochs
        self.seed = seed
        self.patch_size = 24
        self.mask = make_circular_mask(self.patch_size, margin=1.0)
        self.net: _SubBlockPatchEncoder | None = None
        self.scaler: StandardScaler | None = None
        self.kmeans: KMeans | None = None

    def fit(self, images: list[np.ndarray], centers_list: list[np.ndarray | None] | None = None):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        device = get_device()

        # Extract per-image patch pools so we can sample two disjoint sub-blocks per image!
        img_patches: list[torch.Tensor] = []
        mask_t = torch.from_numpy(self.mask).view(1, 1, self.patch_size, self.patch_size).to(device)
        for i, im in enumerate(images):
            c = None if centers_list is None else centers_list[i]
            p, _ = extract_patches_for_image(im, pitch=8, centers=c, global_preprocess=True)
            img_patches.append(torch.from_numpy(p.astype(np.float32)).unsqueeze(1).to(device))

        self.net = _SubBlockPatchEncoder(self.patch_size, self.embed_dim).to(device)
        opt = torch.optim.Adam(self.net.parameters(), lr=3e-3, weight_decay=1e-4)

        n_imgs = len(img_patches)
        sub_n = 48  # patches per mesoscale sub-block
        self.net.train()
        for _ in range(self.epochs):
            # Sample 2 disjoint sub-blocks from each image in the batch
            z1_list, z2_list = [], []
            order = rng.permutation(n_imgs)
            for idx in order:
                P = img_patches[int(idx)]
                perm = torch.randperm(len(P), device=device)
                b1 = P[perm[:sub_n]] * mask_t
                b2 = P[perm[sub_n : 2 * sub_n]] * mask_t
                # Pool patch embeddings across each sub-block -> mesoscale sufficient statistic!
                z1_list.append(self.net(b1).mean(dim=0))
                z2_list.append(self.net(b2).mean(dim=0))
            Z1 = self.net.proj(torch.stack(z1_list, dim=0))
            Z2 = self.net.proj(torch.stack(z2_list, dim=0))

            # VICReg loss: Invariance + Variance + Covariance
            inv_loss = F.mse_loss(Z1, Z2)
            std1 = torch.sqrt(Z1.var(dim=0, unbiased=False) + 1e-4)
            std2 = torch.sqrt(Z2.var(dim=0, unbiased=False) + 1e-4)
            var_loss = F.relu(1.0 - std1).mean() + F.relu(1.0 - std2).mean()

            Z1c = Z1 - Z1.mean(dim=0, keepdim=True)
            Z2c = Z2 - Z2.mean(dim=0, keepdim=True)
            N, D = Z1c.shape
            cov1 = (Z1c.T @ Z1c) / max(N - 1, 1)
            cov2 = (Z2c.T @ Z2c) / max(N - 1, 1)
            off = ~torch.eye(D, dtype=torch.bool, device=device)
            cov_loss = (cov1[off].pow(2).sum() + cov2[off].pow(2).sum()) / D

            loss = 15.0 * inv_loss + 15.0 * var_loss + 1.0 * cov_loss
            opt.zero_grad()
            loss.backward()
            opt.step()

        self.net.eval()
        # Fit patch-level codebook on sampled training embeddings
        all_z = []
        with torch.no_grad():
            for P in img_patches:
                sub = P[: min(len(P), 400)] * mask_t
                all_z.append(self.net(sub).cpu().numpy())
        Z_all = np.concatenate(all_z, axis=0)
        self.scaler = StandardScaler().fit(Z_all)
        Zs = self.scaler.transform(Z_all)
        self.kmeans = KMeans(n_clusters=self.n_codewords, n_init=8, random_state=self.seed).fit(Zs)
        return self

    @torch.no_grad()
    def embed_patches(self, patches: np.ndarray) -> np.ndarray:
        assert self.net is not None and self.scaler is not None
        device = next(self.net.parameters()).device
        mask_t = torch.from_numpy(self.mask).view(1, 1, self.patch_size, self.patch_size).to(device)
        out = []
        for i in range(0, len(patches), 256):
            xb = torch.from_numpy(patches[i : i + 256].astype(np.float32)).unsqueeze(1).to(device)
            out.append(self.net(xb * mask_t).cpu().numpy())
        return self.scaler.transform(np.concatenate(out, axis=0))

    def transform(self, image: np.ndarray, centers: np.ndarray | None = None) -> dict:
        assert self.kmeans is not None
        patches, grid_shape = extract_patches_for_image(image, pitch=8, centers=centers, global_preprocess=True)
        Zs = self.embed_patches(patches)
        dists = self.kmeans.transform(Zs)
        scaled = -dists / 0.8
        scaled -= scaled.max(axis=1, keepdims=True)
        probs = np.exp(scaled)
        probs /= probs.sum(axis=1, keepdims=True) + 1e-12
        return {
            "hist": probs.mean(axis=0).astype(np.float64),
            "mean_embed": np.concatenate([Zs.mean(axis=0), Zs.std(axis=0)]).astype(np.float64),
            "labels": np.argmin(dists, axis=1).astype(np.int32),
            "grid_shape": grid_shape,
        }


# ---------------------------------------------------------------------------
# 2. Coordinate-Free Peak Detection & 25-deg Off-Axis Recovery Benchmark
# ---------------------------------------------------------------------------

def run_coord_free_and_rotated_benchmarks() -> dict:
    """Test zero-coordinate STM inference (auto peak finding) on both 0-deg and 25-deg scans."""
    w_grid = np.linspace(0.0, 1.2, 13)
    true_w0 = 0.55
    target_spins, _ = simulate_kawasaki(n=48, x_se=0.45, w0=true_w0, sweeps=400, burn=150, sample_every=30, seed=7)
    lib_spins = []
    for wi, w in enumerate(w_grid):
        _, samps = simulate_kawasaki(n=48, x_se=0.45, w0=float(w), sweeps=260, burn=120, sample_every=35, seed=200 + wi)
        lib_spins.append(samps[:2])

    out = {}
    for case_name, angle_deg, noise in [
        ("coord_free_0deg_noise012", 0.0, 0.12),
        ("coord_free_0deg_noise025", 0.0, 0.25),
        ("coord_free_25deg_rotated", 25.0, 0.12),
    ]:
        t0 = time.time()
        target_img, true_centers = render_stm_square(target_spins, pitch=8, noise=noise, angle_deg=angle_deg, seed=77)
        auto_centers = detect_atom_centers_auto(target_img, min_distance=5, smooth_sigma=1.4, border_margin=13)

        # Verify symmetry discovery directly from auto-detected peaks!
        p_auto, _ = extract_patches_for_image(target_img, pitch=8, centers=auto_centers, global_preprocess=True)
        sym_auto = discover_symmetry(p_auto, seed=0)

        # Pre-render and auto-detect peaks on trial library ONCE per case (shared across all 3 methods!)
        lib_rendered = []
        for wi, ss in enumerate(lib_spins):
            pair_list = []
            for si, sp in enumerate(ss):
                im_w, _ = render_stm_square(sp, pitch=8, noise=noise, angle_deg=angle_deg, seed=800 + wi * 5 + si)
                c_w = detect_atom_centers_auto(im_w, min_distance=5, smooth_sigma=1.4, border_margin=13)
                pair_list.append((im_w, c_w))
            lib_rendered.append(pair_list)

        # Compare KMeans vs Wavelet vs Ours (Sym-VQ) using ONLY auto-detected peak centers!
        case_methods = {}
        for mk, model in [
            ("kmeans_nb1", KMeansNotebook1Descriptor(n_codewords=12, seed=7)),
            ("wavelet", WaveletScatteringDescriptor(n_codewords=16, seed=7)),
            ("ours_sym_vq", SymmetryVQCNNDescriptor(n_codewords=16, epochs=12, denoiser_epochs=6, seed=7)),
        ]:
            model.fit([target_img], [auto_centers])
            h_target = model.transform(target_img, centers=auto_centers)["hist"]
            lib_hists = []
            for pair_list in lib_rendered:
                hs = [model.transform(im_w, centers=c_w)["hist"] for im_w, c_w in pair_list]
                lib_hists.append(np.mean(hs, axis=0))
            dists = np.array([statistical_distance(h_target, h) for h in lib_hists])
            est_w0 = float(w_grid[int(np.argmin(dists))])
            case_methods[mk] = {
                "name": model.name,
                "est_w0": round(est_w0, 3),
                "abs_err": round(abs(est_w0 - true_w0), 3),
                "s2_curve": [round(float(d * d), 5) for d in dists],
            }

        out[case_name] = {
            "angle_deg": angle_deg,
            "noise": noise,
            "true_w0": true_w0,
            "w_grid": [round(float(w), 3) for w in w_grid],
            "n_peaks_detected": int(len(auto_centers)),
            "discovered_symmetry": sym_auto.name,
            "mirror_axis_deg": round(float(sym_auto.mirror_axis_deg), 1),
            "methods": case_methods,
            "runtime_sec": round(time.time() - t0, 1),
        }
        print(
            f"  [{case_name}] peaks={len(auto_centers)} | sym={sym_auto.name} (ax={sym_auto.mirror_axis_deg:.0f} deg) | "
            + ", ".join(f"{k}: w0={v['est_w0']:.2f} (err={v['abs_err']:.2f})" for k, v in case_methods.items())
        )
    return out


# ---------------------------------------------------------------------------
# 3. rVAE Continuous Pose Angle Histograms across D4, D2, and C6
# ---------------------------------------------------------------------------

def run_rvae_pose_analysis() -> dict:
    """Collect learned continuous rVAE angle histograms across square D4, anisotropic D2, and triangular C6."""
    pose_data = {}
    bins = np.linspace(0.0, 360.0, 25)  # 24 bins (15 deg each)
    bin_centers = [round(float(0.5 * (bins[i] + bins[i + 1])), 1) for i in range(len(bins) - 1)]

    surf, _ = simulate_kawasaki(48, x_se=0.45, w0=0.55, sweeps=300, burn=120, seed=7)
    im_fe, _ = render_stm_square(surf, noise=0.12, seed=7)

    sn_an = simulate_ising_2d_extended(48, temperature=1.4, Jx=1.0, Jy=0.15, n_replicas=2, n_burnin=350, n_sweeps=40, seed=3)
    im_an = [render_stm_square(s, noise=0.12, seed=30 + i)[0] for i, s in enumerate(sn_an[:2])]

    sn_tr = simulate_ising_triangular(48, temperature=3.2, n_replicas=2, n_burnin=300, n_sweeps=40, seed=4)
    tr_p = [render_stm_triangular(s, noise=0.10, seed=40 + i) for i, s in enumerate(sn_tr[:2])]

    for key, title, imgs, ctrs in [
        ("fesete_d4", "FeSeTe Square (D4)", [im_fe], None),
        ("anisotropic_d2", "Anisotropic Chains (D2)", im_an, None),
        ("triangular_c6", "Triangular Lattice (C6)", [p[0] for p in tr_p], [p[1] for p in tr_p]),
    ]:
        rvae = RVAEContinuousDescriptor(n_codewords=16, epochs=12, denoiser_epochs=6, seed=0).fit(imgs, ctrs)
        assert rvae.learned_angles_deg is not None
        hist, _ = np.histogram(rvae.learned_angles_deg, bins=bins, density=False)
        hist_norm = hist.astype(float) / max(hist.sum(), 1.0)
        pose_data[key] = {
            "title": title,
            "bin_centers_deg": bin_centers,
            "density": [round(float(x), 4) for x in hist_norm],
        }
        print(f"  [rVAE pose] {title}: max_bin={bin_centers[int(np.argmax(hist_norm))]} deg, entropy={float(-(hist_norm * np.log(hist_norm + 1e-9)).sum()):.2f}")
    return pose_data


# ---------------------------------------------------------------------------
# 4. Sub-Block VICReg Control + K=32 J1-J2 Codebook Ablation
# ---------------------------------------------------------------------------

def run_vicreg_and_k32_ablations() -> dict:
    """Evaluate Sub-Block VICReg (zero-aug control) across 3 regimes + K=32 VQ-CNN on J1-J2."""
    vicreg_out = {}
    for reg in ("ising_2d_T", "j1_j2_frustrated", "anisotropic"):
        ds = _build_regime_dataset(reg, n_per_param=8, noise=0.12, seed=42)
        tr, te = ds["train"], ds["test"]
        y_tr = np.array([d["label"] for d in tr])
        th_tr = np.array([d["theta"] for d in tr])
        y_te = np.array([d["label"] for d in te])
        th_te = np.array([d["theta"] for d in te])

        t0 = time.time()
        vic = SubBlockVICRegDescriptor(n_codewords=20, epochs=28, seed=42).fit([d["img"] for d in tr])
        fit_s = time.time() - t0
        t1 = time.time()
        tr_o = [vic.transform(d["img"]) for d in tr]
        te_o = [vic.transform(d["img"]) for d in te]
        infer_ms = (time.time() - t1) * 1000.0 / (len(tr) + len(te))

        H_tr, H_te = np.array([o["hist"] for o in tr_o]), np.array([o["hist"] for o in te_o])
        E_tr, E_te = np.array([o["mean_embed"] for o in tr_o]), np.array([o["mean_embed"] for o in te_o])
        p_chk, _ = extract_patches_for_image(te[0]["img"], pitch=8, global_preprocess=True)
        inv_err = measure_symmetry_invariance_error(vic.embed_patches, p_chk, max_patches=250)

        vicreg_out[reg] = {
            "name": vic.name,
            "metrics_hist": evaluate_representation(H_tr, y_tr, th_tr, H_te, y_te, th_te, H_te),
            "metrics_embed": evaluate_representation(E_tr, y_tr, th_tr, E_te, y_te, th_te, H_te),
            "invariance_error": inv_err,
            "fit_sec": round(fit_s, 2),
            "infer_ms": round(infer_ms, 1),
        }
        print(
            f"  [VICReg {reg:16s}] Acc(H)={vicreg_out[reg]['metrics_hist']['clf_acc']:.3f} | "
            f"R2(E)={vicreg_out[reg]['metrics_embed']['param_r2']:.3f} | rot90_err={inv_err['rot90']:.3f}"
        )

    # Higher-K (K=32) J1-J2 ablation
    ds_j2 = _build_regime_dataset("j1_j2_frustrated", n_per_param=8, noise=0.12, seed=42)
    tr, te = ds_j2["train"], ds_j2["test"]
    y_tr, th_tr = np.array([d["label"] for d in tr]), np.array([d["theta"] for d in tr])
    y_te, th_te = np.array([d["label"] for d in te]), np.array([d["theta"] for d in te])

    k32_out = {}
    for K in (12, 20, 32):
        m = SymmetryVQCNNDescriptor(n_codewords=K, epochs=14, denoiser_epochs=6, seed=42).fit([d["img"] for d in tr])
        tr_o = [m.transform(d["img"]) for d in tr]
        te_o = [m.transform(d["img"]) for d in te]
        H_tr, H_te = np.array([o["hist"] for o in tr_o]), np.array([o["hist"] for o in te_o])
        E_tr, E_te = np.array([o["mean_embed"] for o in tr_o]), np.array([o["mean_embed"] for o in te_o])
        k32_out[f"K={K}"] = {
            "K": K,
            "metrics_hist": evaluate_representation(H_tr, y_tr, th_tr, H_te, y_te, th_te, H_te),
            "metrics_embed": evaluate_representation(E_tr, y_tr, th_tr, E_te, y_te, th_te, H_te),
        }
        print(
            f"  [J1-J2 Capacity K={K:2d}] Acc(H)={k32_out[f'K={K}']['metrics_hist']['clf_acc']:.3f} | "
            f"R2(H)={k32_out[f'K={K}']['metrics_hist']['param_r2']:.3f} | R2(E)={k32_out[f'K={K}']['metrics_embed']['param_r2']:.3f}"
        )

    return {"vicreg_control": vicreg_out, "j1_j2_capacity_ablation": k32_out}


def main() -> None:
    t0 = time.time()
    print("=== Extension 1: Coordinate-Free Peak Detection & 25-deg Rotated Scan Recovery ===")
    coord_free = run_coord_free_and_rotated_benchmarks()

    print("\n=== Extension 2: rVAE Continuous Pose Angle Histograms ===")
    rvae_pose = run_rvae_pose_analysis()

    print("\n=== Extension 3: Sub-Block VICReg Zero-Aug Control & J1-J2 K-Capacity Ablation ===")
    abl = run_vicreg_and_k32_ablations()

    spatial_path = os.path.join("experiments", "spatial_results.json")
    with open(spatial_path) as f:
        data = json.load(f)

    data["extensions"] = {
        "coord_free_and_rotated": coord_free,
        "rvae_pose": rvae_pose,
        "vicreg_control": abl["vicreg_control"],
        "j1_j2_capacity_ablation": abl["j1_j2_capacity_ablation"],
        "runtime_sec": round(time.time() - t0, 1),
    }
    # Also attach Sub-Block VICReg directly into multi_regime tables for unified comparison!
    for reg, v_entry in abl["vicreg_control"].items():
        if reg in data.get("multi_regime", {}):
            data["multi_regime"][reg]["methods"]["vicreg_subblock"] = v_entry

    with open(spatial_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\nMerged Track A extensions into {spatial_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
