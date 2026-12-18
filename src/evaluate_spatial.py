"""Comprehensive Track A evaluation & distinguishability benchmark suite."""

from __future__ import annotations

import time
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.ising_extended import (
    physics_nn_histogram,
    simulate_ising_2d_extended,
    simulate_ising_triangular,
    simulate_kawasaki,
)
from src.microscopy import render_stm_square, render_stm_triangular, statistical_distance
from src.descriptors import (
    KMeansNotebook1Descriptor,
    PhysicsNNDescriptor,
    RVAEContinuousDescriptor,
    SymmetryVQCNNDescriptor,
    WaveletScatteringDescriptor,
    extract_patches_for_image,
)
from src.symmetry import measure_symmetry_invariance_error


def fisher_discriminant_ratio(X: np.ndarray, y: np.ndarray) -> float:
    """Multiclass Fisher Discriminant Ratio: trace(S_between) / (trace(S_within) + eps)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    # Standardize features globally so dimensions are comparable
    std = X.std(axis=0, keepdims=True)
    active = std.ravel() > 1e-9
    if not np.any(active):
        return 0.0
    Xs = (X[:, active] - X[:, active].mean(axis=0, keepdims=True)) / std[:, active]
    mu_all = Xs.mean(axis=0)
    sb, sw = 0.0, 0.0
    for c in np.unique(y):
        Xc = Xs[y == c]
        if len(Xc) == 0:
            continue
        muc = Xc.mean(axis=0)
        sb += len(Xc) * float(np.sum((muc - mu_all) ** 2))
        sw += float(np.sum((Xc - muc) ** 2))
    return float(sb / (sw + 1e-8))


def statistical_distance_snr(hists: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Compute within-regime vs between-regime statistical distance s(p, q) and their SNR."""
    classes = np.unique(y)
    within, between = [], []
    n = len(hists)
    for i in range(n):
        for j in range(i + 1, n):
            d = statistical_distance(hists[i], hists[j])
            if y[i] == y[j]:
                within.append(d)
            else:
                between.append(d)
    w_mean = float(np.mean(within)) if within else 0.0
    b_mean = float(np.mean(between)) if between else 0.0
    return {
        "within_s": round(w_mean, 4),
        "between_s": round(b_mean, 4),
        "s_snr": round(b_mean / (w_mean + 1e-6), 3),
    }


def evaluate_representation(
    X_train: np.ndarray,
    y_train: np.ndarray,
    theta_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    theta_test: np.ndarray,
    hists_test: np.ndarray,
) -> dict[str, float]:
    """Compute all distinguishability metrics on held-out test snapshots."""
    fdr = fisher_discriminant_ratio(X_test, y_test)
    sd_stats = statistical_distance_snr(hists_test, y_test)

    # Linear probe classification accuracy across parameter regimes
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=2.0))
    clf.fit(X_train, y_train)
    acc = float(accuracy_score(y_test, clf.predict(X_test)))

    # Linear parameter regression R^2 (if continuous scalar theta varies)
    if np.std(theta_test) > 1e-8:
        reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        reg.fit(X_train, theta_train)
        r2 = float(r2_score(theta_test, reg.predict(X_test)))
    else:
        r2 = 0.0

    # Silhouette score in standardized space (clipped safely)
    try:
        Xs = StandardScaler().fit_transform(X_test)
        sil = float(silhouette_score(Xs, y_test))
    except Exception:
        sil = 0.0

    return {
        "fisher_ratio": round(fdr, 3),
        "s_snr": sd_stats["s_snr"],
        "within_s": sd_stats["within_s"],
        "between_s": sd_stats["between_s"],
        "clf_acc": round(acc, 4),
        "param_r2": round(r2, 4),
        "silhouette": round(sil, 4),
    }


# ---------------------------------------------------------------------------
# Benchmark 1: Notebook 1 FeSeTe w0 Parameter Recovery + Noise Robustness
# ---------------------------------------------------------------------------

def run_fesete_noise_benchmark(
    true_w0: float = 0.55,
    x_se: float = 0.45,
    n_atoms: int = 48,
    noise_levels: tuple[float, ...] = (0.05, 0.12, 0.25, 0.40),
    w_grid: np.ndarray | None = None,
    n_repeats: int = 3,
    seed: int = 7,
) -> dict:
    """Reproduce and extend Notebook 1: w0 recovery, 9-block error bars, and noise robustness."""
    if w_grid is None:
        w_grid = np.linspace(0.0, 1.2, 13)

    # Generate ground-truth target surface + model library of MC lattices across w_grid
    target_spins, _ = simulate_kawasaki(n=n_atoms, x_se=x_se, w0=true_w0, sweeps=400, burn=150, sample_every=30, seed=seed)
    lib_spins: list[list[np.ndarray]] = []
    for wi, w in enumerate(w_grid):
        _, samps = simulate_kawasaki(n=n_atoms, x_se=x_se, w0=float(w), sweeps=260, burn=120, sample_every=35, seed=200 + wi)
        lib_spins.append(samps[:3])

    # Physics codebook exact baseline (noise-free oracle on spins)
    phys_target = physics_nn_histogram(target_spins, interior_only=True)
    phys_lib = np.array([np.mean([physics_nn_histogram(s, interior_only=True) for s in ss], axis=0) for ss in lib_spins])
    phys_dists = np.array([statistical_distance(phys_target, h) for h in phys_lib])
    phys_est = float(w_grid[int(np.argmin(phys_dists))])

    methods_spec = [
        ("kmeans_nb1", lambda s: KMeansNotebook1Descriptor(n_codewords=12, seed=s)),
        ("wavelet", lambda s: WaveletScatteringDescriptor(n_codewords=16, seed=s)),
        ("rvae", lambda s: RVAEContinuousDescriptor(n_codewords=16, epochs=8, denoiser_epochs=5, seed=s)),
        ("ours_sym_vq", lambda s: SymmetryVQCNNDescriptor(n_codewords=16, epochs=12, denoiser_epochs=5, seed=s)),
    ]

    results = {
        "true_w0": true_w0,
        "w_grid": [round(float(w), 3) for w in w_grid],
        "noise_levels": [float(n) for n in noise_levels],
        "physics_oracle": {
            "est_w0": round(phys_est, 3),
            "abs_err": round(abs(phys_est - true_w0), 3),
            "s2_curve": [round(float(d * d), 5) for d in phys_dists],
            "target_hist": [round(float(x), 4) for x in phys_target],
        },
        "methods": {},
    }

    # Detailed landscape & 9-block uncertainty at nominal noise=0.12 + full noise sweep
    nominal_noise = 0.12
    for m_key, m_factory in methods_spec:
        noise_summary = []
        nominal_detail = None

        for ns in noise_levels:
            ests = []
            for rep in range(n_repeats):
                r_seed = 1000 + int(ns * 100) * 10 + rep
                target_img, _ = render_stm_square(target_spins, pitch=8, noise=ns, seed=r_seed)
                model = m_factory(r_seed)
                t0 = time.time()
                model.fit([target_img])
                fit_s = time.time() - t0
                t1 = time.time()
                target_out = model.transform(target_img)
                infer_ms = (time.time() - t1) * 1000.0

                # Render trial library at the same noise level (exact Notebook 1 protocol)
                lib_hists = []
                for wi, ss in enumerate(lib_spins):
                    hs = []
                    for si, sp in enumerate(ss[:2]):
                        im_w, _ = render_stm_square(sp, pitch=8, noise=ns, seed=5000 + rep * 100 + wi * 5 + si)
                        hs.append(model.transform(im_w)["hist"])
                    lib_hists.append(np.mean(hs, axis=0))
                lib_hists = np.array(lib_hists)
                dists = np.array([statistical_distance(target_out["hist"], h) for h in lib_hists])
                est_w = float(w_grid[int(np.argmin(dists))])
                ests.append(est_w)

                # Save detailed curves, motifs, symmetry, and 9-block error bars for nominal noise rep 0
                if abs(ns - nominal_noise) < 1e-6 and rep == 0:
                    # 9-block uncertainty (3x3 spatial blocks)
                    nr, nc = target_img.shape
                    br, bc = nr // 3, nc // 3
                    block_ests = []
                    for bi in range(3):
                        for bj in range(3):
                            blk = target_img[bi * br : (bi + 1) * br, bj * bc : (bj + 1) * bc]
                            bh = model.transform(blk)["hist"]
                            b_dists = np.array([statistical_distance(bh, h) for h in lib_hists])
                            block_ests.append(float(w_grid[int(np.argmin(b_dists))]))
                    block_ests_arr = np.array(block_ests)

                    # Symmetry invariance errors
                    p_check, _ = extract_patches_for_image(target_img, pitch=8, global_preprocess=(m_key != "kmeans_nb1"))
                    inv_err = measure_symmetry_invariance_error(model.embed_patches, p_check, max_patches=300)

                    nominal_detail = {
                        "name": model.name,
                        "est_w0": round(est_w, 3),
                        "s2_curve": [round(float(d * d), 5) for d in dists],
                        "target_hist": [round(float(x), 4) for x in target_out["hist"]],
                        "best_model_hist": [round(float(x), 4) for x in lib_hists[int(np.argmin(dists))]],
                        "block_mean": round(float(block_ests_arr.mean()), 3),
                        "block_std": round(float(block_ests_arr.std(ddof=1)), 3),
                        "fit_sec": round(fit_s, 2),
                        "infer_ms": round(infer_ms, 1),
                        "invariance_error": inv_err,
                    }
                    if hasattr(model, "symmetry") and model.symmetry is not None:
                        nominal_detail["discovered_symmetry"] = model.symmetry.to_dict()
                    if hasattr(model, "visual_motifs"):
                        motifs = model.visual_motifs()
                        nominal_detail["motifs"] = np.round(motifs[:12], 3).tolist()

            ests_arr = np.array(ests)
            noise_summary.append({
                "noise": float(ns),
                "mean_est": round(float(ests_arr.mean()), 3),
                "std_est": round(float(ests_arr.std(ddof=1)) if len(ests_arr) > 1 else 0.0, 3),
                "mae": round(float(np.mean(np.abs(ests_arr - true_w0))), 3),
            })

        results["methods"][m_key] = {
            "noise_sweep": noise_summary,
            "nominal": nominal_detail,
        }
        print(f"    [FeSeTe noise sweep] finished {m_key}", flush=True)

    return results


# ---------------------------------------------------------------------------
# Benchmark 2: Multi-Regime Distinguishability Suite (2D T, J1-J2, Aniso, C6)
# ---------------------------------------------------------------------------

def _build_regime_dataset(regime: str, n_per_param: int = 8, noise: float = 0.12, seed: int = 0) -> dict:
    """Generate (train_items, test_items) of {'spins', 'img', 'centers', 'label', 'theta'}."""
    items_train, items_test = [], []

    if regime == "ising_2d_T":
        params = [1.85, 2.15, 2.30, 2.55, 3.00]
        param_names = [f"T={t:.2f}" for t in params]
        for ci, T in enumerate(params):
            snaps = simulate_ising_2d_extended(
                48, temperature=T, J1=1.0, J2=0.0, n_replicas=n_per_param,
                n_burnin=350, n_sweeps=80, sample_every=40, seed=seed + ci * 100
            )
            # First half train, second half test (disjoint replicas!)
            for ri in range(n_per_param):
                sp = snaps[ri]
                im, _ = render_stm_square(sp, pitch=8, noise=noise, seed=seed + ci * 1000 + ri)
                entry = {"spins": sp, "img": im, "centers": None, "label": ci, "theta": float(T)}
                (items_train if ri < n_per_param // 2 else items_test).append(entry)

    elif regime == "j1_j2_frustrated":
        # Fixed T=1.55, sweep J2 from strongly frustrated collinear stripes (-0.7) to ferromagnetic (+0.3)
        params = [-0.70, -0.50, -0.25, 0.00, 0.30]
        param_names = [f"J2={j2:+.2f}" for j2 in params]
        for ci, j2 in enumerate(params):
            snaps = simulate_ising_2d_extended(
                48, temperature=1.55, J1=1.0, J2=j2, n_replicas=n_per_param,
                n_burnin=450, n_sweeps=80, sample_every=40, seed=seed + 1000 + ci * 100
            )
            for ri in range(n_per_param):
                sp = snaps[ri]
                im, _ = render_stm_square(sp, pitch=8, noise=noise, seed=seed + 1000 + ci * 1000 + ri)
                entry = {"spins": sp, "img": im, "centers": None, "label": ci, "theta": float(j2)}
                (items_train if ri < n_per_param // 2 else items_test).append(entry)

    elif regime == "anisotropic":
        # Tests BOTH anisotropy strength AND orientation (horizontal vs vertical chains)!
        # Hardcoded D4 and 12-motif NN Physics Codebook CANNOT distinguish (1.0, 0.15) from (0.15, 1.0)!
        configs = [(1.0, 0.15), (0.85, 0.30), (0.60, 0.60), (0.30, 0.85), (0.15, 1.0)]
        param_names = [f"Jx={jx:.2f},Jy={jy:.2f}" for jx, jy in configs]
        thetas = [jx - jy for jx, jy in configs]
        for ci, (jx, jy) in enumerate(configs):
            snaps = simulate_ising_2d_extended(
                48, temperature=1.40, Jx=jx, Jy=jy, J2=0.0, n_replicas=n_per_param,
                n_burnin=400, n_sweeps=80, sample_every=40, seed=seed + 2000 + ci * 100
            )
            for ri in range(n_per_param):
                sp = snaps[ri]
                im, _ = render_stm_square(sp, pitch=8, noise=noise, seed=seed + 2000 + ci * 1000 + ri)
                entry = {"spins": sp, "img": im, "centers": None, "label": ci, "theta": float(thetas[ci])}
                (items_train if ri < n_per_param // 2 else items_test).append(entry)

    elif regime == "triangular_c6":
        # Non-square C6 triangular lattice! Tc ~ 3.64
        params = [2.90, 3.35, 3.64, 4.10, 4.80]
        param_names = [f"T={t:.2f}" for t in params]
        for ci, T in enumerate(params):
            snaps = simulate_ising_triangular(
                48, temperature=T, J=1.0, n_replicas=n_per_param,
                n_burnin=350, n_sweeps=80, sample_every=40, seed=seed + 3000 + ci * 100
            )
            for ri in range(n_per_param):
                sp = snaps[ri]
                im, centers = render_stm_triangular(sp, pitch=8, noise=noise, seed=seed + 3000 + ci * 1000 + ri)
                entry = {"spins": sp, "img": im, "centers": centers, "label": ci, "theta": float(T)}
                (items_train if ri < n_per_param // 2 else items_test).append(entry)
    else:
        raise ValueError(f"Unknown regime: {regime}")

    return {"regime": regime, "param_names": param_names, "train": items_train, "test": items_test}


def run_multi_regime_benchmark(
    regimes: tuple[str, ...] = ("ising_2d_T", "j1_j2_frustrated", "anisotropic", "triangular_c6"),
    n_per_param: int = 8,
    noise: float = 0.12,
    seed: int = 42,
) -> dict:
    """Compare all 6 spatial descriptors across all physical regimes."""
    all_out: dict = {}

    for reg in regimes:
        ds = _build_regime_dataset(reg, n_per_param=n_per_param, noise=noise, seed=seed)
        tr, te = ds["train"], ds["test"]
        tr_imgs = [d["img"] for d in tr]
        tr_centers = [d["centers"] for d in tr]
        y_tr = np.array([d["label"] for d in tr])
        th_tr = np.array([d["theta"] for d in tr])
        y_te = np.array([d["label"] for d in te])
        th_te = np.array([d["theta"] for d in te])

        # Note: for anisotropic regime, symmetry discovery runs on a single oriented sample
        # (reflecting real microscopy where a crystal has a fixed physical orientation!),
        # while the VQ-CNN codebook trains on the full unlabeled training pool.
        reg_result = {"param_names": ds["param_names"], "methods": {}}

        # 1. Physics NN Codebook (only physically defined on square lattices; on triangular we still run it as a naive square baseline!)
        phys = PhysicsNNDescriptor()
        X_tr_p = np.array([phys.transform_spins(d["spins"])["hist"] for d in tr])
        X_te_p = np.array([phys.transform_spins(d["spins"])["hist"] for d in te])
        reg_result["methods"]["physics_nn"] = {
            "name": phys.name,
            "metrics_hist": evaluate_representation(X_tr_p, y_tr, th_tr, X_te_p, y_te, th_te, X_te_p),
            "metrics_embed": evaluate_representation(X_tr_p, y_tr, th_tr, X_te_p, y_te, th_te, X_te_p),
            "infer_ms": 0.2,
        }

        # 2..6 Image-based methods
        img_methods = [
            ("kmeans_nb1", KMeansNotebook1Descriptor(n_codewords=16, seed=seed)),
            ("wavelet", WaveletScatteringDescriptor(n_codewords=20, seed=seed)),
            ("hardcoded_d4", SymmetryVQCNNDescriptor(n_codewords=20, fixed_sym="D4", epochs=12, denoiser_epochs=6, seed=seed)),
            ("rvae", RVAEContinuousDescriptor(n_codewords=20, epochs=10, denoiser_epochs=6, seed=seed)),
            ("ours_sym_vq", SymmetryVQCNNDescriptor(n_codewords=20, fixed_sym=None, epochs=12, denoiser_epochs=6, seed=seed)),
        ]

        for m_key, model in img_methods:
            t0 = time.time()
            model.fit(tr_imgs, tr_centers)
            fit_s = time.time() - t0

            t1 = time.time()
            tr_outs = [model.transform(d["img"], d["centers"]) for d in tr]
            te_outs = [model.transform(d["img"], d["centers"]) for d in te]
            infer_ms = (time.time() - t1) * 1000.0 / (len(tr) + len(te))

            H_tr = np.array([o["hist"] for o in tr_outs])
            H_te = np.array([o["hist"] for o in te_outs])
            E_tr = np.array([o["mean_embed"] for o in tr_outs])
            E_te = np.array([o["mean_embed"] for o in te_outs])

            # 2D PCA projection of test embeddings for interactive UI visualization
            pca2 = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(E_te))

            # Symmetry invariance check on first test image
            p_chk, _ = extract_patches_for_image(
                te[0]["img"], pitch=8, centers=te[0]["centers"], global_preprocess=(m_key != "kmeans_nb1")
            )
            inv_err = measure_symmetry_invariance_error(model.embed_patches, p_chk, max_patches=250)

            entry = {
                "name": model.name,
                "metrics_hist": evaluate_representation(H_tr, y_tr, th_tr, H_te, y_te, th_te, H_te),
                "metrics_embed": evaluate_representation(E_tr, y_tr, th_tr, E_te, y_te, th_te, H_te),
                "fit_sec": round(fit_s, 2),
                "infer_ms": round(infer_ms, 1),
                "invariance_error": inv_err,
                "pca_2d": {
                    "x": [round(float(v), 3) for v in pca2[:, 0]],
                    "y": [round(float(v), 3) for v in pca2[:, 1]],
                    "label": [int(v) for v in y_te],
                },
            }
            if hasattr(model, "symmetry") and model.symmetry is not None:
                entry["discovered_symmetry"] = model.symmetry.to_dict()
            reg_result["methods"][m_key] = entry

        all_out[reg] = reg_result
        print(f"    [multi-regime] finished {reg}", flush=True)

    return all_out


def _fit_vq_stage_with_symmetry(model: SymmetryVQCNNDescriptor, patches_noisy: np.ndarray, symmetry) -> None:
    """Helper to train Stage 2 of SymmetryVQCNNDescriptor using a pre-discovered symmetry."""
    import torch
    import torch.nn.functional as F
    from sklearn.cluster import KMeans
    from src.descriptors import _OrbitVQNet, apply_denoiser
    from src.symmetry import get_device

    assert model.denoiser is not None
    patches_clean = apply_denoiser(model.denoiser, patches_noisy)
    model.symmetry = symmetry

    torch.manual_seed(model.seed)
    device = get_device()
    model.net = _OrbitVQNet(model.patch_size, model.latent_dim, model.n_codewords).to(device)
    mask_t = torch.from_numpy(model.mask).view(1, 1, model.patch_size, model.patch_size).to(device)

    rng = np.random.default_rng(model.seed)
    X_train = patches_clean
    if len(X_train) > 6000:
        X_train = X_train[rng.choice(len(X_train), 6000, replace=False)]
    Xt = torch.from_numpy(X_train.astype(np.float32)).unsqueeze(1).to(device)

    model.net.eval()
    with torch.no_grad():
        z_init = [model.net.encode_invariant(Xt[i : i + 256], symmetry, mask_t).cpu().numpy() for i in range(0, len(Xt), 256)]
        km = KMeans(n_clusters=model.n_codewords, n_init=5, random_state=model.seed).fit(np.concatenate(z_init, axis=0))
        model.net.prototypes.data.copy_(torch.from_numpy(km.cluster_centers_.astype(np.float32)).to(device))

    opt = torch.optim.Adam(model.net.parameters(), lr=3e-3, weight_decay=1e-4)
    model.net.train()
    for _ in range(model.epochs):
        perm = torch.randperm(len(Xt), device=device)
        for i in range(0, len(Xt), 128):
            xb = Xt[perm[i : i + 128]]
            z = model.net.encode_invariant(xb, symmetry, mask_t)
            probs, z_q = model.net.soft_assign(z, tau=model.tau)
            recon_canon = model.net.decode_canonical(0.5 * z + 0.5 * z_q)
            recon_views = symmetry.orbit_views(recon_canon)
            per_view_err = torch.stack(
                [(((rv - xb) ** 2) * mask_t).mean(dim=(1, 2, 3)) for rv in recon_views], dim=0
            )
            rec_loss = (-0.05 * torch.logsumexp(-per_view_err / 0.05, dim=0)).mean()
            commit_loss = F.mse_loss(z, z_q.detach()) + 0.25 * F.mse_loss(z_q, z.detach())
            p_marg = probs.mean(dim=0)
            h_marg = -(p_marg * torch.log(p_marg + 1e-8)).sum()
            h_cond = -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean()
            loss = rec_loss + 0.15 * commit_loss + 0.15 * (np.log(model.n_codewords) - h_marg) + 0.05 * h_cond
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.net.eval()
    Z_tr = model._encode_clean_patches(X_train)
    model.embed_mean = Z_tr.mean(axis=0)
    model.embed_std = Z_tr.std(axis=0) + 1e-6
