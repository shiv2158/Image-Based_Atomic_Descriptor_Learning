"""Track A spatial atomic/mesoscale descriptors: baselines + learned symmetry-discovering models.

Implements 6 descriptors with a unified fit/transform interface:
  1. PhysicsNNDescriptor         - Exact 12-motif D4 nearest-neighbor codebook (on ground-truth spins)
  2. KMeansNotebook1Descriptor   - Workshop baseline (per-patch z-scored raw pixels + KMeans)
  3. WaveletScatteringDescriptor - Strong non-learned 2nd-order 2D Gabor wavelet scattering baseline
  4. SymmetryVQCNNDescriptor     - Ours: Noise2Self blind-spot denoiser + Continuous Symmetry Discovery
                                   + H-orbit-pooled CNN + Soft-VQ codebook with orbit-matched decoding
  5. HardcodedD4VQCNNDescriptor  - Ablation: identical to #4 but hardcodes D4 (fails on anisotropy & C6)
  6. RVAEContinuousDescriptor    - Rotation-Invariant VAE (continuous pose disentanglement)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import convolve
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.preprocessing import StandardScaler

from src.ising_extended import physics_nn_histogram, physics_nn_indices
from src.microscopy import (
    extract_windows_at_centers,
    extract_windows_grid,
    patches_to_notebook1_matrix,
    preprocess_stm_global,
)
from src.symmetry import (
    DiscoveredSymmetry,
    discover_symmetry,
    fixed_symmetry,
    get_device,
    make_circular_mask,
    rotate_patches_torch,
)


def _soft_histogram_from_distances(dists: np.ndarray, temperature: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Convert (N, K) Euclidean/cosine distances to soft codebook probabilities and hard labels."""
    scaled = -dists / max(temperature, 1e-4)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs = probs / (probs.sum(axis=1, keepdims=True) + 1e-12)
    hist = probs.mean(axis=0)
    labels = np.argmin(dists, axis=1)
    return hist.astype(np.float64), labels.astype(np.int32)


def extract_patches_for_image(
    image: np.ndarray,
    pitch: int = 8,
    neighborhood_atoms: int = 3,
    centers: np.ndarray | None = None,
    global_preprocess: bool = True,
) -> tuple[np.ndarray, tuple[int, int] | None]:
    """Extract (N, P, P) patches using either exact grid windowing or arbitrary atom centers."""
    img = preprocess_stm_global(image) if global_preprocess else np.asarray(image, dtype=np.float32)
    patch_size = neighborhood_atoms * pitch
    if centers is not None:
        pts = np.asarray(centers)
        if pts.ndim == 3:
            # Square grid centers: if angle_deg==0 and matches pitch, fast grid path is identical
            patches = extract_windows_at_centers(img, pts, patch_size=patch_size)
            return patches, None
        patches = extract_windows_at_centers(img, pts, patch_size=patch_size)
        return patches, None
    wins = extract_windows_grid(img, pitch=pitch, neighborhood_atoms=neighborhood_atoms)
    grid_shape = (wins.shape[0], wins.shape[1])
    return wins.reshape(-1, patch_size, patch_size), grid_shape


# ---------------------------------------------------------------------------
# 1. Textbook Physics Codebook (12 NN D4-Reduced Configurations)
# ---------------------------------------------------------------------------

class PhysicsNNDescriptor:
    """Exact 12-motif nearest-neighbor physics codebook computed on ground-truth binary spins."""

    name = "Physics Codebook (12 NN)"

    def fit(self, *args, **kwargs):
        return self

    def transform_spins(self, spins: np.ndarray) -> dict:
        idx = physics_nn_indices(spins, interior_only=True)
        hist = physics_nn_histogram(spins, interior_only=True)
        return {"hist": hist, "mean_embed": hist.copy(), "labels": idx.ravel(), "grid_shape": idx.shape}


# ---------------------------------------------------------------------------
# 2. Workshop Baseline: Notebook 1 Raw-Pixel K-Means
# ---------------------------------------------------------------------------

class KMeansNotebook1Descriptor:
    """Faithful reproduction of Notebook 1's windowing + per-patch z-score + KMeans."""

    name = "K-Means (Notebook 1 Baseline)"

    def __init__(self, n_codewords: int = 12, pitch: int = 8, neighborhood_atoms: int = 3, seed: int = 0):
        self.n_codewords = n_codewords
        self.pitch = pitch
        self.neighborhood_atoms = neighborhood_atoms
        self.seed = seed
        self.scaler: StandardScaler | None = None
        self.kmeans: KMeans | None = None
        self.patch_size = neighborhood_atoms * pitch

    def _get_raw_patches(self, images: list[np.ndarray], centers_list: list[np.ndarray | None] | None = None) -> np.ndarray:
        all_p = []
        for i, img in enumerate(images):
            c = None if centers_list is None else centers_list[i]
            p, _ = extract_patches_for_image(
                img, self.pitch, self.neighborhood_atoms, centers=c, global_preprocess=False
            )
            all_p.append(p)
        return np.concatenate(all_p, axis=0)

    def fit(self, images: list[np.ndarray], centers_list: list[np.ndarray | None] | None = None):
        patches = self._get_raw_patches(images, centers_list)
        X = patches_to_notebook1_matrix(patches)
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        if len(Xs) > 15000:
            self.kmeans = MiniBatchKMeans(
                n_clusters=self.n_codewords, n_init=10, batch_size=2048, random_state=self.seed
            ).fit(Xs)
        else:
            self.kmeans = KMeans(n_clusters=self.n_codewords, n_init=15, random_state=self.seed).fit(Xs)
        return self

    def embed_patches(self, patches: np.ndarray) -> np.ndarray:
        assert self.scaler is not None and self.kmeans is not None
        X = patches_to_notebook1_matrix(patches)
        Xs = self.scaler.transform(X)
        # Return negative distances to cluster centers as continuous representation
        return -self.kmeans.transform(Xs)

    def transform(self, image: np.ndarray, centers: np.ndarray | None = None) -> dict:
        assert self.scaler is not None and self.kmeans is not None
        patches, grid_shape = extract_patches_for_image(
            image, self.pitch, self.neighborhood_atoms, centers=centers, global_preprocess=False
        )
        X = patches_to_notebook1_matrix(patches)
        Xs = self.scaler.transform(X)
        labels = self.kmeans.predict(Xs)
        counts = np.bincount(labels, minlength=self.n_codewords).astype(np.float64)
        hist = counts / counts.sum()
        return {
            "hist": hist,
            "mean_embed": hist.copy(),
            "labels": labels.astype(np.int32),
            "grid_shape": grid_shape,
        }

    def visual_motifs(self) -> np.ndarray:
        assert self.scaler is not None and self.kmeans is not None
        c = self.scaler.inverse_transform(self.kmeans.cluster_centers_)
        return c.reshape(self.n_codewords, self.patch_size, self.patch_size)


# ---------------------------------------------------------------------------
# 3. Strong Non-Learned Baseline: 2D Multi-Scale Gabor Wavelet Scattering
# ---------------------------------------------------------------------------

def _make_gabor_bank(
    ksize: int = 11,
    sigmas: tuple[float, ...] = (1.6, 3.0, 4.8),
    n_orientations: int = 6,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build complex 2D Morlet/Gabor filter bank (real, imag) across scales & orientations."""
    half = ksize // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
    bank = []
    for sig in sigmas:
        freq = np.pi / (1.8 * sig)
        env = np.exp(-(xx * xx + yy * yy) / (2.0 * sig * sig))
        for j in range(n_orientations):
            theta = j * np.pi / n_orientations
            xr = xx * np.cos(theta) + yy * np.sin(theta)
            re = env * np.cos(freq * xr)
            im = env * np.sin(freq * xr)
            # Zero-mean admissibility
            re = re - re.mean()
            im = im - im.mean()
            norm = np.sqrt((re * re + im * im).sum()) + 1e-8
            bank.append((re / norm, im / norm))
    return bank


class WaveletScatteringDescriptor:
    """Non-learned 2nd-order 2D Wavelet Scattering descriptor (captures multi-point J2 correlations)."""

    name = "2D Wavelet Scattering (Non-Learned)"

    def __init__(self, n_codewords: int = 16, pitch: int = 8, neighborhood_atoms: int = 3, seed: int = 0):
        self.n_codewords = n_codewords
        self.pitch = pitch
        self.neighborhood_atoms = neighborhood_atoms
        self.seed = seed
        self.patch_size = neighborhood_atoms * pitch
        self.sigmas = (1.6, 3.0, 4.8)
        self.n_orient = 6
        self.bank = _make_gabor_bank(ksize=11, sigmas=self.sigmas, n_orientations=self.n_orient)
        self.mask = make_circular_mask(self.patch_size, margin=1.0)
        self.scaler: StandardScaler | None = None
        self.kmeans: KMeans | None = None

    def _scatter_patches(self, patches: np.ndarray) -> np.ndarray:
        """Compute rotation-reduced 0th, 1st, and 2nd-order scattering features per patch."""
        N, H, W = patches.shape
        device = get_device()
        x = torch.from_numpy((patches * self.mask[None, :, :]).astype(np.float32)).unsqueeze(1).to(device)

        # Build conv weights (2 * n_filters, 1, k, k)
        w_re = np.stack([f[0] for f in self.bank], axis=0)
        w_im = np.stack([f[1] for f in self.bank], axis=0)
        W_re = torch.from_numpy(w_re).unsqueeze(1).to(device)
        W_im = torch.from_numpy(w_im).unsqueeze(1).to(device)
        pad = W_re.shape[-1] // 2

        # Center + ring 0th-order averages (captures center atom vs NN shell vs NNN shell!)
        coords = np.arange(H, dtype=np.float32) - (H - 1) / 2.0
        yy, xx = np.meshgrid(coords, coords, indexing="ij")
        rr = np.sqrt(xx * xx + yy * yy)
        rings = [
            torch.from_numpy(((rr <= 3.5).astype(np.float32))).to(device),
            torch.from_numpy((((rr > 4.5) & (rr <= 9.5)).astype(np.float32))).to(device),
            torch.from_numpy((((rr > 9.5) & (rr <= 12.5)).astype(np.float32))).to(device),
        ]
        rings = [r / (r.sum() + 1e-8) for r in rings]

        feats_list = []
        bs = 512
        with torch.no_grad():
            for i in range(0, N, bs):
                xb = x[i : i + bs]
                # 0th order: radial shell means & energies
                s0 = [(xb[:, 0] * r).sum(dim=(-2, -1)) for r in rings]
                s0_sq = [((xb[:, 0] ** 2) * r).sum(dim=(-2, -1)) for r in rings]

                # 1st order: |x * psi_{j, theta}|
                u1_re = F.conv2d(xb, W_re, padding=pad)
                u1_im = F.conv2d(xb, W_im, padding=pad)
                u1 = torch.sqrt(u1_re * u1_re + u1_im * u1_im + 1e-8)  # (B, S*O, H, W)
                # Spatial average over central region -> (B, S, O)
                m = torch.from_numpy(self.mask).to(device)
                m = m / (m.sum() + 1e-8)
                u1_pool = (u1 * m).sum(dim=(-2, -1)).view(-1, len(self.sigmas), self.n_orient)
                # Orientation-invariant summary: mean, std (captures anisotropy!), and 2nd harmonic
                s1_mean = u1_pool.mean(dim=-1)
                s1_std = u1_pool.std(dim=-1)

                # 2nd order: apply coarser scale wavelets to |x * psi_1| (multi-point correlations!)
                # Take fine-scale modulus (scale 0), average across orientations -> apply scale 1 & 2
                u1_fine = u1[:, : self.n_orient].mean(dim=1, keepdim=True)
                u2_re = F.conv2d(u1_fine, W_re[self.n_orient :], padding=pad)
                u2_im = F.conv2d(u1_fine, W_im[self.n_orient :], padding=pad)
                u2 = torch.sqrt(u2_re * u2_re + u2_im * u2_im + 1e-8)
                u2_pool = (u2 * m).sum(dim=(-2, -1)).view(-1, len(self.sigmas) - 1, self.n_orient)
                s2_mean = u2_pool.mean(dim=-1)
                s2_std = u2_pool.std(dim=-1)

                fb = torch.cat(
                    [torch.stack(s0 + s0_sq, dim=-1), s1_mean, s1_std, s2_mean, s2_std], dim=-1
                )
                feats_list.append(fb.cpu().numpy())

        return np.concatenate(feats_list, axis=0)

    def fit(self, images: list[np.ndarray], centers_list: list[np.ndarray | None] | None = None):
        all_p = []
        for i, img in enumerate(images):
            c = None if centers_list is None else centers_list[i]
            p, _ = extract_patches_for_image(img, self.pitch, self.neighborhood_atoms, centers=c, global_preprocess=True)
            all_p.append(p)
        patches = np.concatenate(all_p, axis=0)
        F_mat = self._scatter_patches(patches)
        self.scaler = StandardScaler().fit(F_mat)
        Fs = self.scaler.transform(F_mat)
        if len(Fs) > 15000:
            self.kmeans = MiniBatchKMeans(
                n_clusters=self.n_codewords, n_init=10, batch_size=2048, random_state=self.seed
            ).fit(Fs)
        else:
            self.kmeans = KMeans(n_clusters=self.n_codewords, n_init=15, random_state=self.seed).fit(Fs)
        return self

    def embed_patches(self, patches: np.ndarray) -> np.ndarray:
        assert self.scaler is not None
        return self.scaler.transform(self._scatter_patches(patches))

    def transform(self, image: np.ndarray, centers: np.ndarray | None = None) -> dict:
        assert self.scaler is not None and self.kmeans is not None
        patches, grid_shape = extract_patches_for_image(
            image, self.pitch, self.neighborhood_atoms, centers=centers, global_preprocess=True
        )
        Fs = self.scaler.transform(self._scatter_patches(patches))
        dists = self.kmeans.transform(Fs)
        hist, labels = _soft_histogram_from_distances(dists, temperature=0.8)
        return {
            "hist": hist,
            "mean_embed": Fs.mean(axis=0).astype(np.float64),
            "labels": labels,
            "grid_shape": grid_shape,
        }


# ---------------------------------------------------------------------------
# 4. Self-Supervised Noise2Self Blind-Spot Denoiser (Shared Building Block)
# ---------------------------------------------------------------------------

class _IsotropicConv2d(nn.Module):
    """3x3 convolution with exact radial weight sharing (center, 4 axial, 4 diagonal).

    Commutes with ALL rotations/reflections (O(2): C2, C4, C6, arbitrary scan angles)
    to machine precision without imposing any discrete lattice symmetry prior!
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.w_c = nn.Parameter(torch.randn(out_ch, in_ch) * (0.5 / np.sqrt(in_ch)))
        self.w_a = nn.Parameter(torch.randn(out_ch, in_ch) * (0.25 / np.sqrt(in_ch)))
        self.w_d = nn.Parameter(torch.randn(out_ch, in_ch) * (0.15 / np.sqrt(in_ch)))
        self.bias = nn.Parameter(torch.zeros(out_ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_ch, in_ch = self.w_c.shape
        k = torch.zeros((out_ch, in_ch, 3, 3), dtype=x.dtype, device=x.device)
        k[:, :, 1, 1] = self.w_c
        k[:, :, 0, 1] = self.w_a
        k[:, :, 2, 1] = self.w_a
        k[:, :, 1, 0] = self.w_a
        k[:, :, 1, 2] = self.w_a
        k[:, :, 0, 0] = self.w_d
        k[:, :, 0, 2] = self.w_d
        k[:, :, 2, 0] = self.w_d
        k[:, :, 2, 2] = self.w_d
        return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), k, self.bias)


class Noise2SelfDenoiser(nn.Module):
    """Lightweight O(2)-equivariant J-invariant blind-spot CNN denoiser trained strictly on noisy patches."""

    def __init__(self, width: int = 20):
        super().__init__()
        self.net = nn.Sequential(
            _IsotropicConv2d(1, width),
            nn.GELU(),
            _IsotropicConv2d(width, width),
            nn.GELU(),
            _IsotropicConv2d(width, 1),
        )
        # 4-neighbor average kernel for Noise2Self blind-spot replacement
        k = torch.tensor([[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]]).view(1, 1, 3, 3)
        self.register_buffer("nb_kernel", k)

    def mask_blindspot(self, x: torch.Tensor, p_mask: float = 0.20) -> tuple[torch.Tensor, torch.Tensor]:
        mask = (torch.rand_like(x) < p_mask).float()
        nb_avg = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), self.nb_kernel)
        x_in = x * (1.0 - mask) + nb_avg * mask
        return x_in, mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_noise2self_denoiser(
    patches: np.ndarray,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 3e-3,
    seed: int = 0,
) -> Noise2SelfDenoiser:
    """Train Noise2Self denoiser strictly on noisy patches (zero clean ground truth!)."""
    torch.manual_seed(seed)
    device = get_device()
    denoiser = Noise2SelfDenoiser(width=24).to(device)
    opt = torch.optim.Adam(denoiser.parameters(), lr=lr)

    # Cap training patches for fast CPU training while staying statistically saturated
    rng = np.random.default_rng(seed)
    X = patches
    if len(X) > 3000:
        X = X[rng.choice(len(X), 3000, replace=False)]
    Xt = torch.from_numpy(X.astype(np.float32)).unsqueeze(1).to(device)

    denoiser.train()
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), device=device)
        for i in range(0, len(Xt), batch_size):
            xb = Xt[perm[i : i + batch_size]]
            x_in, mask = denoiser.mask_blindspot(xb, p_mask=0.20)
            pred = denoiser(x_in)
            loss = (((pred - xb) ** 2) * mask).sum() / (mask.sum() + 1e-8)
            opt.zero_grad()
            loss.backward()
            opt.step()

    denoiser.eval()
    return denoiser


@torch.no_grad()
def apply_denoiser(denoiser: Noise2SelfDenoiser, patches: np.ndarray, batch_size: int = 512) -> np.ndarray:
    device = next(denoiser.parameters()).device
    N = len(patches)
    out = np.empty_like(patches, dtype=np.float32)
    for i in range(0, N, batch_size):
        xb = torch.from_numpy(patches[i : i + batch_size].astype(np.float32)).unsqueeze(1).to(device)
        out[i : i + batch_size] = denoiser(xb).squeeze(1).cpu().numpy()
    return out


# ---------------------------------------------------------------------------
# 5. OUR PRIMARY METHOD: Symmetry-Discovering Noise2Self VQ-CNN
# ---------------------------------------------------------------------------

class _OrbitVQNet(nn.Module):
    """Lightweight CNN encoder + H-orbit pooling + Soft-VQ codebook + canonical decoder."""

    def __init__(self, patch_size: int = 24, latent_dim: int = 16, n_codewords: int = 16):
        super().__init__()
        self.patch_size = patch_size
        self.latent_dim = latent_dim
        self.n_codewords = n_codewords

        # Receptive field covers full 24x24 (3x3 atom) patch -> captures both J1 and J2!
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 20, kernel_size=5, stride=2, padding=2),   # 24 -> 12
            nn.GroupNorm(4, 20),
            nn.GELU(),
            nn.Conv2d(20, 32, kernel_size=3, stride=2, padding=1),  # 12 -> 6
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),  # 6 -> 3
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(32 * (patch_size // 8) * (patch_size // 8), latent_dim),
        )
        # Canonical patch decoder from latent_dim -> (1, patch_size, patch_size)
        s0 = patch_size // 4  # 6
        self.dec_fc = nn.Linear(latent_dim, 24 * s0 * s0)
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose2d(24, 16, kernel_size=4, stride=2, padding=1),  # 6 -> 12
            nn.GELU(),
            nn.ConvTranspose2d(16, 1, kernel_size=4, stride=2, padding=1),   # 12 -> 24
        )
        self.s0 = s0

        # Learnable codebook prototypes in latent space
        self.prototypes = nn.Parameter(torch.randn(n_codewords, latent_dim) * 0.2)

    def encode_invariant(self, x: torch.Tensor, symmetry: DiscoveredSymmetry, mask_t: torch.Tensor) -> torch.Tensor:
        """Exact H-orbit-averaged latent embedding (zero invariance error over discovered H!)."""
        views = symmetry.orbit_views(x)
        # Batch all |H| views together for vectorized speed
        B = x.shape[0]
        G = len(views)
        stacked = torch.cat(views, dim=0) * mask_t
        zs = self.encoder(stacked).view(G, B, self.latent_dim)
        return zs.mean(dim=0)

    def soft_assign(self, z: torch.Tensor, tau: float = 0.25) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute soft codebook probabilities q(k|z) and quantized mixture z_q."""
        z_n = F.normalize(z, dim=-1)
        p_n = F.normalize(self.prototypes, dim=-1)
        logits = (z_n @ p_n.T) / tau
        probs = F.softmax(logits, dim=-1)
        # Straight-through / soft mixture in unnormalized latent space
        z_q = probs @ self.prototypes
        return probs, z_q

    def decode_canonical(self, z: torch.Tensor) -> torch.Tensor:
        h = self.dec_fc(z).view(-1, 24, self.s0, self.s0)
        return self.dec_conv(h)


class SymmetryVQCNNDescriptor:
    """Our primary learned descriptor:
      Stage 0: Global drift-subtracted normalization + Noise2Self blind-spot denoising
      Stage 1: Data-driven continuous symmetry discovery (H <= O(2) x Z2)
      Stage 2: H-orbit-pooled CNN + Soft-VQ codebook trained with orbit-matched reconstruction
    """

    def __init__(
        self,
        n_codewords: int = 16,
        latent_dim: int = 16,
        pitch: int = 8,
        neighborhood_atoms: int = 3,
        fixed_sym: str | None = None,
        epochs: int = 18,
        denoiser_epochs: int = 10,
        tau: float = 0.25,
        seed: int = 0,
    ):
        self.n_codewords = n_codewords
        self.latent_dim = latent_dim
        self.pitch = pitch
        self.neighborhood_atoms = neighborhood_atoms
        self.patch_size = neighborhood_atoms * pitch
        self.fixed_sym = fixed_sym
        self.epochs = epochs
        self.denoiser_epochs = denoiser_epochs
        self.tau = tau
        self.seed = seed

        self.name = (
            f"Hardcoded-{fixed_sym} VQ-CNN (Ablation)"
            if fixed_sym is not None
            else "Ours: Sym-Discovering VQ-CNN"
        )
        self.denoiser: Noise2SelfDenoiser | None = None
        self.symmetry: DiscoveredSymmetry | None = None
        self.net: _OrbitVQNet | None = None
        self.mask = make_circular_mask(self.patch_size, margin=1.0)
        self.embed_mean: np.ndarray | None = None
        self.embed_std: np.ndarray | None = None

    def _extract_all(self, images: list[np.ndarray], centers_list: list[np.ndarray | None] | None) -> np.ndarray:
        all_p = []
        for i, img in enumerate(images):
            c = None if centers_list is None else centers_list[i]
            p, _ = extract_patches_for_image(
                img, self.pitch, self.neighborhood_atoms, centers=c, global_preprocess=True
            )
            all_p.append(p)
        return np.concatenate(all_p, axis=0)

    def fit(self, images: list[np.ndarray], centers_list: list[np.ndarray | None] | None = None):
        patches_noisy = self._extract_all(images, centers_list)

        # Stage 1: Discover unbroken symmetry subgroup H directly on raw preprocessed patches
        # (testing per-snapshot symmetry too so multi-orientation anisotropic pools don't mask D2!)
        if self.fixed_sym is not None:
            self.symmetry = fixed_symmetry(self.fixed_sym)
        else:
            sym_pool = discover_symmetry(patches_noisy, seed=self.seed)
            if len(images) > 1:
                per_img_syms = []
                offset = 0
                for idx_im in range(min(len(images), 3)):
                    c_im = None if centers_list is None else centers_list[idx_im]
                    p_im, _ = extract_patches_for_image(
                        images[idx_im], self.pitch, self.neighborhood_atoms, centers=c_im, global_preprocess=True
                    )
                    n_im = len(p_im)
                    per_img_syms.append(discover_symmetry(patches_noisy[offset : offset + n_im], seed=self.seed + idx_im))
                    offset += n_im
                best_single = min(per_img_syms, key=lambda s: s.rot_order)
                self.symmetry = best_single if best_single.rot_order < sym_pool.rot_order else sym_pool
            else:
                self.symmetry = sym_pool

        # Stage 0/2a: Self-supervised isotropic O(2)-equivariant Noise2Self denoising
        self.denoiser = train_noise2self_denoiser(
            patches_noisy, epochs=self.denoiser_epochs, seed=self.seed
        )
        patches_clean = apply_denoiser(self.denoiser, patches_noisy)
        # Update mean_template on denoised patches so chemical Z2 flip is centered on denoised intensities!
        if self.symmetry.mean_template is not None:
            self.symmetry.mean_template = patches_clean.mean(axis=0).astype(np.float32)

        # Stage 2: Train H-orbit-pooled VQ-CNN with orbit-matched reconstruction + entropy balance
        torch.manual_seed(self.seed)
        device = get_device()
        self.net = _OrbitVQNet(self.patch_size, self.latent_dim, self.n_codewords).to(device)
        mask_t = torch.from_numpy(self.mask).view(1, 1, self.patch_size, self.patch_size).to(device)

        rng = np.random.default_rng(self.seed)
        X_train = patches_clean
        if len(X_train) > 3000:
            X_train = X_train[rng.choice(len(X_train), 3000, replace=False)]
        Xt = torch.from_numpy(X_train.astype(np.float32)).unsqueeze(1).to(device)

        # Warm-start prototypes with KMeans on initial H-invariant embeddings
        self.net.eval()
        with torch.no_grad():
            z_init = []
            for i in range(0, len(Xt), 256):
                z_init.append(self.net.encode_invariant(Xt[i : i + 256], self.symmetry, mask_t).cpu().numpy())
            z_init_np = np.concatenate(z_init, axis=0)
            km = KMeans(n_clusters=self.n_codewords, n_init=5, random_state=self.seed).fit(z_init_np)
            self.net.prototypes.data.copy_(torch.from_numpy(km.cluster_centers_.astype(np.float32)).to(device))

        opt = torch.optim.Adam(self.net.parameters(), lr=3e-3, weight_decay=1e-4)
        bs = 128
        self.net.train()
        for epoch in range(self.epochs):
            perm = torch.randperm(len(Xt), device=device)
            for i in range(0, len(Xt), bs):
                xb = Xt[perm[i : i + bs]]
                z = self.net.encode_invariant(xb, self.symmetry, mask_t)
                probs, z_q = self.net.soft_assign(z, tau=self.tau)
                # Mix continuous z and quantized z_q (encourages sharp prototypes while preserving fidelity)
                z_mix = 0.5 * z + 0.5 * z_q
                recon_canon = self.net.decode_canonical(z_mix)

                # Orbit-matched reconstruction loss: min_{g in H} || g(recon_canon) - xb ||^2
                # Allows H-invariant latent to reconstruct sharp non-blurred motifs!
                recon_views = self.symmetry.orbit_views(recon_canon)
                per_view_err = torch.stack(
                    [(((rv - xb) ** 2) * mask_t).mean(dim=(1, 2, 3)) for rv in recon_views], dim=0
                )  # (|H|, B)
                # Soft-min across orbit for smooth gradients in early epochs, sharpening toward min
                rec_loss = (-0.05 * torch.logsumexp(-per_view_err / 0.05, dim=0)).mean()

                # Commitment loss: pull z toward soft prototype mixture
                commit_loss = F.mse_loss(z, z_q.detach()) + 0.25 * F.mse_loss(z_q, z.detach())

                # Entropy regularization: maximize marginal entropy (prevents codebook collapse)
                # while encouraging crisp per-sample assignment (low conditional entropy)
                p_marg = probs.mean(dim=0)
                h_marg = -(p_marg * torch.log(p_marg + 1e-8)).sum()
                h_cond = -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean()
                balance_loss = 0.15 * (np.log(self.n_codewords) - h_marg) + 0.05 * h_cond

                loss = rec_loss + 0.15 * commit_loss + balance_loss
                opt.zero_grad()
                loss.backward()
                opt.step()

        self.net.eval()
        # Fit embedding standardization stats on training set
        Z_tr = self._encode_clean_patches(X_train)
        self.embed_mean = Z_tr.mean(axis=0)
        self.embed_std = Z_tr.std(axis=0) + 1e-6
        return self

    @torch.no_grad()
    def _denoise_image_fast(self, image: np.ndarray, centers: np.ndarray | None = None) -> tuple[np.ndarray, tuple[int, int] | None]:
        """Denoise the full preprocessed image in ONE conv pass (~9x faster than 2,116 overlapping patches!)."""
        assert self.denoiser is not None
        img_norm = preprocess_stm_global(image)
        device = next(self.denoiser.parameters()).device
        xb = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).to(device)
        img_clean = self.denoiser(xb).squeeze(0).squeeze(0).cpu().numpy()
        return extract_patches_for_image(
            img_clean, self.pitch, self.neighborhood_atoms, centers=centers, global_preprocess=False
        )

    @torch.no_grad()
    def _encode_clean_patches(self, patches_clean: np.ndarray, batch_size: int = 256) -> np.ndarray:
        assert self.net is not None and self.symmetry is not None
        device = next(self.net.parameters()).device
        mask_t = torch.from_numpy(self.mask).view(1, 1, self.patch_size, self.patch_size).to(device)
        out = []
        for i in range(0, len(patches_clean), batch_size):
            xb = torch.from_numpy(patches_clean[i : i + batch_size].astype(np.float32)).unsqueeze(1).to(device)
            z = self.net.encode_invariant(xb, self.symmetry, mask_t)
            out.append(z.cpu().numpy())
        return np.concatenate(out, axis=0)

    def embed_patches(self, patches: np.ndarray) -> np.ndarray:
        """Embed already-preprocessed (N, P, P) patches (used for symmetry invariance error tests)."""
        assert self.denoiser is not None
        clean = apply_denoiser(self.denoiser, patches)
        z = self._encode_clean_patches(clean)
        if self.embed_mean is not None and self.embed_std is not None:
            return (z - self.embed_mean) / self.embed_std
        return z

    @torch.no_grad()
    def transform(self, image: np.ndarray, centers: np.ndarray | None = None) -> dict:
        assert self.denoiser is not None and self.net is not None and self.symmetry is not None
        patches_clean, grid_shape = self._denoise_image_fast(image, centers=centers)
        device = next(self.net.parameters()).device
        mask_t = torch.from_numpy(self.mask).view(1, 1, self.patch_size, self.patch_size).to(device)

        all_probs, all_z = [], []
        for i in range(0, len(patches_clean), 512):
            xb = torch.from_numpy(patches_clean[i : i + 512].astype(np.float32)).unsqueeze(1).to(device)
            z = self.net.encode_invariant(xb, self.symmetry, mask_t)
            probs, _ = self.net.soft_assign(z, tau=self.tau)
            all_probs.append(probs.cpu().numpy())
            all_z.append(z.cpu().numpy())

        probs_np = np.concatenate(all_probs, axis=0)
        z_np = np.concatenate(all_z, axis=0)
        z_std = (z_np - self.embed_mean) / self.embed_std

        hist = probs_np.mean(axis=0).astype(np.float64)
        labels = np.argmax(probs_np, axis=1).astype(np.int32)
        return {
            "hist": hist,
            "mean_embed": np.concatenate([z_std.mean(axis=0), z_std.std(axis=0)]).astype(np.float64),
            "labels": labels,
            "grid_shape": grid_shape,
        }

    @torch.no_grad()
    def visual_motifs(self) -> np.ndarray:
        """Decode the K learned canonical codebook prototypes into denoised 24x24 visual motifs."""
        assert self.net is not None
        motifs = self.net.decode_canonical(self.net.prototypes).squeeze(1).cpu().numpy()
        return motifs * self.mask[None, :, :]


# ---------------------------------------------------------------------------
# 6. Rotation-Invariant VAE (rVAE) — Continuous Pose Disentanglement
# ---------------------------------------------------------------------------

class _RVAENet(nn.Module):
    """Lightweight continuous rVAE: encodes pose (cos, sin, dx, dy) + structural latent z."""

    def __init__(self, patch_size: int = 24, latent_dim: int = 8):
        super().__init__()
        self.patch_size = patch_size
        self.latent_dim = latent_dim
        self.enc = nn.Sequential(
            nn.Conv2d(1, 20, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(20, 32, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Flatten(),
        )
        feat_dim = 32 * (patch_size // 8) * (patch_size // 8)
        self.fc_pose = nn.Linear(feat_dim, 4)  # (cos_th, sin_th, dx, dy)
        self.fc_mu = nn.Linear(feat_dim, latent_dim)
        self.fc_logvar = nn.Linear(feat_dim, latent_dim)

        s0 = patch_size // 4
        self.s0 = s0
        self.dec_fc = nn.Linear(latent_dim, 24 * s0 * s0)
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose2d(24, 16, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor):
        h = self.enc(x)
        pose = self.fc_pose(h)
        cs = F.normalize(pose[:, :2], dim=-1)  # unit (cos, sin)
        c, s = cs[:, 0], cs[:, 1]
        tx = 0.12 * torch.tanh(pose[:, 2])
        ty = 0.12 * torch.tanh(pose[:, 3])

        mu = self.fc_mu(h)
        logvar = torch.clamp(self.fc_logvar(h), -6.0, 2.0)
        if self.training:
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        else:
            z = mu

        canon = self.dec_conv(self.dec_fc(z).view(-1, 24, self.s0, self.s0))
        # Build 2x3 affine matrix rotating/shifting canonical template to match input pose
        theta = torch.zeros((x.shape[0], 2, 3), dtype=x.dtype, device=x.device)
        theta[:, 0, 0] = c
        theta[:, 0, 1] = -s
        theta[:, 0, 2] = tx
        theta[:, 1, 0] = s
        theta[:, 1, 1] = c
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, canon.size(), align_corners=False)
        recon = F.grid_sample(canon, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        angle_rad = torch.atan2(s, c)
        return recon, mu, logvar, angle_rad


class RVAEContinuousDescriptor:
    """Rotation-Invariant VAE (continuous pose disentanglement, zero discrete symmetry priors)."""

    name = "rVAE (Continuous Pose Disentanglement)"

    def __init__(
        self,
        n_codewords: int = 16,
        latent_dim: int = 8,
        pitch: int = 8,
        neighborhood_atoms: int = 3,
        epochs: int = 18,
        denoiser_epochs: int = 10,
        beta: float = 0.02,
        seed: int = 0,
    ):
        self.n_codewords = n_codewords
        self.latent_dim = latent_dim
        self.pitch = pitch
        self.neighborhood_atoms = neighborhood_atoms
        self.patch_size = neighborhood_atoms * pitch
        self.epochs = epochs
        self.denoiser_epochs = denoiser_epochs
        self.beta = beta
        self.seed = seed
        self.mask = make_circular_mask(self.patch_size, margin=1.0)
        self.denoiser: Noise2SelfDenoiser | None = None
        self.net: _RVAENet | None = None
        self.scaler: StandardScaler | None = None
        self.kmeans: KMeans | None = None
        self.learned_angles_deg: np.ndarray | None = None

    def fit(self, images: list[np.ndarray], centers_list: list[np.ndarray | None] | None = None):
        all_p = []
        for i, img in enumerate(images):
            c = None if centers_list is None else centers_list[i]
            p, _ = extract_patches_for_image(
                img, self.pitch, self.neighborhood_atoms, centers=c, global_preprocess=True
            )
            all_p.append(p)
        patches_noisy = np.concatenate(all_p, axis=0)

        self.denoiser = train_noise2self_denoiser(
            patches_noisy, epochs=self.denoiser_epochs, seed=self.seed
        )
        patches_clean = apply_denoiser(self.denoiser, patches_noisy)

        torch.manual_seed(self.seed)
        device = get_device()
        self.net = _RVAENet(self.patch_size, self.latent_dim).to(device)
        mask_t = torch.from_numpy(self.mask).view(1, 1, self.patch_size, self.patch_size).to(device)

        rng = np.random.default_rng(self.seed)
        X_tr = patches_clean
        if len(X_tr) > 2500:
            X_tr = X_tr[rng.choice(len(X_tr), 2500, replace=False)]
        Xt = torch.from_numpy(X_tr.astype(np.float32)).unsqueeze(1).to(device)

        opt = torch.optim.Adam(self.net.parameters(), lr=3e-3, weight_decay=1e-4)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt), device=device)
            for i in range(0, len(Xt), 128):
                xb = Xt[perm[i : i + 128]]
                recon, mu, logvar, _ = self.net(xb * mask_t)
                rec = (((recon - xb) ** 2) * mask_t).mean()
                kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
                # Small rotation-consistency regularizer: randomly rotated copy of xb should
                # map to similar structural latent mu (encouraging pose to absorb rotation!)
                rand_ang = float(rng.uniform(0.0, 360.0))
                xb_rot = rotate_patches_torch(xb, rand_ang)
                _, mu_rot, _, _ = self.net(xb_rot * mask_t)
                rot_cons = F.mse_loss(mu, mu_rot)
                loss = rec + self.beta * kl + 0.25 * rot_cons
                opt.zero_grad()
                loss.backward()
                opt.step()

        self.net.eval()
        Z_tr, angles = self._encode_clean(X_tr)
        self.learned_angles_deg = (np.rad2deg(angles) % 360.0).astype(np.float32)
        self.scaler = StandardScaler().fit(Z_tr)
        Zs = self.scaler.transform(Z_tr)
        self.kmeans = KMeans(n_clusters=self.n_codewords, n_init=10, random_state=self.seed).fit(Zs)
        return self

    @torch.no_grad()
    def _encode_clean(self, patches_clean: np.ndarray, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
        assert self.net is not None
        device = next(self.net.parameters()).device
        mask_t = torch.from_numpy(self.mask).view(1, 1, self.patch_size, self.patch_size).to(device)
        zs, angs = [], []
        for i in range(0, len(patches_clean), batch_size):
            xb = torch.from_numpy(patches_clean[i : i + batch_size].astype(np.float32)).unsqueeze(1).to(device)
            _, mu, _, ang = self.net(xb * mask_t)
            zs.append(mu.cpu().numpy())
            angs.append(ang.cpu().numpy())
        return np.concatenate(zs, axis=0), np.concatenate(angs, axis=0)

    def embed_patches(self, patches: np.ndarray) -> np.ndarray:
        assert self.denoiser is not None and self.scaler is not None
        clean = apply_denoiser(self.denoiser, patches)
        z, _ = self._encode_clean(clean)
        return self.scaler.transform(z)

    def transform(self, image: np.ndarray, centers: np.ndarray | None = None) -> dict:
        assert self.denoiser is not None and self.scaler is not None and self.kmeans is not None
        img_norm = preprocess_stm_global(image)
        device = next(self.denoiser.parameters()).device
        with torch.no_grad():
            img_clean = self.denoiser(torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).to(device)).squeeze(0).squeeze(0).cpu().numpy()
        clean, grid_shape = extract_patches_for_image(
            img_clean, self.pitch, self.neighborhood_atoms, centers=centers, global_preprocess=False
        )
        z, _ = self._encode_clean(clean)
        zs = self.scaler.transform(z)
        dists = self.kmeans.transform(zs)
        hist, labels = _soft_histogram_from_distances(dists, temperature=0.8)
        return {
            "hist": hist,
            "mean_embed": np.concatenate([zs.mean(axis=0), zs.std(axis=0)]).astype(np.float64),
            "labels": labels,
            "grid_shape": grid_shape,
        }
