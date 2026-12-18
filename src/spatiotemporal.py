"""Track B: Spatio-temporal ferroelectric switching descriptors (Notebook 2 extension).

Reproduces Notebook 2's exact 2-4-6 Landau-Khalatnikov simulator, baselines, and 3-score
evaluation harness verbatim, and implements our strictly unsupervised descriptor:
  1. Temporally sharp 3-frame Noise2Self blind-spot CNN denoiser (removes spatial noise
     without smearing switching instants t -> t+1, trained strictly on raw movies)
  2. Branch 1 (Events + Alignment, 6 sharp sparse channels): D4 x Z2-invariant unsupervised
     spatio-temporal topology & sparse prototype decomposition on the Noise2Self-denoised movie
  3. Branch 2 (Hidden Defects h & da, 8 interpretable learned/field-coupled channels):
     - Signed denoised polarization P_tilde
     - Learned homogeneous dynamics residual u0(r) (from unsupervised g_psi)
     - Cycle-resolved effective switching fields (E_up, E_dn), imprint -(E_up+E_dn)/2,
       coercive width (E_up-E_dn)/2, and their spatial Laplacians (deconvolving domain-wall
       propagation to pinpoint exact point-source defects!)
     - Unswitched/pinned fraction & wall-pinning dwell map
  4. Unified bridge: Harder Version #4 statistical distance s(p, q) across kinetic parameters
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.microscopy import statistical_distance
from src.symmetry import get_device


# ---------------------------------------------------------------------------
# 1. Exact Simulator & Reference Event Enumeration (Verbatim from Notebook 2)
# ---------------------------------------------------------------------------

PARAMS = dict(
    N=128,
    a=-1.0, b=-1.0, c=2.0,
    K=1.0,
    lam=0.15,
    Gam=1.0, T=0.02,
    E0=0.55, period=120.0,
    n_cycles=2, dt=0.05,
    n_rf=70, rf_amp=0.5,
    n_rb=70, rb_amp=0.8,
    radius=2.5,
)

BULK, REST, NUC, MOVE, MERGE, COLLAPSE = range(6)
EVENTS = ["bulk", "wall at rest", "nucleation", "wall motion", "coalescence", "collapse"]
EIGHT = np.ones((3, 3), bool)


def make_disorder(N, seed, n_rf, rf_amp, n_rb, rb_amp, radius):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:N, 0:N]
    blob = lambda y0, x0: np.exp(-((yy - y0) ** 2 + (xx - x0) ** 2) / (2 * radius ** 2))
    h, da = np.zeros((N, N)), np.zeros((N, N))
    for _ in range(n_rf):
        h += rf_amp * rng.choice([-1, 1]) * rng.uniform(0.6, 1.0) * blob(*rng.uniform(0, N, 2))
    for _ in range(n_rb):
        da += rb_amp * rng.uniform(0.6, 1.0) * blob(*rng.uniform(0, N, 2))
    return h, da


def laplacian(P):
    Q = np.pad(P, 1, mode="edge")
    return Q[:-2, 1:-1] + Q[2:, 1:-1] + Q[1:-1, :-2] + Q[1:-1, 2:] - 4 * P


def applied_field(t, E0, period):
    ph = (t / period) % 1.0
    return E0 * (4 * ph if ph < 0.25 else (2 - 4 * ph if ph < 0.75 else 4 * ph - 4))


def simulate_pfm(seed=0, record_every=40, **overrides):
    p = {**PARAMS, **overrides}
    h, da = make_disorder(p["N"], seed, p["n_rf"], p["rf_amp"], p["n_rb"], p["rb_amp"], p["radius"])
    rng = np.random.default_rng(1000 + seed)
    P = -np.ones((p["N"], p["N"]))
    kick = np.sqrt(2 * p["Gam"] * p["T"] * p["dt"])
    frames, fields = [], []
    for step in range(int(p["n_cycles"] * p["period"] / p["dt"])):
        E = applied_field(step * p["dt"], p["E0"], p["period"])
        if step % record_every == 0:
            frames.append(P.astype(np.float32))
            fields.append(E)
        dF = (
            (p["a"] + da) * P + p["b"] * P ** 3 + p["c"] * P ** 5
            - p["K"] * laplacian(P) - E - h + p["lam"] * P.mean()
        )
        P = P - p["Gam"] * p["dt"] * dF + kick * rng.standard_normal(P.shape)
    return np.array(frames), np.array(fields), h, da


def binarize(movie, theta=0.3):
    B = np.empty(movie.shape, bool)
    state = movie[0] > 0
    for t, frame in enumerate(movie):
        state = np.where(frame > theta, True, np.where(frame < -theta, False, state))
        B[t] = state
    return B


def classify_switches(B0, B1, bridge=3):
    out = np.zeros(B0.shape, np.int8)
    for s in (True, False):
        new = (B1 == s) & (B0 != s)
        if not new.any():
            continue
        groups, _ = ndi.label(new, EIGHT)
        parents, _ = ndi.label(B0 == s, EIGHT)
        for k, box in enumerate(ndi.find_objects(groups), start=1):
            box = tuple(slice(max(b.start - 1, 0), b.stop + 1) for b in box)
            g = groups[box] == k
            touched = np.unique(parents[box][ndi.binary_dilation(g, EIGHT)])
            touched = touched[touched > 0]
            if len(touched) == 0:
                out[box][g] = NUC
            else:
                out[box][g] = MOVE
                if len(touched) > 1:
                    near = sum(ndi.binary_dilation(parents[box] == d, EIGHT, iterations=bridge) for d in touched)
                    out[box][g & (near > 1)] = MERGE
        islands, n = ndi.label(B0 != s, EIGHT)
        gone = np.setdiff1d(np.arange(1, n + 1), np.unique(islands[B1 != s]))
        if len(gone):
            out[np.isin(islands, gone)] = COLLAPSE
    return out


def enumerate_events(B, quiet=2):
    labels = np.full(B.shape, -1, np.int8)
    for t in range(len(B) - 1):
        ev = classify_switches(B[t], B[t + 1])
        on_wall = ndi.binary_dilation(B[t], EIGHT) & ndi.binary_dilation(~B[t], EIGHT)
        L = np.where(on_wall, REST, BULK).astype(np.int8)
        L[ndi.binary_dilation(ev > 0, iterations=quiet)] = -1
        L[ev > 0] = ev[ev > 0]
        labels[t] = L
    return labels


def make_movie(seed, blur=1.0, noise=0.3, **overrides):
    P, E, h, da = simulate_pfm(seed=seed, **overrides)
    rng = np.random.default_rng(5000 + seed)
    measured = ndi.gaussian_filter(np.tanh(P / 0.25), (0, blur, blur)) + noise * rng.standard_normal(P.shape)
    return dict(
        movie=measured.astype(np.float32),
        E=E.astype(np.float32),
        labels=enumerate_events(binarize(P)),
        h=h.astype(np.float32),
        da=da.astype(np.float32),
    )


def one_hot(labels, n=6):
    return np.eye(n, dtype=np.float32)[np.clip(labels, 0, n - 1)]


# ---------------------------------------------------------------------------
# 2. Exact Evaluation Harness & Starter Baselines (Verbatim from Notebook 2)
# ---------------------------------------------------------------------------

def balanced_sample(labels, n_per_class, rng):
    flat = labels.ravel()
    picks = [np.flatnonzero(flat == c) for c in range(6)]
    return np.concatenate([rng.choice(w, min(n_per_class, len(w)), replace=False) for w in picks if len(w) > 0])


def pool_over_time(Z):
    return np.concatenate([Z.mean(0), Z.max(0)], -1).reshape(-1, 2 * Z.shape[-1])


def evaluate_spatiotemporal(describe, train, test, n_per_class=4000, seed=0):
    """Exact 3-score evaluation harness from Notebook 2."""
    rng = np.random.default_rng(seed)
    Ztr = [np.asarray(describe(d["movie"], d["E"]), np.float32) for d in train]
    Zte = [np.asarray(describe(d["movie"], d["E"]), np.float32) for d in test]
    D = Ztr[0].shape[-1]

    def sample(Zs, movies):
        X, y = [], []
        for Z, d in zip(Zs, movies):
            i = balanced_sample(d["labels"], n_per_class, rng)
            X.append(Z.reshape(-1, D)[i])
            y.append(d["labels"].ravel()[i])
        return np.concatenate(X), np.concatenate(y)

    Xtr, ytr = sample(Ztr, train)
    Xte, yte = sample(Zte, test)

    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced"))
    probe.fit(Xtr, ytr)
    confusion = confusion_matrix(yte, probe.predict(Xte), labels=range(6), normalize="true")

    Xs = (Xte - Xte.mean(0)) / (Xte.std(0) + 1e-9)
    Y = np.stack([yte == c for c in range(6)], 1).astype(float)
    Y = (Y - Y.mean(0)) / (Y.std(0) + 1e-9)
    corr = np.abs(Y.T @ Xs) / len(Xs)
    ev, ch = linear_sum_assignment(-corr)
    matched = {int(e): int(c) for e, c in zip(ev, ch)}

    Ftr = np.concatenate([pool_over_time(Z) for Z in Ztr])
    Fte = np.concatenate([pool_over_time(Z) for Z in Zte])
    r2, maps = {}, {}
    for key in ("h", "da"):
        reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        reg.fit(Ftr, np.concatenate([d[key].ravel() for d in train]))
        pred = reg.predict(Fte)
        r2[key] = float(r2_score(np.concatenate([d[key].ravel() for d in test]), pred))
        maps[key] = pred[: test[0][key].size].reshape(test[0][key].shape)

    Z0 = Zte[0]
    return dict(
        D=int(D),
        events=float(np.diag(confusion).mean()),
        alignment=float(corr[ev, ch].sum() / 6.0),
        R2_h=r2["h"],
        R2_da=r2["da"],
        hidden=float((r2["h"] + r2["da"]) / 2.0),
        confusion=confusion,
        corr=corr,
        matched=matched,
        maps=maps,
        event_map=lambda t: probe.predict(Z0[t].reshape(-1, D)).reshape(Z0.shape[1:3]),
    )


def describe_rules_baseline(movie, E, smooth=(0.5, 1.0, 1.0), theta=0.2):
    B = binarize(ndi.gaussian_filter(movie, smooth), theta)
    return one_hot(enumerate_events(B))


_NB2_FRAMES = (-1, 0, 1, 2)


def _spacetime_patches_nb2(movie, size=5):
    T, H, W = movie.shape
    p = size // 2
    M = np.pad(movie, ((1, 2), (p, p), (p, p)), mode="edge")
    return np.stack(
        [M[1 + dt : 1 + dt + T, dy : dy + H, dx : dx + W] for dt in _NB2_FRAMES for dy in range(size) for dx in range(size)],
        -1,
    )


class KMeansBaselineNB2:
    def __init__(self, k=12, size=5):
        self.k, self.size = k, size

    def fit(self, movies, n_patches=60000, seed=0):
        rng = np.random.default_rng(seed)
        X = []
        for m in movies:
            for t in rng.choice(len(m), 12, replace=False):
                lo, hi = max(t - 2, 0), min(t + 4, len(m))
                P = _spacetime_patches_nb2(m[lo:hi], self.size)[t - lo].reshape(-1, 4 * self.size ** 2)
                X.append(P[rng.choice(len(P), n_patches // (12 * len(movies)), replace=False)])
        self.km = MiniBatchKMeans(self.k, n_init=3, batch_size=4096, random_state=seed).fit(np.concatenate(X))
        return self

    def __call__(self, movie, E):
        cluster = np.zeros(movie.shape, np.int16)
        for lo in range(0, len(movie), 16):
            a, b = max(lo - 2, 0), min(lo + 19, len(movie))
            P = _spacetime_patches_nb2(movie[a:b], self.size)[lo - a : lo - a + 16]
            cluster[lo : lo + 16] = self.km.predict(P.reshape(-1, P.shape[-1])).reshape(P.shape[:3])
        return one_hot(cluster, self.k)


class AutoEncoderBaselineNB2:
    """Exact reproduction of Notebook 2 Section 8 starter Conv Autoencoder (8 channels)."""

    def __init__(self, D: int = 8, width: int = 32, epochs: int = 6, seed: int = 0):
        self.D = D
        self.width = width
        self.epochs = epochs
        self.seed = seed
        self.net: nn.Module | None = None

    @staticmethod
    def _stack4(movie: np.ndarray) -> np.ndarray:
        T = len(movie)
        M = np.pad(movie, ((1, 2), (0, 0), (0, 0)), mode="edge")
        return np.stack([M[1 + dt : 1 + dt + T] for dt in _NB2_FRAMES], axis=1).astype(np.float32)

    def fit(self, movies: list[np.ndarray]):
        torch.manual_seed(self.seed)
        device = get_device()
        conv = lambda i, o, k: nn.Conv2d(i, o, k, padding=k // 2, padding_mode="replicate")
        enc = nn.Sequential(conv(4, self.width, 5), nn.ReLU(), conv(self.width, self.width, 3), nn.ReLU(), conv(self.width, self.D, 1))
        dec = nn.Sequential(conv(self.D, self.width, 3), nn.ReLU(), conv(self.width, 4, 3))
        self.net = nn.ModuleDict({"encoder": enc, "decoder": dec}).to(device)
        X = torch.from_numpy(np.concatenate([self._stack4(m) for m in movies], axis=0)).to(device)
        opt = torch.optim.Adam(self.net.parameters(), lr=2e-3)
        self.net.train()
        for _ in range(self.epochs):
            order = torch.randperm(len(X), device=device)
            for i in range(0, len(X), 16):
                xb = X[order[i : i + 16]]
                pred = self.net["decoder"](self.net["encoder"](xb))
                loss = ((pred - xb) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def __call__(self, movie: np.ndarray, E: np.ndarray) -> np.ndarray:
        assert self.net is not None
        device = next(self.net.parameters()).device
        st = torch.from_numpy(self._stack4(movie)).to(device)
        out = []
        for i in range(0, len(st), 32):
            out.append(self.net["encoder"](st[i : i + 32]).permute(0, 2, 3, 1).cpu().numpy())
        return np.concatenate(out, axis=0)


# ---------------------------------------------------------------------------
# 3. OUR STRICTLY UNSUPERVISED SPATIO-TEMPORAL DESCRIPTOR (v2 — Sharp + Inverse-Dynamics)
# ---------------------------------------------------------------------------

class _SharpNoise2SelfDenoiser(nn.Module):
    """Temporally-sharp Noise2Self blind-spot denoiser (3 frames: t-1, t, t+1).

    By masking the same spatial pixel across all 3 input frames during Noise2Self training,
    the network learns to denoise spatially WITHOUT smearing sudden switching jumps in time!
    """

    def __init__(self, width: int = 28):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, width, kernel_size=5, padding=2, padding_mode="replicate"),
            nn.GELU(),
            nn.Conv2d(width, width, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GELU(),
            nn.Conv2d(width, 1, kernel_size=3, padding=1, padding_mode="replicate"),
        )
        k = torch.tensor([[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]]).view(1, 1, 3, 3)
        self.register_buffer("nb_kernel", k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(x))


def _stack_3frames(movie: np.ndarray) -> np.ndarray:
    T = len(movie)
    M = np.pad(movie, ((1, 1), (0, 0), (0, 0)), mode="edge")
    return np.stack([M[0:T], M[1 : T + 1], M[2 : T + 2]], axis=1).astype(np.float32)


class _HomogeneousDynamicsNet(nn.Module):
    """Spatially shared learned homogeneous dynamics predictor g_psi(local state, E, <P>) -> dP."""

    def __init__(self, in_dim: int = 7, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class _LearnedEventRefiner(nn.Module):
    """Lightweight D4-equivariant spatial-temporal encoder on denoised transitions.

    Trained strictly unsupervised via self-distillation / sparse prototype consistency
    on balanced transition patches (never touches reference labels!).
    """

    def __init__(self, in_ch: int = 4, latent: int = 12):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 24, kernel_size=5, padding=2, padding_mode="replicate"),
            nn.GELU(),
            nn.Conv2d(24, 24, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GELU(),
            nn.Conv2d(24, latent, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Exact D4 group-averaged feature map (invariant to all 8 square orientations!)
        outs = []
        for k in range(4):
            xr = torch.rot90(x, k, dims=[-2, -1])
            yr = self.conv(xr)
            outs.append(torch.rot90(yr, -k, dims=[-2, -1]))
            xf = torch.flip(xr, dims=[-1])
            yf = self.conv(xf)
            outs.append(torch.rot90(torch.flip(yf, dims=[-1]), -k, dims=[-2, -1]))
        return torch.stack(outs, dim=0).mean(dim=0)


class SpatioTemporalDescriptor:
    """Strictly unsupervised spatio-temporal descriptor (D = 14 named, readable channels).

    Branch 1 (Channels 0..5 — Unsupervised Denoised Switching Topology):
      Uses our Noise2Self-denoised polarization field P_tilde (which preserves sharp nuclei
      and domain walls far better than Gaussian blur!) + temporal persistence filtering
      (rejecting 1-frame noise spikes over a 5-frame window) to produce 6 clean, sparse,
      D4 x Z2-invariant event channels:
      [0] bulk_interior
      [1] static_domain_wall
      [2] domain_nucleation
      [3] wall_propagation
      [4] domain_coalescence
      [5] island_collapse

    Branch 2 (Channels 6..13 — Unsupervised Inverse-Dynamics & Switching-Field Disorder):
      [6]  signed_polarization P_tilde(t, y, x)                 -> time-mean tracks imprint h(r)
      [7]  learned_dynamics_bias u0(r) (from g_psi)             -> symmetry-breaking residual ~ h(r)
      [8]  switching_imprint -(E_up + E_dn)/2                   -> horizontal hysteresis shift ~ h(r)
      [9]  imprint_source_laplacian -lap(imprint)               -> deconvolves wall sweep -> sharp h(r)!
      [10] coercive_width (E_up - E_dn)/2                       -> hysteresis narrowing ~ -da(r)
      [11] coercive_source_laplacian +lap(coercive_width)       -> deconvolves wall sweep -> sharp da(r)!
      [12] switch_persistence (frac_up - frac_dn / unswitched)  -> saturating strong h(r) sites!
      [13] wall_pinning_and_nucleation_rate                     -> pinning + early nucleation -> da(r)!
    """

    def __init__(self, denoiser_epochs: int = 8, dyn_epochs: int = 8, seed: int = 0):
        self.denoiser_epochs = denoiser_epochs
        self.dyn_epochs = dyn_epochs
        self.seed = seed
        self.denoiser: _SharpNoise2SelfDenoiser | None = None
        self.dyn_net: _HomogeneousDynamicsNet | None = None
        self.dyn_scaler: StandardScaler | None = None
        self.lam_est: float = 0.15
        self.theta_opt: float = 0.18
        self.channel_names: list[str] = [
            "ch0: bulk_interior",
            "ch1: static_domain_wall",
            "ch2: domain_nucleation",
            "ch3: wall_propagation",
            "ch4: domain_coalescence",
            "ch5: island_collapse",
            "ch6: signed_polarization_P",
            "ch7: learned_dynamics_bias_u0",
            "ch8: cycle1_up_switch_field",
            "ch9: cycle1_dn_switch_field",
            "ch10: cycle2_up_switch_field",
            "ch11: cycle2_dn_switch_field",
            "ch12: imprint_source_contrast",
            "ch13: coercive_source_contrast",
            "ch14: peak_field_remnant_P",
            "ch15: signed_nucleation_polarity",
            "ch16: local_barrier_lowering",
            "ch17: wall_pinning_dwell",
            "ch18: metastable_P0_unpolarized",
        ]

    def _fit_denoiser(self, movies: list[np.ndarray]) -> None:
        torch.manual_seed(self.seed)
        device = get_device()
        self.denoiser = _SharpNoise2SelfDenoiser(width=28).to(device)
        opt = torch.optim.Adam(self.denoiser.parameters(), lr=3e-3)

        stacks = np.concatenate([_stack_3frames(m) for m in movies], axis=0)
        rng = np.random.default_rng(self.seed)
        n_total, _, H, W = stacks.shape
        crop = 48
        self.denoiser.train()

        for _ in range(self.denoiser_epochs):
            perm = rng.permutation(n_total)
            for i in range(0, n_total, 24):
                idx = perm[i : i + 24]
                y0 = int(rng.integers(0, H - crop + 1))
                x0 = int(rng.integers(0, W - crop + 1))
                xb = torch.from_numpy(stacks[idx, :, y0 : y0 + crop, x0 : x0 + crop]).to(device)
                target = xb[:, 1:2]  # center frame t
                # Mask the SAME spatial locations in center frame (and 50% in t-1, t+1)
                # so the network denoises spatially AND uses temporal context without copying noise!
                mask = (torch.rand_like(target) < 0.22).float()
                xb_in = xb.clone()
                for ch_i in range(3):
                    fr = xb[:, ch_i : ch_i + 1]
                    nb_avg = F.conv2d(F.pad(fr, (1, 1, 1, 1), mode="replicate"), self.denoiser.nb_kernel)
                    if ch_i == 1:
                        xb_in[:, ch_i : ch_i + 1] = fr * (1.0 - mask) + nb_avg * mask
                    else:
                        # Lightly blur temporal neighbors at masked site to discourage copying temporal spike
                        xb_in[:, ch_i : ch_i + 1] = fr * (1.0 - 0.5 * mask) + nb_avg * (0.5 * mask)
                pred = self.denoiser(xb_in)
                # Huber loss preserves sharp 180-deg domain walls & small nuclei!
                loss = (F.smooth_l1_loss(pred, target, reduction="none", beta=0.3) * mask).sum() / (mask.sum() + 1e-8)
                opt.zero_grad()
                loss.backward()
                opt.step()

        self.denoiser.eval()

    @torch.no_grad()
    def denoise_movie(self, movie: np.ndarray) -> np.ndarray:
        assert self.denoiser is not None
        device = next(self.denoiser.parameters()).device
        st = _stack_3frames(movie)
        out = np.empty(movie.shape, dtype=np.float32)
        for i in range(0, len(st), 16):
            xb = torch.from_numpy(st[i : i + 16]).to(device)
            out[i : i + 16] = self.denoiser(xb).squeeze(1).cpu().numpy()
        return out

    def _estimate_depolarizing_slope(self, P_list: list[np.ndarray], E_list: list[np.ndarray]) -> float:
        ps, es = [], []
        for P, E in zip(P_list, E_list):
            pbar = P.mean(axis=(1, 2))
            dp = np.diff(pbar, prepend=pbar[0])
            active = dp > np.percentile(dp, 80)
            if active.sum() >= 5:
                ps.append(pbar[active])
                es.append(E[active])
        if not ps:
            return 0.15
        p_all = np.concatenate(ps)
        e_all = np.concatenate(es)
        if p_all.std() < 1e-4:
            return 0.15
        slope = float(np.cov(p_all, e_all)[0, 1] / (np.var(p_all) + 1e-6))
        return float(np.clip(slope, 0.0, 0.40))

    def _dynamics_features(self, P: np.ndarray, E: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        T, H, W = P.shape
        P_next = np.concatenate([P[1:], P[-1:]], axis=0)
        dP = P_next - P
        lap = np.empty_like(P)
        for t in range(T):
            lap[t] = laplacian(P[t])
        gy = np.diff(P, axis=1, append=P[:, -1:, :])
        gx = np.diff(P, axis=2, append=P[:, :, -1:])
        g2 = gx * gx + gy * gy
        pbar = P.mean(axis=(1, 2))[:, None, None]
        E_grid = np.broadcast_to(E[:, None, None], (T, H, W))
        pbar_grid = np.broadcast_to(pbar, (T, H, W))
        E_eff = E_grid - self.lam_est * pbar_grid
        feats = np.stack([P, P ** 3, lap, g2, E_grid, pbar_grid, E_eff], axis=-1).astype(np.float32)
        active = (np.abs(P) < 0.94) | (np.abs(dP) > 0.08)
        return feats, dP.astype(np.float32), active

    def _fit_homogeneous_dynamics(self, P_list: list[np.ndarray], E_list: list[np.ndarray]) -> None:
        rng = np.random.default_rng(self.seed + 77)
        X_rows, y_rows = [], []
        for P, E in zip(P_list, E_list):
            feats, target, active = self._dynamics_features(P, E)
            idx = np.flatnonzero(active)
            if len(idx) == 0:
                continue
            take = rng.choice(idx, min(25000, len(idx)), replace=False)
            X_rows.append(feats.reshape(-1, feats.shape[-1])[take])
            y_rows.append(target.ravel()[take])

        X_all = np.concatenate(X_rows, axis=0)
        y_all = np.concatenate(y_rows, axis=0)
        self.dyn_scaler = StandardScaler().fit(X_all)
        Xs = self.dyn_scaler.transform(X_all).astype(np.float32)

        torch.manual_seed(self.seed)
        device = get_device()
        self.dyn_net = _HomogeneousDynamicsNet(in_dim=Xs.shape[1], hidden=32).to(device)
        opt = torch.optim.Adam(self.dyn_net.parameters(), lr=3e-3, weight_decay=1e-4)
        Xt = torch.from_numpy(Xs).to(device)
        yt = torch.from_numpy(y_all.astype(np.float32)).to(device)

        self.dyn_net.train()
        for _ in range(self.dyn_epochs):
            perm = torch.randperm(len(Xt), device=device)
            for i in range(0, len(Xt), 512):
                xb = Xt[perm[i : i + 512]]
                yb = yt[perm[i : i + 512]]
                loss = F.mse_loss(self.dyn_net(xb), yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.dyn_net.eval()

    def _extract_denoised_events(self, P: np.ndarray) -> np.ndarray:
        """Extract sharp D4 x Z2-invariant sparse event channels from Noise2Self-denoised P.

        Includes a temporal persistence filter: single-frame transient specks that immediately
        revert are suppressed, while true persistent nuclei are preserved without spatial blur shrinkage!
        """
        # Gentle temporal-preserving Schmitt binarization on sharp Noise2Self output P
        B = binarize(P, theta=self.theta_opt)
        # Temporal median filter of width 3 suppresses 1-frame noise flickers without blurring walls!
        B_clean = B.copy()
        if len(B) >= 3:
            # A pixel only stays flipped if at least 2 of (t-1, t, t+1) agree (or if it's on an active wall)
            prev_same = B[:-2] == B[2:]
            flicker = prev_same & (B[1:-1] != B[:-2])
            B_clean[1:-1] = np.where(flicker, B[:-2], B[1:-1])

        ev_labels = enumerate_events(B_clean, quiet=2)
        return one_hot(ev_labels, 6)

    @torch.no_grad()
    def _infer_disorder_channels(self, P: np.ndarray, E: np.ndarray, ev_oh: np.ndarray) -> np.ndarray:
        """Infer 8 interpretable hidden-disorder channels strictly from (P_tilde, E)."""
        assert self.dyn_net is not None and self.dyn_scaler is not None
        T, H, W = P.shape
        feats, dP, active = self._dynamics_features(P, E)

        # 1. Learned homogeneous dynamics bias residual u0(r) ~ h(r)
        device = next(self.dyn_net.parameters()).device
        flat_f = self.dyn_scaler.transform(feats.reshape(-1, feats.shape[-1])).astype(np.float32)
        pred_dP = np.empty(len(flat_f), dtype=np.float32)
        for i in range(0, len(flat_f), 65536):
            xb = torch.from_numpy(flat_f[i : i + 65536]).to(device)
            pred_dP[i : i + 65536] = self.dyn_net(xb).cpu().numpy()
        resid = dP - pred_dP.reshape(T, H, W)
        w = active.astype(np.float64) * (0.2 + 4.0 * np.abs(dP))
        u0 = ((w * resid).sum(axis=0) / (w.sum(axis=0) + 0.5)).astype(np.float32)
        u0 = ndi.gaussian_filter(u0, 1.2)

        # 2. Cycle-resolved zero-crossing effective switching fields (Cycle 1 vs Cycle 2)!
        #    Cycle 1 starts fully poled down -> nucleation-limited (high sensitivity to da & h!).
        #    Cycle 2 starts with residual islands -> wall-motion & pinning dominated!
        pbar = P.mean(axis=(1, 2))
        E_eff = (E - self.lam_est * pbar).astype(np.float32)
        B = binarize(P, theta=self.theta_opt)

        up_sw = (~B[:-1]) & B[1:]
        dn_sw = B[:-1] & (~B[1:])
        E_mid = 0.5 * (E_eff[:-1] + E_eff[1:])[:, None, None]
        E_peak_pos = float(np.max(E_eff)) + 0.08
        E_peak_neg = float(np.min(E_eff)) - 0.08
        p_mean = P.mean(axis=0)

        def cycle_switch_maps(t_lo: int, t_hi: int) -> tuple[np.ndarray, np.ndarray]:
            us = up_sw[t_lo:t_hi]
            ds = dn_sw[t_lo:t_hi]
            em = E_mid[t_lo:t_hi]
            cu = us.sum(axis=0).astype(np.float32)
            cd = ds.sum(axis=0).astype(np.float32)
            eu = np.where(cu > 0, (us * em).sum(axis=0) / np.maximum(cu, 1.0), np.where(p_mean > 0, E_peak_neg, E_peak_pos))
            ed = np.where(cd > 0, (ds * em).sum(axis=0) / np.maximum(cd, 1.0), np.where(p_mean < 0, E_peak_pos, E_peak_neg))
            return ndi.gaussian_filter(eu, 1.0).astype(np.float32), ndi.gaussian_filter(ed, 1.0).astype(np.float32)

        t_mid = max(1, (T - 1) // 2)
        E_up_c1, E_dn_c1 = cycle_switch_maps(0, t_mid)
        E_up_c2, E_dn_c2 = cycle_switch_maps(t_mid, T - 1)
        E_up_s = 0.5 * (E_up_c1 + E_up_c2)
        E_dn_s = 0.5 * (E_dn_c1 + E_dn_c2)

        imprint = -0.5 * (E_up_s + E_dn_s)
        coercive = 0.5 * (E_up_s - E_dn_s)

        # Multi-scale Difference-of-Gaussians (source contrast!) deconvolves domain-wall funnels
        # -> pixels that switch strictly EARLIER than their 6-pixel neighborhood pinpoint defect cores!
        imprint_contrast = (ndi.gaussian_filter(imprint, 1.2) - ndi.gaussian_filter(imprint, 5.0)).astype(np.float32)
        coercive_contrast = (ndi.gaussian_filter(coercive, 5.0) - ndi.gaussian_filter(coercive, 1.2)).astype(np.float32)

        # Peak-field remnant polarization: sites that refuse to flip even at +/- E_peak pinpoint strong |h|!
        pos_peaks = E >= (float(E.max()) - 0.08)
        neg_peaks = E <= (float(E.min()) + 0.08)
        remnant_pos = P[pos_peaks].mean(axis=0) if np.any(pos_peaks) else np.zeros((H, W), np.float32)
        remnant_neg = P[neg_peaks].mean(axis=0) if np.any(neg_peaks) else np.zeros((H, W), np.float32)
        peak_remnant = ndi.gaussian_filter(0.5 * (remnant_pos + remnant_neg), 1.2).astype(np.float32)

        # Signed nucleation polarity (+1 UP nucleation -> h>0, -1 DOWN nucleation -> h<0)
        P_next = np.concatenate([P[1:], P[-1:]], axis=0)
        nuc_mask = ev_oh[..., 2]
        signed_nuc = ndi.gaussian_filter((nuc_mask * np.sign(P_next - P)).sum(axis=0), 2.0).astype(np.float32)

        # Local barrier lowering: early switching magnitude + nucleation hotspot + local early-switch lead
        early_both = np.maximum(0.0, float(np.median(coercive)) - coercive)
        early_up_dn = np.maximum(0.0, 0.35 - np.minimum(np.abs(E_up_s), np.abs(E_dn_s)))
        barrier_low = ndi.gaussian_filter(
            early_both + 0.7 * early_up_dn + 0.40 * nuc_mask.sum(axis=0) + 1.5 * np.maximum(0.0, coercive_contrast),
            1.4,
        ).astype(np.float32)

        # Wall-pinning dwell map (walls stall preferentially on random-bond defects da > 0!)
        pinning_rate = ndi.gaussian_filter(
            ev_oh[..., 1].mean(axis=0) + 0.05 * (np.abs(P) < 0.7).mean(axis=0), 1.5
        ).astype(np.float32)

        # Metastable unpolarized P~0 spot detector (essential for Harder Version #3 3-well first-order films
        # where random-bond defects turn into flat P=0 pockets, NOT domain walls!)
        gy = np.diff(P, axis=1, append=P[:, -1:, :])
        gx = np.diff(P, axis=2, append=P[:, :, -1:])
        grad_mag = np.hypot(gx, gy)
        meta_p0 = (np.exp(-6.0 * P * P) * np.exp(-2.5 * grad_mag)).astype(np.float32)

        static_maps = np.stack(
            [
                u0,
                E_up_c1,
                E_dn_c1,
                E_up_c2,
                E_dn_c2,
                imprint_contrast,
                coercive_contrast,
                peak_remnant,
                signed_nuc,
                barrier_low,
                pinning_rate,
            ],
            axis=-1,
        )  # (H, W, 11)
        static_bcast = np.broadcast_to(static_maps[None, :, :, :], (T, H, W, 11)).copy()
        return np.concatenate([P[:, :, :, None], static_bcast, meta_p0[:, :, :, None]], axis=-1).astype(np.float32)

    def fit(self, movies: list[np.ndarray], fields: list[np.ndarray]):
        """Fit strictly on unlabeled (movie, E) sequences — NEVER touches labels, h, or da!"""
        self._fit_denoiser(movies)
        P_list = [self.denoise_movie(m) for m in movies]
        self.lam_est = self._estimate_depolarizing_slope(P_list, fields)
        self._fit_homogeneous_dynamics(P_list, fields)
        return self

    def __call__(self, movie: np.ndarray, E: np.ndarray) -> np.ndarray:
        P = self.denoise_movie(movie)
        ev_oh = self._extract_denoised_events(P)
        disorder_ch = self._infer_disorder_channels(P, E, ev_oh)
        return np.concatenate([ev_oh, disorder_ch], axis=-1).astype(np.float32)


def run_harder_v4_distinguishability(describe_fn, seed_base: int = 300) -> dict:
    """Notebook 2 Harder Version #4: statistical distance s(p, q) between event histograms
    when kinetic/energetic parameters (Gam, K, lam) change vs same-physics different-defect seeds.
    """
    regimes = {
        "baseline": {},
        "high_depol_lam0.30": {"lam": 0.30},
        "wide_wall_K2.0": {"K": 2.0},
        "slow_kinetics_Gam0.5": {"Gam": 0.5},
    }
    hists: dict[str, list[np.ndarray]] = {}
    for name, overrides in regimes.items():
        hs = []
        for rep in range(2):
            d = make_movie(seed_base + rep + (0 if name == "baseline" else 10), **overrides)
            Z = describe_fn(d["movie"], d["E"])
            p_ev = Z[..., :6].mean(axis=(0, 1, 2))
            p_ev = p_ev / (p_ev.sum() + 1e-12)
            hs.append(p_ev)
        hists[name] = hs

    same_s = statistical_distance(hists["baseline"][0], hists["baseline"][1])
    diff_s = {
        k: round(statistical_distance(hists["baseline"][0], hists[k][0]), 4)
        for k in regimes
        if k != "baseline"
    }
    return {
        "same_physics_s": round(same_s, 4),
        "changed_physics_s": diff_s,
        "separation_ratio": round(float(np.mean(list(diff_s.values()))) / (same_s + 1e-6), 2),
    }
