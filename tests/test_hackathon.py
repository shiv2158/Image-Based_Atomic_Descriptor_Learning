"""Unit tests for extended Ising simulators, STM renderer, symmetry discovery, and descriptors."""

from __future__ import annotations

import numpy as np

from src.descriptors import (
    KMeansNotebook1Descriptor,
    SymmetryVQCNNDescriptor,
    WaveletScatteringDescriptor,
    extract_patches_for_image,
)
from src.ising_extended import (
    physics_nn_histogram,
    simulate_ising_2d_extended,
    simulate_ising_triangular,
    simulate_kawasaki,
)
from src.microscopy import (
    extract_windows_grid,
    preprocess_stm_global,
    render_stm_square,
    render_stm_triangular,
    statistical_distance,
)
from src.symmetry import discover_symmetry, measure_symmetry_invariance_error


def test_kawasaki_conserves_composition_and_segregates():
    spins_hi, _ = simulate_kawasaki(n=36, x_se=0.45, w0=0.80, sweeps=200, burn=100, seed=0)
    spins_lo, _ = simulate_kawasaki(n=36, x_se=0.45, w0=0.0, sweeps=200, burn=100, seed=1)
    assert abs(spins_hi.mean() - 0.45) < 0.01
    assert abs(spins_lo.mean() - 0.45) < 0.01
    h_hi = physics_nn_histogram(spins_hi)
    h_lo = physics_nn_histogram(spins_lo)
    assert abs(h_hi.sum() - 1.0) < 1e-9
    # Strong segregation should be well separated from random solid solution in statistical distance
    assert statistical_distance(h_hi, h_lo) > 0.25


def test_j1_j2_collinear_stripes():
    snaps = simulate_ising_2d_extended(
        length=32, temperature=0.85, J1=1.0, J2=-0.7, n_replicas=4,
        n_burnin=450, n_sweeps=60, sample_every=30, seed=0, return_binary=False
    )
    # Strong diagonal antiferromagnetic stripe order (<NNN> strongly negative, <NN> near 0)
    nnns = [
        0.5 * ((s * np.roll(np.roll(s, 1, 0), 1, 1)).mean() + (s * np.roll(np.roll(s, 1, 0), -1, 1)).mean())
        for s in snaps
    ]
    assert np.mean(nnns) < -0.75, f"Expected strong stripe <NNN> < -0.75, got {np.mean(nnns):.3f}"


def test_stm_centered_windowing_and_triangular():
    uniform = np.ones((24, 24), dtype=np.int8)
    img, _ = render_stm_square(uniform, pitch=8, noise=0.0, background=0.0, amp_jitter=0.0, seed=2)
    wins = extract_windows_grid(img, pitch=8, neighborhood_atoms=3)
    assert wins.shape == (22, 22, 24, 24)
    # Verify exact center-symmetry of a uniform patch under 90-deg rotation (zero half-pixel offset!)
    center_patch = wins[10, 10]
    assert np.max(np.abs(center_patch - np.rot90(center_patch))) < 1e-5

    tri = simulate_ising_triangular(length=24, temperature=3.0, n_replicas=1, n_burnin=100, n_sweeps=20, seed=3)[-1]
    img_t, centers_t = render_stm_triangular(tri, pitch=8, noise=0.05, seed=3)
    assert img_t.ndim == 2 and len(centers_t) > 100


def test_continuous_symmetry_discovery_all_classes():
    # Anisotropic -> D2 (rot_order == 2)
    snaps_a = simulate_ising_2d_extended(48, temperature=1.5, Jx=1.0, Jy=0.15, n_replicas=3, n_burnin=300, n_sweeps=40, seed=5)
    pa = np.concatenate([extract_patches_for_image(render_stm_square(s, noise=0.1, seed=i)[0], pitch=8)[0] for i, s in enumerate(snaps_a[:3])])
    sym_a = discover_symmetry(pa, seed=0)
    assert sym_a.rot_order == 2, f"Expected rot_order=2 for anisotropic, got {sym_a.name}"

    # Triangular -> D6 (rot_order == 6)
    snaps_t = simulate_ising_triangular(48, temperature=3.2, n_replicas=3, n_burnin=250, n_sweeps=40, seed=6)
    pt_list = []
    for i, s in enumerate(snaps_t[:3]):
        im, c = render_stm_triangular(s, noise=0.1, seed=i)
        pt_list.append(extract_patches_for_image(im, pitch=8, centers=c)[0])
    sym_t = discover_symmetry(np.concatenate(pt_list), seed=0)
    assert sym_t.rot_order == 6, f"Expected rot_order=6 for triangular, got {sym_t.name}"


def test_symmetry_vq_cnn_exact_invariance_and_smoke():
    surf, _ = simulate_kawasaki(n=36, x_se=0.45, w0=0.55, sweeps=150, burn=80, seed=7)
    img, _ = render_stm_square(surf, pitch=8, noise=0.12, seed=7)
    model = SymmetryVQCNNDescriptor(n_codewords=8, epochs=3, denoiser_epochs=3, seed=0).fit([img])
    out = model.transform(img)
    assert out["hist"].shape == (8,)
    assert abs(out["hist"].sum() - 1.0) < 1e-5
    patches, _ = extract_patches_for_image(img, pitch=8, global_preprocess=True)
    # Check exact invariance along 180 deg (always in discovered D4/D2)
    err = measure_symmetry_invariance_error(model.embed_patches, patches, max_patches=100)
    assert err["rot180"] < 1e-3, f"Expected exact rot180 invariance, got {err}"

    # Smoke-test baseline descriptors
    km = KMeansNotebook1Descriptor(n_codewords=8, seed=0).fit([img])
    wv = WaveletScatteringDescriptor(n_codewords=8, seed=0).fit([img])
    assert abs(km.transform(img)["hist"].sum() - 1.0) < 1e-5
    assert abs(wv.transform(img)["hist"].sum() - 1.0) < 1e-5
