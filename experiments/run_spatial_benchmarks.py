"""Run all Track A spatial benchmarks and save structured JSON + summary tables."""

from __future__ import annotations

import json
import os
import sys
import time

# Allow running directly as `python3 experiments/run_spatial_benchmarks.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.descriptors import extract_patches_for_image
from src.evaluate_spatial import run_fesete_noise_benchmark, run_multi_regime_benchmark
from src.ising_extended import (
    simulate_ising_2d_extended,
    simulate_ising_triangular,
    simulate_kawasaki,
)
from src.microscopy import render_stm_square, render_stm_triangular
from src.symmetry import discover_symmetry


def run_symmetry_showcase() -> list[dict]:
    """Run the 6-regime continuous symmetry discovery showcase (including 25-deg off-axis scan)."""
    cases = []

    def add_case(case_id: str, title: str, expected: str, imgs, centers_list=None):
        all_p = []
        for i, im in enumerate(imgs):
            c = None if centers_list is None else centers_list[i]
            p, _ = extract_patches_for_image(im, pitch=8, neighborhood_atoms=3, centers=c, global_preprocess=True)
            all_p.append(p)
        sym = discover_symmetry(np.concatenate(all_p, axis=0), seed=0)
        d = sym.to_dict()
        d["id"] = case_id
        d["title"] = title
        d["expected"] = expected
        cases.append(d)
        print(f"  [{case_id:18s}] expected={expected:10s} | discovered={sym.name:10s} (mirror={sym.mirror_axis_deg:.0f} deg, |H|={sym.group_size})")

    surf, _ = simulate_kawasaki(48, x_se=0.45, w0=0.55, sweeps=350, burn=150, seed=7)
    img_fe, _ = render_stm_square(surf, noise=0.12, seed=7)
    add_case("fesete_kawasaki", "FeSe0.45Te0.55 (Kawasaki)", "D4", [img_fe])

    snaps_2d = simulate_ising_2d_extended(48, temperature=2.45, J1=1.0, J2=0.0, n_replicas=4, n_burnin=300, n_sweeps=60, sample_every=30, seed=1)
    add_case("ising_2d_sym", "2D Ising (h=0, T=2.45)", "D4 x Z2", [render_stm_square(s, noise=0.12, seed=10 + i)[0] for i, s in enumerate(snaps_2d[:4])])

    snaps_j2 = simulate_ising_2d_extended(48, temperature=1.40, J1=1.0, J2=-0.65, n_replicas=4, n_burnin=400, n_sweeps=60, sample_every=30, seed=2)
    add_case("j1_j2_frustrated", "J1-J2 Frustrated (J2=-0.65)", "D4 x Z2", [render_stm_square(s, noise=0.12, seed=20 + i)[0] for i, s in enumerate(snaps_j2[:4])])

    snaps_aniso = simulate_ising_2d_extended(48, temperature=1.50, Jx=1.0, Jy=0.15, n_replicas=4, n_burnin=400, n_sweeps=60, sample_every=30, seed=3)
    add_case("anisotropic", "Anisotropic (Jx=1.0, Jy=0.15)", "D2 x Z2", [render_stm_square(s, noise=0.12, seed=30 + i)[0] for i, s in enumerate(snaps_aniso[:4])])

    snaps_tri = simulate_ising_triangular(48, temperature=3.20, J=1.0, n_replicas=4, n_burnin=300, n_sweeps=60, sample_every=30, seed=4)
    tri_pairs = [render_stm_triangular(s, noise=0.10, seed=40 + i) for i, s in enumerate(snaps_tri[:4])]
    add_case("triangular_c6", "Triangular Lattice (C6)", "D6 x Z2", [p[0] for p in tri_pairs], [p[1] for p in tri_pairs])

    img_rot, c_rot = render_stm_square(surf, noise=0.12, angle_deg=25.0, seed=7)
    add_case("rotated_25deg", "FeSeTe Rotated 25 deg", "D4", [img_rot], [c_rot])

    return cases


def main() -> None:
    t_all = time.time()
    print("=== 1. Continuous Symmetry Discovery Showcase (6 Regimes) ===")
    sym_cases = run_symmetry_showcase()

    print("\n=== 2. Notebook 1 FeSeTe Parameter Recovery & Noise Sweep ===")
    t0 = time.time()
    fesete = run_fesete_noise_benchmark(
        true_w0=0.55,
        x_se=0.45,
        n_atoms=48,
        noise_levels=(0.05, 0.12, 0.25, 0.40),
        n_repeats=2,
        seed=7,
    )
    print(f"Completed FeSeTe noise benchmark in {time.time() - t0:.1f}s")
    print(f"  Physics Oracle (ground-truth spins): est_w0={fesete['physics_oracle']['est_w0']:.2f} (true=0.55)")
    for mk, mv in fesete["methods"].items():
        nom = mv["nominal"]
        maes = ", ".join(f"sig={ns['noise']:.2f}: MAE={ns['mae']:.3f}" for ns in mv["noise_sweep"])
        print(f"  {mk:14s} | nom est={nom['est_w0']:.2f} (blk {nom['block_mean']:.2f}+/-{nom['block_std']:.2f}) | {maes}")

    print("\n=== 3. Multi-Regime Distinguishability Suite (4 Regimes x 6 Methods) ===")
    t0 = time.time()
    multi = run_multi_regime_benchmark(
        regimes=("ising_2d_T", "j1_j2_frustrated", "anisotropic", "triangular_c6"),
        n_per_param=8,
        noise=0.12,
        seed=42,
    )
    print(f"Completed multi-regime benchmark in {time.time() - t0:.1f}s")
    for reg, rdata in multi.items():
        print(f"\n  --- Regime: {reg} ---")
        print(f"  {'Method':28s} | {'Acc(H)':>7s} | {'R2(H)':>7s} | {'FDR(E)':>7s} | {'R2(E)':>7s} | {'s_SNR':>6s} | {'Sym':>10s}")
        for mk, mv in rdata["methods"].items():
            mh, me = mv["metrics_hist"], mv["metrics_embed"]
            sym_name = mv.get("discovered_symmetry", {}).get("name", "-")
            print(
                f"  {mv['name'][:28]:28s} | {mh['clf_acc']:7.3f} | {mh['param_r2']:7.3f} | "
                f"{me['fisher_ratio']:7.2f} | {me['param_r2']:7.3f} | {mh['s_snr']:6.2f} | {sym_name:>10s}"
            )

    out_path = os.path.join("experiments", "spatial_results.json")
    payload = {
        "symmetry_showcase": sym_cases,
        "fesete_noise": fesete,
        "multi_regime": multi,
        "total_runtime_sec": round(time.time() - t_all, 1),
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved Track A results to {out_path} in {time.time() - t_all:.1f}s total.")


if __name__ == "__main__":
    main()
