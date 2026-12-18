"""Run Track B spatio-temporal benchmark (exact Notebook 2 harness + live AE baseline + Harder v1-v4)."""

from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.spatiotemporal import (
    AutoEncoderBaselineNB2,
    EVENTS,
    KMeansBaselineNB2,
    SpatioTemporalDescriptor,
    describe_rules_baseline,
    evaluate_spatiotemporal,
    make_movie,
    one_hot,
    run_harder_v4_distinguishability,
)


def _run_harder_regime(label: str, overrides: dict, extra_seeds: tuple[int, ...] = (20, 21)) -> dict:
    """Compare Physics Rules vs. our strictly unsupervised SpatioTemporalDescriptor on a harder regime."""
    tr = [make_movie(s, **overrides) for s in (0, 1)]
    te = [make_movie(s, **overrides) for s in (2, 3)]
    ex = [make_movie(s, **overrides) for s in extra_seeds]

    res_rules = evaluate_spatiotemporal(describe_rules_baseline, tr, te, n_per_class=2500, seed=0)
    ours_h = SpatioTemporalDescriptor(denoiser_epochs=6, dyn_epochs=6, seed=0).fit(
        [d["movie"] for d in tr + ex], [d["E"] for d in tr + ex]
    )
    res_ours = evaluate_spatiotemporal(ours_h, tr, te, n_per_class=2500, seed=0)

    out = {
        "label": label,
        "overrides": overrides,
        "rules": {
            "events": round(res_rules["events"], 3),
            "alignment": round(res_rules["alignment"], 3),
            "R2_h": round(res_rules["R2_h"], 3),
            "R2_da": round(res_rules["R2_da"], 3),
            "hidden": round(res_rules["hidden"], 3),
        },
        "ours": {
            "events": round(res_ours["events"], 3),
            "alignment": round(res_ours["alignment"], 3),
            "R2_h": round(res_ours["R2_h"], 3),
            "R2_da": round(res_ours["R2_da"], 3),
            "hidden": round(res_ours["hidden"], 3),
        },
    }
    print(
        f"  [{label:26s}] Rules: ev={out['rules']['events']:.3f} al={out['rules']['alignment']:.3f} hid={out['rules']['hidden']:.3f} | "
        f"Ours: ev={out['ours']['events']:.3f} al={out['ours']['alignment']:.3f} R2_h={out['ours']['R2_h']:.3f} R2_da={out['ours']['R2_da']:.3f} hid={out['ours']['hidden']:.3f}"
    )
    return out


def main() -> None:
    t0 = time.time()
    print("=== Generating Notebook 2 exact train (seeds 0,1) & test (seeds 2,3) movies ===")
    train = [make_movie(seed) for seed in (0, 1)]
    test = [make_movie(seed) for seed in (2, 3)]
    print(f"Generated 4 benchmark movies in {time.time() - t0:.1f}s")

    t1 = time.time()
    extra_seeds = (10, 11, 12, 13)
    extra = [make_movie(s) for s in extra_seeds]
    print(f"Generated {len(extra)} extra unlabeled training movies (seeds {extra_seeds}) in {time.time() - t1:.1f}s")

    board: dict[str, dict] = {}

    def run_entry(key: str, label: str, fn):
        ts = time.time()
        res = evaluate_spatiotemporal(fn, train, test, n_per_class=4000, seed=0)
        dt = time.time() - ts
        board[key] = {
            "name": label,
            "D": res["D"],
            "events": round(res["events"], 4),
            "alignment": round(res["alignment"], 4),
            "R2_h": round(res["R2_h"], 4),
            "R2_da": round(res["R2_da"], 4),
            "hidden": round(res["hidden"], 4),
            "eval_sec": round(dt, 1),
            "matched": res["matched"],
            "per_class_recall": [round(float(x), 3) for x in np.diag(res["confusion"])],
            "matched_corr": [round(float(res["corr"][ev, res["matched"][ev]]), 3) for ev in range(6)],
        }
        print(
            f"  {label:32s} | D={res['D']:2d} | events={res['events']:.3f} | "
            f"align={res['alignment']:.3f} | R2_h={res['R2_h']:.3f} | R2_da={res['R2_da']:.3f} | "
            f"hidden={res['hidden']:.3f} ({dt:.1f}s)"
        )
        return res

    print("\n=== Evaluating All Baselines (Including Live Conv Autoencoder) & Our Descriptor ===")
    ref_map = {id(d["movie"]): d["labels"] for d in train + test}
    run_entry("reference", "Reference labels (oracle)", lambda m, E: one_hot(ref_map[id(m)]))
    res_rules = run_entry("physics_rules", "Baseline 1: Physics rules", describe_rules_baseline)

    km_model = KMeansBaselineNB2(k=12).fit([d["movie"] for d in train])
    run_entry("kmeans_nb2", "Baseline 2: K-means (4x5x5)", km_model)

    ae_model = AutoEncoderBaselineNB2(D=8, width=32, epochs=6, seed=0).fit([d["movie"] for d in train])
    run_entry("autoencoder_nb2", "Baseline 3: Conv Autoencoder", ae_model)

    t_fit = time.time()
    fit_movies = [d["movie"] for d in train + extra]
    fit_fields = [d["E"] for d in train + extra]
    ours = SpatioTemporalDescriptor(denoiser_epochs=8, dyn_epochs=8, seed=0).fit(
        fit_movies, fit_fields
    )
    fit_sec = time.time() - t_fit
    print(f"\nTrained SpatioTemporalDescriptor unsupervised in {fit_sec:.1f}s (estimated lam={ours.lam_est:.3f})")
    res_ours = run_entry("ours_st", "Ours: N2S + InvDyn + CycleSwitch", ours)

    print("\n  Per-class recall (ours):", dict(zip(EVENTS, board["ours_st"]["per_class_recall"])))
    print("  1-to-1 alignment per event (ours):", dict(zip(EVENTS, board["ours_st"]["matched_corr"])))

    print("\n=== Running Harder Versions #1, #2, #3, and #4 ===")
    harder_stress = {
        "v1_high_noise": _run_harder_regime("Harder #1: Noise=0.60", {"noise": 0.60}),
        "v2_sparse_frames": _run_harder_regime("Harder #2: Sparse (80 steps)", {"record_every": 80}),
        "v3_first_order_3well": _run_harder_regime(
            "Harder #3: 3-Well 1st-Order", {"a": 0.2, "b": -2.2, "c": 2.0, "E0": 0.25}
        ),
    }
    hv4 = run_harder_v4_distinguishability(ours, seed_base=300)
    print(f"  [Harder #4: Stat-Dist] same s={hv4['same_physics_s']:.4f} | changed={hv4['changed_physics_s']} | ratio={hv4['separation_ratio']:.2f}x")

    # Export downsampled test[0] frames, defect maps, and full 19-channel snapshot at frame 16!
    d0 = test[0]
    Z0 = ours(d0["movie"], d0["E"])
    P0_clean = ours.denoise_movie(d0["movie"])
    key_frames = [4, 8, 12, 16, 20, 26, 32, 38, 44, 48, 54, 58]
    ui_frames = []
    for t in key_frames:
        ui_frames.append({
            "t": int(t),
            "E": round(float(d0["E"][t]), 3),
            "measured": np.round(d0["movie"][t, ::2, ::2], 2).tolist(),
            "denoised": np.round(P0_clean[t, ::2, ::2], 2).tolist(),
            "ref_events": d0["labels"][t, ::2, ::2].astype(int).tolist(),
            "ours_events": res_ours["event_map"](t)[::2, ::2].astype(int).tolist(),
            "rules_events": res_rules["event_map"](t)[::2, ::2].astype(int).tolist(),
        })

    ui_defects = {
        "true_h": np.round(d0["h"][::2, ::2], 3).tolist(),
        "pred_h_ours": np.round(res_ours["maps"]["h"][::2, ::2], 3).tolist(),
        "pred_h_rules": np.round(res_rules["maps"]["h"][::2, ::2], 3).tolist(),
        "true_da": np.round(d0["da"][::2, ::2], 3).tolist(),
        "pred_da_ours": np.round(res_ours["maps"]["da"][::2, ::2], 3).tolist(),
        "pred_da_rules": np.round(res_rules["maps"]["da"][::2, ::2], 3).tolist(),
    }

    # Snapshot of all D channels at active frame t=16 (64x64) for channel-gallery figure!
    ch_snap_t = 16
    ui_channel_gallery = {
        "frame_t": ch_snap_t,
        "E": round(float(d0["E"][ch_snap_t]), 3),
        "names": ours.channel_names,
        "maps": [np.round(Z0[ch_snap_t, ::2, ::2, k], 3).tolist() for k in range(Z0.shape[-1])],
    }

    payload = {
        "events_names": EVENTS,
        "channel_names": ours.channel_names,
        "lam_est": round(float(ours.lam_est), 4),
        "fit_sec": round(fit_sec, 1),
        "leaderboard": board,
        "harder_stress": harder_stress,
        "harder_v4": hv4,
        "ui_frames": ui_frames,
        "ui_defects": ui_defects,
        "ui_channel_gallery": ui_channel_gallery,
        "total_runtime_sec": round(time.time() - t0, 1),
    }
    out_path = os.path.join("experiments", "spatiotemporal_results.json")
    with open(out_path, "w") as f:
        json.dump(payload, f)
    print(f"\nSaved Track B results to {out_path} in {time.time() - t0:.1f}s total.")


if __name__ == "__main__":
    main()
