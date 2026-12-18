"""Generate a clean, self-contained Track B drop-in submission notebook matching Notebook 2's Section 10."""

from __future__ import annotations

import json
import os


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.splitlines()]}


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.splitlines()],
    }


def main() -> None:
    cells = [
        md_cell(
            "# Problem 2.6 (Track B Submission): Strictly Unsupervised Spatio-Temporal Descriptor\n\n"
            "Drop-in solution for `spatiotemporal_descriptor_challenge.ipynb` Section 10 (`describe_mine(movie, E)`).\n\n"
            "### Method Overview (Zero Label / Defect Leakage)\n"
            "1. **Temporally-Sharp 3-Frame Noise2Self Denoiser:** Blind-spot 2.5D CNN trained strictly on unlabeled movies (`train` + extra `make_movie(seed)` seeds) with Huber loss, removing Gaussian sensor noise without blurring 180° domain walls or shrinking tiny nuclei.\n"
            "2. **Branch 1 (Channels 0–5 — Events & 1-to-1 Alignment):** $D_4 \\times \\mathbb{Z}_2$-invariant denoised switching topology with 3-frame temporal flicker suppression.\n"
            "3. **Branch 2 (Channels 6–18 — Hidden Random-Field $h$ & Random-Bond $\\delta a$):** Learned homogeneous inverse-dynamics bias residual $u_0(\\mathbf{r})$, cycle-resolved effective switching fields ($E_{\\uparrow,1}, E_{\\downarrow,1}, E_{\\uparrow,2}, E_{\\downarrow,2}$), multi-scale Difference-of-Gaussians defect-source contrast (deconvolving domain-wall funnels), peak-field remnant polarization, signed nucleation polarity, wall-pinning dwell, and metastable $P \\approx 0$ unpolarized pocket detector (for Harder Version #3)."
        ),
        code_cell(
            "import os, sys, time\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "from matplotlib.colors import ListedColormap\n"
            "from matplotlib.patches import Patch\n\n"
            "# Ensure repository root is on path\n"
            "REPO_ROOT = os.path.abspath(os.path.join(os.getcwd(), '..')) if os.path.basename(os.getcwd()) == 'experiments' else os.getcwd()\n"
            "if REPO_ROOT not in sys.path:\n"
            "    sys.path.insert(0, REPO_ROOT)\n\n"
            "from src.spatiotemporal import (\n"
            "    EVENTS, make_movie, evaluate_spatiotemporal, one_hot,\n"
            "    describe_rules_baseline, KMeansBaselineNB2, AutoEncoderBaselineNB2,\n"
            "    SpatioTemporalDescriptor, run_harder_v4_distinguishability,\n"
            ")\n"
            "print('Loaded Track B module from', REPO_ROOT)"
        ),
        code_cell(
            "# 1. Generate exact Notebook 2 train (seeds 0,1), test (seeds 2,3), and extra unlabeled training movies\n"
            "t0 = time.time()\n"
            "train = [make_movie(seed) for seed in (0, 1)]\n"
            "test = [make_movie(seed) for seed in (2, 3)]\n"
            "extra = [make_movie(seed) for seed in (10, 11, 12, 13)]  # strictly movie & E only!\n"
            "print(f'Generated 8 movies in {time.time() - t0:.1f}s')"
        ),
        code_cell(
            "# 2. Fit our strictly unsupervised descriptor on (movie, E) ONLY — never touches labels, h, or da\n"
            "t0 = time.time()\n"
            "model = SpatioTemporalDescriptor(denoiser_epochs=8, dyn_epochs=8, seed=0).fit(\n"
            "    [d['movie'] for d in train + extra],\n"
            "    [d['E'] for d in train + extra],\n"
            ")\n"
            "print(f'Fitted unsupervised in {time.time() - t0:.1f}s | estimated depolarizing slope lam = {model.lam_est:.3f}')\n\n"
            "def describe_mine(movie, E):\n"
            "    '''Drop-in Section 10 interface: (T, H, W), (T,) -> (T, H, W, D).'''\n"
            "    return model(movie, E)"
        ),
        code_cell(
            "# 3. Score against all 3 baselines on the exact Notebook 2 evaluation harness\n"
            "entries = [\n"
            "    ('Baseline 1: Physics rules', describe_rules_baseline),\n"
            "    ('Baseline 2: K-means (4x5x5)', KMeansBaselineNB2(k=12).fit([d['movie'] for d in train])),\n"
            "    ('Baseline 3: Conv Autoencoder', AutoEncoderBaselineNB2(D=8, epochs=6, seed=0).fit([d['movie'] for d in train])),\n"
            "    ('Ours: describe_mine (D=19)', describe_mine),\n"
            "]\n"
            "print(f'{\"Method\":30s}{\"D\":>4s}{\"events\":>9s}{\"align\":>9s}{\"R2_h\":>8s}{\"R2_da\":>8s}{\"hidden\":>8s}')\n"
            "results = {}\n"
            "for name, fn in entries:\n"
            "    r = evaluate_spatiotemporal(fn, train, test, n_per_class=4000, seed=0)\n"
            "    results[name] = r\n"
            "    print(f'{name:30s}{r[\"D\"]:4d}{r[\"events\"]:9.3f}{r[\"alignment\"]:9.3f}{r[\"R2_h\"]:8.3f}{r[\"R2_da\"]:8.3f}{r[\"hidden\"]:8.3f}')"
        ),
        code_cell(
            "# 4. Visualize all 19 named descriptor channels on held-out test[0] at active switching frame t=16\n"
            "d0 = test[0]\n"
            "Z0 = describe_mine(d0['movie'], d0['E'])\n"
            "t_show = 16\n"
            "fig, axes = plt.subplots(4, 5, figsize=(15, 11.5), constrained_layout=True)\n"
            "for k, ax in enumerate(axes.ravel()):\n"
            "    if k < Z0.shape[-1]:\n"
            "        arr = Z0[t_show, :, :, k]\n"
            "        if k < 6:\n"
            "            ax.imshow(arr, cmap='viridis', vmin=0, vmax=1)\n"
            "        else:\n"
            "            vmax = float(np.percentile(np.abs(arr), 98)) + 1e-4\n"
            "            ax.imshow(arr, cmap='RdBu_r', vmin=-vmax, vmax=vmax)\n"
            "        ax.set_title(model.channel_names[k], fontsize=8.5)\n"
            "        ax.set(xticks=[], yticks=[])\n"
            "    else:\n"
            "        ax.axis('off')\n"
            "fig.suptitle(f'All {Z0.shape[-1]} Named Unsupervised Channels — Held-Out Movie 0, Frame {t_show} (E={d0[\"E\"][t_show]:+.2f})', fontsize=12)\n"
            "plt.show()"
        ),
        code_cell(
            "# 5. Visualize True vs. Predicted Hidden Defect Maps h(r) and da(r) + Harder Version #4 Statistical Distance\n"
            "r_ours = results['Ours: describe_mine (D=19)']\n"
            "fig, ax = plt.subplots(2, 2, figsize=(8.5, 8.0), constrained_layout=True)\n"
            "ax[0, 0].imshow(d0['h'], cmap='RdBu_r', vmin=-0.6, vmax=0.6); ax[0, 0].set_title('True Random-Field h(r)')\n"
            "ax[0, 1].imshow(r_ours['maps']['h'], cmap='RdBu_r', vmin=-0.6, vmax=0.6); ax[0, 1].set_title(f'Ours Predicted h(r) (R²={r_ours[\"R2_h\"]:.3f})')\n"
            "ax[1, 0].imshow(d0['da'], cmap='Greys', vmin=0, vmax=1); ax[1, 0].set_title('True Random-Bond δa(r)')\n"
            "ax[1, 1].imshow(r_ours['maps']['da'], cmap='Greys', vmin=0, vmax=1); ax[1, 1].set_title(f'Ours Predicted δa(r) (R²={r_ours[\"R2_da\"]:.3f})')\n"
            "for a in ax.ravel(): a.set(xticks=[], yticks=[])\n"
            "plt.show()\n\n"
            "hv4 = run_harder_v4_distinguishability(describe_mine, seed_base=300)\n"
            "print('Harder Version #4 Statistical Distance:', hv4)"
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path = os.path.join("experiments", "TrackB_Submission_Notebook.ipynb")
    with open(out_path, "w") as f:
        json.dump(nb, f, indent=2)
    print(f"Created clean Track B drop-in submission notebook at {out_path}")


if __name__ == "__main__":
    main()
