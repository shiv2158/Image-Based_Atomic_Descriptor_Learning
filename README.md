# Symmetry-Adaptive Image-Based Atomic Pattern Discovery

**Shiv Garg · Georgia Institute of Technology**  
*Microscopy Hackathon 2026 — Challenge 2.6 (Rama Vasudevan, ORNL)*

A unified, self-supervised representation-learning framework and interactive laboratory for **Microscopy Hackathon 2026 — Problem 2.6 (Rama Vasudevan, ORNL)**, covering both:

- **Track A (Spatial Atomic Descriptors):** Continuous symmetry discovery ($H \le O(2) \times \mathbb{Z}_2$), Noise2Self blind-spot denoising, and $H$-orbit-pooled Soft-VQ CNN descriptors evaluated across $\text{FeSe}_x\text{Te}_{1-x}$ Kawasaki MC, standard 2D Ising, $J_1$-$J_2$ frustrated stripes, anisotropic Ising ($J_x \neq J_y$), triangular ($C_6$) lattices, and off-axis rotated STM scans.
- **Track B (Spatio-Temporal Ferroelectric Switching Extension):** Strictly unsupervised Noise2Self 2.5D denoising + $D_4 \times \mathbb{Z}_2$-invariant denoised switching topology + learned homogeneous inverse-dynamics residual & spatial-Laplacian switching-field source maps (`describe_mine(movie, E)`), evaluated directly on Notebook 2's 3-score harness (`events`, `alignment`, `hidden defects R²`) and Harder Version #4 statistical distance.

## Quickstart

```bash
# 1. Install dependencies (CPU or GPU PyTorch)
pip install -r requirements.txt

# 2. Run unit tests (solvers, symmetry discovery, descriptors)
python3 -m unittest tests/test_solvers.py -v
python3 -c "import tests.test_hackathon as th; [getattr(th, n)() for n in dir(th) if n.startswith('test_')]"

# 3. Run Track A (Spatial) and Track B (Spatio-Temporal) benchmarks
python3 experiments/run_spatial_benchmarks.py
python3 experiments/run_spatiotemporal_benchmark.py

# 4. Export benchmark JSON to the interactive Web UI and launch local server
python3 export_web_data.py
python3 serve_ui.py
# Open http://127.0.0.1:8000/
```

## Project Layout

- `src/ising_extended.py` — Vectorized 4-color $J_1$-$J_2$/anisotropic 2D Ising, strided-subgrid Kawasaki MC, 3-color triangular ($C_6$) Ising, and exact 12-motif NN physics codebook.
- `src/microscopy.py` — Fast vectorized STM renderer (square + arbitrary scan angle + triangular $C_6$), global drift-subtracted normalization, and NumPy sliding-window extraction.
- `src/symmetry.py` — Data-driven continuous angular + reflection + chemical-contrast $\mathbb{Z}_2$ symmetry discovery and invariance error metrics.
- `src/descriptors.py` — 6 spatial descriptors: Physics 12-NN, Notebook 1 K-Means, 2D Gabor Wavelet Scattering, Hardcoded-$D_4$ VQ-CNN, Continuous rVAE, and **Ours: Symmetry-Discovering Noise2Self VQ-CNN**.
- `src/evaluate_spatial.py` — Notebook 1 FeSeTe parameter recovery & noise sweep + 4-regime distinguishability suite (Fisher ratio, linear probe Acc/$R^2$, statistical distance SNR).
- `src/spatiotemporal.py` — Exact Notebook 2 simulator/evaluation harness + our strictly unsupervised `SpatioTemporalDescriptor` + Harder Version #4 statistical distance test.
- `web/` — 2-tab interactive **Microscopy Descriptor Lab** (Live Ising $\to$ STM $\to$ Descriptor Sandbox + Track A/B Benchmark Explorer).
- `Microscopy-Hackathon-2026/` — Original challenge starter notebooks for reference.

## GPU Scaling

All PyTorch models automatically select `cuda -> mps -> cpu` via `src.symmetry.get_device()`. On a GPU node, you can increase `n_repeats`, `n_per_param`, or extra Track B training movies in `experiments/run_spatial_benchmarks.py` and `experiments/run_spatiotemporal_benchmark.py` with zero code changes.
