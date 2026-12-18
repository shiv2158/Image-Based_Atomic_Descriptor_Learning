# Symmetry-Adaptive Image-Based Atomic Pattern Discovery

**Shiv Garg · Georgia Institute of Technology**  
*Accessible Overview — Microscopy Hackathon 2026 (Challenge 2.6)*

---

## 1. Problem Overview

Atomic-scale images resemble noisy grids of bright and dark sites, and dynamic microscopy movies resemble grainy time-lapse sequences of regions flipping between states. The objective of this project is to learn compact numerical summaries (**descriptors**) directly from raw pixels that automatically determine:
1. **Local structure:** Which neighborhood motifs (clusters, checkerboards, stripes, or directional chains) appear across the image.
2. **Active symmetries:** Which geometric transformations (rotations, mirror flips, or bright/dark swaps) leave the underlying material unchanged—for example, recognizing that a $90^\circ$ rotation preserves a square lattice while changing a stretched directional material.
3. **Hidden physical parameters and defects:** Which interaction strengths or invisible subsurface defects govern the observed behavior, and how cleanly different material regimes can be separated.

### Limitations of Handcrafted Rules
Traditional physics descriptors rely on a pre-written rulebook (such as inspecting each atom and its 4 cardinal neighbors while assuming $90^\circ$ rotational invariance). This approach breaks down when:
- **Higher-order couplings enter:** Diagonal repulsion creates alternating stripes that 4-neighbor rules cannot resolve.
- **Directional anisotropy breaks symmetry:** Stronger horizontal than vertical coupling makes $90^\circ$ rotations physically distinct, causing hardcoded square-symmetric models to fail.
- **Lattice geometry or scan angle changes:** Hexagonal/triangular lattices ($60^\circ$ symmetry) or off-axis camera rotations ($25^\circ$) violate axis-aligned square assumptions.
- **Sensor noise increases:** Naive pixel clustering memorizes random static rather than true atomic structure.

---

## 2. Two-Track Scope

This project addresses both parts of Challenge 2.6:
- **Part 1 (Track A — Spatial Images):** Discovering symmetries and local pattern dictionaries directly from blurry, unevenly lit, noisy atomic snapshots across five distinct physical systems.
- **Part 2 (Track B — Dynamic Movies):** Analyzing noisy time-lapse switching movies to isolate six local space-time events and uncover two invisible subsurface defect maps without access to ground-truth labels.

---

## 3. Part 1: Still Atomic Images

### A. Extended Lattice & Microscope Simulation
To benchmark across diverse physics without hardcoded assumptions, we built a vectorized simulator ([src/ising_extended.py](src/ising_extended.py) & [src/microscopy.py](src/microscopy.py)) covering five regimes:
1. **Mixed Alloy ($\text{FeSe}_{0.45}\text{Te}_{0.55}$):** Fixed 45% bright / 55% dark atoms that swap positions under conserved dynamics.
2. **Standard Square Grid (Temperature Sweep):** Binary sites flipping freely across the critical ordering threshold ($T_c \approx 2.27$).
3. **Alternating Stripes ($J_1$-$J_2$ Frustrated):** Diagonal repulsion creates stripe order invisible to nearest-neighbor-only counts.
4. **Directional Chains (Anisotropic):** Unequal horizontal and vertical bond strengths ($J_x \neq J_y$) stretch domains into chains.
5. **Triangular Lattice ($C_6$) & Tilted Scans ($25^\circ$):** Six-neighbor hexagonal geometry and off-axis rotated crystal scans.

Each lattice is passed through a realistic microscope model adding finite-tip Gaussian blur, uneven background illumination, and random sensor noise.

### B. Data-Driven Continuous Symmetry Discovery
Instead of assuming $90^\circ$ square symmetry a priori, [src/symmetry.py](src/symmetry.py) tests candidate symmetries directly on raw image patches:
1. Circular patches are extracted and rotated continuously across $0^\circ\text{–}345^\circ$, reflected across mirror axes at $5^\circ$ steps, and tested under contrast inversion.
2. Each transformed patch distribution is compared against the original distribution, calibrated against a split-half null threshold computed from two halves of the same untouched image.

**Verified Symmetry Discoveries (6/6 Exact, Zero Priors):**
- Mixed Alloy (`45/55`) $\to$ **`D4`** (correctly rejects bright/dark swap due to uneven composition).
- Standard Square Grid & Striped Grid $\to$ **`D4 x Z2`**.
- Directional Chains ($J_x \neq J_y$) $\to$ **`D2 x Z2`** (automatically drops invalid $90^\circ$ invariance).
- Triangular Lattice $\to$ **`D6 x Z2`** (detects 6-fold symmetry).
- Tilted $25^\circ$ Square Scan $\to$ **`D4`** (pinpoints exact $115^\circ$ mirror axis).

### C. Self-Supervised Denoising & Symmetry-Pooled Codebook
Our encoder ([src/descriptors.py](src/descriptors.py)) learns strictly from noisy images:
1. **Isotropic Blind-Spot Denoiser (Noise2Self):** Random pixels are masked and predicted from surrounding neighbors. Because sensor noise is spatially independent, the network strips noise while preserving true atomic structure—and radially symmetric filters ensure zero artificial directional bias.
2. **Symmetry-Pooled Vector-Quantized CNN:** Pools features strictly over the discovered symmetry group $H$ to form a compact 12–20 motif visual dictionary alongside a continuous summary embedding.
3. **Coordinate-Free Peak Detection:** Automatic local-maximum peak finding (`detect_atom_centers_auto`) extracts atomic patches directly from raw tilted images with zero pre-known coordinates.

### Part 1 Key Results
- **5× Tighter Uncertainty & High-Noise Robustness:** On Mixed Alloy inference ($w_0 = 0.55$), our model recovers `0.57 ± 0.05` across sub-regions (**5× tighter** than raw k-means at `0.57 ± 0.25`) and holds `MAE = 0.050` up to extreme noise $\sigma = 0.40$ (where raw k-means degrades to `0.550`).
- **Outperforms Hardcoded Physics on Anisotropy:** On directional chains, 4-neighbor textbook rules (`R² = -0.123`) and hardcoded-$D_4$ CNNs (`R² = -0.002` hist / `0.144` emb) fail. Our symmetry-discovering model identifies `D2 x Z2`, achieves **`100%` classification accuracy (`R² = 0.988`, `s-SNR = 4.58`)**, and stays invariant under $180^\circ$ turns (`0.008` error) while remaining sensitive to $90^\circ$ turns (`1.163`).
- **Coordinate-Free & $25^\circ$-Tilted Scans:** Achieves `0.05` parameter recovery error across `0°` and `25°` auto-detected scans (vs. `0.15–0.35` for raw k-means).
- **Ablation Insights:** Zero-augmentation contrastive learning (VICReg) retains high rotational leakage (`0.75–0.99`), and continuous pose-predicting VAEs (rVAE) collapse onto a single angle mode on symmetric crystals—confirming the value of explicit data-driven symmetry discovery.

---

## 4. Part 2: Dynamic Switching Movies & Hidden Defects

In Part 2 ([src/spatiotemporal.py](src/spatiotemporal.py)), the input is a noisy, blurred, contrast-saturated switching movie driven by a cycling external field $E(t)$. The model must produce per-pixel descriptors that linearly capture:
1. **Six Switching Events:** Quiet interior (*bulk*), paused border (*wall at rest*), new domain birth (*nucleation*), advancing border (*wall motion*), two domains merging (*coalescence*), and shrinking island disappearance (*collapse*).
2. **Two Invisible Subsurface Defect Maps:**
   - **One-Way Bias $h(\mathbf{r})$:** Locally shifts switching thresholds asymmetrically, favoring $+1$ or $-1$.
   - **Weak Spots $\delta a(\mathbf{r})$:** Lower the switching barrier symmetrically and pin moving domain walls.

### Strictly Unsupervised Architecture (19 Named Channels)
Trained solely on unlabeled `(movie, E)` pairs without touching event labels or defect maps:
- **Channels 0–5 (Denoised Event Topology):** A 3-frame blind-spot denoiser removes movie noise without blurring sharp walls or tiny nuclei, followed by temporal flicker suppression to isolate all six events with crisp 1-to-1 channel readability.
- **Channels 6–18 (Hidden Defect Recovery):**
  - *Learned Homogeneous Dynamics Residual:* A shared network learns baseline defect-free motion; persistent local residuals expose hidden bias $h(\mathbf{r})$.
  - *Cycle-Resolved Switching Fields:* Measures the effective field at which each pixel flips in Cycle 1 (nucleation-dominated) and Cycle 2 (wall-motion-dominated).
  - *Multi-Scale Source Deconvolution:* Difference-of-Gaussians filtering on switching-field maps isolates point-source defect centers from outward-propagating domain walls.
  - *Metastable $P \approx 0$ Detector:* Identifies flat unpolarized pockets in 3-state first-order films.

### Part 2 Key Results (Exact Notebook 2 Evaluation Harness)

| Method | Event Accuracy (Score 1) | Channel Clarity (Score 2) | Hidden Bias $R^2(h)$ | Weak-Spot $R^2(\delta a)$ | Hidden Avg. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Physics Rules Baseline | 0.623 | 0.640 | 0.027 | 0.170 | 0.099 |
| Patch Clustering (K-Means) | 0.494 | 0.271 | 0.226 | 0.016 | 0.121 |
| Conv Autoencoder Baseline | 0.659 | 0.155 | 0.363 | 0.078 | 0.221 |
| **Ours (Strictly Unsupervised)** | **0.852** | **0.731** | **0.481** | **0.226** | **0.353** |

- **Double Noise ($\sigma = 0.60$):** Maintains `0.775` event accuracy and `0.337` hidden-defect fit (**3.7×** physics rules).
- **3-State First-Order Film:** Achieves `0.682` event accuracy and **`0.663` hidden-defect fit** (`R²(h) = 0.670`, `R²(da) = 0.655`), compared to `0.439 / 0.181` for physics rules.
- **Kinetic Parameter Distinction (Harder #4):** Achieves **`4.22×`** statistical-distance separation when kinetic or energetic parameters vary.

---

## 5. Interactive Application & Presentation Assets

- **Interactive Web App (`python3 serve_ui.py` $\to$ `http://127.0.0.1:8000/`):** Live simulation sandbox and complete benchmark explorer (responsive across desktop and mobile).
- **300-DPI Presentation Figures:** Six publication figures in [results/figures/](results/figures/).
- **Drop-In Submission Notebook:** [experiments/TrackB_Submission_Notebook.ipynb](experiments/TrackB_Submission_Notebook.ipynb).
