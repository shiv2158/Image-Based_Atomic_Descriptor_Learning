# 2.6 Automated learning of atomic or mesoscale descriptors (Rama Vasudevan, ORNL)

## Challenge

Develop an automated method to learn descriptors for atomically or mesoscopically resolved images that respects symmetry constraints and has similar performance to textbook/physics-based descriptors.

## Input

* Ising model simulations (generated inside notebook 1)
* Notebook with baseline methods

## Expected output

* A computationally efficient method for learning atomic-scale descriptors that can accept images as input
* The method must be competitive with traditional physics-based descriptors, and learn without the need to impose physics a priori (such as symmetry) in new situations (such as, e.g., adding next-nearest neighbor interactions to the model)
* Performance can be gauged by distinguishability of the system under choice of descriptors for different parameters chosen in the Ising model

## Notebooks

* **Notebook 1:** [13_00_Knowledge_Extraction_FeSeTe.ipynb](13_00_Knowledge_Extraction_FeSeTe.ipynb). This is the main challenge. It simulates an Ising-type lattice model of the FeSe$_x$Te$_{1-x}$ surface, renders it as an STM-like image, and compares a physics codebook (the 12 symmetry-distinct nearest-neighbor configurations) with a k-means codebook learned from image windows. Both are scored by how well the statistical distance between configuration histograms recovers the interaction energy.
* **Notebook 2:** [spatiotemporal_descriptor_challenge.ipynb](spatiotemporal_descriptor_challenge.ipynb). The spatiotemporal extension of the problem is in notebook 2, with a 2-4-6 Landau model and Landau–Khalatnikov dynamics that simulates PFM-like movies of ferroelectric switching in a film with defects. The task there is to learn descriptors of what happens locally in space and time (nucleation, domain wall motion, coalescence) that are as readable as a physics-based list of events, with a rule-based enumeration of events and k-means on space-time patches as the baselines.

Notebook 1 needs `pycroscopy` and `sidpy` (it installs them if they are missing). Notebook 2 needs `numpy`, `scipy`, `scikit-learn` and `matplotlib`, and optionally `torch` for the learned starter model.

## Contacts

Rama Vasudevan (vasudevanrk@ornl.gov)
