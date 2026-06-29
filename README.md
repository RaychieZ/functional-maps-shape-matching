# Functional Maps for Shape Matching on Triangulated Surfaces

This repository contains a Python implementation of a spectral **Functional Maps** pipeline for shape matching on triangulated surfaces. The project is based on my master's thesis work on shape analysis and non-rigid correspondence between 3D surfaces.

Instead of estimating a pointwise map directly, the method represents correspondence as a linear operator between spaces of functions on two shapes. This functional representation allows descriptor transfer, spectral regularization, and region-level correspondence recovery.

## Overview

The pipeline includes:

- Loading and preprocessing triangular meshes
- Mesh decimation and simple boundary closing for FAUST scans
- Cotangent Laplace-Beltrami discretization
- Mass-weighted eigenbasis computation
- Gaussian curvature, HKS, and WKS descriptor construction
- Heat-diffusion smoothing of curvature descriptors
- Functional map estimation in a truncated spectral basis
- Transfer of a source region to the target shape
- Visualization of spectral functions and transferred regions

## Example Results

### Preprocessed Source Mesh

![Closed source mesh](results/closed_source_mesh.png)

### Laplace-Beltrami Eigenfunction

![Eigenfunction](results/eigenfunction.png)

### Heat-Smoothed Curvature Descriptor

![Smoothed curvature](results/smoothed_curvature.png)

### Source Head Region

![Source head region](results/source_head_region.png)

### Transferred Head Region

![Transferred head region](results/transferred_head_region_clean.png)

## Method

Given two surfaces \(S_1\) and \(S_2\), the goal is to estimate a correspondence between them through a functional map

$$
C : L^2(S_1) \to L^2(S_2).
$$

After discretizing each surface and computing Laplace-Beltrami eigenbases \(\Phi_1\) and \(\Phi_2\), functions are represented by spectral coefficients. A descriptor function \(f\) on the source is projected as

$$
a = \Phi_1^\top M_1 f,
$$

where \(M_1\) is the mass matrix. The functional map transfers the coefficients by

$$
b = C a,
$$

and reconstructs the transferred function on the target as

$$
g = \Phi_2 b.
$$

The functional map \(C\) is estimated from corresponding descriptor pairs, including Gaussian curvature, Heat Kernel Signatures, and Wave Kernel Signatures.

## Repository Structure

~~~text
functional-maps-shape-matching/
├── README.md
├── demo.py
├── requirements.txt
├── src/
│   ├── load_mesh.py
│   ├── spectral.py
│   ├── descriptors.py
│   ├── solving.py
│   ├── errors.py
│   ├── plotting.py
│   ├── Dirac.py
│   ├── characteristic.py
│   └── gamma.py
├── results/
│   ├── closed_source_mesh.png
│   ├── eigenfunction.png
│   ├── smoothed_curvature.png
│   ├── source_head_region.png
│   └── transferred_head_region_clean.png
└── data/
~~~

## Installation

Clone the repository and install the required Python packages:

~~~bash
git clone https://github.com/YOUR_USERNAME/functional-maps-shape-matching.git
cd functional-maps-shape-matching
pip install -r requirements.txt
~~~

## Data

This demo uses meshes from the FAUST dataset. The dataset is not included in this repository.

After downloading the FAUST scans, place them under

~~~text
data/MPI-FAUST/training/scans/
~~~

or set the environment variable

~~~bash
export FAUST_DATA_DIR="/path/to/MPI-FAUST/training/scans"
~~~

The demo currently uses:

~~~text
tr_scan_000.ply
tr_scan_018.ply
~~~

## Running the Demo

Run:

~~~bash
python demo.py
~~~

The script will:

1. Load two FAUST meshes
2. Decimate and preprocess the meshes
3. Compute Laplace-Beltrami eigenfunctions
4. Construct curvature, HKS, and WKS descriptors
5. Estimate the functional map
6. Transfer a source head region to the target mesh
7. Save visualizations to the `results/` folder

Example output:

~~~text
C: (80, 80)
remove_constant_used: True
raw selected: 305
clean selected: 105
dilated selected: 132
Demo completed successfully.
Results saved in ./results/
~~~

## Notes

This is a research-oriented implementation intended for demonstrating the main computational pipeline behind functional maps. The quality of the recovered correspondence depends on mesh preprocessing, descriptor quality, basis size, regularization, and the intrinsic symmetry of the shapes.

The current version focuses on a clean, reproducible end-to-end demo rather than a fully optimized production implementation.

## References

- Ovsjanikov et al., *Functional Maps: A Flexible Representation of Maps Between Shapes*, 2012.
- Sun, Ovsjanikov, and Guibas, *A Concise and Provably Informative Multi-Scale Signature Based on Heat Diffusion*, 2009.
- Aubry, Schlickewei, and Cremers, *The Wave Kernel Signature: A Quantum Mechanical Approach to Shape Analysis*, 2011.
