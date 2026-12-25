<p>
  <img src="https://raw.githubusercontent.com/mengxu98/figures/main/realm/py-realm.svg#gh-light-mode-only" width="320" alt="py-realm logo"/>
  <img src="https://raw.githubusercontent.com/mengxu98/figures/main/realm/py-realm-dark.svg#gh-dark-mode-only" width="320" alt="py-realm logo"/>
</p>

## **Overview**

`py-realm` implements **REALM** (**R**eciprocal **E**mbedding and **A**ffinity **L**earning on **M**anifolds) in Python for spatial and single-cell transcriptomics. The R package is available in [realm](https://github.com/mengxu98/realm).

<img src="https://raw.githubusercontent.com/mengxu98/figures/main/realm/realm.svg#gh-light-mode-only" alt="REALM workflow diagram"/>
<img src="https://raw.githubusercontent.com/mengxu98/figures/main/realm/realm-dark.svg#gh-dark-mode-only" alt="REALM workflow diagram"/>

## **Installation**

`py-realm` compiles a native C++17 shared library (`librealm_core`) at install time:

- **Linux (CI-verified)**: requires `g++` (C++17 with OpenMP).
- **macOS (CI-verified)**: requires Xcode Command Line Tools (`clang++`); install `brew install libomp` for OpenMP multithreading (falls back to single-threaded build without `libomp`).
- **Windows**: source builds require a C++17 compiler toolchain and are not yet CI-verified.

```bash
pip install git+https://github.com/mengxu98/py-realm.git
```

## **Quick Start**

```python
from realm import realm

# AnnData (spatial or scRNA-seq)
res = realm(adata, spatial_key="spatial", use_hvg=True, key_added="X_realm")

# Expression matrix (cells x genes) with or without spatial coordinates
res = realm(X, coords=coords, d=20)
res = realm(X, coords=None, d=20)
```

## **Cross-Language Consistency with R (`realm`)**

Both `py-realm` and `realm` compile the same C++17 solver (`realm_core.cpp`, `realm_kernels.h`), verified against a shared deterministic regression fixture under a two-layer contract:

- **Fixed graphs & solver core / explicit `omega` and `lam`**: Procrustes relative error `< 1e-4` (verified `<= 1.1e-6`), 15-NN neighborhood overlap `>= 0.99`, and matched downstream Leiden partitions (`ARI >= 0.99`).
- **Auto-calibrated mode (`omega="auto"`, `lam="auto"`)**: two-fold Noise2Self cross-fitting uses language-native RNGs, so coordinate equality is not guaranteed; validate monotone energy, PCG convergence, local k-NN overlap, and downstream clustering stability rather than distance Spearman alone.
