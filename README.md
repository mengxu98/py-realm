<p>
  <img src="https://raw.githubusercontent.com/mengxu98/figures/main/realm/py-realm.svg#gh-light-mode-only" width="320" alt="py-realm logo"/>
  <img src="https://raw.githubusercontent.com/mengxu98/figures/main/realm/py-realm-dark.svg#gh-dark-mode-only" width="320" alt="py-realm logo"/>
</p>

## **Overview**

`py-realm` implements **REALM** (**R**eciprocal **E**mbedding and **A**ffinity **L**earning on **M**anifolds) in Python for spatial and single-cell transcriptomics. The R package is available in [realm](https://github.com/mengxu98/realm).

<img src="https://raw.githubusercontent.com/mengxu98/figures/main/realm/realm.svg#gh-light-mode-only" alt="REALM workflow diagram"/>
<img src="https://raw.githubusercontent.com/mengxu98/figures/main/realm/realm-dark.svg#gh-dark-mode-only" alt="REALM workflow diagram"/>

## **Installation**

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
