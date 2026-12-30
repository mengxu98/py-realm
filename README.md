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

Use a dense or sparse cell-by-gene expression matrix. Match the optional coordinates to its row order.

```python
import numpy as np
from realm import realm

i = np.arange(257)
a, b = i[:, None], np.arange(1, 49)
X = ((a * 31 + b * 19 + a * b) % 149) / 128 + 4 * ((a // 86) == (b % 3))
xy = np.column_stack((i % 17, i // 17))
fit = realm(X, coords=xy)
print(fit.embedding.shape)
```

For non-spatial matrix input, call `realm(X)`. For AnnData, `realm(adata)` also saves the embedding in `adata.obsm["X_realm"]`.
