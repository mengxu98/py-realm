import numpy as np
from scipy.spatial.distance import pdist

from realm import realm


def _deterministic_fixture(n: int = 120, g: int = 40):
    i = np.arange(1, n + 1, dtype=np.float64)[:, None]
    j = np.arange(1, g + 1, dtype=np.float64)[None, :]
    grp = ((np.arange(n) * 3) // n).astype(np.int64)
    coords = np.column_stack(
        [
            (grp * 4.0) + np.cos(0.7 * i[:, 0]) * 0.6 + 0.15 * np.sin(1.9 * i[:, 0]),
            np.sin(0.5 * i[:, 0]) * 0.6 + 0.15 * np.cos(2.3 * i[:, 0]),
        ]
    )
    X = (
        1.5 * np.cos(0.35 * (grp[:, None] + 1.0) * j)
        + 0.45 * np.sin(0.17 * i + 0.29 * j)
        + 0.25 * np.cos(0.61 * i * (j % 5 + 1.0))
    )
    return X, coords


def test_cross_language_deterministic_parity_nonspatial():
    X, _ = _deterministic_fixture()
    res = realm(
        X,
        coords=None,
        d=8,
        omega=0.0,
        lam=3.5,
        k_spat=6,
        k_expr=12,
        seed=11,
        cores=1,
        check_connectivity=True,
    )
    assert res.energy_monotone
    assert res.cg_converged
    assert res.n_components_final == res.n_components_init
    assert res.k_macro == 3
    assert res.n_iters_run == 5
    assert np.isclose(res.energy_init, -11.6481384, atol=1e-3)
    assert np.isclose(res.energy_final, -22.4467950, atol=1e-3)
    dists = pdist(res.embedding)
    assert np.isclose(float(dists.mean()), 3.602577, atol=1e-3)
    assert np.isclose(float(np.median(dists)), 4.617238, atol=1e-3)
    assert np.isclose(float(np.quantile(dists, 0.9)), 5.166597, atol=1e-3)


def test_cross_language_deterministic_parity_spatial():
    X, coords = _deterministic_fixture()
    res = realm(
        X,
        coords=coords,
        d=8,
        omega=0.6,
        lam=3.5,
        k_spat=6,
        k_expr=12,
        seed=11,
        cores=1,
        check_connectivity=True,
    )
    assert res.energy_monotone
    assert res.cg_converged
    assert res.n_components_final == res.n_components_init
    assert res.k_macro == 3
    assert res.n_iters_run == 5
    assert np.isclose(res.energy_init, -5.8606566, atol=1e-3)
    assert np.isclose(res.energy_final, -16.9236502, atol=1e-3)
    dists = pdist(res.embedding)
    assert np.isclose(float(dists.mean()), 3.535587, atol=1e-3)
    assert np.isclose(float(np.median(dists)), 4.725518, atol=1e-3)
    assert np.isclose(float(np.quantile(dists, 0.9)), 5.070504, atol=1e-3)
