import numpy as np
import pytest
from scipy import sparse
from threadpoolctl import threadpool_info

from realm import build_local_affinity_graph, estimate_spatial_weight, realm
from realm import _core


def _blas_state():
    return {
        pool["filepath"]: pool["num_threads"]
        for pool in threadpool_info()
        if pool["user_api"] == "blas"
    }


def _check_graph(a, b):
    assert a.shape == b.shape
    for name in ("indptr", "indices", "data"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


@pytest.mark.parametrize("implicit", [False, True])
def test_parallel_reductions_reproduce_fit(implicit):
    rng = np.random.default_rng(530)
    n = 2053
    x = rng.standard_normal((n, 96))
    if implicit:
        x[rng.random(x.shape) < 0.9] = 0
        x = sparse.csr_matrix(x)
    xy = rng.normal(size=(n, 2))
    options = dict(
        coords=xy,
        seed=19,
        d=20,
        max_iters=3,
        mixed_precision_pcg=not implicit,
        return_graphs=True,
    )
    reference = realm(x, cores=1, **options)
    for cores in (2, 4, 8):
        result = realm(x, cores=cores, **options)
        assert result.openmp_threads == (cores if result.backend == "cpp_openmp" else 1)
        assert result.energy_final == reference.energy_final
        assert result.total_cg_iters == reference.total_cg_iters
        assert result.max_cg_rel_residual == reference.max_cg_rel_residual
        assert result.r2_self == reference.r2_self
        for name in ("embedding", "gene_basis", "core_embedding", "spatial_trust"):
            np.testing.assert_array_equal(
                getattr(result, name), getattr(reference, name)
            )
        for name in ("affinity", "expression_affinity", "spatial_affinity"):
            _check_graph(getattr(reference, name), getattr(result, name))


def test_native_fit_uses_one_blas_thread_and_restores_state(monkeypatch):
    rng = np.random.default_rng(736)
    x = rng.normal(size=(367, 242))
    xy = rng.normal(size=(len(x), 2))
    lib = _core._load_core_lib()
    initial = lib.realm_get_max_threads(), _blas_state()
    fit = _core._fit_arrays
    calls = []

    def check_fit(*args, **kwargs):
        assert all(value == 1 for value in _blas_state().values())
        calls.append(lib.realm_get_max_threads())
        return fit(*args, **kwargs)

    monkeypatch.setattr(_core, "_fit_arrays", check_fit)
    baseline = realm(x, coords=xy, seed=19, cores=1)
    for cores in (4, 8):
        calls.clear()
        result = realm(x, coords=xy, seed=19, cores=cores)
        assert calls and set(calls) == {result.openmp_threads}
        np.testing.assert_array_equal(result.embedding, baseline.embedding)
        assert (lib.realm_get_max_threads(), _blas_state()) == initial
        est = estimate_spatial_weight(x, xy, seed=19, cores=cores)
        assert est == estimate_spatial_weight(x, xy, seed=19, cores=1)
        assert (lib.realm_get_max_threads(), _blas_state()) == initial
        _check_graph(
            build_local_affinity_graph(result.embedding, cores=cores),
            build_local_affinity_graph(result.embedding, cores=1),
        )
        assert (lib.realm_get_max_threads(), _blas_state()) == initial

    def fail_fit(*args, **kwargs):
        raise RuntimeError("injected SVD failure")

    monkeypatch.setattr(_core, "_fit_arrays", fail_fit)
    with pytest.raises(RuntimeError, match="injected SVD failure"):
        realm(x, coords=xy, seed=19, cores=4)
    assert (lib.realm_get_max_threads(), _blas_state()) == initial


def test_spatial_neighbors_resolve_distance_ties_by_row():
    index = np.arange(193)
    xy = np.column_stack((index % 17, index // 17))
    xy[::23] = 0
    squared = np.sum((xy[:, None, :] - xy[None, :, :]) ** 2, axis=2).astype(float)
    np.fill_diagonal(squared, np.inf)
    nearest = np.argsort(squared, axis=1, kind="stable")[:, :6]
    expected = np.zeros_like(squared, dtype=bool)
    expected[index[:, None], nearest] = True
    graph = build_local_affinity_graph(xy, k=6, cores=2)
    np.testing.assert_array_equal(graph.toarray() != 0, expected | expected.T)


def test_proposals_match_recorded_decisions():
    x, xy = (
        np.random.default_rng(391).normal(size=(124, 45)),
        np.arange(248).reshape(-1, 2),
    )
    result = realm(x, coords=xy, seed=29, cores=2)
    assert result.cg_converged and result.n_iters_run > 0
    for prev, item in zip(result.trajectory, result.trajectory[1:]):
        proposal = item["proposal"]
        rollback = not np.isfinite(proposal) or proposal > prev["energy"] + 1e-8
        assert item["rollback"] == rollback
        assert item["energy"] == (prev["energy"] if rollback else proposal)


@pytest.mark.parametrize("representation", ["c", "fortran", "view", "csr"])
def test_float32_input_matches_double_and_stays_intact(representation, monkeypatch):
    rng = np.random.default_rng(624)
    x = rng.normal(size=(361, 85)).astype(np.float32)
    xy = rng.normal(size=(len(x), 2))
    if representation == "fortran":
        x = np.asfortranarray(x)
    elif representation == "view":
        x = x[:, ::2]
    elif representation == "csr":
        x[np.abs(x) < 1.6] = 0
        x = sparse.csr_matrix(x)
    source = x.data if sparse.issparse(x) else x
    before = source.copy()
    source.flags.writeable = False
    opts = dict(coords=xy, d=12, seed=11, cores=2, max_iters=4, return_graphs=True)
    reference = realm(x.astype(np.float64), **opts)
    lib = _core._load_core_lib()
    run = lib.realm_fit_run
    layouts = []

    def inspect_input(*args):
        layouts.append(args[4])
        if representation == "c" and args[4] == 2:
            assert args[3].value == source.ctypes.data
        return run(*args)

    monkeypatch.setattr(lib, "realm_fit_run", inspect_input)
    result = realm(x, **opts)
    assert layouts == [2]
    assert result.trajectory == reference.trajectory
    np.testing.assert_array_equal(source, before)
    np.testing.assert_array_equal(result.embedding, reference.embedding)
    np.testing.assert_array_equal(result.gene_basis, reference.gene_basis)
    _check_graph(result.affinity, reference.affinity)
    assert estimate_spatial_weight(x, xy, cores=2) == estimate_spatial_weight(
        x.astype(np.float64), xy, cores=2
    )
    assert layouts == [2, 2, 0]
