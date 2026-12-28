import numpy as np
import pytest
from scipy import sparse
from realm import (
    REALMConfig,
    build_local_affinity_graph,
    check_single_cluster,
    diffuse_embedding,
    estimate_spatial_weight,
    realm,
)
from realm._core import _subspace_basis


def _synthetic_spatial(n: int = 240, g: int = 80, seed: int = 7):
    rng = np.random.default_rng(seed)
    n_half = n // 2
    coords = np.vstack(
        [
            rng.normal(loc=(0.0, 0.0), scale=0.6, size=(n_half, 2)),
            rng.normal(loc=(4.0, 0.0), scale=0.6, size=(n - n_half, 2)),
        ]
    )
    w1 = rng.normal(0.0, 1.0, size=(3, g))
    w2 = rng.normal(0.0, 1.0, size=(3, g))
    x1 = (
        rng.normal(0.0, 1.0, size=(n_half, 3)) @ w1
        + 2.0
        + rng.normal(0.0, 0.3, size=(n_half, g))
    )
    x2 = (
        rng.normal(0.0, 1.0, size=(n - n_half, 3)) @ w2
        - 2.0
        + rng.normal(0.0, 0.3, size=(n - n_half, g))
    )
    X = np.vstack([x1, x2])
    return X, coords


def test_realm_spatial_monotonic_and_connected():
    X, coords = _synthetic_spatial()
    cfg = REALMConfig(d=12, check_connectivity=True, seed=11)
    res = realm(X, coords=coords, config=cfg)
    assert res.embedding.shape == (240, 12)
    assert res.gene_basis.shape == (80, 12)
    assert res.energy_monotone
    assert res.energy_final <= res.energy_init + 1e-8
    assert res.n_components_final == res.n_components_init
    assert res.trajectory[-1]["max_cg_rel_residual"] < 1e-4
    assert res.core_embedding is not None and res.core_embedding.shape == (240, 12)
    gram = res.gene_basis.T @ res.gene_basis
    assert np.allclose(gram, np.eye(12), atol=1e-6)
    assert res.affinity is None
    assert res.expression_affinity is None
    assert res.spatial_affinity is None


def test_realm_nonspatial_scrna_mode():
    X, _ = _synthetic_spatial()
    res = realm(X, coords=None, omega=0.0, d=10, seed=19)
    assert res.embedding.shape == (240, 10)
    assert res.energy_monotone
    assert res.trajectory[-1]["max_cg_rel_residual"] < 1e-4


def test_realm_deterministic_reproducibility():
    X, coords = _synthetic_spatial()
    r1 = realm(X, coords=coords, d=10, seed=29)
    r2 = realm(X, coords=coords, d=10, seed=29)
    assert np.allclose(r1.embedding, r2.embedding, atol=1e-12)
    assert np.isclose(r1.energy_final, r2.energy_final, atol=1e-12)


def test_realm_return_graphs_and_local_affinity_helper():
    X, coords = _synthetic_spatial()
    r_base = realm(X, coords=coords, d=10, seed=11)
    r_g = realm(X, coords=coords, d=10, seed=11, return_graphs=True)
    assert np.allclose(r_base.embedding, r_g.embedding, atol=1e-12)
    assert np.isclose(r_base.energy_final, r_g.energy_final, atol=1e-12)
    for mat in (r_g.affinity, r_g.expression_affinity, r_g.spatial_affinity):
        assert sparse.isspmatrix_csr(mat)
        assert mat.shape == (240, 240)
        assert np.all(mat.data > 0.0)
        diff = (mat - mat.T).toarray()
        assert np.max(np.abs(diff)) < 1e-12
    w = (
        r_g.spatial_trust
        if r_g.spatial_trust is not None
        else np.full(240, r_g.omega_eff)
    )
    W_ij = 0.5 * (w[:, None] + w[None, :])
    fused = (
        W_ij * r_g.spatial_affinity.toarray()
        + (1.0 - W_ij) * r_g.expression_affinity.toarray()
    )
    assert np.allclose(r_g.affinity.toarray(), fused, atol=1e-12)

    r_ns = realm(X, coords=None, omega=0.0, d=10, seed=11, return_graphs=True)
    assert r_ns.spatial_affinity is None
    assert np.allclose(
        r_ns.affinity.toarray(), r_ns.expression_affinity.toarray(), atol=1e-12
    )

    g_loc = build_local_affinity_graph(r_base.embedding, k=15, seed=11)
    assert sparse.isspmatrix_csr(g_loc)
    assert g_loc.shape == (240, 240)
    assert np.all(g_loc.data > 0.0)
    assert np.max(np.abs((g_loc - g_loc.T).toarray())) < 1e-12


def test_realm_object_return_graphs():
    anndata = pytest.importorskip("anndata")
    X, coords = _synthetic_spatial(n=120, g=40, seed=17)
    ad = anndata.AnnData(X=X)
    ad.obsm["spatial"] = coords
    res_ad = realm(ad, d=8, seed=11, return_graphs=True)
    assert ad.obsm["X_realm"].shape == (120, 8)
    assert np.allclose(ad.obsm["X_realm"], res_ad.embedding)
    for k in (
        "X_realm_affinity",
        "X_realm_expression_affinity",
        "X_realm_spatial_affinity",
    ):
        assert k in ad.obsp
        assert sparse.isspmatrix_csr(ad.obsp[k])
        assert ad.obsp[k].shape == (120, 120)


def test_subspace_basis_matches_qr_and_handles_ill_conditioned():
    rng = np.random.default_rng(41)
    Z1 = rng.normal(0.0, 1.0, size=(300, 12))
    Z2 = Z1 + 0.15 * rng.normal(0.0, 1.0, size=(300, 12))
    c1, r1 = _subspace_basis(Z1, 12)
    c2, r2 = _subspace_basis(Z2, 12)
    cross_fast = r2 @ (c2.T @ c1) @ r1.T
    delta_fast = float(
        np.sqrt(max(0.0, 1.0 - float(np.sum(cross_fast * cross_fast)) / 12.0))
    )

    q1, _ = np.linalg.qr(Z1 - Z1.mean(axis=0, keepdims=True), mode="reduced")
    q2, _ = np.linalg.qr(Z2 - Z2.mean(axis=0, keepdims=True), mode="reduced")
    cross_qr = q2.T @ q1
    delta_qr = float(np.sqrt(max(0.0, 1.0 - float(np.sum(cross_qr * cross_qr)) / 12.0)))
    assert abs(delta_fast - delta_qr) < 1e-12

    Z_rank_def = Z1.copy()
    Z_rank_def[:, -1] = Z_rank_def[:, 0]
    c_rd, r_rd = _subspace_basis(Z_rank_def, 12)
    assert np.allclose(r_rd, np.eye(12))
    assert c_rd.shape == (300, 12)


def test_diffuse_embedding_identity_and_smoothing():
    X, coords = _synthetic_spatial(n=180, g=60, seed=13)
    res = realm(X, coords=coords, d=10, seed=11, return_graphs=True)
    Z0 = diffuse_embedding(res.embedding, res.affinity, omega=0.0, steps=2)
    Z_zero_steps = diffuse_embedding(res.embedding, res.affinity, omega=0.6, steps=0)
    assert np.array_equal(Z0, res.embedding)
    assert np.array_equal(Z_zero_steps, res.embedding)
    assert Z0 is not res.embedding

    Z_sm = diffuse_embedding(res.embedding, res.affinity, omega=0.6, steps=2)
    assert Z_sm.shape == res.embedding.shape
    assert np.all(np.isfinite(Z_sm))
    assert not np.allclose(Z_sm, res.embedding)
    assert float(np.var(Z_sm)) < float(np.var(res.embedding))

    with pytest.raises(ValueError):
        diffuse_embedding(res.embedding, res.affinity, omega=1.5, steps=1)
    with pytest.raises(ValueError):
        diffuse_embedding(res.embedding, res.affinity, omega=0.6, steps=-1)


def test_check_single_cluster_homogeneous_vs_structured():
    rng = np.random.default_rng(73)
    n, g = 240, 50
    coords_null = rng.uniform(0.0, 10.0, size=(n, 2))
    grad = np.outer(coords_null[:, 0], rng.normal(0.0, 0.8, size=g))
    X_null = grad + rng.normal(0.0, 1.0, size=(n, g))
    fake_labels = np.repeat([0, 1, 2], n // 3)
    g_null = check_single_cluster(
        X_null, coords_null, labels=fake_labels, k=16, n_permutations=19, seed=11
    )
    assert g_null["is_single_cluster"] is True
    assert g_null["has_structure"] is False
    assert np.all(g_null["labels"] == 0)

    X_str, coords_str = _synthetic_spatial(n=240, g=60, seed=7)
    cand_labels = np.repeat([0, 1], 120)
    g_str = check_single_cluster(
        X_str, coords_str, labels=cand_labels, k=16, n_permutations=19, seed=11
    )
    assert g_str["is_single_cluster"] is False
    assert g_str["has_structure"] is True
    assert np.array_equal(g_str["labels"], cand_labels)

    # Verify sparse input matches dense input exactly
    g_str_sp = check_single_cluster(
        sparse.csr_matrix(X_str),
        coords_str,
        labels=cand_labels,
        k=16,
        n_permutations=19,
        seed=11,
    )
    assert np.isclose(g_str["mean_coherence"], g_str_sp["mean_coherence"], atol=1e-12)
    assert np.isclose(g_str["max_coherence"], g_str_sp["max_coherence"], atol=1e-12)


def test_sparse_implicit_csr_and_inexact_cg_parity():
    rng = np.random.default_rng(101)
    n, g = 300, 120
    X_dense = np.zeros((n, g), dtype=np.float32)
    mask = rng.random((n, g)) < 0.10  # 10% density triggers implicit CSR path
    X_dense[mask] = rng.exponential(1.5, size=int(mask.sum())).astype(np.float32)
    X_dense[: n // 2, :20] += (rng.random((n // 2, 20)) < 0.15) * 2.5
    X_dense[n // 2 :, 20:40] += (rng.random((n - n // 2, 20)) < 0.15) * 2.5
    coords = np.vstack(
        [
            rng.normal((0.0, 0.0), 0.7, (n // 2, 2)),
            rng.normal((3.5, 0.0), 0.7, (n - n // 2, 2)),
        ]
    )
    X_sp = sparse.csr_matrix(X_dense)
    r_dense = realm(
        X_dense,
        coords=coords,
        d=12,
        seed=11,
        inexact_cg=False,
        mixed_precision_pcg=False,
        cg_tol=1e-6,
    )
    r_sparse = realm(
        X_sp,
        coords=coords,
        d=12,
        seed=11,
        inexact_cg=False,
        mixed_precision_pcg=False,
        cg_tol=1e-6,
    )
    assert r_sparse.energy_monotone and r_sparse.cg_converged
    rel_e = abs(r_sparse.energy_final - r_dense.energy_final) / (
        abs(r_dense.energy_final) + 1e-12
    )
    assert rel_e < 1e-5
    u, _, vt = np.linalg.svd(
        r_sparse.embedding.T @ r_dense.embedding, full_matrices=False
    )
    assert np.max(np.abs(r_sparse.embedding @ (u @ vt) - r_dense.embedding)) < 1e-3

    r_inex = realm(
        X_sp, coords=coords, d=12, seed=11, inexact_cg=True, mixed_precision_pcg=True
    )
    assert r_inex.energy_monotone and r_inex.cg_converged
    assert r_inex.total_cg_iters <= r_sparse.total_cg_iters
    u2, _, vt2 = np.linalg.svd(
        r_inex.embedding.T @ r_sparse.embedding, full_matrices=False
    )
    assert np.max(np.abs(r_inex.embedding @ (u2 @ vt2) - r_sparse.embedding)) < 2e-2


def test_high_dimension_d_gt_30_and_reject_legacy_n_jobs():
    X, coords = _synthetic_spatial(n=120, g=80, seed=13)
    res = realm(X, coords=coords, d=32, max_iters=3, seed=11, cores=2)
    assert res.embedding.shape == (120, 32)
    assert res.gene_basis.shape == (80, 32)
    assert res.energy_monotone and res.cg_converged
    with pytest.raises(TypeError):
        realm(X, coords=coords, d=8, n_jobs=2)


def test_realm_auto_omega_noise2self():
    rng = np.random.default_rng(7)
    k_dom, per_dom, g = 6, 50, 80
    n = k_dom * per_dom
    centers = [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0), (0.0, 5.0), (5.0, 5.0), (10.0, 5.0)]
    coords = np.vstack(
        [rng.normal(loc=c, scale=0.6, size=(per_dom, 2)) for c in centers]
    )
    mus = rng.normal(0.0, 1.2, size=(k_dom, g))
    X = np.vstack(
        [mus[c] + rng.normal(0.0, 1.5, size=(per_dom, g)) for c in range(k_dom)]
    )
    est_str = estimate_spatial_weight(X, coords, k_spat="auto", seed=11, cores=2)
    coords_shuf = coords[rng.permutation(n)]
    est_null = estimate_spatial_weight(X, coords_shuf, k_spat="auto", seed=11, cores=2)
    assert 0.0 <= est_null["omega"] < est_str["omega"] <= 0.65
    assert est_null["omega"] < 0.15
    assert est_str["omega"] > 0.50

    r_auto = realm(X, coords=coords, omega="auto", lam="auto", d=10, seed=11, cores=2)
    assert r_auto.embedding.shape == (n, 10)
    assert r_auto.energy_monotone and r_auto.cg_converged
    assert np.isclose(r_auto.omega_eff, est_str["omega"], atol=1e-12)
    assert np.isclose(r_auto.lam_eff, est_str["lam"], atol=1e-12)
    assert r_auto.k_spat_eff == est_str["k_spat"]
    assert 2.5 <= r_auto.lam_eff <= 9.0
    assert np.isclose(np.sqrt(np.mean(r_auto.embedding**2)), 1.0, atol=1e-6)

    for mode in ("zm_z", "zm_xwg", "none"):
        rm = realm(X, coords=coords, d=10, seed=11, cores=2, dual_readout=mode)
        assert rm.embedding.shape == (n, 10) and rm.energy_monotone

    r_auto_ns = realm(X, coords=None, omega="auto", lam="auto", d=10, seed=11, cores=2)
    assert r_auto_ns.omega_eff == 0.0
    assert r_auto_ns.lam_eff == 3.5
    assert r_auto_ns.energy_monotone

    r_sp = realm(
        sparse.csr_matrix(X),
        coords=coords,
        omega="auto",
        lam="auto",
        d=10,
        seed=11,
        cores=2,
    )
    assert r_sp.energy_monotone
    assert abs(r_sp.omega_eff - r_auto.omega_eff) < 1e-2
    assert abs(r_sp.lam_eff - r_auto.lam_eff) < 1e-2


def test_realm_adaptive_components_and_ablation_flags():
    X, coords = _synthetic_spatial(n=240, g=80, seed=7)
    r_full = realm(X, coords=coords, d=10, seed=11, cores=2)
    assert r_full.energy_monotone and r_full.cg_converged
    assert 0.0 <= r_full.r2_self <= 1.0
    assert r_full.spatial_trust is not None
    assert r_full.spatial_trust.shape == (240,)
    assert np.all(r_full.spatial_trust > 0.0)
    assert np.all(r_full.spatial_trust <= r_full.omega_eff + 1e-12)

    # Disabling per-cell spatial gate yields uniform omega_eff fusion
    r_nogate = realm(
        X,
        coords=coords,
        d=10,
        seed=11,
        cores=2,
        spatial_gate_eta=0.0,
        return_graphs=True,
    )
    assert r_nogate.energy_monotone and np.allclose(
        r_nogate.spatial_trust, r_nogate.omega_eff, atol=1e-12
    )
    fused = (
        r_nogate.omega_eff * r_nogate.spatial_affinity
        + (1.0 - r_nogate.omega_eff) * r_nogate.expression_affinity
    ).toarray()
    assert np.allclose(r_nogate.affinity.toarray(), fused, atol=1e-12)

    # Ablation flags: freeze_p, zero Schatten dispersion, zero EB shrinkage, centroid (rank 0)
    for kw in (
        dict(freeze_p=True),
        dict(schatten_kappa_lam=0.0),
        dict(eb_shrink=0.0),
        dict(subspace_rank=0),
        dict(use_macro=False),
        dict(update_edges=False),
    ):
        ra = realm(X, coords=coords, d=10, seed=11, cores=2, **kw)
        assert ra.embedding.shape == (240, 10)
        assert ra.energy_monotone and ra.cg_converged


def test_zero_expression_with_spatial_coords():
    rng = np.random.default_rng(17)
    X0 = np.zeros((30, 10), dtype=np.float32)
    coords0 = rng.normal(size=(30, 2)).astype(np.float32)
    res = realm(X0, coords=coords0, d=6, max_iters=4, seed=11, cores=1)
    assert res.embedding.shape == (30, 6)
    assert res.energy_monotone and res.cg_converged
    assert np.all(np.isfinite(res.embedding))


def test_spatial_noise_temperature_modulation():
    rng = np.random.default_rng(23)
    n, g = 220, 80
    coords = np.column_stack([rng.uniform(0, 10, n), rng.uniform(0, 10, n)])
    sig = np.outer(coords[:, 0] > 5.0, rng.normal(0.0, 0.35, g))
    X_low = sig + rng.normal(0.0, 1.5, size=(n, g))
    r_mod = realm(X_low, coords=coords, d=10, seed=11, cores=2)
    r_uni = realm(X_low, coords=coords, d=10, seed=11, cores=2, spatial_noise_kappa=0.0)
    assert r_mod.energy_monotone and r_mod.cg_converged
    assert r_uni.energy_monotone and r_uni.cg_converged
    assert r_mod.r2_self < 0.19
    assert not np.allclose(r_mod.embedding, r_uni.embedding)

    # Exact rank-d matrix (zero reconstruction residual) must remain finite
    U = rng.normal(size=(80, 6))
    V = rng.normal(size=(6, 20))
    res_exact = realm(U @ V, coords=coords[:80], d=6, seed=11, cores=2)
    assert res_exact.energy_monotone and np.all(np.isfinite(res_exact.embedding))
