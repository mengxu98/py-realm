from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy import sparse

import realm as package
from realm import _build
from realm import (
    build_local_affinity_graph,
    estimate_spatial_weight,
    realm,
)


def test_public_interface():
    assert set(package.__all__) == {
        "REALMConfig",
        "REALMResult",
        "build_local_affinity_graph",
        "estimate_spatial_weight",
        "realm",
    }
    assert all(callable(getattr(package, name)) for name in package.__all__)


def inputs():
    i = np.arange(1, 54, dtype=float)
    a, b = i[:, None], np.arange(1, 12)
    x = (a * 31 + b * 19 + a * b * 7 + a * a * 3 + 38 * (a**3 + b**2 * a)) % 149
    xy = np.c_[i * 37 % 101 + i * i / 8192, i * i * 13 % 97 + i / 1024]
    return x / 128, xy


def test_copy_only_reuses_eligible_storage():
    x, xy = inputs()
    original = x.astype("f")
    work = original.copy()
    ref = realm(work, xy, d=4)
    np.testing.assert_array_equal(work, original)
    res = realm(work, xy, d=4, copy_x=False)
    np.testing.assert_array_equal(ref.embedding, res.embedding)
    assert not np.array_equal(work, original)
    for view in (original.copy(), np.asfortranarray(original)):
        if view.flags.c_contiguous:
            view.flags.writeable = False
        fit = realm(view, xy, d=4, copy_x=False)
        np.testing.assert_array_equal(fit.embedding, ref.embedding)
        np.testing.assert_array_equal(view, original)


def test_sparse_expression_avoids_dense_conversion(monkeypatch):
    x, xy = inputs()

    def reject(*args, **kwargs):
        pytest.fail("unexpected dense conversion")

    monkeypatch.setattr(sparse.csr_matrix, "toarray", reject)
    data = sparse.csr_matrix(x)
    realm(data, xy, d=4)
    estimate_spatial_weight(data, xy)
    with pytest.raises(ValueError, match="256 MiB"):
        build_local_affinity_graph(sparse.csr_matrix((65537, 512)))


def test_invalid_fitting_arguments():
    x, xy = inputs()
    for key, value in (
        ("return_graphs", 1),
        ("copy_x", None),
        ("spatial_noise_kappa", -1),
        ("local_bandwidth", np.nan),
    ):
        with pytest.raises(ValueError, match=key):
            realm(x, xy, d=4, **{key: value})
    with pytest.raises(TypeError, match="retun_graphs"):
        realm(x, xy, retun_graphs=True)


def test_scalar_options():
    x, xy = inputs()
    for key, value in (
        ("cores", 1.5),
        ("cores", True),
        ("cores", 0),
        ("k_spat", True),
        ("omega", "0.5"),
        ("lam", np.bool_(True)),
        ("dual_readout", ["none"]),
        ("spatial_noise_kappa", "1"),
    ):
        with pytest.raises(ValueError, match=key):
            realm(x, xy, d=4, **{key: value})
    with pytest.raises(TypeError, match="cores"):
        realm(x, n_jobs=1)


def test_named_coordinates_follow_expression_rows():
    pd = pytest.importorskip("pandas")
    x, xy = inputs()
    labels = [f"cell{i}" for i in range(len(x))]
    frame = pd.DataFrame(x, index=labels)
    coords = pd.DataFrame(xy, index=labels)
    ref = realm(x, xy, d=4, omega=0.55)
    for table in (coords.iloc[::-1], pd.DataFrame(xy)):
        fit = realm(frame, table, d=4, omega=0.55)
        np.testing.assert_array_equal(fit.embedding, ref.embedding)
        assert estimate_spatial_weight(frame, table) == estimate_spatial_weight(x, xy)
    for bad in ("unknown", labels[1], None, ""):
        invalid = coords.rename(index={labels[0]: bad})
        with pytest.raises(ValueError, match="coords"):
            realm(frame, invalid, d=4)
        with pytest.raises(ValueError, match="coords"):
            estimate_spatial_weight(frame, invalid)


def test_anndata_refit_only_replaces_owned_graphs(tmp_path):
    ad = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    x, xy = inputs()
    data = ad.AnnData(x)
    assert realm(data, d=4).omega_eff == 0
    with pytest.raises(ValueError, match="spatial_key"):
        realm(data, spatial_key="spatial", d=4)
    with pytest.raises(ValueError, match="use_hvg"):
        realm(data, use_hvg="false", d=4)
    coords = pd.DataFrame(xy, index=data.obs_names)
    fit = realm(data, coords.iloc[::-1], d=4, omega=0.55, return_graphs=True)
    np.testing.assert_array_equal(
        fit.embedding, realm(x, xy, d=4, omega=0.55).embedding
    )
    data.obsm["spatial"] = xy
    data.write_h5ad(tmp_path / "fit.h5ad")
    data = ad.read_h5ad(tmp_path / "fit.h5ad")
    with pytest.raises(ValueError, match="coords"):
        realm(data, coords.rename(index={"0": "unknown"}), d=4)
    np.testing.assert_array_equal(data.obsm["X_realm"], fit.embedding)
    assert len(data.obsp) == 3
    realm(data, d=4, key_added="other", omega=0.55, return_graphs=True)
    other = set(data.obsp) - set(data.uns["_realm_graphs"]["X_realm"])
    assert len(other) == 3
    realm(data, d=4, omega=0, return_graphs=True)
    assert set(data.obsp) == other | {"X_realm_affinity", "X_realm_expression_affinity"}
    realm(data, d=4)
    assert set(data.obsp) == other
    realm(data, key_added="other", d=4)
    assert not data.obsp and "_realm_graphs" not in data.uns
    custom = sparse.eye(len(x), format="csr")
    data.obsp["X_realm_affinity"] = custom
    before = data.obsm["X_realm"].copy()
    with pytest.raises(ValueError, match="already in use"):
        realm(data, d=3, return_graphs=True)
    np.testing.assert_array_equal(data.obsm["X_realm"], before)
    realm(data, d=3)
    assert (data.obsp["X_realm_affinity"] != custom).nnz == 0


@pytest.mark.parametrize("available", [True, False])
def test_macos_serial_build_warns(tmp_path, monkeypatch, available):
    attempts = []

    def compile_library(args, check):
        assert check
        attempts.append("-fopenmp" in args)
        if attempts[-1]:
            raise subprocess.CalledProcessError(1, args)
        Path(args[-1]).touch()

    monkeypatch.setattr(_build.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(_build, "_eigen", lambda: str(tmp_path))
    monkeypatch.setattr(Path, "is_file", lambda self: available)
    monkeypatch.setattr(_build.subprocess, "run", compile_library)
    target = tmp_path / "librealm_fit.dylib"
    reason = "compilation failed" if available else "was not found"
    with pytest.warns(RuntimeWarning, match=f"OpenMP {reason}"):
        _build._compile_core(tmp_path / "realm_core.cpp", target)
    assert attempts == ([True, False] if available else [False])
    assert target.exists()


def test_spatial_dimensions():
    x, xy = inputs()
    for bad in (xy[:, :1], np.tile(xy, (1, 2))):
        with pytest.raises(ValueError, match="coords"):
            realm(x, bad, d=4)
        with pytest.raises(ValueError, match="coords"):
            estimate_spatial_weight(x, bad)
    xyz = np.column_stack((xy, x[:, 0]))
    assert realm(x, xyz, d=4).embedding.shape == (len(x), 4)
    assert np.isfinite(estimate_spatial_weight(x, xyz)["omega"])


def test_named_range_index_is_not_positional():
    pd = pytest.importorskip("pandas")
    x, xy = inputs()
    ids = pd.RangeIndex(len(x), name="cell_id")
    frame = pd.DataFrame(x, index=ids[::-1])
    coords = pd.DataFrame(xy, index=ids)
    fit = realm(frame, coords, d=4, omega=0.55)
    ref = realm(x, xy[::-1], d=4, omega=0.55)
    np.testing.assert_array_equal(fit.embedding, ref.embedding)
    assert estimate_spatial_weight(frame, coords) == estimate_spatial_weight(
        x, xy[::-1]
    )


def test_anndata_feature_mask():
    ad = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    x, _ = inputs()
    data = ad.AnnData(x)
    mask = np.arange(x.shape[1]) % 2 == 0
    for bad in (
        mask.astype(str),
        np.where(mask, 1, np.nan),
        pd.array([True, pd.NA] + [False] * (len(mask) - 2), dtype="boolean"),
        mask.astype(int) * 2,
    ):
        data.var["highly_variable"] = bad
        with pytest.raises(ValueError, match="highly_variable"):
            realm(data, d=3)
    np.testing.assert_array_equal(
        realm(data, use_hvg=False, d=3).embedding, realm(x, d=3).embedding
    )
    for good in (mask, mask.astype(int), mask.astype(float)):
        data.var["highly_variable"] = good
        np.testing.assert_array_equal(
            realm(data, d=3).embedding, realm(x[:, mask], d=3).embedding
        )


def test_anndata_mutations_are_scoped():
    ad = pytest.importorskip("anndata")
    x, xy = inputs()
    data = ad.AnnData(np.ascontiguousarray(x, dtype=np.float32))
    data.obsm["xy"] = xy
    for key in ("xy", " ", "a/b", None):
        with pytest.raises(ValueError, match="key_added"):
            realm(data, spatial_key="xy", key_added=key, d=4)
    opts = {"spatial_key": "xy", "d": 4, "omega": 0.55}
    realm(data, return_graphs=True, **opts)
    registered = dict(data.uns["_realm_graphs"]["X_realm"])
    with pytest.raises(ValueError, match="view"):
        realm(data[:20], **opts)
    assert data.uns["_realm_graphs"]["X_realm"] == registered
    realm(data, return_graphs=True, **opts)
    before = data.X.copy()
    for field in ("spatial_affinity", "affinity"):
        key = "X_realm_" + field
        if field == "affinity":
            data.obsp[key] = sparse.eye(len(x), format="csr")
        else:
            data.obsp[key].data *= 0.5
        with pytest.raises(ValueError, match="already in use"):
            realm(data, copy_x=False, return_graphs=True, **opts)
        np.testing.assert_array_equal(data.X, before)
    preserved = {
        key: data.obsp[key].copy()
        for key in ("X_realm_spatial_affinity", "X_realm_affinity")
    }
    realm(data, **opts)
    assert set(data.obsp) == set(preserved)
    for key, graph in preserved.items():
        assert (data.obsp[key] != graph).nnz == 0
