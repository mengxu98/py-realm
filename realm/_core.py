import ctypes
from hashlib import blake2b
import platform
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from threading import RLock
from typing import Any, Dict, List, Optional, Union
import numpy as np
from scipy import sparse
from ._build import _compile_core
from threadpoolctl import threadpool_limits


_LIB_CACHE: Optional[ctypes.CDLL] = None
_THREAD_LOCK = RLock()


@contextmanager
def _thread_scope(cores: int):
    if (
        isinstance(cores, (bool, np.bool_))
        or not isinstance(cores, (int, np.integer))
        or not 1 <= cores <= np.iinfo(np.int32).max
    ):
        raise ValueError("cores must be a positive integer")
    with _THREAD_LOCK:
        lib = _load_core_lib()
        previous = lib.realm_get_max_threads()
        with threadpool_limits(limits=1, user_api="blas"):
            try:
                lib.realm_set_num_threads(int(cores))
                yield lib
            finally:
                lib.realm_set_num_threads(previous)


@dataclass(frozen=True)
class REALMConfig:
    d: int = 20
    k_spat: Union[int, str] = "auto"
    k_expr: int = 15
    omega: Union[float, str] = "auto"
    lam: Union[float, str] = "auto"
    gamma: float = 0.15
    beta: float = 0.5
    tilde_eta_s: float = 5.0
    tilde_eta_e: float = 3.0
    tilde_tau: float = 0.25
    macro_resolution: float = 0.6
    subspace_rank: int = 3
    eb_shrink: float = 1.5
    schatten_p: float = 1.5
    schatten_kappa_lam: float = 0.07
    spatial_gate_eta: float = 2.5
    spatial_noise_kappa: float = 1.5
    freeze_p: bool = False
    max_iters: int = 6
    energy_tol: float = 5e-5
    subspace_tol: float = 1e-3
    cg_tol: float = 1e-5
    warm_start: bool = True
    seed: int = 11
    update_edges: bool = True
    update_basis: bool = True
    use_macro: bool = True
    check_connectivity: bool = False
    cores: int = 8
    p_inner_steps: int = 2
    adaptive_rank: bool = True
    local_bandwidth: bool = True
    copy_x: bool = True
    return_graphs: bool = False
    inexact_cg: bool = True
    mixed_precision_pcg: bool = True
    dual_readout: str = "zm_z"
    alpha_temper: float = 0.08


@dataclass
class REALMResult:
    embedding: np.ndarray
    gene_basis: np.ndarray
    trajectory: List[Dict[str, float]]
    n_iters_run: int
    total_cg_iters: int
    max_cg_rel_residual: float
    cg_converged: bool
    energy_init: float
    energy_final: float
    energy_monotone: bool
    n_components_init: int
    n_components_final: int
    wall_seconds: float
    backend: str
    openmp_threads: int
    omega_eff: float = 0.6
    lam_eff: float = 3.5
    k_spat_eff: int = 6
    k_macro: int = 0
    r2_self: float = 0.0
    spatial_trust: Optional[np.ndarray] = None
    core_embedding: Optional[np.ndarray] = None
    affinity: Optional[sparse.csr_matrix] = None
    expression_affinity: Optional[sparse.csr_matrix] = None
    spatial_affinity: Optional[sparse.csr_matrix] = None


def _load_core_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    pkg_dir = Path(__file__).resolve().parent
    src_path = pkg_dir / "csrc" / "realm_core.cpp"
    headers = list(src_path.parent.glob("*.h"))
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    lib_path = pkg_dir / f"librealm_fit{ext}"
    src_mtime = max(
        src_path.stat().st_mtime if src_path.is_file() else 0.0,
        *(h.stat().st_mtime for h in headers),
        0.0,
    )
    checkout = (pkg_dir.parent / "pyproject.toml").is_file()
    if not lib_path.is_file() or (checkout and src_mtime > lib_path.stat().st_mtime):
        _compile_core(src_path, lib_path)
    lib = ctypes.CDLL(str(lib_path))

    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    lib.realm_has_openmp.argtypes = []
    lib.realm_has_openmp.restype = ctypes.c_int

    lib.realm_get_max_threads.argtypes = []
    lib.realm_get_max_threads.restype = ctypes.c_int

    lib.realm_set_num_threads.argtypes = [ctypes.c_int32]
    lib.realm_set_num_threads.restype = None

    handle = ctypes.c_void_p
    ci = ctypes.c_int
    ip = ctypes.POINTER(ci)
    lib.realm_fit_run.argtypes = [
        ci,
        ci,
        ci,
        ctypes.c_void_p,
        ci,
        c_i32_p,
        c_i32_p,
        ci,
        c_f64_p,
        ci,
        ctypes.POINTER(ctypes.c_char_p),
        c_f64_p,
        ctypes.c_char_p,
        ci,
    ]
    lib.realm_fit_run.restype = handle
    lib.realm_fit_free.argtypes = [handle]
    lib.realm_fit_free.restype = None
    lib.realm_fit_array.argtypes = [handle, ci, ip, ip]
    lib.realm_fit_array.restype = c_f64_p
    lib.realm_fit_graph.argtypes = [
        handle,
        ci,
        ctypes.POINTER(c_i64_p),
        ctypes.POINTER(c_i64_p),
    ]
    lib.realm_fit_graph.restype = c_f64_p

    _LIB_CACHE = lib
    return lib


def _ptr_f64(arr: Optional[np.ndarray]) -> ctypes.POINTER(ctypes.c_double):
    if arr is None:
        return ctypes.POINTER(ctypes.c_double)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i32(arr: Optional[np.ndarray]) -> ctypes.POINTER(ctypes.c_int32):
    if arr is None:
        return ctypes.POINTER(ctypes.c_int32)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def realm(
    X: Any,
    coords: Optional[np.ndarray] = None,
    config: Optional[REALMConfig] = None,
    **kwargs: Any,
) -> REALMResult:
    """Fit a cell-by-gene matrix or AnnData object.

    With copy_x=False the native solver may reuse and normalize a writable,
    aligned C-contiguous float32 input in place. The default preserves X.
    Sparse expression data use at most 256 MiB for dense packing. Match
    ordered inputs, storage format, options and native builds for bitwise
    comparisons. The default six states include initialization. BLAS limits
    apply to the whole process, so use separate processes for concurrent fits.

    Supply two or three coordinate columns. Labeled coordinates are aligned
    to the observation index. An unnamed default RangeIndex uses row order.
    For AnnData, pass an independent object, not a view. Explicit spatial keys
    must exist and differ from the output key. The highly_variable column
    must contain booleans or numeric zeros and ones without missing values.
    Refitting replaces or removes only unchanged graphs from the same key.
    Move conflicting graphs or choose another output key before exporting.
    """
    if "n_jobs" in kwargs:
        raise TypeError("n_jobs is not supported. Use cores instead")
    if hasattr(X, "X") and hasattr(X, "obsm") and hasattr(X, "var"):
        key = kwargs.get("spatial_key")
        if (
            coords is None
            and key is not None
            and (not isinstance(key, str) or key not in X.obsm)
        ):
            raise ValueError("spatial_key does not identify an entry in obsm")
        return _fit_object(X, coords=coords, config=config, **kwargs)
    coords = _align_coords(coords, getattr(X, "index", None))
    cfg = config if config is not None else REALMConfig(**kwargs)
    if config is not None and kwargs:
        merged = dict(cfg.__dict__)
        merged.update(kwargs)
        cfg = REALMConfig(**merged)

    with _thread_scope(cfg.cores):
        return _fit_matrix(X, coords, cfg)


def _align_coords(coords, labels):
    ids = getattr(coords, "index", None)
    if not hasattr(ids, "get_indexer") or not hasattr(labels, "is_unique"):
        return coords
    if (
        isinstance(getattr(ids, "start", None), int)
        and ids.name is None
        and ids.start == 0
        and ids.step == 1
    ):
        return coords
    if (
        len(ids) != len(labels)
        or not ids.is_unique
        or not labels.is_unique
        or ids.hasnans
        or labels.hasnans
        or "" in ids
        or "" in labels
    ):
        raise ValueError("coords must have unique row names matching the observations")
    if ids.equals(labels):
        return coords
    order = ids.get_indexer(labels)
    if (order < 0).any():
        raise ValueError("coords row names must match the observations")
    return coords.iloc[order]


def _dense_embedding(embedding):
    if sparse.issparse(embedding):
        if embedding.shape[0] * embedding.shape[1] > 33554432:
            raise ValueError("Sparse embedding exceeds the 256 MiB dense input budget")
        return embedding.astype(np.float64, copy=False).toarray()
    return np.asarray(embedding)


def _fit_arrays(lib, X, coords, options, mode=0):
    flags = (
        "local_bandwidth",
        "adaptive_rank",
        "freeze_p",
        "update_edges",
        "update_basis",
        "use_macro",
        "warm_start",
        "check_connectivity",
        "return_graphs",
        "mixed_precision_pcg",
        "inexact_cg",
        "copy_x",
    )
    for key, value in options.items():
        if key in flags:
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{key} must be boolean")
        elif not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{key} must be numeric")
    inplace = (
        mode == 0
        and not options.get("copy_x", True)
        and isinstance(X, np.ndarray)
        and X.dtype == np.float32
        and X.flags.c_contiguous
        and X.flags.writeable
        and X.flags.aligned
        and not np.shares_memory(X, coords)
    )
    if mode == 2:
        X = _dense_embedding(X)
    elif not sparse.issparse(X):
        X = np.asarray(X)
    if len(X.shape) != 2 or max(X.shape) > np.iinfo(np.int32).max:
        raise ValueError(
            "Expected a two-dimensional input within the 32-bit index range"
        )
    n, g = X.shape
    rows = cols = None
    if sparse.issparse(X):
        csr = X.tocsr(copy=False)
        if not csr.has_canonical_format or not csr.data.all():
            if csr is X:
                csr = csr.copy()
            csr.sum_duplicates()
            csr.eliminate_zeros()
            csr.sort_indices()
        if csr.nnz > np.iinfo(np.int32).max:
            raise ValueError("Too many nonzeros for 32-bit sparse indices")
        rows = np.ascontiguousarray(csr.indptr, dtype=np.int32)
        cols = np.ascontiguousarray(csr.indices, dtype=np.int32)
        X = csr.data
    single = mode in (0, 1) and X.dtype == np.float32
    data = np.require(
        X, dtype=np.float32 if single else np.float64, requirements=["C", "A"]
    )
    xy = None
    if coords is not None:
        xy = np.ascontiguousarray(coords, dtype=np.float64)
        if (
            xy.ndim != 2
            or xy.shape[0] != n
            or xy.shape[1] not in (2, 3)
            or not np.isfinite(xy).all()
        ):
            raise ValueError(
                "coords must be finite with one row per observation and 2 or 3 columns"
            )
    options = {k: v for k, v in options.items() if k not in ("copy_x", "cores")}
    keys = (ctypes.c_char_p * len(options))(*(k.encode() for k in options))
    values = np.array(list(options.values()), dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("Fitting options must be scalars")
    err = ctypes.create_string_buffer(512)
    handle = lib.realm_fit_run(
        mode,
        n,
        g,
        data.ctypes.data_as(ctypes.c_void_p),
        3 if inplace else 2 if single else 0,
        _ptr_i32(rows),
        _ptr_i32(cols),
        0 if xy is None else xy.shape[1],
        _ptr_f64(xy),
        len(keys),
        keys,
        _ptr_f64(values),
        err,
        len(err),
    )
    if not handle:
        raise ValueError(err.value.decode(errors="replace"))

    def array(i):
        r, c = ctypes.c_int(), ctypes.c_int()
        p = lib.realm_fit_array(handle, i, ctypes.byref(r), ctypes.byref(c))
        if not r.value or not c.value:
            return None
        return np.ctypeslib.as_array(p, shape=(r.value, c.value)).copy()

    def graph(i):
        ip = ctypes.POINTER(ctypes.c_int64)()
        ix = ctypes.POINTER(ctypes.c_int64)()
        p = lib.realm_fit_graph(handle, i, ctypes.byref(ip), ctypes.byref(ix))
        if not p:
            return None
        ptr = np.ctypeslib.as_array(ip, shape=(n + 1,)).copy()
        size = int(ptr[-1])
        indices = np.ctypeslib.as_array(ix, shape=(size,)).copy()
        values = np.ctypeslib.as_array(p, shape=(size,)).copy()
        result = sparse.csr_matrix((values, indices, ptr), shape=(n, n))
        result.eliminate_zeros()
        return result

    try:
        if mode == 2:
            return graph(0)
        if mode == 1:
            return array(5)[0]
        return tuple(array(i) for i in range(6)) + tuple(graph(i) for i in range(3))
    finally:
        lib.realm_fit_free(handle)


def _auto_value(value, name):
    if isinstance(value, str):
        if value.strip().lower() == "auto":
            return -1.0
        raise ValueError(f"Invalid {name}")
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Invalid {name}")
    number = float(value)
    if (
        not np.isfinite(number)
        or number < 0
        or (name == "omega" and number > 1)
        or (
            name == "k_spat"
            and (
                number < 1 or number > np.iinfo(np.int32).max or not number.is_integer()
            )
        )
    ):
        raise ValueError(f"Invalid {name}")
    return number


def _fit_matrix(X: Any, coords: Optional[np.ndarray], cfg: REALMConfig) -> REALMResult:
    t0 = time.perf_counter()
    lib = _load_core_lib()
    options = dict(vars(cfg))
    for key in ("omega", "lam", "k_spat"):
        options[key] = _auto_value(options[key], key)
    choices = {"none": 0, "zm_z": 1, "zm_xwg": 2}
    if not isinstance(cfg.dual_readout, str):
        raise ValueError("dual_readout must be a single string")
    mode = cfg.dual_readout.strip().lower()
    if mode not in choices:
        raise ValueError("dual_readout must be zm_z, zm_xwg, or none")
    options["dual_readout"] = choices[mode]
    z, w, core, trust, history, stats, affinity, expr, space = _fit_arrays(
        lib, X, coords, options
    )
    _, r2, omega, lam, k, km, iters, ok = stats[0]
    if not ok:
        warnings.warn("REALM PCG reached its iteration limit", RuntimeWarning)
    trajectory = [
        dict(
            iter=int(i),
            energy=float(e),
            rel_energy_drop=float(drop),
            subspace_delta=float(delta),
            n_components=int(c),
            max_cg_rel_residual=float(res),
            cg_iters=int(cg),
            proposal=float(proposal),
            edge_step=float(step),
            membership_source=int(source),
            rollback=bool(rollback),
        )
        for i, e, drop, delta, c, res, cg, proposal, step, source, rollback in history
    ]
    return REALMResult(
        embedding=z,
        gene_basis=w,
        trajectory=trajectory,
        n_iters_run=len(trajectory) - 1,
        total_cg_iters=int(iters),
        max_cg_rel_residual=float(history[:, 5].max()),
        cg_converged=bool(ok),
        energy_init=float(history[0, 1]),
        energy_final=float(history[-1, 1]),
        energy_monotone=bool(np.all(history[1:, 1] <= history[:-1, 1] + 1e-8)),
        n_components_init=int(history[0, 4]),
        n_components_final=int(history[-1, 4]),
        wall_seconds=time.perf_counter() - t0,
        backend="cpp_openmp" if lib.realm_has_openmp() else "cpp_serial",
        openmp_threads=int(lib.realm_get_max_threads()),
        omega_eff=float(omega),
        lam_eff=float(lam),
        k_spat_eff=int(k),
        k_macro=int(km),
        r2_self=float(r2),
        spatial_trust=None if trust is None else trust.ravel(),
        core_embedding=core,
        affinity=affinity,
        expression_affinity=expr,
        spatial_affinity=space,
    )


def estimate_spatial_weight(
    X: Any,
    coords: np.ndarray,
    k_spat: Union[int, str] = "auto",
    seed: int = 11,
    local_bandwidth: bool = True,
    cores: int = 8,
) -> Dict[str, float]:
    """Estimate adaptive spatial scale, mixing weight, and smoothness via cross-fit Noise2Self."""
    with _thread_scope(cores) as lib:
        if coords is None:
            raise ValueError("coords are required")
        options = dict(
            k_spat=_auto_value(k_spat, "k_spat"),
            seed=seed,
            local_bandwidth=local_bandwidth,
            omega=-1.0,
            lam=-1.0,
            spatial_gate_eta=2.5,
        )
        coords = _align_coords(coords, getattr(X, "index", None))
        a, r, o, l, k, *_ = _fit_arrays(lib, X, coords, options, 1)
        return dict(
            a_cv=float(a), r2_self=float(r), omega=float(o), lam=float(l), k_spat=int(k)
        )


def build_local_affinity_graph(
    embedding: np.ndarray,
    k: int = 15,
    seed: int = 11,
    local_bandwidth: bool = True,
    cores: int = 8,
) -> sparse.csr_matrix:
    """Build a symmetric neighbor graph. Sparse embeddings must fit in 256 MiB as doubles."""
    with _thread_scope(cores) as lib:
        return _fit_arrays(
            lib,
            embedding,
            None,
            dict(k_expr=k, seed=seed, local_bandwidth=local_bandwidth),
            2,
        )


def _graph_signature(graph):
    if getattr(graph, "format", None) != "csr":
        return None
    digest = blake2b(digest_size=16)
    digest.update(np.asarray(graph.shape, dtype="<i8"))
    for part in (graph.indptr, graph.indices, graph.data):
        digest.update(part.dtype.str.encode())
        digest.update(np.ascontiguousarray(part))
    return digest.hexdigest()


def _fit_object(
    data: Any,
    coords: Optional[np.ndarray] = None,
    spatial_key: Optional[str] = "spatial",
    use_hvg: bool = True,
    key_added: str = "X_realm",
    config: Optional[REALMConfig] = None,
    **kwargs: Any,
) -> REALMResult:
    if not isinstance(use_hvg, (bool, np.bool_)):
        raise ValueError("use_hvg must be boolean")
    if getattr(data, "is_view", False):
        raise ValueError("Pass a copy of the AnnData view before fitting")
    if not isinstance(key_added, str) or not key_added.strip() or "/" in key_added:
        raise ValueError("key_added must be a nonempty key without slashes")
    if key_added == spatial_key or (key_added == "spatial" and key_added in data.obsm):
        raise ValueError("key_added must not overwrite spatial coordinates")
    if use_hvg and "highly_variable" in data.var:
        hv = data.var["highly_variable"]
        if not hv.isin([False, True]).all() or hv.isna().any():
            raise ValueError("highly_variable must contain only booleans or 0 and 1")
        X = data.X[:, hv.to_numpy(dtype=bool)]
    else:
        X = data.X
    if coords is None and spatial_key is not None:
        coords = data.obsm.get(spatial_key)
    coords = _align_coords(coords, data.obs_names)
    records = data.uns.get("_realm_graphs", {})
    previous = records.get(key_added, {})
    fields = ("affinity", "expression_affinity", "spatial_affinity")
    keys = {f"{key_added}_{field}": field for field in fields}
    existing = keys.keys() & data.obsp.keys()
    owned = {
        key
        for key in existing
        if isinstance(previous, dict)
        and key in previous
        and _graph_signature(data.obsp[key]) == previous[key]
    }
    occupied = existing - owned
    export = kwargs.get("return_graphs", getattr(config, "return_graphs", False))
    if occupied and isinstance(export, (bool, np.bool_)) and export:
        required = occupied - {f"{key_added}_spatial_affinity"}
        if required:
            raise ValueError(f"Graph names already in use: {sorted(required)}")
        copy_x = kwargs.get("copy_x", getattr(config, "copy_x", True))
        if isinstance(copy_x, (bool, np.bool_)) and not copy_x:
            kwargs["copy_x"] = True
    res = realm(X, coords=coords, config=config, **kwargs)
    generated = {
        key: getattr(res, field)
        for key, field in keys.items()
        if getattr(res, field) is not None
    }
    conflicts = generated.keys() & occupied
    if conflicts:
        raise ValueError(f"Graph names already in use: {sorted(conflicts)}")
    data.obsm[key_added] = res.embedding
    for key in owned - generated.keys():
        data.obsp.pop(key, None)
    for key, graph in generated.items():
        data.obsp[key] = graph
    if generated:
        data.uns.setdefault("_realm_graphs", {})[key_added] = {
            key: _graph_signature(graph) for key, graph in generated.items()
        }
    elif key_added in records:
        del records[key_added]
        if not records:
            del data.uns["_realm_graphs"]
    return res
