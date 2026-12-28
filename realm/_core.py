import ctypes
import os
import platform
import shutil
import subprocess
import sys
import time
import warnings
from contextlib import nullcontext
from dataclasses import dataclass

try:
    from threadpoolctl import threadpool_limits
except Exception:
    threadpool_limits = None
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.utils.extmath import randomized_svd


_LIB_CACHE: Optional[ctypes.CDLL] = None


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


def _compile_core(src_path: Path, lib_path: Path) -> None:
    system = platform.system()
    tmp_path = lib_path.with_name(f".{lib_path.name}.{os.getpid()}.tmp")
    if system == "Darwin":
        compiler = shutil.which("clang++") or "c++"
        omp_candidates = []
        py_lib = Path(sys.prefix, "lib", "libomp.dylib")
        if py_lib.is_file():
            inc_dir = None
            for inc_try in (
                Path(sys.prefix, "include"),
                Path("/opt/homebrew/opt/libomp/include"),
                Path("/usr/local/opt/libomp/include"),
            ):
                if (inc_try / "omp.h").is_file():
                    inc_dir = inc_try
                    break
            if inc_dir is not None:
                omp_candidates.append((inc_dir, Path(sys.prefix, "lib")))
        else:
            for omp_prefix in ("/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"):
                if (
                    Path(omp_prefix, "lib", "libomp.dylib").is_file()
                    and Path(omp_prefix, "include", "omp.h").is_file()
                ):
                    omp_candidates.append(
                        (Path(omp_prefix, "include"), Path(omp_prefix, "lib"))
                    )
        for inc_dir, lib_dir in omp_candidates:
            cmd_omp = [
                compiler,
                "-O3",
                "-std=c++17",
                "-Xpreprocessor",
                "-fopenmp",
                f"-I{inc_dir}",
                f"-L{lib_dir}",
                "-lomp",
                f"-Wl,-rpath,{lib_dir}",
                "-shared",
                "-fPIC",
                str(src_path),
                "-o",
                str(tmp_path),
            ]
            try:
                subprocess.run(cmd_omp, check=True)
                os.replace(tmp_path, lib_path)
                return
            except subprocess.CalledProcessError:
                tmp_path.unlink(missing_ok=True)
                break
        cmd = [
            compiler,
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(src_path),
            "-o",
            str(tmp_path),
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp_path, lib_path)
    else:
        compiler = shutil.which("g++") or shutil.which("c++") or "g++"
        cmd = [
            compiler,
            "-O3",
            "-std=c++17",
            "-fopenmp",
            "-shared",
            "-fPIC",
            str(src_path),
            "-o",
            str(tmp_path),
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp_path, lib_path)


def _load_core_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    pkg_dir = Path(__file__).resolve().parent
    src_path = pkg_dir / "csrc" / "realm_core.cpp"
    hdr_path = pkg_dir / "csrc" / "realm_kernels.h"
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    lib_path = pkg_dir / f"librealm_core{ext}"
    src_mtime = max(
        src_path.stat().st_mtime if src_path.is_file() else 0.0,
        hdr_path.stat().st_mtime if hdr_path.is_file() else 0.0,
    )
    if (not lib_path.is_file()) or (src_mtime > lib_path.stat().st_mtime):
        _compile_core(src_path, lib_path)
    lib = ctypes.CDLL(str(lib_path))

    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_f32_p = ctypes.POINTER(ctypes.c_float)

    lib.realm_has_openmp.argtypes = []
    lib.realm_has_openmp.restype = ctypes.c_int

    lib.realm_get_max_threads.argtypes = []
    lib.realm_get_max_threads.restype = ctypes.c_int

    lib.realm_set_num_threads.argtypes = [ctypes.c_int32]
    lib.realm_set_num_threads.restype = None

    lib.realm_f32_col_sum.argtypes = [ctypes.c_int64, ctypes.c_int64, c_f32_p, c_f64_p]
    lib.realm_f32_col_sum.restype = None

    lib.realm_f32_center_norm2.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        c_f32_p,
        c_f32_p,
    ]
    lib.realm_f32_center_norm2.restype = ctypes.c_double

    lib.realm_f32_scale_norm2.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        c_f32_p,
        ctypes.c_float,
    ]
    lib.realm_f32_scale_norm2.restype = ctypes.c_double

    lib.realm_compute_rev_indices_csr.argtypes = [
        ctypes.c_int64,
        c_i64_p,
        c_i64_p,
        c_i64_p,
    ]
    lib.realm_compute_rev_indices_csr.restype = None

    lib.realm_build_union_count_csr.argtypes = [
        ctypes.c_int64,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        c_i64_p,
    ]
    lib.realm_build_union_count_csr.restype = None

    lib.realm_build_union_fill_csr.argtypes = [
        ctypes.c_int64,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        c_i64_p,
    ]
    lib.realm_build_union_fill_csr.restype = None

    lib.realm_fuse_union_gather.argtypes = [
        ctypes.c_int64,
        c_i64_p,
        c_f64_p,
        c_i64_p,
        c_f64_p,
        ctypes.c_double,
        c_f64_p,
    ]
    lib.realm_fuse_union_gather.restype = None

    lib.realm_edge_dist2_csr.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.realm_edge_dist2_csr.restype = None

    lib.realm_degree_normalize_z.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        c_i64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.realm_degree_normalize_z.restype = None

    lib.realm_block_pcg_csr.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        ctypes.c_double,
        ctypes.c_double,
        c_f64_p,
        c_f64_p,
        ctypes.c_double,
        ctypes.c_int32,
        c_f64_p,
        c_i32_p,
    ]
    lib.realm_block_pcg_csr.restype = ctypes.c_int

    lib.realm_gibbs_update_csr.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_f64_p,
    ]
    lib.realm_gibbs_update_csr.restype = None

    lib.realm_gibbs_update_csr_ext.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.realm_gibbs_update_csr_ext.restype = None

    lib.realm_blend_weights_csr.argtypes = [
        ctypes.c_int64,
        c_f64_p,
        c_f64_p,
        ctypes.c_double,
        c_f64_p,
    ]
    lib.realm_blend_weights_csr.restype = None

    lib.realm_edge_energy_csr.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        c_f64_p,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.realm_edge_energy_csr.restype = ctypes.c_double

    lib.realm_edge_energy_csr_ext.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        c_f64_p,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_f64_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.realm_edge_energy_csr_ext.restype = ctypes.c_double

    lib.realm_macro_p_obj_from_d2.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        c_f64_p,
        c_f64_p,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.realm_macro_p_obj_from_d2.restype = ctypes.c_double

    lib.realm_macro_stats_csr.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_i32_p,
    ]
    lib.realm_macro_stats_csr.restype = None

    lib.realm_macro_eval_d2.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_i32_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.realm_macro_eval_d2.restype = None

    lib.realm_macro_p_update_coupled.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        c_f64_p,
        c_f64_p,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        c_f64_p,
    ]
    lib.realm_macro_p_update_coupled.restype = None

    lib.realm_macro_target_and_energy.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_i32_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.realm_macro_target_and_energy.restype = ctypes.c_double

    lib.realm_topk_update_block.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        c_f32_p,
        c_f32_p,
        c_i64_p,
    ]
    lib.realm_topk_update_block.restype = None

    lib.realm_nndescent_knn.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        c_f32_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint64,
        c_i64_p,
        c_f32_p,
    ]
    lib.realm_nndescent_knn.restype = None

    lib.realm_block_pcg_csr_ext2.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        ctypes.c_double,
        c_f64_p,
        ctypes.c_double,
        c_f64_p,
        c_f64_p,
        ctypes.c_double,
        ctypes.c_int32,
        c_f64_p,
        c_i32_p,
        ctypes.c_double,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.realm_block_pcg_csr_ext2.restype = ctypes.c_int

    lib.realm_p_entropy.argtypes = [ctypes.c_int64, ctypes.c_int64, c_f64_p]
    lib.realm_p_entropy.restype = ctypes.c_double

    lib.realm_count_positive_components.argtypes = [
        ctypes.c_int64,
        c_i64_p,
        c_i64_p,
        c_f64_p,
    ]
    lib.realm_count_positive_components.restype = ctypes.c_int32

    lib.realm_knn_to_undirected_edges.argtypes = [
        ctypes.c_int64,
        ctypes.c_int32,
        c_i64_p,
        c_f64_p,
        ctypes.c_double,
        c_i64_p,
        c_f64_p,
    ]
    lib.realm_knn_to_undirected_edges.restype = ctypes.c_int64

    lib.realm_csr_col_stats_f32.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        c_i64_p,
        c_i64_p,
        c_f32_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.realm_csr_col_stats_f32.restype = None

    lib.realm_csr_spmm_centered_f32.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        c_i64_p,
        c_i64_p,
        c_f32_p,
        c_f64_p,
        ctypes.c_double,
        c_f64_p,
        c_f64_p,
    ]
    lib.realm_csr_spmm_centered_f32.restype = None

    lib.realm_csr_t_spmm_centered_f32.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        c_i64_p,
        c_i64_p,
        c_f32_p,
        c_f64_p,
        ctypes.c_double,
        c_f64_p,
        c_f64_p,
    ]
    lib.realm_csr_t_spmm_centered_f32.restype = None

    lib.realm_macro_p_update_coupled_union.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        c_f64_p,
        c_f64_p,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        c_i64_p,
        c_f64_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        c_f64_p,
        c_f64_p,
    ]
    lib.realm_macro_p_update_coupled_union.restype = ctypes.c_double

    lib.realm_block_pcg_csr_f32.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        c_i64_p,
        c_i32_p,
        c_f64_p,
        ctypes.c_double,
        ctypes.c_double,
        c_f64_p,
        c_f64_p,
        ctypes.c_double,
        ctypes.c_int32,
        c_f64_p,
        c_i32_p,
    ]
    lib.realm_block_pcg_csr_f32.restype = ctypes.c_int

    lib.realm_fast_louvain_csr.argtypes = [
        ctypes.c_int64,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        ctypes.c_double,
        ctypes.c_uint64,
        c_i64_p,
    ]
    lib.realm_fast_louvain_csr.restype = ctypes.c_int32

    lib.realm_nndescent_knn_v3.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        c_f32_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint64,
        c_i64_p,
        c_f32_p,
    ]
    lib.realm_nndescent_knn_v3.restype = None

    lib.realm_knn_sym_csr_count.argtypes = [
        ctypes.c_int64,
        ctypes.c_int32,
        c_i64_p,
        c_i64_p,
    ]
    lib.realm_knn_sym_csr_count.restype = None

    lib.realm_knn_sym_csr_build.argtypes = [
        ctypes.c_int64,
        ctypes.c_int32,
        c_i64_p,
        c_f64_p,
        ctypes.c_double,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        c_f64_p,
    ]
    lib.realm_knn_sym_csr_build.restype = None

    lib.realm_macro_stats_csr_v3.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_i32_p,
    ]
    lib.realm_macro_stats_csr_v3.restype = None

    lib.realm_row_norm_spmv_f64.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.realm_row_norm_spmv_f64.restype = None

    lib.realm_macro_eb_eval_d2.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_i32_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.realm_macro_eb_eval_d2.restype = None

    lib.realm_macro_eb_target_and_energy.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_i32_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.realm_macro_eb_target_and_energy.restype = ctypes.c_double

    lib.realm_fuse_union_per_cell.argtypes = [
        ctypes.c_int64,
        c_i64_p,
        c_i32_p,
        c_i64_p,
        c_f64_p,
        c_i64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.realm_fuse_union_per_cell.restype = None

    lib.realm_row_dirichlet_energy.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        c_f64_p,
        ctypes.c_double,
        c_f64_p,
    ]
    lib.realm_row_dirichlet_energy.restype = None

    lib.realm_per_cell_spatial_gate.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        c_i64_p,
        c_i64_p,
        c_f64_p,
        c_f64_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_f64_p,
    ]
    lib.realm_per_cell_spatial_gate.restype = None

    lib.realm_gemm_f32_xw.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        c_f32_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.realm_gemm_f32_xw.restype = None

    lib.realm_gemm_f32_xtz.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        c_f32_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.realm_gemm_f32_xtz.restype = None

    lib.realm_block_pcg_csr_f32_ws.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        c_i64_p,
        c_i32_p,
        c_f64_p,
        ctypes.c_double,
        ctypes.c_double,
        c_f64_p,
        c_f64_p,
        ctypes.c_double,
        ctypes.c_int32,
        c_f64_p,
        c_i32_p,
        c_f32_p,
        c_f32_p,
        c_f32_p,
        c_f32_p,
        c_f32_p,
        c_f32_p,
    ]
    lib.realm_block_pcg_csr_f32_ws.restype = ctypes.c_int

    _LIB_CACHE = lib
    return lib


def _ptr_i64(arr: Optional[np.ndarray]) -> ctypes.POINTER(ctypes.c_int64):
    if arr is None:
        return ctypes.POINTER(ctypes.c_int64)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


def _ptr_f64(arr: Optional[np.ndarray]) -> ctypes.POINTER(ctypes.c_double):
    if arr is None:
        return ctypes.POINTER(ctypes.c_double)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i32(arr: Optional[np.ndarray]) -> ctypes.POINTER(ctypes.c_int32):
    if arr is None:
        return ctypes.POINTER(ctypes.c_int32)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _ptr_f32(arr: Optional[np.ndarray]) -> ctypes.POINTER(ctypes.c_float):
    if arr is None:
        return ctypes.POINTER(ctypes.c_float)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _exclude_self_kneighbors(
    dists: np.ndarray, indices: np.ndarray, k_eff: int
) -> Tuple[np.ndarray, np.ndarray]:
    n = indices.shape[0]
    row_ids = np.arange(n, dtype=np.int64)[:, None]
    is_self = indices == row_ids
    has_self = np.any(is_self, axis=1)
    if np.all(has_self) and np.all(is_self[:, 0]):
        return dists[:, 1 : k_eff + 1], indices[:, 1 : k_eff + 1]
    out_d = np.empty((n, k_eff), dtype=np.float64)
    out_i = np.empty((n, k_eff), dtype=np.int64)
    for i in range(n):
        row_i = indices[i]
        row_d = dists[i]
        mask = row_i != i
        sel_i = row_i[mask][:k_eff]
        sel_d = row_d[mask][:k_eff]
        m = len(sel_i)
        out_i[i, :m] = sel_i
        out_d[i, :m] = sel_d
        if m < k_eff:
            out_i[i, m:] = sel_i[-1] if m > 0 else i
            out_d[i, m:] = sel_d[-1] if m > 0 else 0.0
    return out_d, out_i


def _exact_knn_tiled_cpp(
    X: np.ndarray, k_eff: int, lib: ctypes.CDLL
) -> Tuple[np.ndarray, np.ndarray]:
    n = X.shape[0]
    Xf = np.ascontiguousarray(X, dtype=np.float32)
    norms2 = np.einsum("ij,ij->i", Xf, Xf)
    best_d2 = np.full((n, k_eff), np.float32(1e30), dtype=np.float32)
    best_idx = np.zeros((n, k_eff), dtype=np.int64)
    rb = 2048
    cb = 4096
    for i0 in range(0, n, rb):
        i1 = min(n, i0 + rb)
        Xb = Xf[i0:i1]
        nb = norms2[i0:i1, None]
        bd_slice = best_d2[i0:i1]
        bi_slice = best_idx[i0:i1]
        for j0 in range(0, n, cb):
            j1 = min(n, j0 + cb)
            dist2 = nb + norms2[None, j0:j1] - 2.0 * (Xb @ Xf[j0:j1].T)
            dist2 = np.ascontiguousarray(dist2, dtype=np.float32)
            lib.realm_topk_update_block(
                i1 - i0,
                j1 - j0,
                i0,
                j0,
                k_eff,
                _ptr_f32(dist2),
                _ptr_f32(bd_slice),
                _ptr_i64(bi_slice),
            )
    order = np.argsort(best_d2, axis=1)
    row_idx = np.arange(n)[:, None]
    sorted_d2 = np.maximum(best_d2[row_idx, order], 0.0)
    sorted_idx = best_idx[row_idx, order]
    return np.sqrt(sorted_d2, dtype=np.float64), sorted_idx


def _knn_highd_cpp(
    X: np.ndarray,
    k_eff: int,
    lib: ctypes.CDLL,
    seed: int = 11,
    exact_threshold: int = 8192,
    n_iters: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    n, d = X.shape
    if n <= exact_threshold:
        return _exact_knn_tiled_cpp(X, k_eff, lib)
    Xf = np.ascontiguousarray(X, dtype=np.float32)
    out_idx = np.empty((n, k_eff), dtype=np.int64)
    out_dist = np.empty((n, k_eff), dtype=np.float32)
    lib.realm_nndescent_knn_v3(
        n,
        d,
        _ptr_f32(Xf),
        int(k_eff),
        int(n_iters),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        _ptr_i64(out_idx),
        _ptr_f32(out_dist),
    )
    return out_dist.astype(np.float64), out_idx


def _build_sym_csr_cpp(
    d_nbr: np.ndarray,
    idx_nbr: np.ndarray,
    lib: ctypes.CDLL,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, k_eff = idx_nbr.shape
    d_c = np.ascontiguousarray(d_nbr, dtype=np.float64)
    i_c = np.ascontiguousarray(idx_nbr, dtype=np.int64)
    pos = d_c[d_c > 0]
    g_med = max(float(np.median(pos)) if len(pos) > 0 else 1.0, 1e-8)
    raw_ip = np.empty(n + 1, dtype=np.int64)
    lib.realm_knn_sym_csr_count(n, int(k_eff), _ptr_i64(i_c), _ptr_i64(raw_ip))
    raw_nnz = int(raw_ip[n])
    out_ip = np.empty(n + 1, dtype=np.int64)
    out_ix = np.empty(max(raw_nnz, 1), dtype=np.int64)
    out_dt = np.empty(max(raw_nnz, 1), dtype=np.float64)
    lib.realm_knn_sym_csr_build(
        n,
        int(k_eff),
        _ptr_i64(i_c),
        _ptr_f64(d_c),
        g_med,
        _ptr_i64(raw_ip),
        _ptr_i64(out_ip),
        _ptr_i64(out_ix),
        _ptr_f64(out_dt),
    )
    nnz = int(out_ip[n])
    return out_ip, out_ix[:nnz].copy(), out_dt[:nnz].copy()


def _build_sym_knn(
    features: np.ndarray,
    k: int,
    use_kdtree: bool,
    lib: ctypes.CDLL,
    seed: int,
    local_bandwidth: bool,
    cores: int,
) -> sparse.csr_matrix:
    X = np.asarray(features, dtype=np.float64)
    n = X.shape[0]
    k_eff = min(int(k), max(1, n - 1))
    if use_kdtree:
        tree = cKDTree(X)
        q_k = min(k_eff + 4, n)
        dists, indices = tree.query(X, k=q_k, workers=max(1, int(cores)))
        if q_k == 1:
            dists = dists[:, None]
            indices = indices[:, None]
        d_nbr, idx_nbr = _exclude_self_kneighbors(
            dists, indices.astype(np.int64), k_eff
        )
    else:
        d_nbr, idx_nbr = _knn_highd_cpp(X, k_eff, lib=lib, seed=seed)

    if local_bandwidth:
        ip, ix, dt = _build_sym_csr_cpp(d_nbr, idx_nbr, lib)
        A = sparse.csr_matrix((dt, ix, ip), shape=(n, n))
        A.sort_indices()
        return A

    rows = np.repeat(np.arange(n, dtype=np.int64), k_eff)
    cols = idx_nbr.reshape(-1).astype(np.int64)
    d_flat = d_nbr.reshape(-1)
    pos = d_nbr[d_nbr > 0]
    sigma = max(float(np.median(pos)) if len(pos) > 0 else 1.0, 1e-8)
    vals = np.maximum(np.exp(-((d_flat / sigma) ** 2)), 1e-8)

    mask = rows != cols
    A = sparse.csr_matrix((vals[mask], (rows[mask], cols[mask])), shape=(n, n))
    A = (0.5 * (A + A.T)).tocsr()
    A.eliminate_zeros()
    row_sum = np.asarray(A.sum(axis=1)).ravel()
    inv = np.where(row_sum > 1e-12, 1.0 / row_sum, 0.0)
    A = (sparse.diags(inv) @ A).tocsr()
    A = (0.5 * (A + A.T)).tocsr()
    A.data = np.maximum(A.data, 1e-8)
    A.sort_indices()
    return A


def _compute_rev_indices(
    A: sparse.csr_matrix, lib: ctypes.CDLL
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    A.sort_indices()
    indptr = np.ascontiguousarray(A.indptr, dtype=np.int64)
    indices = np.ascontiguousarray(A.indices, dtype=np.int64)
    data = np.ascontiguousarray(A.data, dtype=np.float64)
    n = A.shape[0]
    rev_idx = np.empty(len(indices), dtype=np.int64)
    lib.realm_compute_rev_indices_csr(
        n, _ptr_i64(indptr), _ptr_i64(indices), _ptr_i64(rev_idx)
    )
    return indptr, indices, data, rev_idx


def _build_union_mapping(
    n: int,
    e_indptr: np.ndarray,
    e_indices: np.ndarray,
    s_indptr: Optional[np.ndarray],
    s_indices: Optional[np.ndarray],
    lib: ctypes.CDLL,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    if s_indptr is None or s_indices is None:
        return (
            e_indptr.copy(),
            e_indices.copy(),
            np.arange(len(e_indices), dtype=np.int64),
            None,
        )
    u_indptr = np.empty(n + 1, dtype=np.int64)
    lib.realm_build_union_count_csr(
        n,
        _ptr_i64(e_indptr),
        _ptr_i64(e_indices),
        _ptr_i64(s_indptr),
        _ptr_i64(s_indices),
        _ptr_i64(u_indptr),
    )
    nnz_u = int(u_indptr[n])
    u_indices = np.empty(nnz_u, dtype=np.int64)
    u_to_e = np.empty(nnz_u, dtype=np.int64)
    u_to_s = np.empty(nnz_u, dtype=np.int64)
    lib.realm_build_union_fill_csr(
        n,
        _ptr_i64(e_indptr),
        _ptr_i64(e_indices),
        _ptr_i64(s_indptr),
        _ptr_i64(s_indices),
        _ptr_i64(u_indptr),
        _ptr_i64(u_indices),
        _ptr_i64(u_to_e),
        _ptr_i64(u_to_s),
    )
    return u_indptr, u_indices, u_to_e, u_to_s


def _count_positive_components(
    n: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    lib: Optional[ctypes.CDLL] = None,
) -> int:
    if lib is not None:
        return int(
            lib.realm_count_positive_components(
                n, _ptr_i64(indptr), _ptr_i64(indices), _ptr_f64(data)
            )
        )
    A = sparse.csr_matrix((data.copy(), indices, indptr), shape=(n, n))
    A.eliminate_zeros()
    return int(connected_components(A, directed=False)[0])


def _prepare_unit_matrix_f32(
    X: Any, lib: ctypes.CDLL, copy_x: bool = True, chunk_rows: int = 8192
) -> Tuple[np.ndarray, float]:
    n, g = X.shape
    if sparse.issparse(X):
        X_csr = X.tocsr()
        X_f32 = np.empty((n, g), dtype=np.float32)
        col_sum = np.zeros(g, dtype=np.float64)
        for i0 in range(0, n, chunk_rows):
            i1 = min(n, i0 + chunk_rows)
            blk = X_csr[i0:i1].toarray().astype(np.float32, copy=False)
            X_f32[i0:i1] = blk
            col_sum += np.sum(blk, axis=0, dtype=np.float64)
    else:
        if (
            (not copy_x)
            and isinstance(X, np.ndarray)
            and X.dtype == np.float32
            and X.flags["C_CONTIGUOUS"]
        ):
            X_f32 = X
        else:
            X_f32 = np.array(X, dtype=np.float32, order="C", copy=True)
        col_sum = np.empty(g, dtype=np.float64)
        lib.realm_f32_col_sum(n, g, _ptr_f32(X_f32), _ptr_f64(col_sum))

    col_mean = np.ascontiguousarray(col_sum / float(n), dtype=np.float32)
    sq_sum = float(
        lib.realm_f32_center_norm2(n, g, _ptr_f32(X_f32), _ptr_f32(col_mean))
    )
    rms = float(np.sqrt(sq_sum / float(n))) + 1e-12
    inv_rms = float(np.float32(1.0 / rms))
    x_norm2 = float(
        lib.realm_f32_scale_norm2(n, g, _ptr_f32(X_f32), ctypes.c_float(inv_rms))
    )
    return X_f32, x_norm2


def _mm_xw(
    X_f32: np.ndarray,
    W_f64: np.ndarray,
    chunk_rows: int = 8192,
    lib: Optional[ctypes.CDLL] = None,
) -> np.ndarray:
    n, g = X_f32.shape
    d = W_f64.shape[1]
    if lib is not None and (n * g >= 200_000):
        W_c = np.ascontiguousarray(W_f64, dtype=np.float64)
        out = np.empty((n, d), dtype=np.float64)
        lib.realm_gemm_f32_xw(n, g, d, _ptr_f32(X_f32), _ptr_f64(W_c), _ptr_f64(out))
        return out
    W_f32 = np.ascontiguousarray(W_f64, dtype=np.float32)
    out = np.empty((n, d), dtype=np.float64)
    for i0 in range(0, n, chunk_rows):
        i1 = min(n, i0 + chunk_rows)
        out[i0:i1] = X_f32[i0:i1] @ W_f32
    return out


def _mm_xtz(
    X_f32: np.ndarray,
    Z_f64: np.ndarray,
    chunk_rows: int = 8192,
    lib: Optional[ctypes.CDLL] = None,
) -> np.ndarray:
    n, g = X_f32.shape
    d = Z_f64.shape[1]
    if lib is not None and (n * g >= 200_000):
        Z_c = np.ascontiguousarray(Z_f64, dtype=np.float64)
        out = np.empty((g, d), dtype=np.float64)
        lib.realm_gemm_f32_xtz(n, g, d, _ptr_f32(X_f32), _ptr_f64(Z_c), _ptr_f64(out))
        return out
    out = np.zeros((g, d), dtype=np.float64)
    for i0 in range(0, n, chunk_rows):
        i1 = min(n, i0 + chunk_rows)
        z_blk = np.ascontiguousarray(Z_f64[i0:i1], dtype=np.float32)
        out += X_f32[i0:i1].T @ z_blk
    return out


class _ImplicitCenteredCSR:
    __slots__ = (
        "n",
        "g",
        "indptr",
        "indices",
        "data",
        "col_mean",
        "inv_rms",
        "lib",
        "_x_norm2",
    )

    def __init__(self, X_csr: sparse.csr_matrix, lib: ctypes.CDLL):
        X_csr = X_csr.tocsr()
        self.n, self.g = X_csr.shape
        self.indptr = np.ascontiguousarray(X_csr.indptr, dtype=np.int64)
        self.indices = np.ascontiguousarray(X_csr.indices, dtype=np.int64)
        self.data = np.ascontiguousarray(X_csr.data, dtype=np.float32)
        self.lib = lib
        col_sum = np.empty(self.g, dtype=np.float64)
        sum_sq = ctypes.c_double(0.0)
        lib.realm_csr_col_stats_f32(
            self.n,
            self.g,
            _ptr_i64(self.indptr),
            _ptr_i64(self.indices),
            _ptr_f32(self.data),
            _ptr_f64(col_sum),
            ctypes.byref(sum_sq),
        )
        self.col_mean = np.ascontiguousarray(col_sum / float(self.n), dtype=np.float64)
        sq_centered = max(
            float(sum_sq.value)
            - float(self.n) * float(np.dot(self.col_mean, self.col_mean)),
            0.0,
        )
        rms = float(np.sqrt(sq_centered / float(self.n))) + 1e-12
        self.inv_rms = 1.0 / rms
        self._x_norm2 = sq_centered * (self.inv_rms * self.inv_rms)

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.n, self.g)

    def xw(self, W_f64: np.ndarray) -> np.ndarray:
        W_c = np.ascontiguousarray(W_f64, dtype=np.float64)
        d = W_c.shape[1]
        out = np.empty((self.n, d), dtype=np.float64)
        self.lib.realm_csr_spmm_centered_f32(
            self.n,
            self.g,
            d,
            _ptr_i64(self.indptr),
            _ptr_i64(self.indices),
            _ptr_f32(self.data),
            _ptr_f64(self.col_mean),
            float(self.inv_rms),
            _ptr_f64(W_c),
            _ptr_f64(out),
        )
        return out

    def xtz(self, Z_f64: np.ndarray) -> np.ndarray:
        Z_c = np.ascontiguousarray(Z_f64, dtype=np.float64)
        d = Z_c.shape[1]
        out = np.empty((self.g, d), dtype=np.float64)
        self.lib.realm_csr_t_spmm_centered_f32(
            self.n,
            self.g,
            d,
            _ptr_i64(self.indptr),
            _ptr_i64(self.indices),
            _ptr_f32(self.data),
            _ptr_f64(self.col_mean),
            float(self.inv_rms),
            _ptr_f64(Z_c),
            _ptr_f64(out),
        )
        return out

    def row_norm2(self) -> np.ndarray:
        d64 = self.data.astype(np.float64, copy=False)
        mu = self.col_mean
        row_ids = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(self.indptr))
        row_sq = np.bincount(row_ids, weights=d64 * d64, minlength=self.n)
        row_xm = np.bincount(row_ids, weights=d64 * mu[self.indices], minlength=self.n)
        mu2 = float(np.dot(mu, mu))
        return np.maximum(row_sq - 2.0 * row_xm + mu2, 0.0) * (
            self.inv_rms * self.inv_rms
        )

    def gram(self) -> np.ndarray:
        X_csr = sparse.csr_matrix(
            (self.data.astype(np.float64), self.indices, self.indptr),
            shape=(self.n, self.g),
        )
        C = (X_csr.T @ X_csr).toarray() - float(self.n) * np.outer(
            self.col_mean, self.col_mean
        )
        C *= self.inv_rms * self.inv_rms
        return 0.5 * (C + C.T)


def _randomized_svd_implicit(
    op: _ImplicitCenteredCSR, n_components: int, n_iter: int = 4, seed: int = 11
):
    rng = np.random.RandomState(int(seed))
    n_random = min(n_components + 10, min(op.n, op.g))
    Q = rng.normal(size=(op.g, n_random))
    Q = op.xw(Q)
    Q, _ = np.linalg.qr(Q, mode="reduced")
    for _ in range(n_iter):
        Q = op.xtz(Q)
        Q, _ = np.linalg.qr(Q, mode="reduced")
        Q = op.xw(Q)
        Q, _ = np.linalg.qr(Q, mode="reduced")
    B = op.xtz(Q).T  # (n_random, g)
    Uhat, s, Vt = np.linalg.svd(B, full_matrices=False)
    U = Q @ Uhat
    # deterministic sign flip matching sklearn.utils.extmath.svd_flip
    max_abs_cols = np.argmax(np.abs(U), axis=0)
    signs = np.sign(U[max_abs_cols, range(U.shape[1])])
    signs[signs == 0] = 1.0
    U *= signs
    Vt *= signs[:, None]
    return U[:, :n_components], s[:n_components], Vt[:n_components, :]


def _unsupervised_macro_init(
    Z: np.ndarray, resolution: float, seed: int, lib: ctypes.CDLL
) -> np.ndarray:
    n = Z.shape[0]
    k = min(15, max(2, n - 1))
    d_nbr, idx_nbr = _knn_highd_cpp(Z, k, lib=lib, seed=int(seed) + 17, n_iters=3)
    z_ip, z_ix, wz = _build_sym_csr_cpp(d_nbr, idx_nbr, lib)
    labels = np.empty(n, dtype=np.int64)
    k_mac = int(
        lib.realm_fast_louvain_csr(
            n,
            _ptr_i64(z_ip),
            _ptr_i64(z_ix),
            _ptr_f64(wz),
            float(resolution),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            _ptr_i64(labels),
        )
    )
    if k_mac < 2:
        warnings.warn(
            "Macro Louvain initialization returned <2 clusters; applying deterministic principal-axis median split.",
            RuntimeWarning,
        )
        Zc = Z - np.mean(Z, axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(Zc, full_matrices=False)
        proj = Zc @ vt[0]
        med = float(np.median(proj))
        labels = (proj > med).astype(np.int64)
        k_mac = int(len(np.unique(labels)))
        if k_mac < 2:
            labels = np.arange(n, dtype=np.int64) % 2
            k_mac = 2
    elif k_mac > 32:
        labels = np.minimum(labels, 31)
        k_mac = 32
    P = np.full((n, k_mac), 1e-4 / max(1, k_mac), dtype=np.float64)
    P[np.arange(n), labels] += 1.0
    P /= np.sum(P, axis=1, keepdims=True)
    return np.ascontiguousarray(P, dtype=np.float64)


def _polar_orthonormal(M: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(M, full_matrices=False)
    return np.ascontiguousarray(u @ vt, dtype=np.float64)


def _subspace_basis(z: np.ndarray, d_eff: int) -> Tuple[np.ndarray, np.ndarray]:
    centered = z - np.mean(z, axis=0, keepdims=True)
    gram = centered.T @ centered
    if np.linalg.cond(gram) < 1e7:
        try:
            return centered, np.linalg.inv(np.linalg.cholesky(gram))
        except np.linalg.LinAlgError:
            pass
    return np.linalg.qr(centered, mode="reduced")[0], np.eye(d_eff, dtype=np.float64)


def _fit_macro_subspaces(
    Z: np.ndarray,
    P_prev: np.ndarray,
    lib: ctypes.CDLL,
    subspace_rank: int,
    adaptive_rank: bool,
    eb_shrink: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    n, d = Z.shape
    k = P_prev.shape[1]
    M = np.empty((k, d), dtype=np.float64)
    cov_flat = np.empty((k, d, d), dtype=np.float64)
    n_eff = np.empty(k, dtype=np.float64)
    n_act = np.empty(k, dtype=np.int32)
    lib.realm_macro_stats_csr_v3(
        n,
        d,
        k,
        _ptr_f64(Z),
        _ptr_f64(P_prev),
        _ptr_f64(M),
        _ptr_f64(cov_flat),
        _ptr_f64(n_eff),
        _ptr_i32(n_act),
    )
    if int(subspace_rank) <= 0:
        V_all = np.zeros((k, 1, d), dtype=np.float64)
        rho_all = np.zeros((k, 1), dtype=np.float64)
        r_effs = np.zeros(k, dtype=np.int32)
        return (
            M,
            np.ascontiguousarray(V_all, dtype=np.float64),
            np.ascontiguousarray(rho_all, dtype=np.float64),
            r_effs,
            1,
        )
    r_max = min(int(subspace_rank), max(1, d - 1))
    V_all = np.zeros((k, r_max, d), dtype=np.float64)
    rho_all = np.zeros((k, r_max), dtype=np.float64)
    r_effs = np.empty(k, dtype=np.int32)
    eb_c = float(eb_shrink)
    for c in range(k):
        cov = 0.5 * (cov_flat[c] + cov_flat[c].T)
        evals, evecs = np.linalg.eigh(cov)
        if adaptive_rank:
            r_eff = min(
                r_max, max(1, int(np.floor(float(n_eff[c]) / max(float(d), 1.0))))
            )
        else:
            r_eff = min(r_max, max(1, int(n_act[c]) - 1))
        r_effs[c] = r_eff
        top_v = evals[-r_eff:][::-1]
        V_all[c, :r_eff, :] = evecs[:, -r_eff:][:, ::-1].T
        if eb_c > 0.0 and d > r_eff:
            noise_v = float(np.mean(np.maximum(evals[:-r_eff], 0.0)))
            rho_all[c, :r_eff] = np.clip(
                1.0 - eb_c * noise_v / np.maximum(top_v, 1e-12), 0.0, 1.0
            )
        else:
            rho_all[c, :r_eff] = 1.0
    return (
        M,
        np.ascontiguousarray(V_all, dtype=np.float64),
        np.ascontiguousarray(rho_all, dtype=np.float64),
        r_effs,
        r_max,
    )


def _schatten_tangent_and_val(
    Z: np.ndarray,
    p_sch: float,
    kappa_rel: float,
    s_ref: float,
) -> Tuple[Optional[np.ndarray], float]:
    if kappa_rel <= 0.0:
        return None, 0.0
    Zc = Z - np.mean(Z, axis=0, keepdims=True)
    G = Zc.T @ Zc
    G = 0.5 * (G + G.T)
    evals, evecs = np.linalg.eigh(G)
    s = np.sqrt(np.maximum(evals, 1e-18))
    kappa_eff = float(kappa_rel) * (float(s_ref) ** (2.0 - float(p_sch)))
    val = -kappa_eff * float(np.sum(np.power(s, float(p_sch))))
    s_floor = 0.03 * float(s[-1])
    mult = np.power(s, float(p_sch) - 2.0)
    mult = np.where(
        s > s_floor,
        mult,
        np.power(max(s_floor, 1e-12), float(p_sch) - 2.0) * (s / max(s_floor, 1e-12)),
    )
    M = (evecs * mult[None, :]) @ evecs.T
    tangent = (0.5 * kappa_eff * float(p_sch)) * (Zc @ M)
    return tangent, val


def _bern_kl_sum(w: np.ndarray, w0: float) -> float:
    wc = np.clip(w, 1e-12, 1.0 - 1e-12)
    w0c = min(max(float(w0), 1e-12), 1.0 - 1e-12)
    return float(
        np.sum(wc * np.log(wc / w0c) + (1.0 - wc) * np.log((1.0 - wc) / (1.0 - w0c)))
    )


def _fast_svd_and_gram(
    X_f32: np.ndarray,
    d_pca: int,
    seed: int,
    lib: Optional[ctypes.CDLL] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    n, g = X_f32.shape
    if n >= 2 * g and g <= 512:
        C = (X_f32.T @ X_f32).astype(np.float64)
        C = 0.5 * (C + C.T)
        _, evecs = np.linalg.eigh(C)
        V = np.ascontiguousarray(evecs[:, -d_pca:][:, ::-1], dtype=np.float64)
        Z = _mm_xw(X_f32, V, lib=lib)
        idx_max = np.argmax(np.abs(Z), axis=0)
        signs = np.sign(Z[idx_max, np.arange(Z.shape[1])])
        signs[signs == 0] = 1.0
        Z *= signs[None, :]
        V *= signs[None, :]
        return Z, V.T, C
    if lib is not None and (n * g >= 500_000):
        rng = np.random.RandomState(int(seed))
        n_rand = min(d_pca + 10, min(n, g))
        Q = rng.normal(size=(g, n_rand))
        Q = _mm_xw(X_f32, Q, lib=lib)
        Q, _ = np.linalg.qr(Q, mode="reduced")
        for _ in range(2):
            Q = _mm_xtz(X_f32, Q, lib=lib)
            Q, _ = np.linalg.qr(Q, mode="reduced")
            Q = _mm_xw(X_f32, Q, lib=lib)
            Q, _ = np.linalg.qr(Q, mode="reduced")
        B = _mm_xtz(X_f32, Q, lib=lib).T
        Uhat, s, Vt = np.linalg.svd(B, full_matrices=False)
        U = Q @ Uhat
        idx_max = np.argmax(np.abs(U), axis=0)
        signs = np.sign(U[idx_max, np.arange(U.shape[1])])
        signs[signs == 0] = 1.0
        U *= signs[None, :]
        Vt *= signs[:, None]
        Z = np.ascontiguousarray(U[:, :d_pca] * s[None, :d_pca], dtype=np.float64)
        return Z, np.ascontiguousarray(Vt[:d_pca, :], dtype=np.float64), None
    u, s, vt = randomized_svd(
        X_f32, n_components=d_pca, n_iter=2, random_state=int(seed)
    )
    return (
        (u * s[None, :]).astype(np.float64, copy=False),
        vt.astype(np.float64, copy=False),
        None,
    )


def _fuse_views_per_cell(
    Z_m: np.ndarray,
    Z_s: np.ndarray,
    w_cell: np.ndarray,
    d: int = 20,
    alpha: float = 0.08,
) -> np.ndarray:
    Zm_c = Z_m - np.mean(Z_m, axis=0, keepdims=True)
    Zm_c /= float(np.linalg.norm(Zm_c)) + 1e-12
    Zs_c = Z_s - np.mean(Z_s, axis=0, keepdims=True)
    Zs_c /= float(np.linalg.norm(Zs_c)) + 1e-12
    ws = np.clip(0.5 * w_cell, 0.0, 0.5)[:, None]
    aug = np.hstack([np.sqrt(1.0 - ws) * Zm_c, np.sqrt(ws) * Zs_c])
    G = aug.T @ aug
    G = 0.5 * (G + G.T)
    evals, evecs = np.linalg.eigh(G)
    d_take = min(int(d), G.shape[0])
    s = np.sqrt(np.maximum(evals[-d_take:][::-1], 1e-12))
    V = evecs[:, -d_take:][:, ::-1]
    Z_out = (aug @ V) * np.power(s, -float(alpha))[None, :]
    idx_max = np.argmax(np.abs(Z_out), axis=0)
    signs = np.sign(Z_out[idx_max, np.arange(Z_out.shape[1])])
    signs[signs == 0] = 1.0
    Z_out *= signs[None, :]
    rms = float(np.sqrt(np.mean(Z_out * Z_out))) + 1e-12
    return np.ascontiguousarray(Z_out / rms, dtype=np.float64)


def _fuse_views_fast(
    views: List[np.ndarray], weights: List[float], d: int = 20, alpha: float = 0.08
) -> np.ndarray:
    parts = []
    for Zv, w in zip(views, weights):
        if w <= 1e-8:
            continue
        Zc = Zv - np.mean(Zv, axis=0, keepdims=True)
        nm = float(np.linalg.norm(Zc)) + 1e-12
        parts.append(np.sqrt(w) * (Zc / nm))
    aug = np.hstack(parts)
    G = aug.T @ aug
    G = 0.5 * (G + G.T)
    evals, evecs = np.linalg.eigh(G)
    d_take = min(int(d), G.shape[0])
    s = np.sqrt(np.maximum(evals[-d_take:][::-1], 1e-12))
    V = evecs[:, -d_take:][:, ::-1]
    Z_out = (aug @ V) * np.power(s, -float(alpha))[None, :]
    idx_max = np.argmax(np.abs(Z_out), axis=0)
    signs = np.sign(Z_out[idx_max, np.arange(Z_out.shape[1])])
    signs[signs == 0] = 1.0
    Z_out *= signs[None, :]
    rms = float(np.sqrt(np.mean(Z_out * Z_out))) + 1e-12
    return np.ascontiguousarray(Z_out / rms, dtype=np.float64)


def realm(
    X: Any,
    coords: Optional[np.ndarray] = None,
    config: Optional[REALMConfig] = None,
    **kwargs: Any,
) -> REALMResult:
    if hasattr(X, "X") and hasattr(X, "obsm") and hasattr(X, "var"):
        return _realm_object(X, coords=coords, config=config, **kwargs)
    cfg = config if config is not None else REALMConfig(**kwargs)
    if config is not None and kwargs:
        merged = dict(cfg.__dict__)
        merged.update(kwargs)
        cfg = REALMConfig(**merged)

    n_thr = max(1, int(cfg.cores))
    ctx = (
        threadpool_limits(limits=n_thr)
        if threadpool_limits is not None
        else nullcontext()
    )
    with ctx:
        return _realm_impl(X, coords, cfg)


def _realm_impl(X: Any, coords: Optional[np.ndarray], cfg: REALMConfig) -> REALMResult:
    t0 = time.perf_counter()
    lib = _load_core_lib()
    lib.realm_set_num_threads(max(1, int(cfg.cores)))
    has_omp = bool(lib.realm_has_openmp())
    backend_name = "cpp_openmp" if has_omp else "cpp_serial"

    n, g = X.shape
    if n < 3 or g < 2:
        raise ValueError("X must have at least 3 observations and 2 features")
    d_eff = min(int(cfg.d), n - 1, g)
    use_sparse_op = sparse.issparse(X) and (X.nnz / float(n * g) < 0.25)
    if use_sparse_op:
        X_op = _ImplicitCenteredCSR(X, lib=lib)
        x_norm2 = float(X_op._x_norm2)
        _xw = X_op.xw
        _xtz = X_op.xtz
    else:
        X_unit, x_norm2 = _prepare_unit_matrix_f32(X, lib=lib, copy_x=cfg.copy_x)

        def _xw(W):
            return _mm_xw(X_unit, W, lib=lib)

        def _xtz(Z):
            return _mm_xtz(X_unit, Z, lib=lib)

    is_auto_omega = isinstance(cfg.omega, str) and cfg.omega.strip().lower() == "auto"
    if isinstance(cfg.omega, str) and not is_auto_omega:
        raise ValueError(
            f"omega must be a float in [0, 1] or 'auto', got {cfg.omega!r}"
        )
    if (not is_auto_omega) and (not (0.0 <= float(cfg.omega) <= 1.0)):
        raise ValueError(f"omega must be in [0, 1], got {cfg.omega!r}")

    is_auto_lam = isinstance(cfg.lam, str) and cfg.lam.strip().lower() == "auto"
    if isinstance(cfg.lam, str) and not is_auto_lam:
        raise ValueError(f"lam must be a non-negative float or 'auto', got {cfg.lam!r}")
    if (not is_auto_lam) and (float(cfg.lam) < 0.0):
        raise ValueError(f"lam must be non-negative, got {cfg.lam!r}")

    is_auto_k_spat = (
        isinstance(cfg.k_spat, str) and cfg.k_spat.strip().lower() == "auto"
    )
    if isinstance(cfg.k_spat, str) and not is_auto_k_spat:
        raise ValueError(f"k_spat must be a positive int or 'auto', got {cfg.k_spat!r}")
    if (not is_auto_k_spat) and int(cfg.k_spat) < 1:
        raise ValueError(f"k_spat must be >= 1, got {cfg.k_spat!r}")
    dual_mode = str(cfg.dual_readout).strip().lower()
    if dual_mode not in ("zm_z", "zm_xwg", "none"):
        raise ValueError(
            f"dual_readout must be 'zm_z', 'zm_xwg', or 'none', got {cfg.dual_readout!r}"
        )

    has_spatial = coords is not None and (is_auto_omega or float(cfg.omega) > 0.0)
    if has_spatial and np.asarray(coords).shape[0] != n:
        raise ValueError("coords must have the same number of rows as X")
    gamma_eff = float(cfg.gamma) if cfg.use_macro else 0.0
    n_rounds = (
        int(cfg.max_iters)
        if (cfg.update_edges or cfg.update_basis or cfg.use_macro)
        else 1
    )

    d_pca = min(max(20, d_eff), n - 1, g)
    C_gram = None
    if use_sparse_op:
        if n >= 2 * g and g <= 2200:
            C_gram = X_op.gram()
            _, evecs = np.linalg.eigh(C_gram)
            V = np.ascontiguousarray(evecs[:, -d_pca:][:, ::-1], dtype=np.float64)
            Z_pca = X_op.xw(V)
            idx_max = np.argmax(np.abs(Z_pca), axis=0)
            signs = np.sign(Z_pca[idx_max, np.arange(Z_pca.shape[1])])
            signs[signs == 0] = 1.0
            Z_pca *= signs[None, :]
            V *= signs[None, :]
            vt0 = V.T
        else:
            u0, s0, vt0 = _randomized_svd_implicit(
                X_op, n_components=d_pca, n_iter=3, seed=int(cfg.seed)
            )
            Z_pca = (u0 * s0[None, :]).astype(np.float64, copy=False)
            del u0, s0
    else:
        Z_pca, vt0, C_gram = _fast_svd_and_gram(
            X_unit, d_pca=d_pca, seed=int(cfg.seed), lib=lib
        )
    Ae0 = _build_sym_knn(
        Z_pca,
        k=cfg.k_expr,
        use_kdtree=False,
        lib=lib,
        seed=cfg.seed,
        local_bandwidth=cfg.local_bandwidth,
        cores=cfg.cores,
    )
    del Z_pca

    k_spat_eff = 6
    r2_self = 0.5
    if has_spatial:
        xy = np.asarray(coords, dtype=np.float64)
        q_max = min(16 if is_auto_k_spat else int(cfg.k_spat) + 4, n)
        dists_sp, idx_sp = cKDTree(xy).query(
            xy, k=q_max, workers=max(1, int(cfg.cores))
        )
        if q_max == 1:
            dists_sp = dists_sp[:, None]
            idx_sp = idx_sp[:, None]
        max_k_avail = min(15 if is_auto_k_spat else int(cfg.k_spat), max(1, n - 1))
        d_sp, i_sp = _exclude_self_kneighbors(
            dists_sp, idx_sp.astype(np.int64), max_k_avail
        )

        def _make_sp_csr(k_cur: int) -> sparse.csr_matrix:
            if cfg.local_bandwidth:
                ip_c, ix_c, dt_c = _build_sym_csr_cpp(
                    d_sp[:, :k_cur], i_sp[:, :k_cur], lib
                )
                A_c = sparse.csr_matrix((dt_c, ix_c, ip_c), shape=(n, n))
                A_c.sort_indices()
                return A_c
            return _build_sym_knn(
                xy,
                k=k_cur,
                use_kdtree=True,
                lib=lib,
                seed=cfg.seed,
                local_bandwidth=False,
                cores=cfg.cores,
            )

        grid_ratio = (
            float(np.median(d_sp[:, 5] / np.maximum(d_sp[:, 0], 1e-12)))
            if d_sp.shape[1] >= 6
            else 0.0
        )
        As_dict: Dict[int, sparse.csr_matrix] = {}
        if is_auto_k_spat:
            k6 = min(6, d_sp.shape[1])
            As_dict[k6] = _make_sp_csr(k6)
            if grid_ratio >= 1.65 and d_sp.shape[1] >= 15:
                As_dict[15] = _make_sp_csr(15)
        else:
            ks_req = min(int(cfg.k_spat), d_sp.shape[1])
            As_dict[ks_req] = _make_sp_csr(ks_req)

        if (
            is_auto_omega
            or is_auto_lam
            or len(As_dict) > 1
            or float(cfg.spatial_gate_eta) > 0.0
        ):
            est_ms = _estimate_spatial_weight_multiscale(
                X_op if use_sparse_op else X_unit,
                As_dict,
                lib=lib,
                C_gram=C_gram,
                seed=int(cfg.seed),
            )
            k_spat_eff = max(est_ms.keys(), key=lambda kk: est_ms[kk]["a_cv"])
            est = est_ms[k_spat_eff]
            As0 = As_dict[k_spat_eff]
            omega_eff = float(est["omega"]) if is_auto_omega else float(cfg.omega)
            lam_eff = float(est["lam"]) if is_auto_lam else float(cfg.lam)
            r2_self = float(est["r2_self"])
        else:
            k_spat_eff = next(iter(As_dict.keys()))
            As0 = As_dict[k_spat_eff]
            omega_eff = float(cfg.omega)
            lam_eff = float(cfg.lam)
        e_indptr, e_indices, we0, e_rev = _compute_rev_indices(Ae0, lib)
        nnz_e = len(we0)
        s_indptr, s_indices, ws0, s_rev = _compute_rev_indices(As0, lib)
        nnz_s = len(ws0)
    else:
        omega_eff = 0.0
        lam_eff = 3.5 if is_auto_lam else float(cfg.lam)
        e_indptr, e_indices, we0, e_rev = _compute_rev_indices(Ae0, lib)
        nnz_e = len(we0)
        s_indptr = s_indices = ws0 = s_rev = None
        nnz_s = 0

    u_indptr, u_indices, u_to_e, u_to_s = _build_union_mapping(
        n, e_indptr, e_indices, s_indptr, s_indices, lib
    )
    nnz_u = len(u_indices)
    u_indices32 = np.ascontiguousarray(u_indices, dtype=np.int32)
    s_indices32 = (
        np.ascontiguousarray(s_indices, dtype=np.int32)
        if s_indices is not None
        else None
    )

    we_cur = we0.copy()
    ws_cur = ws0.copy() if ws0 is not None else None
    we_cand = np.empty_like(we0)
    ws_cand = np.empty_like(ws0) if ws0 is not None else None
    we_try = np.empty_like(we0)
    ws_try = np.empty_like(ws0) if ws0 is not None else None
    wu_cur = np.empty(nnz_u, dtype=np.float64)
    wu_try = np.empty(nnz_u, dtype=np.float64)
    w_cell_cur = np.full(n, omega_eff, dtype=np.float64)
    w_cell_cand = np.full(n, omega_eff, dtype=np.float64)
    w_cell_try = np.full(n, omega_eff, dtype=np.float64)

    lib.realm_fuse_union_gather(
        nnz_u,
        _ptr_i64(u_to_e),
        _ptr_f64(we_cur),
        _ptr_i64(u_to_s),
        _ptr_f64(ws_cur),
        omega_eff,
        _ptr_f64(wu_cur),
    )

    pcg_r = np.empty((n, d_eff), dtype=np.float64)
    pcg_p = np.empty((n, d_eff), dtype=np.float64)
    pcg_q = np.empty((n, d_eff), dtype=np.float64)
    pcg_wnorm = np.empty(nnz_u, dtype=np.float64)
    ws_inv_sqrt_deg = np.empty(n, dtype=np.float32)
    ws_w_norm = np.empty(max(nnz_u, nnz_s, 1), dtype=np.float32)
    ws_Xf = np.empty((n, d_eff), dtype=np.float32)
    ws_Rf = np.empty((n, d_eff), dtype=np.float32)
    ws_Pf = np.empty((n, d_eff), dtype=np.float32)
    ws_Qf = np.empty((n, d_eff), dtype=np.float32)
    cg_all_converged = True

    def _solve_cg(
        wu: np.ndarray,
        rhs: np.ndarray,
        gamma_c: float,
        x_init: Optional[np.ndarray],
        tol_override: Optional[float] = None,
        ip: Optional[np.ndarray] = None,
        ix64: Optional[np.ndarray] = None,
        ix32: Optional[np.ndarray] = None,
        lam_override: Optional[float] = None,
        use_f32_override: Optional[bool] = None,
    ) -> Tuple[np.ndarray, float, int]:
        nonlocal cg_all_converged
        ip_c = u_indptr if ip is None else ip
        ix64_c = u_indices if ix64 is None else ix64
        ix32_c = u_indices32 if ix32 is None else ix32
        lam_c = lam_eff if lam_override is None else float(lam_override)
        tol_c = float(cfg.cg_tol if tol_override is None else tol_override)
        use_f32 = (
            cfg.mixed_precision_pcg
            if use_f32_override is None
            else bool(use_f32_override)
        ) and (n < 2_000_000_000)
        Z_out = (
            np.ascontiguousarray(x_init.copy(), dtype=np.float64)
            if x_init is not None
            else np.zeros((n, d_eff), dtype=np.float64)
        )
        rhs_c = np.ascontiguousarray(rhs, dtype=np.float64)
        mres = ctypes.c_double(0.0)
        tits = ctypes.c_int32(0)
        if use_f32:
            rc = lib.realm_block_pcg_csr_f32_ws(
                n,
                d_eff,
                _ptr_i64(ip_c),
                _ptr_i32(ix32_c),
                _ptr_f64(wu),
                float(gamma_c),
                float(lam_c),
                _ptr_f64(rhs_c),
                _ptr_f64(Z_out),
                tol_c,
                200,
                ctypes.byref(mres),
                ctypes.byref(tits),
                _ptr_f32(ws_inv_sqrt_deg),
                _ptr_f32(ws_w_norm),
                _ptr_f32(ws_Xf),
                _ptr_f32(ws_Rf),
                _ptr_f32(ws_Pf),
                _ptr_f32(ws_Qf),
            )
            if rc < 0:
                raise RuntimeError(f"realm_block_pcg_csr_f32_ws failed with rc={rc}")
            if rc == 1:
                cg_all_converged = False
                warnings.warn(
                    f"REALM PCG (f32) reached maxiter=200 with max_rel_res={mres.value:.2e}",
                    RuntimeWarning,
                )
            return Z_out, float(mres.value), int(tits.value)
        wn_buf = (
            pcg_wnorm
            if len(wu) <= len(pcg_wnorm)
            else np.empty(len(wu), dtype=np.float64)
        )
        rc = lib.realm_block_pcg_csr_ext2(
            n,
            d_eff,
            _ptr_i64(ip_c),
            _ptr_i64(ix64_c),
            _ptr_f64(wu),
            float(gamma_c),
            ctypes.POINTER(ctypes.c_double)(),
            float(lam_c),
            _ptr_f64(rhs_c),
            _ptr_f64(Z_out),
            tol_c,
            300,
            ctypes.byref(mres),
            ctypes.byref(tits),
            0.0,
            ctypes.POINTER(ctypes.c_int64)(),
            ctypes.POINTER(ctypes.c_int64)(),
            ctypes.POINTER(ctypes.c_double)(),
            _ptr_f64(pcg_r),
            _ptr_f64(pcg_p),
            _ptr_f64(pcg_q),
            _ptr_f64(wn_buf),
        )
        if rc < 0:
            raise RuntimeError(f"realm_block_pcg_csr_ext2 failed with rc={rc}")
        if rc == 1:
            cg_all_converged = False
            warnings.warn(
                f"REALM PCG reached maxiter=300 with max_rel_res={mres.value:.2e}",
                RuntimeWarning,
            )
        return Z_out, float(mres.value), int(tits.value)

    W_g = np.ascontiguousarray(vt0[:d_eff].T, dtype=np.float64)
    del vt0
    XWg0 = _xw(W_g)
    tol0 = (
        max(float(cfg.cg_tol), 5e-4)
        if (cfg.inexact_cg and n_rounds > 1)
        else float(cfg.cg_tol)
    )
    Z_cur, res0, cg_it0 = _solve_cg(wu_cur, XWg0, 0.0, None, tol_override=tol0)
    del XWg0
    Zc0 = Z_cur - np.mean(Z_cur, axis=0, keepdims=True)
    s_ref = float(np.sqrt(np.sum(Zc0 * Zc0) / max(d_eff, 1))) + 1e-12
    del Zc0
    kappa_rel = (
        float(cfg.schatten_kappa_lam) * lam_eff
        if (n_rounds > 1 and float(cfg.schatten_kappa_lam) > 0.0)
        else 0.0
    )
    p_sch = float(cfg.schatten_p)

    W_g = _polar_orthonormal(_xtz(Z_cur))
    XWg_cur = _xw(W_g)
    total_cg_iters = int(cg_it0)

    Zd_buf = np.empty((n, d_eff), dtype=np.float64)
    lib.realm_degree_normalize_z(
        n,
        d_eff,
        _ptr_i64(u_indptr),
        _ptr_f64(wu_cur),
        _ptr_f64(Z_cur),
        _ptr_f64(Zd_buf),
        ctypes.POINTER(ctypes.c_double)(),
    )
    d2_e0 = np.empty(nnz_e, dtype=np.float64)
    lib.realm_edge_dist2_csr(
        n,
        d_eff,
        _ptr_i64(e_indptr),
        _ptr_i64(e_indices),
        _ptr_f64(Zd_buf),
        _ptr_f64(d2_e0),
    )
    eta_e = max(float(cfg.tilde_eta_e) * float(np.median(0.5 * lam_eff * d2_e0)), 1e-6)
    del d2_e0
    if has_spatial and s_indptr is not None and s_indices is not None:
        d2_s0 = np.empty(nnz_s, dtype=np.float64)
        lib.realm_edge_dist2_csr(
            n,
            d_eff,
            _ptr_i64(s_indptr),
            _ptr_i64(s_indices),
            _ptr_f64(Zd_buf),
            _ptr_f64(d2_s0),
        )
        eta_s = max(
            float(cfg.tilde_eta_s) * float(np.median(0.5 * lam_eff * d2_s0)), 1e-6
        )
        del d2_s0
    else:
        eta_s = 1.0

    # Continuous Bayesian SNR-weighted per-cell spatial gate calibration (fixed once from Z^(0))
    snr_scale = float(np.clip((r2_self - 0.14) / 0.05, 0.0, 1.0))
    node_temp_s: Optional[np.ndarray] = None
    kappa_noise = float(cfg.spatial_noise_kappa)
    if (
        has_spatial
        and cfg.update_edges
        and (n_rounds > 1)
        and (kappa_noise > 0.0)
        and (snr_scale < 1.0 - 1e-12)
    ):
        x_row2 = (
            X_op.row_norm2()
            if use_sparse_op
            else np.einsum("ij,ij->i", X_unit, X_unit, dtype=np.float64)
        )
        resid_i = np.maximum(
            x_row2
            - 2.0 * np.einsum("ij,ij->i", Z_cur, XWg_cur)
            + np.einsum("ij,ij->i", Z_cur, Z_cur),
            0.0,
        )
        med_r = float(np.median(resid_i))
        if med_r > 1e-12:
            v_rel = np.clip(resid_i / med_r, 0.25, 3.0)
            node_temp_s = np.ascontiguousarray(
                1.0 + kappa_noise * (1.0 - snr_scale) * v_rel, dtype=np.float64
            )

    gate_active = (
        (float(cfg.spatial_gate_eta) > 0.0)
        and has_spatial
        and (omega_eff > 1e-6)
        and (snr_scale > 1e-3)
        and cfg.update_edges
        and (n_rounds > 1)
    )
    if gate_active:
        ee0_row = np.empty(n, dtype=np.float64)
        lib.realm_row_dirichlet_energy(
            n,
            d_eff,
            _ptr_i64(e_indptr),
            _ptr_i64(e_indices),
            _ptr_f64(we0),
            _ptr_f64(Zd_buf),
            lam_eff,
            _ptr_f64(ee0_row),
        )
        eta_w_fixed = max(
            (float(cfg.spatial_gate_eta) / max(snr_scale, 1e-4))
            * float(np.median(ee0_row)),
            1e-6,
        )
        del ee0_row
    else:
        eta_w_fixed = 1e9

    b_e = float(cfg.beta) * eta_e if (cfg.use_macro and cfg.update_edges) else 0.0
    b_s = (
        float(cfg.beta) * eta_s
        if (cfg.use_macro and cfg.update_edges and has_spatial)
        else 0.0
    )

    P_cur = R_cur = M_cur = V_cur = rho_cur = r_effs_cur = None
    d2_buf = d2_cand_buf = P_cand = P_try = R_buf = None
    r_max_cur = 1
    tau_p = 0.05
    k_mac = 0
    res_sum_cur = 0.0
    if cfg.use_macro:
        P0 = _unsupervised_macro_init(
            Z_cur, resolution=cfg.macro_resolution, seed=cfg.seed, lib=lib
        )
        k_mac = int(P0.shape[1])
        M_cur, V_cur, rho_cur, r_effs_cur, r_max_cur = _fit_macro_subspaces(
            Z_cur,
            P0,
            lib=lib,
            subspace_rank=cfg.subspace_rank,
            adaptive_rank=cfg.adaptive_rank,
            eb_shrink=cfg.eb_shrink,
        )
        d2_buf = np.empty((n, k_mac), dtype=np.float64)
        d2_gap = np.empty(n, dtype=np.float64)
        lib.realm_macro_eb_eval_d2(
            n,
            d_eff,
            k_mac,
            r_max_cur,
            _ptr_f64(Z_cur),
            _ptr_f64(M_cur),
            _ptr_f64(V_cur),
            _ptr_f64(rho_cur),
            _ptr_i32(r_effs_cur),
            _ptr_f64(d2_buf),
            _ptr_f64(d2_gap),
        )
        tau_p = max(
            float(cfg.tilde_tau) * gamma_eff * float(np.median(d2_gap) + 1e-6), 1e-6
        )
        del d2_gap
        P_cur = np.empty((n, k_mac), dtype=np.float64)
        P_cand = np.empty((n, k_mac), dtype=np.float64)
        P_try = np.empty((n, k_mac), dtype=np.float64)
        d2_cand_buf = np.empty((n, k_mac), dtype=np.float64)
        if cfg.freeze_p:
            np.copyto(P_cur, P0)
        else:
            lib.realm_macro_p_update_coupled_union(
                n,
                k_mac,
                _ptr_f64(d2_buf),
                _ptr_f64(P0),
                _ptr_i64(u_indptr),
                _ptr_i64(u_indices),
                _ptr_i64(u_to_e),
                _ptr_f64(we_cur),
                _ptr_i64(u_to_s),
                _ptr_f64(ws_cur),
                omega_eff,
                gamma_eff,
                tau_p,
                b_e,
                b_s,
                int(cfg.p_inner_steps),
                _ptr_f64(P_cur),
                ctypes.POINTER(ctypes.c_double)(),
            )
        del P0
        R_cur = np.empty((n, d_eff), dtype=np.float64)
        R_buf = np.empty((n, d_eff), dtype=np.float64)
        res_sum_cur = float(
            lib.realm_macro_eb_target_and_energy(
                n,
                d_eff,
                k_mac,
                r_max_cur,
                _ptr_f64(Z_cur),
                _ptr_f64(M_cur),
                _ptr_f64(V_cur),
                _ptr_f64(rho_cur),
                _ptr_i32(r_effs_cur),
                _ptr_f64(P_cur),
                _ptr_f64(R_cur),
            )
        )

    def _edge_and_gate_energy(
        Z: np.ndarray,
        wu: np.ndarray,
        we: np.ndarray,
        ws: Optional[np.ndarray],
        w_cell: np.ndarray,
        P: Optional[np.ndarray],
    ) -> float:
        if node_temp_s is not None:
            e_edge = float(
                lib.realm_edge_energy_csr_ext(
                    n,
                    d_eff,
                    k_mac,
                    _ptr_i64(u_indptr),
                    _ptr_i64(u_indices),
                    _ptr_f64(wu),
                    _ptr_i64(e_indptr),
                    _ptr_i64(e_indices),
                    _ptr_f64(we),
                    _ptr_f64(we0),
                    _ptr_i64(s_indptr),
                    _ptr_i64(s_indices),
                    _ptr_f64(ws),
                    _ptr_f64(ws0),
                    _ptr_f64(Z),
                    _ptr_f64(P),
                    omega_eff,
                    lam_eff,
                    eta_e,
                    eta_s,
                    b_e,
                    b_s,
                    ctypes.POINTER(ctypes.c_double)(),
                    ctypes.POINTER(ctypes.c_double)(),
                    _ptr_f64(node_temp_s),
                )
            )
        else:
            e_edge = float(
                lib.realm_edge_energy_csr(
                    n,
                    d_eff,
                    k_mac,
                    _ptr_i64(u_indptr),
                    _ptr_i64(u_indices),
                    _ptr_f64(wu),
                    _ptr_i64(e_indptr),
                    _ptr_i64(e_indices),
                    _ptr_f64(we),
                    _ptr_f64(we0),
                    _ptr_i64(s_indptr),
                    _ptr_i64(s_indices),
                    _ptr_f64(ws),
                    _ptr_f64(ws0),
                    _ptr_f64(Z),
                    _ptr_f64(P),
                    omega_eff,
                    lam_eff,
                    eta_e,
                    eta_s,
                    b_e,
                    b_s,
                )
            )
        e_gate = (eta_w_fixed * _bern_kl_sum(w_cell, omega_eff)) if gate_active else 0.0
        return e_edge + e_gate

    def _exact_macro_residual(
        Z: np.ndarray,
        P: Optional[np.ndarray],
        M_s: Optional[np.ndarray],
        V_s: Optional[np.ndarray],
        rho_s: Optional[np.ndarray],
        re_s: Optional[np.ndarray],
        rm_s: int,
        precomputed_res_sum: Optional[float] = None,
    ) -> float:
        if (
            gamma_eff <= 0.0
            or P is None
            or M_s is None
            or V_s is None
            or rho_s is None
            or re_s is None
        ):
            return 0.0
        if precomputed_res_sum is None:
            res_sum = float(
                lib.realm_macro_eb_target_and_energy(
                    n,
                    d_eff,
                    k_mac,
                    rm_s,
                    _ptr_f64(Z),
                    _ptr_f64(M_s),
                    _ptr_f64(V_s),
                    _ptr_f64(rho_s),
                    _ptr_i32(re_s),
                    _ptr_f64(P),
                    ctypes.POINTER(ctypes.c_double)(),
                )
            )
        else:
            res_sum = precomputed_res_sum
        ent = float(lib.realm_p_entropy(n, k_mac, _ptr_f64(P)))
        return float(gamma_eff * res_sum + tau_p * ent)

    def _p_obj_from_d2(
        P: np.ndarray, we: np.ndarray, ws: Optional[np.ndarray]
    ) -> float:
        assert d2_buf is not None
        return float(
            lib.realm_macro_p_obj_from_d2(
                n,
                k_mac,
                _ptr_f64(d2_buf),
                _ptr_f64(P),
                _ptr_i64(e_indptr),
                _ptr_i64(e_indices),
                _ptr_f64(we),
                _ptr_i64(s_indptr),
                _ptr_i64(s_indices),
                _ptr_f64(ws),
                omega_eff,
                gamma_eff,
                tau_p,
                b_e,
                b_s,
            )
        )

    def _full_energy_with_edge(
        Z: np.ndarray,
        XWg: np.ndarray,
        wu: np.ndarray,
        we: np.ndarray,
        ws: Optional[np.ndarray],
        w_cell: np.ndarray,
        P: Optional[np.ndarray],
        M_s: Optional[np.ndarray],
        V_s: Optional[np.ndarray],
        rho_s: Optional[np.ndarray],
        re_s: Optional[np.ndarray],
        rm_s: int,
        precomputed_res_sum: Optional[float] = None,
    ) -> Tuple[float, float]:
        recon = float(
            x_norm2 - 2.0 * np.einsum("ij,ij->", Z, XWg) + np.einsum("ij,ij->", Z, Z)
        )
        _, sp_val = _schatten_tangent_and_val(Z, p_sch, kappa_rel, s_ref)
        e_edge = _edge_and_gate_energy(Z, wu, we, ws, w_cell, P)
        e_mac = _exact_macro_residual(
            Z, P, M_s, V_s, rho_s, re_s, rm_s, precomputed_res_sum=precomputed_res_sum
        )
        return recon + sp_val + e_edge + e_mac, e_edge

    energy_prev, e_edge_cur = _full_energy_with_edge(
        Z_cur,
        XWg_cur,
        wu_cur,
        we_cur,
        ws_cur,
        w_cell_cur,
        P_cur,
        M_cur,
        V_cur,
        rho_cur,
        r_effs_cur,
        r_max_cur,
        precomputed_res_sum=res_sum_cur if cfg.use_macro else None,
    )
    cen_prev, rot_prev = _subspace_basis(Z_cur, d_eff)
    n_comp0 = _count_positive_components(n, u_indptr, u_indices, wu_cur, lib=lib)

    traj: List[Dict[str, float]] = [
        {
            "iter": 0,
            "energy": float(energy_prev),
            "rel_energy_drop": 0.0,
            "subspace_delta": 0.0,
            "n_components": n_comp0,
            "max_cg_rel_residual": float(res0),
            "cg_iters": int(cg_it0),
        }
    ]

    for it in range(1, n_rounds):
        we_next, ws_next, wu_next, w_cell_next = we_cur, ws_cur, wu_cur, w_cell_cur
        edge_accepted_flag = False
        if cfg.update_edges:
            lib.realm_degree_normalize_z(
                n,
                d_eff,
                _ptr_i64(u_indptr),
                _ptr_f64(wu_cur),
                _ptr_f64(Z_cur),
                _ptr_f64(Zd_buf),
                ctypes.POINTER(ctypes.c_double)(),
            )
            lib.realm_gibbs_update_csr(
                n,
                d_eff,
                k_mac,
                _ptr_i64(e_indptr),
                _ptr_i64(e_indices),
                _ptr_i64(e_rev),
                _ptr_f64(we0),
                _ptr_f64(Zd_buf),
                _ptr_f64(P_cur),
                lam_eff,
                b_e,
                eta_e,
                _ptr_f64(we_cand),
            )
            if has_spatial and ws_cand is not None and s_indptr is not None:
                if node_temp_s is not None:
                    lib.realm_gibbs_update_csr_ext(
                        n,
                        d_eff,
                        k_mac,
                        _ptr_i64(s_indptr),
                        _ptr_i64(s_indices),
                        _ptr_i64(s_rev),
                        _ptr_f64(ws0),
                        _ptr_f64(Zd_buf),
                        _ptr_f64(P_cur),
                        lam_eff,
                        b_s,
                        eta_s,
                        ctypes.POINTER(ctypes.c_double)(),
                        ctypes.POINTER(ctypes.c_double)(),
                        ctypes.POINTER(ctypes.c_double)(),
                        _ptr_f64(node_temp_s),
                        _ptr_f64(ws_cand),
                    )
                else:
                    lib.realm_gibbs_update_csr(
                        n,
                        d_eff,
                        k_mac,
                        _ptr_i64(s_indptr),
                        _ptr_i64(s_indices),
                        _ptr_i64(s_rev),
                        _ptr_f64(ws0),
                        _ptr_f64(Zd_buf),
                        _ptr_f64(P_cur),
                        lam_eff,
                        b_s,
                        eta_s,
                        _ptr_f64(ws_cand),
                    )
            if (
                gate_active
                and ws_cand is not None
                and s_indptr is not None
                and s_indices is not None
            ):
                lib.realm_per_cell_spatial_gate(
                    n,
                    d_eff,
                    _ptr_i64(e_indptr),
                    _ptr_i64(e_indices),
                    _ptr_f64(we_cand),
                    _ptr_i64(s_indptr),
                    _ptr_i64(s_indices),
                    _ptr_f64(ws_cand),
                    _ptr_f64(Zd_buf),
                    lam_eff,
                    omega_eff,
                    eta_w_fixed,
                    _ptr_f64(w_cell_cand),
                )
            else:
                np.copyto(w_cell_cand, w_cell_cur)
            e0_edge = e_edge_cur
            alpha = 1.0
            for _ in range(6):
                lib.realm_blend_weights_csr(
                    nnz_e, _ptr_f64(we_cur), _ptr_f64(we_cand), alpha, _ptr_f64(we_try)
                )
                if (
                    has_spatial
                    and ws_cur is not None
                    and ws_cand is not None
                    and ws_try is not None
                ):
                    lib.realm_blend_weights_csr(
                        nnz_s,
                        _ptr_f64(ws_cur),
                        _ptr_f64(ws_cand),
                        alpha,
                        _ptr_f64(ws_try),
                    )
                if gate_active:
                    lib.realm_blend_weights_csr(
                        n,
                        _ptr_f64(w_cell_cur),
                        _ptr_f64(w_cell_cand),
                        alpha,
                        _ptr_f64(w_cell_try),
                    )
                    lib.realm_fuse_union_per_cell(
                        n,
                        _ptr_i64(u_indptr),
                        _ptr_i32(u_indices32),
                        _ptr_i64(u_to_e),
                        _ptr_f64(we_try),
                        _ptr_i64(u_to_s),
                        _ptr_f64(ws_try),
                        _ptr_f64(w_cell_try),
                        _ptr_f64(wu_try),
                    )
                else:
                    np.copyto(w_cell_try, w_cell_cur)
                    lib.realm_fuse_union_gather(
                        nnz_u,
                        _ptr_i64(u_to_e),
                        _ptr_f64(we_try),
                        _ptr_i64(u_to_s),
                        _ptr_f64(ws_try),
                        omega_eff,
                        _ptr_f64(wu_try),
                    )
                e_try_edge = _edge_and_gate_energy(
                    Z_cur, wu_try, we_try, ws_try, w_cell_try, P_cur
                )
                if np.isfinite(e_try_edge) and e_try_edge <= e0_edge + 1e-8:
                    we_next = we_try
                    ws_next = ws_try if ws_try is not None else None
                    wu_next = wu_try
                    w_cell_next = w_cell_try
                    edge_accepted_flag = True
                    break
                alpha *= 0.5

        T_sp, _ = _schatten_tangent_and_val(Z_cur, p_sch, kappa_rel, s_ref)
        rhs = XWg_cur + (
            gamma_eff * R_cur if (cfg.use_macro and R_cur is not None) else 0.0
        )
        if T_sp is not None:
            rhs = rhs + T_sp
        if cfg.inexact_cg:
            if it == n_rounds - 1:
                tol_it = float(cfg.cg_tol)
            elif it <= 2:
                tol_it = max(float(cfg.cg_tol), 2e-3)
            else:
                tol_it = max(float(cfg.cg_tol), 5e-4)
        else:
            tol_it = float(cfg.cg_tol)
        Z_next, res_a, it_a = _solve_cg(
            wu_next,
            rhs,
            gamma_eff,
            Z_cur if cfg.warm_start else None,
            tol_override=tol_it,
        )
        total_cg_iters += it_a

        W_next, XWg_next = W_g, XWg_cur
        if cfg.update_basis:
            W_next = _polar_orthonormal(_xtz(Z_next))
            XWg_next = _xw(W_next)

        P_next, R_next = P_cur, R_cur
        M_next, V_next, rho_next, r_effs_next, r_max_next = (
            M_cur,
            V_cur,
            rho_cur,
            r_effs_cur,
            r_max_cur,
        )
        res_sum_next: Optional[float] = None
        p_src_tag = 0
        r_swapped_flag = False
        if (
            cfg.use_macro
            and P_cur is not None
            and d2_buf is not None
            and d2_cand_buf is not None
            and P_cand is not None
            and P_try is not None
            and R_buf is not None
        ):
            e_sub_old = float(
                lib.realm_macro_eb_target_and_energy(
                    n,
                    d_eff,
                    k_mac,
                    r_max_cur,
                    _ptr_f64(Z_next),
                    _ptr_f64(M_cur),
                    _ptr_f64(V_cur),
                    _ptr_f64(rho_cur),
                    _ptr_i32(r_effs_cur),
                    _ptr_f64(P_cur),
                    ctypes.POINTER(ctypes.c_double)(),
                )
            )
            M_cand, V_cand, rho_cand, re_cand, rm_cand = _fit_macro_subspaces(
                Z_next,
                P_cur,
                lib=lib,
                subspace_rank=cfg.subspace_rank,
                adaptive_rank=cfg.adaptive_rank,
                eb_shrink=cfg.eb_shrink,
            )
            lib.realm_macro_eb_eval_d2(
                n,
                d_eff,
                k_mac,
                rm_cand,
                _ptr_f64(Z_next),
                _ptr_f64(M_cand),
                _ptr_f64(V_cand),
                _ptr_f64(rho_cand),
                _ptr_i32(re_cand),
                _ptr_f64(d2_cand_buf),
                ctypes.POINTER(ctypes.c_double)(),
            )
            e_sub_check = float(np.einsum("ij,ij->", P_cur, d2_cand_buf))
            if np.isfinite(e_sub_check) and e_sub_check <= e_sub_old + 1e-9:
                M_next, V_next, rho_next, r_effs_next, r_max_next = (
                    M_cand,
                    V_cand,
                    rho_cand,
                    re_cand,
                    rm_cand,
                )
                d2_buf, d2_cand_buf = d2_cand_buf, d2_buf
            else:
                lib.realm_macro_eb_eval_d2(
                    n,
                    d_eff,
                    k_mac,
                    r_max_next,
                    _ptr_f64(Z_next),
                    _ptr_f64(M_next),
                    _ptr_f64(V_next),
                    _ptr_f64(rho_next),
                    _ptr_i32(r_effs_next),
                    _ptr_f64(d2_buf),
                    ctypes.POINTER(ctypes.c_double)(),
                )
            if not cfg.freeze_p:
                f_init_c = ctypes.c_double(0.0)
                e_mac_after = float(
                    lib.realm_macro_p_update_coupled_union(
                        n,
                        k_mac,
                        _ptr_f64(d2_buf),
                        _ptr_f64(P_cur),
                        _ptr_i64(u_indptr),
                        _ptr_i64(u_indices),
                        _ptr_i64(u_to_e),
                        _ptr_f64(we_next),
                        _ptr_i64(u_to_s),
                        _ptr_f64(ws_next),
                        omega_eff,
                        gamma_eff,
                        tau_p,
                        b_e,
                        b_s,
                        int(cfg.p_inner_steps),
                        _ptr_f64(P_cand),
                        ctypes.byref(f_init_c),
                    )
                )
                e_mac_before = float(f_init_c.value)
                if np.isfinite(e_mac_after) and e_mac_after <= e_mac_before + 1e-9:
                    P_next = P_cand
                    p_src_tag = 1
                else:
                    alpha_p = 0.5
                    for _ in range(5):
                        np.multiply(P_cur, 1.0 - alpha_p, out=P_try)
                        P_try += alpha_p * P_cand
                        e_try = _p_obj_from_d2(P_try, we_next, ws_next)
                        if np.isfinite(e_try) and e_try <= e_mac_before + 1e-9:
                            P_next = P_try
                            p_src_tag = 2
                            break
                        alpha_p *= 0.5

            res_sum_next = float(
                lib.realm_macro_eb_target_and_energy(
                    n,
                    d_eff,
                    k_mac,
                    r_max_next,
                    _ptr_f64(Z_next),
                    _ptr_f64(M_next),
                    _ptr_f64(V_next),
                    _ptr_f64(rho_next),
                    _ptr_i32(r_effs_next),
                    _ptr_f64(P_next),
                    _ptr_f64(R_buf),
                )
            )
            R_next = R_buf
            r_swapped_flag = True

        energy_now, e_edge_next = _full_energy_with_edge(
            Z_next,
            XWg_next,
            wu_next,
            we_next,
            ws_next,
            w_cell_next,
            P_next,
            M_next,
            V_next,
            rho_next,
            r_effs_next,
            r_max_next,
            precomputed_res_sum=res_sum_next,
        )
        if (not np.isfinite(energy_now)) or (energy_now > energy_prev + 1e-8):
            we_next, ws_next, wu_next, w_cell_next = we_cur, ws_cur, wu_cur, w_cell_cur
            Z_next, W_next, XWg_next = Z_cur, W_g, XWg_cur
            P_next, R_next = P_cur, R_cur
            M_next, V_next, rho_next, r_effs_next, r_max_next = (
                M_cur,
                V_cur,
                rho_cur,
                r_effs_cur,
                r_max_cur,
            )
            energy_now = energy_prev
            e_edge_next = e_edge_cur
        else:
            if edge_accepted_flag:
                we_cur, we_try = we_try, we_cur
                if ws_cur is not None and ws_try is not None:
                    ws_cur, ws_try = ws_try, ws_cur
                wu_cur, wu_try = wu_try, wu_cur
                w_cell_cur, w_cell_try = w_cell_try, w_cell_cur
                we_next, ws_next, wu_next, w_cell_next = (
                    we_cur,
                    ws_cur,
                    wu_cur,
                    w_cell_cur,
                )
            if p_src_tag == 1 and P_cur is not None and P_cand is not None:
                P_cur, P_cand = P_cand, P_cur
                P_next = P_cur
            elif p_src_tag == 2 and P_cur is not None and P_try is not None:
                P_cur, P_try = P_try, P_cur
                P_next = P_cur
            if r_swapped_flag and R_cur is not None and R_buf is not None:
                R_cur, R_buf = R_buf, R_cur
                R_next = R_cur

        cen_now, rot_now = _subspace_basis(Z_next, d_eff)
        cross_q = rot_now @ (cen_now.T @ cen_prev) @ rot_prev.T
        sub_delta = float(
            np.sqrt(max(0.0, 1.0 - float(np.sum(cross_q * cross_q)) / float(d_eff)))
        )
        if abs(sub_delta - cfg.subspace_tol) < 1e-7 or sub_delta < 1e-6:
            q_prev_exact = np.linalg.qr(
                Z_cur - np.mean(Z_cur, axis=0, keepdims=True), mode="reduced"
            )[0]
            q_now_exact = np.linalg.qr(
                Z_next - np.mean(Z_next, axis=0, keepdims=True), mode="reduced"
            )[0]
            cross_q = q_now_exact.T @ q_prev_exact
            sub_delta = float(
                np.sqrt(max(0.0, 1.0 - float(np.sum(cross_q * cross_q)) / float(d_eff)))
            )
        rel_drop = float((energy_prev - energy_now) / (abs(energy_prev) + 1e-12))
        n_comp = (
            _count_positive_components(n, u_indptr, u_indices, wu_next, lib=lib)
            if cfg.check_connectivity
            else n_comp0
        )

        traj.append(
            {
                "iter": int(it),
                "energy": float(energy_now),
                "rel_energy_drop": rel_drop,
                "subspace_delta": sub_delta,
                "n_components": n_comp,
                "max_cg_rel_residual": float(res_a),
                "cg_iters": int(it_a),
            }
        )

        we_cur, ws_cur, wu_cur, w_cell_cur = we_next, ws_next, wu_next, w_cell_next
        Z_cur, W_g, XWg_cur, P_cur, R_cur = Z_next, W_next, XWg_next, P_next, R_next
        M_cur, V_cur, rho_cur, r_effs_cur, r_max_cur = (
            M_next,
            V_next,
            rho_next,
            r_effs_next,
            r_max_next,
        )
        energy_prev = energy_now
        e_edge_cur = e_edge_next
        cen_prev, rot_prev = cen_now, rot_now

        if it >= 4 and abs(rel_drop) < cfg.energy_tol and sub_delta < cfg.subspace_tol:
            break

    n_comp_final = _count_positive_components(n, u_indptr, u_indices, wu_cur, lib=lib)
    traj[-1]["n_components"] = n_comp_final

    # Purified dual-channel spectral readout on the converged heterogeneous-cycle state
    if dual_mode == "none":
        Z_out = Z_cur
    elif (
        has_spatial
        and omega_eff > 0.0
        and s_indptr is not None
        and s_indices is not None
        and ws_cur is not None
    ):
        tol_ro = max(float(cfg.cg_tol), 5e-4) if cfg.inexact_cg else float(cfg.cg_tol)
        Z_m, _, cg_m = _solve_cg(
            wu_cur, Z_cur, 0.0, Z_cur, tol_override=tol_ro, lam_override=0.4 * lam_eff
        )
        rhs_s = XWg_cur if dual_mode == "zm_xwg" else Z_cur
        Z_s, _, cg_s = _solve_cg(
            ws_cur,
            rhs_s,
            0.0,
            Z_cur,
            tol_override=tol_ro,
            ip=s_indptr,
            ix64=s_indices,
            ix32=s_indices32,
            lam_override=lam_eff,
        )
        total_cg_iters += int(cg_m + cg_s)
        if gate_active:
            Z_out = _fuse_views_per_cell(
                Z_m, Z_s, w_cell_cur, d=d_eff, alpha=cfg.alpha_temper
            )
        else:
            w_s = 0.5 * omega_eff
            Z_out = _fuse_views_fast(
                [Z_m, Z_s], [1.0 - w_s, w_s], d=d_eff, alpha=cfg.alpha_temper
            )
    else:
        Z_out = _fuse_views_fast([Z_cur], [1.0], d=d_eff, alpha=cfg.alpha_temper)

    affinity_out: Optional[sparse.csr_matrix] = None
    expr_affinity_out: Optional[sparse.csr_matrix] = None
    spat_affinity_out: Optional[sparse.csr_matrix] = None
    if cfg.return_graphs:
        affinity_out = sparse.csr_matrix(
            (wu_cur.copy(), u_indices.copy(), u_indptr.copy()), shape=(n, n)
        )
        affinity_out.eliminate_zeros()
        affinity_out.sort_indices()
        expr_affinity_out = sparse.csr_matrix(
            (we_cur.copy(), e_indices.copy(), e_indptr.copy()), shape=(n, n)
        )
        expr_affinity_out.sort_indices()
        if (
            has_spatial
            and s_indptr is not None
            and s_indices is not None
            and ws_cur is not None
        ):
            spat_affinity_out = sparse.csr_matrix(
                (ws_cur.copy(), s_indices.copy(), s_indptr.copy()), shape=(n, n)
            )
            spat_affinity_out.sort_indices()

    return REALMResult(
        embedding=Z_out,
        gene_basis=W_g,
        trajectory=traj,
        n_iters_run=int(len(traj) - 1),
        total_cg_iters=int(total_cg_iters),
        max_cg_rel_residual=float(max(r["max_cg_rel_residual"] for r in traj)),
        cg_converged=bool(cg_all_converged),
        energy_init=float(traj[0]["energy"]),
        energy_final=float(traj[-1]["energy"]),
        energy_monotone=bool(
            all(
                traj[i]["energy"] <= traj[i - 1]["energy"] + 1e-8
                for i in range(1, len(traj))
            )
        ),
        n_components_init=int(n_comp0),
        n_components_final=int(n_comp_final),
        wall_seconds=float(time.perf_counter() - t0),
        backend=backend_name,
        openmp_threads=int(lib.realm_get_max_threads()),
        omega_eff=float(omega_eff),
        lam_eff=float(lam_eff),
        k_spat_eff=int(k_spat_eff),
        k_macro=int(k_mac),
        r2_self=float(r2_self),
        spatial_trust=w_cell_cur.copy() if has_spatial else None,
        core_embedding=Z_cur,
        affinity=affinity_out,
        expression_affinity=expr_affinity_out,
        spatial_affinity=spat_affinity_out,
    )


def _unit_median_degree(A: sparse.csr_matrix) -> sparse.csr_matrix:
    deg = np.asarray(A.sum(axis=1)).ravel()
    pos = deg[deg > 1e-12]
    med = float(np.median(pos)) if len(pos) > 0 else 1.0
    out = A.copy().tocsr()
    out.data = out.data / max(med, 1e-12)
    return out


def _estimate_spatial_weight_multiscale(
    X_unit_or_op: Any,
    As_dict: Dict[int, sparse.csr_matrix],
    lib: ctypes.CDLL,
    C_gram: Optional[np.ndarray] = None,
    seed: int = 11,
) -> Dict[int, Dict[str, float]]:
    n, g = X_unit_or_op.shape
    if n < 6 or g < 4:
        return {
            k: {"a_cv": 0.0, "r2_self": 0.5, "omega": 0.0, "lam": 3.5} for k in As_dict
        }
    rng_g = np.random.default_rng(int(seed) + 101)
    perm_g = rng_g.permutation(g)
    half = max(1, g // 2)
    g1 = perm_g[:half]
    g2 = perm_g[half:] if half < g else perm_g[:half]
    dv = max(1, min(20, max(5, n // 50), n - 1, len(g1), len(g2)))

    if C_gram is not None:
        _, ev1 = np.linalg.eigh(C_gram[np.ix_(g1, g1)])
        V1_full = np.zeros((g, dv), dtype=np.float64)
        V1_full[g1] = ev1[:, -dv:][:, ::-1]
        _, ev2 = np.linalg.eigh(C_gram[np.ix_(g2, g2)])
        V2_full = np.zeros((g, dv), dtype=np.float64)
        V2_full[g2] = ev2[:, -dv:][:, ::-1]
        if isinstance(X_unit_or_op, _ImplicitCenteredCSR):
            F1 = np.ascontiguousarray(X_unit_or_op.xw(V1_full), dtype=np.float64)
            F2 = np.ascontiguousarray(X_unit_or_op.xw(V2_full), dtype=np.float64)
        else:
            F1 = np.ascontiguousarray(
                (X_unit_or_op @ V1_full.astype(np.float32)).astype(np.float64)
            )
            F2 = np.ascontiguousarray(
                (X_unit_or_op @ V2_full.astype(np.float32)).astype(np.float64)
            )
    elif isinstance(X_unit_or_op, _ImplicitCenteredCSR):
        X_csr = sparse.csr_matrix(
            (X_unit_or_op.data, X_unit_or_op.indices, X_unit_or_op.indptr), shape=(n, g)
        )
        inv_rms = float(X_unit_or_op.inv_rms)
        mu = X_unit_or_op.col_mean

        def _sub_svd(cols: np.ndarray, rs: int) -> np.ndarray:
            sub = X_csr[:, cols].tocsr()
            mu_sub = mu[cols]

            class _SubOp:
                n = X_csr.shape[0]
                g = len(cols)
                shape = (X_csr.shape[0], len(cols))

                def xw(self, W: np.ndarray) -> np.ndarray:
                    W64 = np.asarray(W, dtype=np.float64)
                    return inv_rms * (
                        sub.dot(W64) - np.outer(np.ones(self.n), mu_sub @ W64)
                    )

                def xtz(self, Z: np.ndarray) -> np.ndarray:
                    Z64 = np.asarray(Z, dtype=np.float64)
                    return inv_rms * (
                        sub.T.dot(Z64) - np.outer(mu_sub, Z64.sum(axis=0))
                    )

            u, s, _ = _randomized_svd_implicit(
                _SubOp(), n_components=dv, n_iter=2, seed=rs
            )
            return np.ascontiguousarray((u * s[None, :]).astype(np.float64, copy=False))

        F1 = _sub_svd(g1, int(seed) + 101)
        F2 = _sub_svd(g2, int(seed) + 202)
    else:
        u1, s1, _ = randomized_svd(
            X_unit_or_op[:, g1], n_components=dv, n_iter=2, random_state=int(seed) + 101
        )
        u2, s2, _ = randomized_svd(
            X_unit_or_op[:, g2], n_components=dv, n_iter=2, random_state=int(seed) + 202
        )
        F1 = np.ascontiguousarray((u1 * s1[None, :]).astype(np.float64, copy=False))
        F2 = np.ascontiguousarray((u2 * s2[None, :]).astype(np.float64, copy=False))

    F1c = F1 - np.mean(F1, axis=0, keepdims=True)
    F2c = F2 - np.mean(F2, axis=0, keepdims=True)
    rng_c = np.random.default_rng(int(seed) + 77)
    perm_c = rng_c.permutation(n)
    fA, fB = perm_c[: n // 2], perm_c[n // 2 :]
    trA = fA[:16384] if len(fA) > 16384 else fA
    trB = fB[:16384] if len(fB) > 16384 else fB

    pairs = []
    for Fa, Fb in ((F1c, F2c), (F2c, F1c)):
        Ft = Fb / np.maximum(np.std(Fb, axis=0, keepdims=True), 1e-6)
        Ys = np.empty_like(Ft)
        for tr, te in ((trA, fB), (trB, fA)):
            G = Fa[tr].T @ Fa[tr]
            reg = max(1e-2 * float(np.trace(G)) / max(Fa.shape[1], 1), 1e-6)
            B = np.linalg.solve(G + reg * np.eye(Fa.shape[1]), Fa[tr].T @ Ft[tr])
            Ys[te] = Fa[te] @ B
        E0 = Ft - Ys
        r2_s = float(np.clip(1.0 - float(np.mean(E0 * E0)), 0.0, 1.0))
        pairs.append((Ft, np.ascontiguousarray(Ys, dtype=np.float64), E0, r2_s))
    r2_self = 0.5 * (pairs[0][3] + pairs[1][3])

    Yp = np.empty((n, dv), dtype=np.float64)
    out: Dict[int, Dict[str, float]] = {}
    for k, As0 in As_dict.items():
        ip = np.ascontiguousarray(As0.indptr, dtype=np.int64)
        ix = np.ascontiguousarray(As0.indices, dtype=np.int64)
        dt = np.ascontiguousarray(As0.data, dtype=np.float64)
        a_vals = []
        for Ft, Ys_c, E0, _ in pairs:
            lib.realm_row_norm_spmv_f64(
                n,
                dv,
                _ptr_i64(ip),
                _ptr_i64(ix),
                _ptr_f64(dt),
                _ptr_f64(Ys_c),
                _ptr_f64(Yp),
            )
            E1 = Ft - Yp
            diff = E0 - E1
            a_val = float(
                np.clip(np.sum(diff * E0) / (np.sum(diff * diff) + 1e-12), 0.0, 1.0)
            )
            a_vals.append(a_val)
        a_cv = 0.5 * (a_vals[0] + a_vals[1])
        omega_hat = float(min(0.65, (2.0 * a_cv) / (1.0 + a_cv)))
        lam_hat = float(np.clip(3.5 * ((1.0 - r2_self) / 0.45), 2.5, 9.0))
        out[k] = {
            "a_cv": float(a_cv),
            "r2_self": float(r2_self),
            "omega": omega_hat,
            "lam": lam_hat,
        }
    return out


def _estimate_spatial_weight_from_graph(
    X_unit_or_op: Any,
    As0: sparse.csr_matrix,
    seed: int = 11,
) -> Dict[str, float]:
    lib = _load_core_lib()
    return _estimate_spatial_weight_multiscale(
        X_unit_or_op, {0: As0}, lib=lib, C_gram=None, seed=seed
    )[0]


def estimate_spatial_weight(
    X: Any,
    coords: np.ndarray,
    k_spat: Union[int, str] = "auto",
    seed: int = 11,
    local_bandwidth: bool = True,
    cores: int = 8,
) -> Dict[str, float]:
    """Estimate adaptive spatial scale, mixing weight, and smoothness via cross-fit Noise2Self."""
    lib = _load_core_lib()
    lib.realm_set_num_threads(max(1, int(cores)))
    n, g = X.shape
    xy = np.asarray(coords, dtype=np.float64)
    if xy.shape[0] != n:
        raise ValueError("coords must have the same number of rows as X")
    use_sparse_op = sparse.issparse(X) and (X.nnz / float(n * g) < 0.25)
    if use_sparse_op:
        X_rep = _ImplicitCenteredCSR(X, lib=lib)
        C_gram = X_rep.gram() if (n >= 2 * g and g <= 2200) else None
    else:
        X_rep = _prepare_unit_matrix_f32(X, lib=lib, copy_x=True)[0]
        C_gram = (
            (X_rep.T @ X_rep).astype(np.float64) if (n >= 2 * g and g <= 2200) else None
        )
        if C_gram is not None:
            C_gram = 0.5 * (C_gram + C_gram.T)

    is_auto_ks = isinstance(k_spat, str) and k_spat.strip().lower() == "auto"
    q_max = min(16 if is_auto_ks else int(k_spat) + 4, n)
    dists_sp, idx_sp = cKDTree(xy).query(xy, k=q_max, workers=max(1, int(cores)))
    if q_max == 1:
        dists_sp, idx_sp = dists_sp[:, None], idx_sp[:, None]
    max_k = min(15 if is_auto_ks else int(k_spat), max(1, n - 1))
    d_sp, i_sp = _exclude_self_kneighbors(dists_sp, idx_sp.astype(np.int64), max_k)
    grid_ratio = (
        float(np.median(d_sp[:, 5] / np.maximum(d_sp[:, 0], 1e-12)))
        if d_sp.shape[1] >= 6
        else 0.0
    )

    def _mk(kc: int) -> sparse.csr_matrix:
        if local_bandwidth:
            ip_c, ix_c, dt_c = _build_sym_csr_cpp(d_sp[:, :kc], i_sp[:, :kc], lib)
            A_c = sparse.csr_matrix((dt_c, ix_c, ip_c), shape=(n, n))
            A_c.sort_indices()
            return A_c
        return _build_sym_knn(
            xy,
            k=kc,
            use_kdtree=True,
            lib=lib,
            seed=int(seed),
            local_bandwidth=False,
            cores=int(cores),
        )

    As_dict: Dict[int, sparse.csr_matrix] = {}
    if is_auto_ks:
        k6 = min(6, d_sp.shape[1])
        As_dict[k6] = _mk(k6)
        if grid_ratio >= 1.65 and d_sp.shape[1] >= 15:
            As_dict[15] = _mk(15)
    else:
        ks_req = min(int(k_spat), d_sp.shape[1])
        As_dict[ks_req] = _mk(ks_req)

    res_all = _estimate_spatial_weight_multiscale(
        X_rep, As_dict, lib=lib, C_gram=C_gram, seed=int(seed)
    )
    k_best = max(res_all.keys(), key=lambda kk: res_all[kk]["a_cv"])
    out = dict(res_all[k_best])
    out["k_spat"] = int(k_best)
    return out


def build_local_affinity_graph(
    embedding: np.ndarray,
    k: int = 15,
    seed: int = 11,
    local_bandwidth: bool = True,
    cores: int = 8,
) -> sparse.csr_matrix:
    lib = _load_core_lib()
    lib.realm_set_num_threads(max(1, int(cores)))
    return _build_sym_knn(
        np.asarray(embedding, dtype=np.float64),
        k=int(k),
        use_kdtree=False,
        lib=lib,
        seed=int(seed),
        local_bandwidth=bool(local_bandwidth),
        cores=int(cores),
    )


def diffuse_embedding(
    embedding: np.ndarray,
    affinity: sparse.spmatrix,
    omega: Union[float, str] = 0.6,
    steps: int = 2,
) -> np.ndarray:
    """Apply optional lazy random-walk diffusion on a learned affinity graph.

    Computes ``((1 - omega) * I + omega * D^{-1} A)^steps @ embedding``.
    This helper is opt-in and never applied automatically inside ``realm``.
    When ``omega == 0.0`` or ``steps == 0``, a float64 copy of ``embedding`` is
    returned unchanged. Intended for coarse spatial tissue domains when stronger
    post-hoc smoothing is desired; avoid applying for fine mosaic structures or
    single-cell typing.
    """
    Z = np.array(embedding, dtype=np.float64, copy=True)
    if Z.ndim != 2:
        raise ValueError("embedding must be a 2D array of shape (n, d)")
    n = Z.shape[0]
    w = float(omega)
    m = int(steps)
    if not (0.0 <= w <= 1.0):
        raise ValueError("omega must be in [0.0, 1.0]")
    if m < 0:
        raise ValueError("steps must be non-negative")
    if not sparse.issparse(affinity):
        A = sparse.csr_matrix(affinity, dtype=np.float64)
    else:
        A = affinity.tocsr().astype(np.float64, copy=False)
    if A.shape != (n, n):
        raise ValueError(
            f"affinity shape {A.shape} does not match embedding rows ({n}, {n})"
        )
    if m == 0 or w == 0.0:
        return Z
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 1e-12, 1.0 / deg, 0.0)
    isolated = deg <= 1e-12
    P = sparse.diags(inv_deg) @ A
    for _ in range(m):
        Z_nbr = P @ Z
        if np.any(isolated):
            Z_nbr[isolated] = Z[isolated]
        Z = (1.0 - w) * Z + w * Z_nbr
    return np.ascontiguousarray(Z, dtype=np.float64)


def check_single_cluster(
    X: Any,
    coords: np.ndarray,
    labels: Optional[np.ndarray] = None,
    k: int = 16,
    n_permutations: int = 19,
    seed: int = 11,
) -> Dict[str, Any]:
    """Opt-in permutation guard testing whether spatial expression residuals show local coherence.

    Regresses linear spatial coordinates out of ``X``, L2-normalizes each
    residual observation, and compares mean pairwise cosine coherence within
    each spatial ``k``-neighborhood against ``n_permutations`` spatial index
    permutations. Designed to flag homogeneous or purely linear-gradient tissue
    controls where unsupervised partitioning would otherwise over-split a single
    domain. If ``labels`` is provided and no residual spatial structure exceeds
    the permutation null, the returned ``labels`` array is collapsed to a single
    cluster (all zeros).
    """
    xy = np.asarray(coords, dtype=np.float64)
    if xy.ndim != 2:
        raise ValueError("coords must be a 2D array of shape (n, dim)")
    n = xy.shape[0]
    if X.shape[0] != n:
        raise ValueError("X and coords must have the same number of rows")
    if int(n_permutations) < 1:
        raise ValueError("n_permutations must be >= 1")
    lbl_arr = None
    if labels is not None:
        lbl_arr = np.asarray(labels)
        if lbl_arr.shape[0] != n:
            raise ValueError("labels must have the same length as X and coords")

    k_eff = min(int(k), n)
    if n < 4 or k_eff < 2:
        return {
            "is_single_cluster": True,
            "has_structure": False,
            "mean_coherence": 0.0,
            "null_max_mean_coherence": 0.0,
            "max_coherence": 0.0,
            "null_max_coherence": 0.0,
            "labels": np.zeros(n, dtype=np.int64) if lbl_arr is not None else None,
        }

    X_arr = np.asarray(X.toarray() if sparse.issparse(X) else X, dtype=np.float64)
    design = np.column_stack(
        [np.ones(n, dtype=np.float64), xy - np.mean(xy, axis=0, keepdims=True)]
    )
    coef, _, _, _ = np.linalg.lstsq(design, X_arr, rcond=None)
    resid = X_arr - design @ coef
    norms = np.linalg.norm(resid, axis=1, keepdims=True)
    resid = resid / np.maximum(norms, 1e-10)
    r_norm2 = np.einsum("ij,ij->i", resid, resid)

    idx = np.asarray(cKDTree(xy).query(xy, k=k_eff)[1], dtype=np.int64)
    if idx.ndim == 1:
        idx = idx[:, None]
    denom = float(k_eff * (k_eff - 1))

    def _local_coherence(nn: np.ndarray) -> np.ndarray:
        acc = np.zeros_like(resid)
        n2 = np.zeros(n, dtype=np.float64)
        for a in range(k_eff):
            ia = nn[:, a]
            acc += resid[ia]
            n2 += r_norm2[ia]
        return (np.einsum("ij,ij->i", acc, acc) - n2) / denom

    rng = np.random.default_rng(int(seed) + 6107)
    actual = _local_coherence(idx)
    null = np.empty((int(n_permutations), n), dtype=np.float64)
    for p_idx in range(int(n_permutations)):
        perm = rng.permutation(n)
        null[p_idx] = _local_coherence(perm[idx])

    mean_coh = float(np.mean(actual))
    null_max_mean = float(np.max(np.mean(null, axis=1)))
    max_coh = float(np.max(actual))
    null_max = float(np.max(null))
    has_structure = bool((mean_coh > null_max_mean) or (max_coh > null_max))

    out_labels = None
    if lbl_arr is not None:
        out_labels = lbl_arr.copy() if has_structure else np.zeros(n, dtype=np.int64)

    return {
        "is_single_cluster": not has_structure,
        "has_structure": has_structure,
        "mean_coherence": mean_coh,
        "null_max_mean_coherence": null_max_mean,
        "max_coherence": max_coh,
        "null_max_coherence": null_max,
        "labels": out_labels,
    }


def _realm_object(
    data: Any,
    coords: Optional[np.ndarray] = None,
    spatial_key: Optional[str] = "spatial",
    use_hvg: bool = True,
    key_added: str = "X_realm",
    config: Optional[REALMConfig] = None,
    **kwargs: Any,
) -> REALMResult:
    if use_hvg and "highly_variable" in data.var:
        hv = np.asarray(data.var["highly_variable"].values, dtype=bool)
        X = data.X[:, hv]
    else:
        X = data.X
    coord_mat = None
    if coords is not None:
        coord_mat = np.asarray(coords, dtype=np.float64)
    elif spatial_key is not None and spatial_key in data.obsm:
        coord_mat = np.asarray(data.obsm[spatial_key], dtype=np.float64)
    res = realm(X, coords=coord_mat, config=config, **kwargs)
    data.obsm[key_added] = res.embedding
    if res.affinity is not None:
        data.obsp[f"{key_added}_affinity"] = res.affinity
    if res.expression_affinity is not None:
        data.obsp[f"{key_added}_expression_affinity"] = res.expression_affinity
    if res.spatial_affinity is not None:
        data.obsp[f"{key_added}_spatial_affinity"] = res.spatial_affinity
    return res
