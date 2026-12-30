from dataclasses import asdict

import numpy as np

from realm import REALMConfig, realm


def test_matrix_defaults():
    assert asdict(REALMConfig()) == {
        "adaptive_rank": True,
        "alpha_temper": 0.08,
        "beta": 0.5,
        "cg_tol": 1e-05,
        "check_connectivity": False,
        "copy_x": True,
        "cores": 8,
        "d": 20,
        "dual_readout": "zm_z",
        "eb_shrink": 1.5,
        "energy_tol": 5e-05,
        "freeze_p": False,
        "gamma": 0.15,
        "inexact_cg": True,
        "k_expr": 15,
        "k_spat": "auto",
        "lam": "auto",
        "local_bandwidth": True,
        "macro_resolution": 0.6,
        "max_iters": 6,
        "mixed_precision_pcg": True,
        "omega": "auto",
        "p_inner_steps": 2,
        "return_graphs": False,
        "schatten_kappa_lam": 0.07,
        "schatten_p": 1.5,
        "seed": 11,
        "spatial_gate_eta": 2.5,
        "spatial_noise_kappa": 1.5,
        "subspace_rank": 3,
        "subspace_tol": 0.001,
        "tilde_eta_e": 3.0,
        "tilde_eta_s": 5.0,
        "tilde_tau": 0.25,
        "update_basis": True,
        "update_edges": True,
        "use_macro": True,
        "warm_start": True,
    }


def test_default_calibration_and_five_updates():
    i = np.arange(257)
    a, b = i[:, None], np.arange(1, 49)
    x = ((a * 31 + b * 19 + a * b) % 149) / 128 + 4 * ((a // 86) == (b % 3))
    fit = realm(x, coords=np.column_stack((i % 17, i // 17)))
    assert fit.n_iters_run == 5
    assert [r["iter"] for r in fit.trajectory] == list(range(6))
    assert [r["edge_step"] for r in fit.trajectory] == [0, 1, 0.5, 0.5, 0.5, 1]
    assert not any(r["rollback"] for r in fit.trajectory)
    assert fit.k_spat_eff == 6
    assert fit.cg_converged and fit.energy_monotone
    assert abs(fit.omega_eff - 0.20457678592133624) <= 1e-12
    assert abs(fit.lam_eff - 4.715418062251195) <= 1e-12
    expected = [
        4.483239032515801,
        4.387285893691603,
        -2.850936484145737,
        -1.9452973219859109,
        -1.820676795555841,
    ]
    np.testing.assert_allclose(fit.embedding[::64, 0], expected, rtol=0, atol=1e-12)
