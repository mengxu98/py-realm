#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {

int realm_has_openmp() {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}

int realm_get_max_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

void realm_set_num_threads(int32_t n_threads) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(static_cast<int>(n_threads));
    }
#else
    (void)n_threads;
#endif
}

void realm_f32_col_sum(int64_t n, int64_t g, const float *X, double *col_sum_out) {
    std::fill(col_sum_out, col_sum_out + g, 0.0);
    const int nt = realm_get_max_threads();
    std::vector<double> tl(static_cast<size_t>(nt) * static_cast<size_t>(g), 0.0);
#pragma omp parallel if (n >= 1024)
    {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        double *loc = tl.data() + static_cast<size_t>(tid) * static_cast<size_t>(g);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const float *row = X + i * g;
            for (int64_t j = 0; j < g; ++j) {
                loc[j] += static_cast<double>(row[j]);
            }
        }
    }
    for (int t = 0; t < nt; ++t) {
        const double *loc = tl.data() + static_cast<size_t>(t) * static_cast<size_t>(g);
        for (int64_t j = 0; j < g; ++j) {
            col_sum_out[j] += loc[j];
        }
    }
}

double realm_f32_center_norm2(int64_t n, int64_t g, float *X, const float *col_mean) {
    double sq_sum = 0.0;
#pragma omp parallel for reduction(+ : sq_sum) schedule(static) if (n >= 1024)
    for (int64_t i = 0; i < n; ++i) {
        float *row = X + i * g;
        double acc = 0.0;
        for (int64_t j = 0; j < g; ++j) {
            const float v = row[j] - col_mean[j];
            row[j] = v;
            const double vd = static_cast<double>(v);
            acc += vd * vd;
        }
        sq_sum += acc;
    }
    return sq_sum;
}

double realm_f32_scale_norm2(int64_t n, int64_t g, float *X, float scale) {
    double sq_sum = 0.0;
#pragma omp parallel for reduction(+ : sq_sum) schedule(static) if (n >= 1024)
    for (int64_t i = 0; i < n; ++i) {
        float *row = X + i * g;
        double acc = 0.0;
        for (int64_t j = 0; j < g; ++j) {
            const float v = row[j] * scale;
            row[j] = v;
            const double vd = static_cast<double>(v);
            acc += vd * vd;
        }
        sq_sum += acc;
    }
    return sq_sum;
}

void realm_compute_rev_indices_csr(int64_t n, const int64_t *indptr, const int64_t *indices,
                                   int64_t *rev_idx_out) {
#pragma omp parallel for schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
            const int64_t j = indices[k];
            const int64_t lo = indptr[j];
            const int64_t hi = indptr[j + 1];
            const int64_t *ptr = std::lower_bound(indices + lo, indices + hi, i);
            rev_idx_out[k] =
                (ptr < indices + hi && *ptr == i) ? static_cast<int64_t>(ptr - indices) : k;
        }
    }
}

void realm_build_union_count_csr(int64_t n, const int64_t *e_indptr, const int64_t *e_indices,
                                 const int64_t *s_indptr, const int64_t *s_indices,
                                 int64_t *u_indptr_out) {
    std::vector<int64_t> row_counts(static_cast<size_t>(n), 0);
#pragma omp parallel for schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        int64_t pe = e_indptr[i];
        const int64_t pe_end = e_indptr[i + 1];
        int64_t ps = s_indptr[i];
        const int64_t ps_end = s_indptr[i + 1];
        int64_t cnt = 0;
        while (pe < pe_end && ps < ps_end) {
            const int64_t je = e_indices[pe];
            const int64_t js = s_indices[ps];
            if (je < js) {
                ++pe;
            } else if (js < je) {
                ++ps;
            } else {
                ++pe;
                ++ps;
            }
            ++cnt;
        }
        cnt += (pe_end - pe) + (ps_end - ps);
        row_counts[static_cast<size_t>(i)] = cnt;
    }
    u_indptr_out[0] = 0;
    for (int64_t i = 0; i < n; ++i) {
        u_indptr_out[i + 1] = u_indptr_out[i] + row_counts[static_cast<size_t>(i)];
    }
}

void realm_build_union_fill_csr(int64_t n, const int64_t *e_indptr, const int64_t *e_indices,
                                const int64_t *s_indptr, const int64_t *s_indices,
                                const int64_t *u_indptr, int64_t *u_indices_out,
                                int64_t *u_to_e_out, int64_t *u_to_s_out) {
#pragma omp parallel for schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        int64_t pe = e_indptr[i];
        const int64_t pe_end = e_indptr[i + 1];
        int64_t ps = s_indptr[i];
        const int64_t ps_end = s_indptr[i + 1];
        int64_t pu = u_indptr[i];
        while (pe < pe_end && ps < ps_end) {
            const int64_t je = e_indices[pe];
            const int64_t js = s_indices[ps];
            if (je < js) {
                u_indices_out[pu] = je;
                u_to_e_out[pu] = pe;
                u_to_s_out[pu] = -1;
                ++pe;
            } else if (js < je) {
                u_indices_out[pu] = js;
                u_to_e_out[pu] = -1;
                u_to_s_out[pu] = ps;
                ++ps;
            } else {
                u_indices_out[pu] = je;
                u_to_e_out[pu] = pe;
                u_to_s_out[pu] = ps;
                ++pe;
                ++ps;
            }
            ++pu;
        }
        while (pe < pe_end) {
            u_indices_out[pu] = e_indices[pe];
            u_to_e_out[pu] = pe;
            u_to_s_out[pu] = -1;
            ++pe;
            ++pu;
        }
        while (ps < ps_end) {
            u_indices_out[pu] = s_indices[ps];
            u_to_e_out[pu] = -1;
            u_to_s_out[pu] = ps;
            ++ps;
            ++pu;
        }
    }
}

void realm_fuse_union_gather(int64_t nnz_u, const int64_t *u_to_e, const double *we,
                             const int64_t *u_to_s, const double *ws, double omega,
                             double *wu_out) {
    const double we_coef = 1.0 - omega;
    const bool use_s = (u_to_s != nullptr && ws != nullptr && omega > 0.0);
#pragma omp parallel for schedule(static) if (nnz_u >= 20000)
    for (int64_t k = 0; k < nnz_u; ++k) {
        double v = 0.0;
        const int64_t pe = u_to_e[k];
        if (pe >= 0) {
            v += we_coef * we[pe];
        }
        if (use_s) {
            const int64_t ps = u_to_s[k];
            if (ps >= 0) {
                v += omega * ws[ps];
            }
        }
        wu_out[k] = v;
    }
}

void realm_edge_dist2_csr(int64_t n, int64_t d, const int64_t *indptr, const int64_t *indices,
                          const double *Z_deg, double *d2_out) {
#pragma omp parallel for schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const double *zi = Z_deg + i * d;
        for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
            const double *zj = Z_deg + indices[k] * d;
            double s = 0.0;
            for (int64_t c = 0; c < d; ++c) {
                const double df = zi[c] - zj[c];
                s += df * df;
            }
            d2_out[k] = s;
        }
    }
}

void realm_degree_normalize_z(int64_t n, int64_t d, const int64_t *u_indptr, const double *wu,
                              const double *Z, double *Z_deg_out, double *deg_out) {
#pragma omp parallel for schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        double deg = 0.0;
        for (int64_t k = u_indptr[i]; k < u_indptr[i + 1]; ++k) {
            deg += wu[k];
        }
        if (deg_out != nullptr) {
            deg_out[i] = deg;
        }
        const double inv_s = 1.0 / std::sqrt(std::max(deg, 1e-12));
        const double *zi = Z + i * d;
        double *zo = Z_deg_out + i * d;
        for (int64_t c = 0; c < d; ++c) {
            zo[c] = zi[c] * inv_s;
        }
    }
}

static inline void apply_lsym_csr_all(int64_t n, int64_t d, const int64_t *indptr,
                                      const int64_t *indices, const double *w_norm_unit,
                                      const double *P, double *Q) {
    if (d <= 64) {
#pragma omp parallel for schedule(static) if (n >= 2000)
        for (int64_t i = 0; i < n; ++i) {
            double acc[64];
            const int64_t row_start = indptr[i];
            const int64_t row_end = indptr[i + 1];
            const double *p_i = P + i * d;
            double *q_i = Q + i * d;
            for (int64_t c = 0; c < d; ++c) {
                acc[c] = 0.0;
            }
            for (int64_t k = row_start; k < row_end; ++k) {
                const double w = w_norm_unit[k];
                const double *p_j = P + indices[k] * d;
                for (int64_t c = 0; c < d; ++c) {
                    acc[c] += w * p_j[c];
                }
            }
            for (int64_t c = 0; c < d; ++c) {
                q_i[c] = p_i[c] - acc[c];
            }
        }
        return;
    }
#pragma omp parallel if (n >= 2000)
    {
        std::vector<double> acc(static_cast<size_t>(d), 0.0);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const int64_t row_start = indptr[i];
            const int64_t row_end = indptr[i + 1];
            const double *p_i = P + i * d;
            double *q_i = Q + i * d;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int64_t k = row_start; k < row_end; ++k) {
                const double w = w_norm_unit[k];
                const double *p_j = P + indices[k] * d;
                for (int64_t c = 0; c < d; ++c) {
                    acc[static_cast<size_t>(c)] += w * p_j[c];
                }
            }
            for (int64_t c = 0; c < d; ++c) {
                q_i[c] = p_i[c] - acc[static_cast<size_t>(c)];
            }
        }
    }
}

static inline void apply_h_csr_all(int64_t n, int64_t d, const int64_t *indptr,
                                   const int64_t *indices, const double *w_norm, double diag_coeff,
                                   double gamma, const double *rho_node, const double *P, double *Q,
                                   double xi_biharm, const int64_t *s_indptr,
                                   const int64_t *s_indices, const double *ws_norm_unit,
                                   double *tmp_buf, double *tmp_buf2) {
    const double base_diag = diag_coeff - gamma;
    if (d == 20) {
#pragma omp parallel for schedule(static) if (n >= 2000)
        for (int64_t i = 0; i < n; ++i) {
            double acc[20];
            const int64_t row_start = indptr[i];
            const int64_t row_end = indptr[i + 1];
            const double *p_i = P + i * 20;
            double *q_i = Q + i * 20;
            const double dc =
                (rho_node != nullptr) ? (base_diag + gamma * rho_node[i]) : diag_coeff;
            for (int64_t c = 0; c < 20; ++c) {
                acc[c] = 0.0;
            }
            for (int64_t k = row_start; k < row_end; ++k) {
                const double w = w_norm[k];
                const double *p_j = P + indices[k] * 20;
                for (int64_t c = 0; c < 20; ++c) {
                    acc[c] += w * p_j[c];
                }
            }
            for (int64_t c = 0; c < 20; ++c) {
                q_i[c] = dc * p_i[c] - acc[c];
            }
        }
    } else if (d <= 64) {
#pragma omp parallel for schedule(static) if (n >= 2000)
        for (int64_t i = 0; i < n; ++i) {
            double acc[64];
            const int64_t row_start = indptr[i];
            const int64_t row_end = indptr[i + 1];
            const double *p_i = P + i * d;
            double *q_i = Q + i * d;
            const double dc =
                (rho_node != nullptr) ? (base_diag + gamma * rho_node[i]) : diag_coeff;
            for (int64_t c = 0; c < d; ++c) {
                acc[c] = 0.0;
            }
            for (int64_t k = row_start; k < row_end; ++k) {
                const double w = w_norm[k];
                const double *p_j = P + indices[k] * d;
                for (int64_t c = 0; c < d; ++c) {
                    acc[c] += w * p_j[c];
                }
            }
            for (int64_t c = 0; c < d; ++c) {
                q_i[c] = dc * p_i[c] - acc[c];
            }
        }
    } else {
#pragma omp parallel if (n >= 2000)
        {
            std::vector<double> acc(static_cast<size_t>(d), 0.0);
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n; ++i) {
                const int64_t row_start = indptr[i];
                const int64_t row_end = indptr[i + 1];
                const double *p_i = P + i * d;
                double *q_i = Q + i * d;
                const double dc =
                    (rho_node != nullptr) ? (base_diag + gamma * rho_node[i]) : diag_coeff;
                std::fill(acc.begin(), acc.end(), 0.0);
                for (int64_t k = row_start; k < row_end; ++k) {
                    const double w = w_norm[k];
                    const double *p_j = P + indices[k] * d;
                    for (int64_t c = 0; c < d; ++c) {
                        acc[static_cast<size_t>(c)] += w * p_j[c];
                    }
                }
                for (int64_t c = 0; c < d; ++c) {
                    q_i[c] = dc * p_i[c] - acc[static_cast<size_t>(c)];
                }
            }
        }
    }
    if (xi_biharm > 0.0 && s_indptr != nullptr && s_indices != nullptr && ws_norm_unit != nullptr) {
        apply_lsym_csr_all(n, d, s_indptr, s_indices, ws_norm_unit, P, tmp_buf);
        apply_lsym_csr_all(n, d, s_indptr, s_indices, ws_norm_unit, tmp_buf, tmp_buf2);
        const int64_t nd = n * d;
#pragma omp parallel for schedule(static) if (nd >= 40000)
        for (int64_t idx = 0; idx < nd; ++idx) {
            Q[idx] += xi_biharm * tmp_buf2[idx];
        }
    }
}

static inline void apply_h_csr_subset(int64_t n, int64_t d, const int64_t *indptr,
                                      const int64_t *indices, const double *w_norm,
                                      double diag_coeff, double gamma, const double *rho_node,
                                      const double *P, double *Q, const int64_t *active_cols,
                                      int64_t n_active, double xi_biharm, const int64_t *s_indptr,
                                      const int64_t *s_indices, const double *ws_norm_unit,
                                      double *tmp_buf, double *tmp_buf2) {
    if (xi_biharm > 0.0 && s_indptr != nullptr && s_indices != nullptr && ws_norm_unit != nullptr) {
        apply_h_csr_all(n, d, indptr, indices, w_norm, diag_coeff, gamma, rho_node, P, Q, xi_biharm,
                        s_indptr, s_indices, ws_norm_unit, tmp_buf, tmp_buf2);
        return;
    }
    const double base_diag = diag_coeff - gamma;
    if (n_active <= 64) {
#pragma omp parallel for schedule(static) if (n >= 2000)
        for (int64_t i = 0; i < n; ++i) {
            double acc[64];
            const int64_t row_start = indptr[i];
            const int64_t row_end = indptr[i + 1];
            const double *p_i = P + i * d;
            double *q_i = Q + i * d;
            const double dc =
                (rho_node != nullptr) ? (base_diag + gamma * rho_node[i]) : diag_coeff;
            for (int64_t a = 0; a < n_active; ++a) {
                acc[a] = 0.0;
            }
            for (int64_t k = row_start; k < row_end; ++k) {
                const double w = w_norm[k];
                const double *p_j = P + indices[k] * d;
                for (int64_t a = 0; a < n_active; ++a) {
                    acc[a] += w * p_j[active_cols[a]];
                }
            }
            for (int64_t a = 0; a < n_active; ++a) {
                const int64_t c = active_cols[a];
                q_i[c] = dc * p_i[c] - acc[a];
            }
        }
        return;
    }
#pragma omp parallel if (n >= 2000)
    {
        std::vector<double> acc(static_cast<size_t>(n_active), 0.0);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const int64_t row_start = indptr[i];
            const int64_t row_end = indptr[i + 1];
            const double *p_i = P + i * d;
            double *q_i = Q + i * d;
            const double dc =
                (rho_node != nullptr) ? (base_diag + gamma * rho_node[i]) : diag_coeff;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int64_t k = row_start; k < row_end; ++k) {
                const double w = w_norm[k];
                const double *p_j = P + indices[k] * d;
                for (int64_t a = 0; a < n_active; ++a) {
                    acc[static_cast<size_t>(a)] += w * p_j[active_cols[a]];
                }
            }
            for (int64_t a = 0; a < n_active; ++a) {
                const int64_t c = active_cols[a];
                q_i[c] = dc * p_i[c] - acc[static_cast<size_t>(a)];
            }
        }
    }
}

double realm_biharmonic_energy_csr(int64_t n, int64_t d, const int64_t *s_indptr,
                                   const int64_t *s_indices, const double *ws0, const double *Z) {
    const int64_t nnz_s = s_indptr[n];
    std::vector<double> inv_s(static_cast<size_t>(n), 0.0);
#pragma omp parallel for schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        double deg = 0.0;
        for (int64_t k = s_indptr[i]; k < s_indptr[i + 1]; ++k) {
            deg += ws0[k];
        }
        inv_s[static_cast<size_t>(i)] = (deg > 1e-12) ? (1.0 / std::sqrt(deg)) : 0.0;
    }
    std::vector<double> w_unit(static_cast<size_t>(nnz_s), 0.0);
#pragma omp parallel for schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const double si = inv_s[static_cast<size_t>(i)];
        for (int64_t k = s_indptr[i]; k < s_indptr[i + 1]; ++k) {
            w_unit[static_cast<size_t>(k)] = si * ws0[k] * inv_s[static_cast<size_t>(s_indices[k])];
        }
    }
    std::vector<double> lz(static_cast<size_t>(n) * static_cast<size_t>(d), 0.0);
    apply_lsym_csr_all(n, d, s_indptr, s_indices, w_unit.data(), Z, lz.data());
    double sq = 0.0;
    const int64_t nd = n * d;
#pragma omp parallel for reduction(+ : sq) schedule(static) if (nd >= 40000)
    for (int64_t idx = 0; idx < nd; ++idx) {
        sq += lz[static_cast<size_t>(idx)] * lz[static_cast<size_t>(idx)];
    }
    return sq;
}

int realm_block_pcg_csr_ext2(int64_t n, int64_t d, const int64_t *indptr, const int64_t *indices,
                             const double *data, double gamma, const double *rho_node, double lam,
                             const double *B, double *X, double tol, int32_t maxiter,
                             double *out_max_rel_res, int32_t *out_total_iters, double xi_biharm,
                             const int64_t *s_indptr, const int64_t *s_indices, const double *ws0,
                             double *ws_r, double *ws_p, double *ws_q, double *ws_wnorm) {
    if (d <= 0 || n <= 0) {
        return -1;
    }
    const int64_t nnz = indptr[n];
    std::vector<double> inv_sqrt_deg(static_cast<size_t>(n), 0.0);
#pragma omp parallel for schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        double s = 0.0;
        for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
            s += data[k];
        }
        inv_sqrt_deg[static_cast<size_t>(i)] = (s > 1e-12) ? (1.0 / std::sqrt(s)) : 0.0;
    }

    std::vector<double> w_norm_own;
    double *w_norm_ptr = ws_wnorm;
    if (w_norm_ptr == nullptr) {
        w_norm_own.resize(static_cast<size_t>(nnz), 0.0);
        w_norm_ptr = w_norm_own.data();
    }
#pragma omp parallel for schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const double scale_i = lam * inv_sqrt_deg[static_cast<size_t>(i)];
        for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
            w_norm_ptr[static_cast<size_t>(k)] =
                scale_i * data[k] * inv_sqrt_deg[static_cast<size_t>(indices[k])];
        }
    }

    std::vector<double> ws_norm_unit;
    std::vector<double> tmp_b1;
    std::vector<double> tmp_b2;
    const bool use_biharm =
        (xi_biharm > 0.0 && s_indptr != nullptr && s_indices != nullptr && ws0 != nullptr);
    if (use_biharm) {
        const int64_t nnz_s = s_indptr[n];
        std::vector<double> inv_s(static_cast<size_t>(n), 0.0);
#pragma omp parallel for schedule(static) if (n >= 2000)
        for (int64_t i = 0; i < n; ++i) {
            double deg = 0.0;
            for (int64_t k = s_indptr[i]; k < s_indptr[i + 1]; ++k) {
                deg += ws0[k];
            }
            inv_s[static_cast<size_t>(i)] = (deg > 1e-12) ? (1.0 / std::sqrt(deg)) : 0.0;
        }
        ws_norm_unit.resize(static_cast<size_t>(nnz_s), 0.0);
#pragma omp parallel for schedule(static) if (n >= 2000)
        for (int64_t i = 0; i < n; ++i) {
            const double si = inv_s[static_cast<size_t>(i)];
            for (int64_t k = s_indptr[i]; k < s_indptr[i + 1]; ++k) {
                ws_norm_unit[static_cast<size_t>(k)] =
                    si * ws0[k] * inv_s[static_cast<size_t>(s_indices[k])];
            }
        }
        tmp_b1.resize(static_cast<size_t>(n) * static_cast<size_t>(d), 0.0);
        tmp_b2.resize(static_cast<size_t>(n) * static_cast<size_t>(d), 0.0);
    }

    const double diag_coeff = 1.0 + gamma + lam;
    const double base_diag = 1.0 + lam + (use_biharm ? xi_biharm : 0.0);
    const double inv_diag = 1.0 / std::max(diag_coeff + (use_biharm ? xi_biharm : 0.0), 1e-8);
    std::vector<double> inv_diag_vec;
    if (rho_node != nullptr) {
        inv_diag_vec.resize(static_cast<size_t>(n), 0.0);
#pragma omp parallel for schedule(static) if (n >= 2000)
        for (int64_t i = 0; i < n; ++i) {
            inv_diag_vec[static_cast<size_t>(i)] =
                1.0 / std::max(base_diag + gamma * rho_node[i], 1e-8);
        }
    }
    const size_t nd = static_cast<size_t>(n) * static_cast<size_t>(d);

    std::vector<double> R_own;
    std::vector<double> P_own;
    std::vector<double> Q_own;
    double *R = ws_r;
    double *P = ws_p;
    double *Q = ws_q;
    if (R == nullptr) {
        R_own.resize(nd, 0.0);
        R = R_own.data();
    }
    if (P == nullptr) {
        P_own.resize(nd, 0.0);
        P = P_own.data();
    }
    if (Q == nullptr) {
        Q_own.resize(nd, 0.0);
        Q = Q_own.data();
    }
    std::vector<uint8_t> active(static_cast<size_t>(d), 1);
    std::vector<int64_t> active_cols;
    active_cols.reserve(static_cast<size_t>(d));
    std::vector<double> b_norm2(static_cast<size_t>(d), 0.0);
    std::vector<double> rz_old(static_cast<size_t>(d), 0.0);
    std::vector<int32_t> col_iters(static_cast<size_t>(d), 0);

    apply_h_csr_all(n, d, indptr, indices, w_norm_ptr, diag_coeff, gamma, rho_node, X, Q,
                    use_biharm ? xi_biharm : 0.0, s_indptr, s_indices,
                    use_biharm ? ws_norm_unit.data() : nullptr,
                    use_biharm ? tmp_b1.data() : nullptr, use_biharm ? tmp_b2.data() : nullptr);

    const int n_threads = realm_get_max_threads();
    std::vector<double> tl_b(static_cast<size_t>(n_threads) * static_cast<size_t>(d), 0.0);
    std::vector<double> tl_r(static_cast<size_t>(n_threads) * static_cast<size_t>(d), 0.0);
    std::vector<double> tl_rz(static_cast<size_t>(n_threads) * static_cast<size_t>(d), 0.0);

#pragma omp parallel if (n >= 2000)
    {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        double *lb = tl_b.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
        double *lr = tl_r.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
        double *lrz = tl_rz.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const int64_t base = i * d;
            const double id =
                (rho_node != nullptr) ? inv_diag_vec[static_cast<size_t>(i)] : inv_diag;
            for (int64_t c = 0; c < d; ++c) {
                const double bval = B[base + c];
                const double rval = bval - Q[base + c];
                const double zval = id * rval;
                R[base + c] = rval;
                P[base + c] = zval;
                lb[c] += bval * bval;
                lr[c] += rval * rval;
                lrz[c] += rval * zval;
            }
        }
    }

    int64_t active_count = 0;
    std::vector<double> tol2(static_cast<size_t>(d), 0.0);
    for (int64_t c = 0; c < d; ++c) {
        double bn = 0.0;
        double rn = 0.0;
        double rzv = 0.0;
        for (int t = 0; t < n_threads; ++t) {
            const size_t idx_tc =
                static_cast<size_t>(t) * static_cast<size_t>(d) + static_cast<size_t>(c);
            bn += tl_b[idx_tc];
            rn += tl_r[idx_tc];
            rzv += tl_rz[idx_tc];
        }
        b_norm2[static_cast<size_t>(c)] = bn;
        const double denom = std::sqrt(bn) + 1e-12;
        tol2[static_cast<size_t>(c)] = (tol * denom) * (tol * denom);
        rz_old[static_cast<size_t>(c)] = rzv;
        if (rn <= tol2[static_cast<size_t>(c)]) {
            active[static_cast<size_t>(c)] = 0;
        } else {
            active_cols.push_back(c);
            active_count += 1;
        }
    }

    std::vector<double> tl_pq(static_cast<size_t>(n_threads) * static_cast<size_t>(d), 0.0);
    std::vector<double> alpha(static_cast<size_t>(d), 0.0);
    std::vector<double> beta(static_cast<size_t>(d), 0.0);

    for (int32_t it = 0; it < maxiter && active_count > 0; ++it) {
        std::fill(tl_pq.begin(), tl_pq.end(), 0.0);
        if (!use_biharm && d == 20 && (active_count == 20 || active_count >= 8)) {
            const double base_diag_h = diag_coeff - gamma;
#pragma omp parallel if (n >= 2000)
            {
                const int tid =
#ifdef _OPENMP
                    omp_get_thread_num();
#else
                    0;
#endif
                double *lpq = tl_pq.data() + static_cast<size_t>(tid) * 20;
                double acc[20];
#pragma omp for schedule(static)
                for (int64_t i = 0; i < n; ++i) {
                    const int64_t row_start = indptr[i];
                    const int64_t row_end = indptr[i + 1];
                    const double *p_i = P + i * 20;
                    double *q_i = Q + i * 20;
                    const double dc =
                        (rho_node != nullptr) ? (base_diag_h + gamma * rho_node[i]) : diag_coeff;
                    for (int64_t c = 0; c < 20; ++c) {
                        acc[c] = 0.0;
                    }
                    for (int64_t k = row_start; k < row_end; ++k) {
                        const double w = w_norm_ptr[k];
                        const double *p_j = P + indices[k] * 20;
                        for (int64_t c = 0; c < 20; ++c) {
                            acc[c] += w * p_j[c];
                        }
                    }
                    for (int64_t c = 0; c < 20; ++c) {
                        const double qv = dc * p_i[c] - acc[c];
                        q_i[c] = qv;
                        lpq[c] += p_i[c] * qv;
                    }
                }
            }
        } else if (!use_biharm && active_count == d && d <= 64) {
            const double base_diag_h = diag_coeff - gamma;
#pragma omp parallel if (n >= 2000)
            {
                const int tid =
#ifdef _OPENMP
                    omp_get_thread_num();
#else
                    0;
#endif
                double *lpq = tl_pq.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
                double acc[64];
#pragma omp for schedule(static)
                for (int64_t i = 0; i < n; ++i) {
                    const int64_t row_start = indptr[i];
                    const int64_t row_end = indptr[i + 1];
                    const double *p_i = P + i * d;
                    double *q_i = Q + i * d;
                    const double dc =
                        (rho_node != nullptr) ? (base_diag_h + gamma * rho_node[i]) : diag_coeff;
                    for (int64_t c = 0; c < d; ++c) {
                        acc[c] = 0.0;
                    }
                    for (int64_t k = row_start; k < row_end; ++k) {
                        const double w = w_norm_ptr[k];
                        const double *p_j = P + indices[k] * d;
                        for (int64_t c = 0; c < d; ++c) {
                            acc[c] += w * p_j[c];
                        }
                    }
                    for (int64_t c = 0; c < d; ++c) {
                        const double qv = dc * p_i[c] - acc[c];
                        q_i[c] = qv;
                        lpq[c] += p_i[c] * qv;
                    }
                }
            }
        } else if (!use_biharm && active_count <= 64) {
            const double base_diag_h = diag_coeff - gamma;
            const int64_t *acols = active_cols.data();
#pragma omp parallel if (n >= 2000)
            {
                const int tid =
#ifdef _OPENMP
                    omp_get_thread_num();
#else
                    0;
#endif
                double *lpq = tl_pq.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
                double acc[64];
#pragma omp for schedule(static)
                for (int64_t i = 0; i < n; ++i) {
                    const int64_t row_start = indptr[i];
                    const int64_t row_end = indptr[i + 1];
                    const double *p_i = P + i * d;
                    double *q_i = Q + i * d;
                    const double dc =
                        (rho_node != nullptr) ? (base_diag_h + gamma * rho_node[i]) : diag_coeff;
                    for (int64_t a = 0; a < active_count; ++a) {
                        acc[a] = 0.0;
                    }
                    for (int64_t k = row_start; k < row_end; ++k) {
                        const double w = w_norm_ptr[k];
                        const double *p_j = P + indices[k] * d;
                        for (int64_t a = 0; a < active_count; ++a) {
                            acc[a] += w * p_j[acols[a]];
                        }
                    }
                    for (int64_t a = 0; a < active_count; ++a) {
                        const int64_t c = acols[a];
                        const double qv = dc * p_i[c] - acc[a];
                        q_i[c] = qv;
                        lpq[c] += p_i[c] * qv;
                    }
                }
            }
        } else {
            if (active_count == d || (d == 20 && active_count >= 8)) {
                apply_h_csr_all(n, d, indptr, indices, w_norm_ptr, diag_coeff, gamma, rho_node, P,
                                Q, use_biharm ? xi_biharm : 0.0, s_indptr, s_indices,
                                use_biharm ? ws_norm_unit.data() : nullptr,
                                use_biharm ? tmp_b1.data() : nullptr,
                                use_biharm ? tmp_b2.data() : nullptr);
            } else {
                apply_h_csr_subset(
                    n, d, indptr, indices, w_norm_ptr, diag_coeff, gamma, rho_node, P, Q,
                    active_cols.data(), active_count, use_biharm ? xi_biharm : 0.0, s_indptr,
                    s_indices, use_biharm ? ws_norm_unit.data() : nullptr,
                    use_biharm ? tmp_b1.data() : nullptr, use_biharm ? tmp_b2.data() : nullptr);
            }
#pragma omp parallel if (n >= 2000)
            {
                const int tid =
#ifdef _OPENMP
                    omp_get_thread_num();
#else
                    0;
#endif
                double *lpq = tl_pq.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
#pragma omp for schedule(static)
                for (int64_t i = 0; i < n; ++i) {
                    const int64_t base = i * d;
                    for (int64_t a = 0; a < active_count; ++a) {
                        const int64_t c = active_cols[static_cast<size_t>(a)];
                        lpq[c] += P[base + c] * Q[base + c];
                    }
                }
            }
        }

        for (int64_t a = 0; a < active_count; ++a) {
            const int64_t c = active_cols[static_cast<size_t>(a)];
            double pq = 0.0;
            for (int t = 0; t < n_threads; ++t) {
                pq +=
                    tl_pq[static_cast<size_t>(t) * static_cast<size_t>(d) + static_cast<size_t>(c)];
            }
            if ((!std::isfinite(pq)) || pq <= 1e-30) {
                active[static_cast<size_t>(c)] = 0;
                alpha[static_cast<size_t>(c)] = 0.0;
            } else {
                alpha[static_cast<size_t>(c)] = rz_old[static_cast<size_t>(c)] / pq;
                col_iters[static_cast<size_t>(c)] += 1;
            }
        }

        std::fill(tl_r.begin(), tl_r.end(), 0.0);
        std::fill(tl_rz.begin(), tl_rz.end(), 0.0);
        if (active_count == d) {
#pragma omp parallel if (n >= 2000)
            {
                const int tid =
#ifdef _OPENMP
                    omp_get_thread_num();
#else
                    0;
#endif
                double *lr = tl_r.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
                double *lrz = tl_rz.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
#pragma omp for schedule(static)
                for (int64_t i = 0; i < n; ++i) {
                    const int64_t base = i * d;
                    const double id =
                        (rho_node != nullptr) ? inv_diag_vec[static_cast<size_t>(i)] : inv_diag;
                    for (int64_t c = 0; c < d; ++c) {
                        const double a = alpha[static_cast<size_t>(c)];
                        X[base + c] += a * P[base + c];
                        const double rnew = R[base + c] - a * Q[base + c];
                        R[base + c] = rnew;
                        const double r2 = rnew * rnew;
                        lr[c] += r2;
                        lrz[c] += id * r2;
                    }
                }
            }
        } else {
#pragma omp parallel if (n >= 2000)
            {
                const int tid =
#ifdef _OPENMP
                    omp_get_thread_num();
#else
                    0;
#endif
                double *lr = tl_r.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
                double *lrz = tl_rz.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
#pragma omp for schedule(static)
                for (int64_t i = 0; i < n; ++i) {
                    const int64_t base = i * d;
                    const double id =
                        (rho_node != nullptr) ? inv_diag_vec[static_cast<size_t>(i)] : inv_diag;
                    for (int64_t a = 0; a < active_count; ++a) {
                        const int64_t c = active_cols[static_cast<size_t>(a)];
                        if (active[static_cast<size_t>(c)]) {
                            const double al = alpha[static_cast<size_t>(c)];
                            X[base + c] += al * P[base + c];
                            const double rnew = R[base + c] - al * Q[base + c];
                            R[base + c] = rnew;
                            const double r2 = rnew * rnew;
                            lr[c] += r2;
                            lrz[c] += id * r2;
                        }
                    }
                }
            }
        }

        active_cols.clear();
        for (int64_t c = 0; c < d; ++c) {
            if (!active[static_cast<size_t>(c)]) {
                beta[static_cast<size_t>(c)] = 0.0;
                continue;
            }
            double rn = 0.0;
            double rz_new = 0.0;
            for (int t = 0; t < n_threads; ++t) {
                const size_t idx_tc =
                    static_cast<size_t>(t) * static_cast<size_t>(d) + static_cast<size_t>(c);
                rn += tl_r[idx_tc];
                rz_new += tl_rz[idx_tc];
            }
            if ((!std::isfinite(rn)) || rn <= tol2[static_cast<size_t>(c)]) {
                active[static_cast<size_t>(c)] = 0;
                beta[static_cast<size_t>(c)] = 0.0;
            } else {
                beta[static_cast<size_t>(c)] =
                    rz_new / std::max(rz_old[static_cast<size_t>(c)], 1e-30);
                rz_old[static_cast<size_t>(c)] = rz_new;
                active_cols.push_back(c);
            }
        }
        active_count = static_cast<int64_t>(active_cols.size());

        if (active_count == d) {
#pragma omp parallel for schedule(static) if (n >= 2000)
            for (int64_t i = 0; i < n; ++i) {
                const int64_t base = i * d;
                const double id =
                    (rho_node != nullptr) ? inv_diag_vec[static_cast<size_t>(i)] : inv_diag;
                for (int64_t c = 0; c < d; ++c) {
                    P[base + c] = id * R[base + c] + beta[static_cast<size_t>(c)] * P[base + c];
                }
            }
        } else if (active_count > 0) {
#pragma omp parallel for schedule(static) if (n >= 2000)
            for (int64_t i = 0; i < n; ++i) {
                const int64_t base = i * d;
                const double id =
                    (rho_node != nullptr) ? inv_diag_vec[static_cast<size_t>(i)] : inv_diag;
                for (int64_t a = 0; a < active_count; ++a) {
                    const int64_t c = active_cols[static_cast<size_t>(a)];
                    P[base + c] = id * R[base + c] + beta[static_cast<size_t>(c)] * P[base + c];
                }
            }
        }
    }

    apply_h_csr_all(n, d, indptr, indices, w_norm_ptr, diag_coeff, gamma, rho_node, X, Q,
                    use_biharm ? xi_biharm : 0.0, s_indptr, s_indices,
                    use_biharm ? ws_norm_unit.data() : nullptr,
                    use_biharm ? tmp_b1.data() : nullptr, use_biharm ? tmp_b2.data() : nullptr);
    std::fill(tl_r.begin(), tl_r.end(), 0.0);
#pragma omp parallel if (n >= 2000)
    {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        double *lr = tl_r.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const int64_t base = i * d;
            for (int64_t c = 0; c < d; ++c) {
                const double diff = Q[base + c] - B[base + c];
                lr[c] += diff * diff;
            }
        }
    }

    double max_rel = 0.0;
    int32_t tot_it = 0;
    bool all_finite = true;
    for (int64_t c = 0; c < d; ++c) {
        double rn = 0.0;
        for (int t = 0; t < n_threads; ++t) {
            rn += tl_r[static_cast<size_t>(t) * static_cast<size_t>(d) + static_cast<size_t>(c)];
        }
        if (!std::isfinite(rn)) {
            all_finite = false;
            max_rel = std::numeric_limits<double>::infinity();
        } else {
            const double rel = std::sqrt(rn) / (std::sqrt(b_norm2[static_cast<size_t>(c)]) + 1e-12);
            if (rel > max_rel) {
                max_rel = rel;
            }
        }
        tot_it += col_iters[static_cast<size_t>(c)];
    }
    *out_max_rel_res = max_rel;
    *out_total_iters = tot_it;
    if (!all_finite) {
        return -2;
    }
    return (active_count == 0 && max_rel <= tol * 1.05 + 1e-12) ? 0 : 1;
}

int realm_block_pcg_csr_ext(int64_t n, int64_t d, const int64_t *indptr, const int64_t *indices,
                            const double *data, double gamma, double lam, const double *B,
                            double *X, double tol, int32_t maxiter, double *out_max_rel_res,
                            int32_t *out_total_iters, double xi_biharm, const int64_t *s_indptr,
                            const int64_t *s_indices, const double *ws0) {
    return realm_block_pcg_csr_ext2(n, d, indptr, indices, data, gamma, nullptr, lam, B, X, tol,
                                    maxiter, out_max_rel_res, out_total_iters, xi_biharm, s_indptr,
                                    s_indices, ws0, nullptr, nullptr, nullptr, nullptr);
}

int realm_block_pcg_csr(int64_t n, int64_t d, const int64_t *indptr, const int64_t *indices,
                        const double *data, double gamma, double lam, const double *B, double *X,
                        double tol, int32_t maxiter, double *out_max_rel_res,
                        int32_t *out_total_iters) {
    return realm_block_pcg_csr_ext(n, d, indptr, indices, data, gamma, lam, B, X, tol, maxiter,
                                   out_max_rel_res, out_total_iters, 0.0, nullptr, nullptr,
                                   nullptr);
}

void realm_gibbs_update_csr_ext(int64_t n, int64_t d, int64_t k_macro, const int64_t *indptr,
                                const int64_t *indices, const int64_t *rev_idx, const double *w0,
                                const double *Z_deg, const double *P_macro, double lam, double b_m,
                                double eta_m, const double *edge_b_scale, const double *w_min,
                                const double *w_max, const double *node_temp, double *w_out) {
    const int64_t nnz = indptr[n];
    std::vector<double> w_dir(static_cast<size_t>(nnz), 1e-8);
    const double inv_eta = 1.0 / std::max(eta_m, 1e-8);
    const double half_lam = 0.5 * lam;
    const double half_b = 0.5 * b_m;
    const bool use_p = (P_macro != nullptr && k_macro > 0 && b_m > 0.0);

#pragma omp parallel for schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const int64_t row_start = indptr[i];
        const int64_t row_end = indptr[i + 1];
        if (row_start >= row_end) {
            continue;
        }
        const double *zi = Z_deg + i * d;
        const double *pi = use_p ? (P_macro + i * k_macro) : nullptr;
        const double ti = (node_temp != nullptr) ? node_temp[i] : 1.0;
        double rmax = -1e30;
        for (int64_t k = row_start; k < row_end; ++k) {
            const int64_t j = indices[k];
            const double *zj = Z_deg + j * d;
            double d2 = 0.0;
            for (int64_t c = 0; c < d; ++c) {
                const double df = zi[c] - zj[c];
                d2 += df * df;
            }
            double cost = half_lam * d2;
            if (use_p) {
                const double sc = (edge_b_scale != nullptr) ? edge_b_scale[k] : 1.0;
                if (sc > 0.0) {
                    const double *pj = P_macro + j * k_macro;
                    double dp2 = 0.0;
                    for (int64_t c = 0; c < k_macro; ++c) {
                        const double df = pi[c] - pj[c];
                        dp2 += df * df;
                    }
                    cost += (half_b * sc) * dp2;
                }
            }
            const double scaled_cost =
                (node_temp != nullptr) ? (cost / std::max(eta_m * 0.5 * (ti + node_temp[j]), 1e-8))
                                       : (cost * inv_eta);
            const double lw = std::log(std::max(w0[k], 1e-12)) - scaled_cost;
            w_dir[static_cast<size_t>(k)] = lw;
            if (lw > rmax) {
                rmax = lw;
            }
        }
        double rsum = 0.0;
        for (int64_t k = row_start; k < row_end; ++k) {
            const double shifted =
                std::max(-40.0, std::min(0.0, w_dir[static_cast<size_t>(k)] - rmax));
            const double ev = std::exp(shifted);
            w_dir[static_cast<size_t>(k)] = ev;
            rsum += ev;
        }
        const double inv_sum = 1.0 / std::max(rsum, 1e-12);
        for (int64_t k = row_start; k < row_end; ++k) {
            w_dir[static_cast<size_t>(k)] = std::max(w_dir[static_cast<size_t>(k)] * inv_sum, 1e-8);
        }
    }

#pragma omp parallel for schedule(static) if (nnz >= 20000)
    for (int64_t k = 0; k < nnz; ++k) {
        double sym = std::max(
            0.5 * (w_dir[static_cast<size_t>(k)] + w_dir[static_cast<size_t>(rev_idx[k])]), 1e-8);
        if (w_min != nullptr && sym < w_min[k]) {
            sym = w_min[k];
        }
        if (w_max != nullptr && sym > w_max[k]) {
            sym = w_max[k];
        }
        w_out[k] = sym;
    }
}

void realm_gibbs_update_csr(int64_t n, int64_t d, int64_t k_macro, const int64_t *indptr,
                            const int64_t *indices, const int64_t *rev_idx, const double *w0,
                            const double *Z_deg, const double *P_macro, double lam, double b_m,
                            double eta_m, double *w_out) {
    realm_gibbs_update_csr_ext(n, d, k_macro, indptr, indices, rev_idx, w0, Z_deg, P_macro, lam,
                               b_m, eta_m, nullptr, nullptr, nullptr, nullptr, w_out);
}

void realm_exact_edge_target_csr(int64_t n, int64_t d, int64_t k_macro, const int64_t *u_indptr,
                                 const int64_t *u_indices, const double *wu,
                                 const int64_t *m_indptr, const int64_t *m_indices,
                                 const double *wm0, const double *Z, const double *P_macro,
                                 double lam, double b_m, double eta_m, double *w_tgt_out) {
    std::vector<double> deg(static_cast<size_t>(n), 0.0);
    std::vector<double> Z_deg(static_cast<size_t>(n) * static_cast<size_t>(d), 0.0);
    realm_degree_normalize_z(n, d, u_indptr, wu, Z, Z_deg.data(), deg.data());

    std::vector<double> h_ratio(static_cast<size_t>(n), 0.0);
#pragma omp parallel for schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const double *yi = Z_deg.data() + i * d;
        double hi = 0.0;
        for (int64_t k = u_indptr[i]; k < u_indptr[i + 1]; ++k) {
            const double *yj = Z_deg.data() + u_indices[k] * d;
            double dot = 0.0;
            for (int64_t c = 0; c < d; ++c) {
                dot += yi[c] * yj[c];
            }
            hi += wu[k] * dot;
        }
        h_ratio[static_cast<size_t>(i)] =
            (deg[static_cast<size_t>(i)] > 1e-12) ? (hi / deg[static_cast<size_t>(i)]) : 0.0;
    }

    const double inv_eta = 1.0 / std::max(eta_m, 1e-8);
    const double half_b = 0.5 * b_m;
    const bool use_p = (P_macro != nullptr && k_macro > 0 && b_m > 0.0);

#pragma omp parallel for schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const double *yi = Z_deg.data() + i * d;
        const double hri = h_ratio[static_cast<size_t>(i)];
        const double *pi = use_p ? (P_macro + i * k_macro) : nullptr;
        for (int64_t k = m_indptr[i]; k < m_indptr[i + 1]; ++k) {
            const int64_t j = m_indices[k];
            const double *yj = Z_deg.data() + j * d;
            double dot = 0.0;
            for (int64_t c = 0; c < d; ++c) {
                dot += yi[c] * yj[c];
            }
            double grad_dir = lam * (-dot + 0.5 * (hri + h_ratio[static_cast<size_t>(j)]));
            if (use_p) {
                const double *pj = P_macro + j * k_macro;
                double dp2 = 0.0;
                for (int64_t c = 0; c < k_macro; ++c) {
                    const double df = pi[c] - pj[c];
                    dp2 += df * df;
                }
                grad_dir += half_b * dp2;
            }
            const double ex = std::max(-20.0, std::min(20.0, -grad_dir * inv_eta));
            const double w_val = std::max(wm0[k], 1e-12) * std::exp(ex);
            w_tgt_out[k] = std::max(1e-8, std::min(1e4, w_val));
        }
    }
}

void realm_blend_weights_log_csr(int64_t nnz, const double *w_cur, const double *w_tgt,
                                 double alpha, double *w_out) {
    const double om = 1.0 - alpha;
#pragma omp parallel for schedule(static) if (nnz >= 20000)
    for (int64_t k = 0; k < nnz; ++k) {
        const double lv =
            om * std::log(std::max(w_cur[k], 1e-12)) + alpha * std::log(std::max(w_tgt[k], 1e-12));
        w_out[k] = std::max(1e-8, std::min(1e4, std::exp(lv)));
    }
}

void realm_blend_weights_csr(int64_t nnz, const double *w_cur, const double *w_cand, double alpha,
                             double *w_out) {
    const double om = 1.0 - alpha;
#pragma omp parallel for schedule(static) if (nnz >= 20000)
    for (int64_t k = 0; k < nnz; ++k) {
        w_out[k] = std::max(om * w_cur[k] + alpha * w_cand[k], 1e-8);
    }
}

void realm_fuse_union_weights(int64_t nnz_u, int64_t nnz_e, const int64_t *e_to_u, const double *we,
                              int64_t nnz_s, const int64_t *s_to_u, const double *ws, double omega,
                              double *wu_out) {
#pragma omp parallel for schedule(static) if (nnz_u >= 20000)
    for (int64_t k = 0; k < nnz_u; ++k) {
        wu_out[k] = 0.0;
    }
    const double we_coef = 1.0 - omega;
    for (int64_t k = 0; k < nnz_e; ++k) {
        wu_out[e_to_u[k]] += we_coef * we[k];
    }
    if (ws != nullptr && nnz_s > 0 && omega > 0.0) {
        for (int64_t k = 0; k < nnz_s; ++k) {
            wu_out[s_to_u[k]] += omega * ws[k];
        }
    }
}

double realm_edge_energy_csr_ext(int64_t n, int64_t d, int64_t k_macro, const int64_t *u_indptr,
                                 const int64_t *u_indices, const double *wu,
                                 const int64_t *e_indptr, const int64_t *e_indices,
                                 const double *we, const double *we0, const int64_t *s_indptr,
                                 const int64_t *s_indices, const double *ws, const double *ws0,
                                 const double *Z, const double *P_macro, double omega, double lam,
                                 double eta_e, double eta_s, double b_e, double b_s,
                                 const double *edge_b_scale_e, const double *edge_b_scale_s,
                                 const double *node_temp_s) {
    std::vector<double> inv_sqrt_deg(static_cast<size_t>(n), 0.0);
#pragma omp parallel for schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        double deg = 0.0;
        for (int64_t k = u_indptr[i]; k < u_indptr[i + 1]; ++k) {
            deg += wu[k];
        }
        inv_sqrt_deg[static_cast<size_t>(i)] = (deg > 1e-12) ? (1.0 / std::sqrt(deg)) : 0.0;
    }

    double sm_sum = 0.0;
#pragma omp parallel for reduction(+ : sm_sum) schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const double *zi = Z + i * d;
        double zi2 = 0.0;
        for (int64_t c = 0; c < d; ++c) {
            zi2 += zi[c] * zi[c];
        }
        double cross = 0.0;
        const double is_i = inv_sqrt_deg[static_cast<size_t>(i)];
        for (int64_t k = u_indptr[i]; k < u_indptr[i + 1]; ++k) {
            const int64_t j = u_indices[k];
            const double *zj = Z + j * d;
            double dot = 0.0;
            for (int64_t c = 0; c < d; ++c) {
                dot += zi[c] * zj[c];
            }
            cross += wu[k] * (is_i * inv_sqrt_deg[static_cast<size_t>(j)]) * dot;
        }
        sm_sum += (zi2 - cross);
    }

    const int64_t nnz_e = e_indptr[n];
    double kl_e = 0.0;
#pragma omp parallel for reduction(+ : kl_e) schedule(static) if (nnz_e >= 20000)
    for (int64_t k = 0; k < nnz_e; ++k) {
        const double w = std::max(we[k], 1e-12);
        const double w0 = std::max(we0[k], 1e-12);
        kl_e += w * std::log(w / w0) - w + w0;
    }

    double kl_s = 0.0;
    if (ws != nullptr && ws0 != nullptr && s_indptr != nullptr && omega > 0.0) {
        if (node_temp_s != nullptr && s_indices != nullptr) {
#pragma omp parallel for reduction(+ : kl_s) schedule(static) if (n >= 2000)
            for (int64_t i = 0; i < n; ++i) {
                const double ti = node_temp_s[i];
                for (int64_t k = s_indptr[i]; k < s_indptr[i + 1]; ++k) {
                    const double w = std::max(ws[k], 1e-12);
                    const double w0 = std::max(ws0[k], 1e-12);
                    kl_s +=
                        0.5 * (ti + node_temp_s[s_indices[k]]) * (w * std::log(w / w0) - w + w0);
                }
            }
        } else {
            const int64_t nnz_s = s_indptr[n];
#pragma omp parallel for reduction(+ : kl_s) schedule(static) if (nnz_s >= 20000)
            for (int64_t k = 0; k < nnz_s; ++k) {
                const double w = std::max(ws[k], 1e-12);
                const double w0 = std::max(ws0[k], 1e-12);
                kl_s += w * std::log(w / w0) - w + w0;
            }
        }
    }

    double pc = 0.0;
    if (P_macro != nullptr && k_macro > 0 && (b_e > 0.0 || b_s > 0.0)) {
        if (b_e > 0.0) {
            double p_e = 0.0;
#pragma omp parallel for reduction(+ : p_e) schedule(static) if (n >= 2000)
            for (int64_t i = 0; i < n; ++i) {
                const double *pi = P_macro + i * k_macro;
                for (int64_t k = e_indptr[i]; k < e_indptr[i + 1]; ++k) {
                    const double sc = (edge_b_scale_e != nullptr) ? edge_b_scale_e[k] : 1.0;
                    if (sc <= 0.0) {
                        continue;
                    }
                    const int64_t j = e_indices[k];
                    const double *pj = P_macro + j * k_macro;
                    double dp2 = 0.0;
                    for (int64_t c = 0; c < k_macro; ++c) {
                        const double df = pi[c] - pj[c];
                        dp2 += df * df;
                    }
                    p_e += (we[k] * sc) * dp2;
                }
            }
            pc += (1.0 - omega) * b_e * 0.5 * p_e;
        }
        if (ws != nullptr && s_indptr != nullptr && s_indices != nullptr && b_s > 0.0 &&
            omega > 0.0) {
            double p_s = 0.0;
#pragma omp parallel for reduction(+ : p_s) schedule(static) if (n >= 2000)
            for (int64_t i = 0; i < n; ++i) {
                const double *pi = P_macro + i * k_macro;
                for (int64_t k = s_indptr[i]; k < s_indptr[i + 1]; ++k) {
                    const double sc = (edge_b_scale_s != nullptr) ? edge_b_scale_s[k] : 1.0;
                    if (sc <= 0.0) {
                        continue;
                    }
                    const int64_t j = s_indices[k];
                    const double *pj = P_macro + j * k_macro;
                    double dp2 = 0.0;
                    for (int64_t c = 0; c < k_macro; ++c) {
                        const double df = pi[c] - pj[c];
                        dp2 += df * df;
                    }
                    p_s += (ws[k] * sc) * dp2;
                }
            }
            pc += omega * b_s * 0.5 * p_s;
        }
    }

    return lam * sm_sum + (1.0 - omega) * eta_e * kl_e + omega * eta_s * kl_s + pc;
}

double realm_edge_energy_csr(int64_t n, int64_t d, int64_t k_macro, const int64_t *u_indptr,
                             const int64_t *u_indices, const double *wu, const int64_t *e_indptr,
                             const int64_t *e_indices, const double *we, const double *we0,
                             const int64_t *s_indptr, const int64_t *s_indices, const double *ws,
                             const double *ws0, const double *Z, const double *P_macro,
                             double omega, double lam, double eta_e, double eta_s, double b_e,
                             double b_s) {
    return realm_edge_energy_csr_ext(n, d, k_macro, u_indptr, u_indices, wu, e_indptr, e_indices,
                                     we, we0, s_indptr, s_indices, ws, ws0, Z, P_macro, omega, lam,
                                     eta_e, eta_s, b_e, b_s, nullptr, nullptr, nullptr);
}

static inline double eval_macro_smoothness_scaled(int64_t n, int64_t k_macro, const int64_t *indptr,
                                                  const int64_t *indices, const double *w,
                                                  const double *edge_scale, const double *P_macro) {
    double acc = 0.0;
#pragma omp parallel for reduction(+ : acc) schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const double *pi = P_macro + i * k_macro;
        for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
            const double sc = (edge_scale != nullptr) ? edge_scale[k] : 1.0;
            if (sc <= 0.0) {
                continue;
            }
            const int64_t j = indices[k];
            const double *pj = P_macro + j * k_macro;
            double dp2 = 0.0;
            for (int64_t c = 0; c < k_macro; ++c) {
                const double df = pi[c] - pj[c];
                dp2 += df * df;
            }
            acc += (w[k] * sc) * dp2;
        }
    }
    return 0.5 * acc;
}

double realm_macro_smoothness_csr(int64_t n, int64_t k_macro, const int64_t *indptr,
                                  const int64_t *indices, const double *w, const double *P_macro) {
    return eval_macro_smoothness_scaled(n, k_macro, indptr, indices, w, nullptr, P_macro);
}

double realm_macro_p_obj_from_d2_ext(int64_t n, int64_t k_macro, const double *d2_mat,
                                     const double *P, const double *rho_node,
                                     const int64_t *e_indptr, const int64_t *e_indices,
                                     const double *we, const double *edge_b_scale_e,
                                     const int64_t *s_indptr, const int64_t *s_indices,
                                     const double *ws, const double *edge_b_scale_s, double omega,
                                     double gamma, double tau_p, double b_e, double b_s) {
    double base = 0.0;
#pragma omp parallel for reduction(+ : base) schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const double *pi = P + i * k_macro;
        const double *di = d2_mat + i * k_macro;
        const double ri = (rho_node != nullptr) ? rho_node[i] : 1.0;
        const double gi_eff = gamma * ri;
        double acc = 0.0;
        for (int64_t c = 0; c < k_macro; ++c) {
            const double pc = std::max(pi[c], 1e-12);
            acc += gi_eff * pi[c] * di[c] + tau_p * pc * std::log(pc);
        }
        base += acc;
    }
    if (b_e > 0.0 && e_indptr != nullptr && we != nullptr) {
        base +=
            (1.0 - omega) * b_e *
            eval_macro_smoothness_scaled(n, k_macro, e_indptr, e_indices, we, edge_b_scale_e, P);
    }
    if (omega > 0.0 && b_s > 0.0 && s_indptr != nullptr && ws != nullptr) {
        base +=
            omega * b_s *
            eval_macro_smoothness_scaled(n, k_macro, s_indptr, s_indices, ws, edge_b_scale_s, P);
    }
    return base;
}

double realm_macro_p_obj_from_d2(int64_t n, int64_t k_macro, const double *d2_mat, const double *P,
                                 const int64_t *e_indptr, const int64_t *e_indices,
                                 const double *we, const int64_t *s_indptr,
                                 const int64_t *s_indices, const double *ws, double omega,
                                 double gamma, double tau_p, double b_e, double b_s) {
    return realm_macro_p_obj_from_d2_ext(n, k_macro, d2_mat, P, nullptr, e_indptr, e_indices, we,
                                         nullptr, s_indptr, s_indices, ws, nullptr, omega, gamma,
                                         tau_p, b_e, b_s);
}

void realm_macro_stats_csr_ext(int64_t n, int64_t d, int64_t k_macro, const double *Z,
                               const double *P_macro, const double *rho_node, double *M_out,
                               double *cov_out, double *n_eff_out, int32_t *n_active_out) {
#pragma omp parallel for schedule(static) if (k_macro >= 2 && n >= 1000)
    for (int64_t c = 0; c < k_macro; ++c) {
        double wsum = 0.0;
        double w2sum = 0.0;
        int32_t act = 0;
        std::vector<double> mu(static_cast<size_t>(d), 0.0);
        std::vector<double> diff(static_cast<size_t>(d), 0.0);
        for (int64_t i = 0; i < n; ++i) {
            const double ri = (rho_node != nullptr) ? rho_node[i] : 1.0;
            const double w = ri * std::max(P_macro[i * k_macro + c], 0.0);
            wsum += w;
            w2sum += w * w;
            if (w > 0.05) {
                act += 1;
            }
            const double *zi = Z + i * d;
            for (int64_t j = 0; j < d; ++j) {
                mu[static_cast<size_t>(j)] += w * zi[j];
            }
        }
        const double inv_w = 1.0 / (wsum + 1e-12);
        double *mc = M_out + c * d;
        for (int64_t j = 0; j < d; ++j) {
            mu[static_cast<size_t>(j)] *= inv_w;
            mc[j] = mu[static_cast<size_t>(j)];
        }
        n_eff_out[c] = (w2sum > 1e-18) ? ((wsum * wsum) / w2sum) : 0.0;
        n_active_out[c] = act;
        double *cov = cov_out + c * d * d;
        std::fill(cov, cov + d * d, 0.0);
        for (int64_t i = 0; i < n; ++i) {
            const double ri = (rho_node != nullptr) ? rho_node[i] : 1.0;
            const double w = ri * std::max(P_macro[i * k_macro + c], 0.0);
            if (w <= 1e-15) {
                continue;
            }
            const double *zi = Z + i * d;
            for (int64_t j = 0; j < d; ++j) {
                diff[static_cast<size_t>(j)] = zi[j] - mu[static_cast<size_t>(j)];
            }
            for (int64_t r = 0; r < d; ++r) {
                const double wdr = w * diff[static_cast<size_t>(r)];
                double *crow = cov + r * d;
                for (int64_t s = r; s < d; ++s) {
                    crow[s] += wdr * diff[static_cast<size_t>(s)];
                }
            }
        }
        for (int64_t r = 0; r < d; ++r) {
            for (int64_t s = 0; s < r; ++s) {
                cov[r * d + s] = cov[s * d + r];
            }
        }
    }
}

void realm_macro_stats_csr(int64_t n, int64_t d, int64_t k_macro, const double *Z,
                           const double *P_macro, double *M_out, double *cov_out, double *n_eff_out,
                           int32_t *n_active_out) {
    realm_macro_stats_csr_ext(n, d, k_macro, Z, P_macro, nullptr, M_out, cov_out, n_eff_out,
                              n_active_out);
}

void realm_macro_eval_d2(int64_t n, int64_t d, int64_t k_macro, int64_t r_max, const double *Z,
                         const double *M, const double *V_all, const int32_t *r_effs,
                         double *d2_out, double *d2_gap_out) {
#pragma omp parallel if (n >= 2000)
    {
        std::vector<double> diff(static_cast<size_t>(d), 0.0);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const double *zi = Z + i * d;
            double *d2_row = d2_out + i * k_macro;
            double min1 = 1e300;
            double min2 = 1e300;
            for (int64_t c = 0; c < k_macro; ++c) {
                const double *mc = M + c * d;
                const double *vc = V_all + c * d * r_max;
                const int32_t r = r_effs[c];
                double norm2 = 0.0;
                for (int64_t j = 0; j < d; ++j) {
                    const double df = zi[j] - mc[j];
                    diff[static_cast<size_t>(j)] = df;
                    norm2 += df * df;
                }
                double proj2 = 0.0;
                for (int32_t q = 0; q < r; ++q) {
                    double dot = 0.0;
                    const double *vq = vc + static_cast<int64_t>(q) * d;
                    for (int64_t j = 0; j < d; ++j) {
                        dot += diff[static_cast<size_t>(j)] * vq[j];
                    }
                    proj2 += dot * dot;
                }
                const double d2 = std::max(0.0, norm2 - proj2);
                d2_row[c] = d2;
                if (d2 < min1) {
                    min2 = min1;
                    min1 = d2;
                } else if (d2 < min2) {
                    min2 = d2;
                }
            }
            if (d2_gap_out != nullptr) {
                d2_gap_out[i] = (k_macro > 1) ? (min2 - min1) : 0.0;
            }
        }
    }
}

static inline double eval_p_obj_and_grad(int64_t n, int64_t k_macro, const double *d2_mat,
                                         const double *P, const double *rho_node,
                                         const int64_t *e_indptr, const int64_t *e_indices,
                                         const double *we, const double *edge_b_scale_e,
                                         const int64_t *s_indptr, const int64_t *s_indices,
                                         const double *ws, const double *edge_b_scale_s, double ce,
                                         double cs, double gamma, double tau_p, double *grad_out) {
    double total = 0.0;
#pragma omp parallel for reduction(+ : total) schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const double *pi = P + i * k_macro;
        const double *di = d2_mat + i * k_macro;
        double *gi = grad_out + i * k_macro;
        for (int64_t c = 0; c < k_macro; ++c) {
            gi[c] = 0.0;
        }
        if (ce > 0.0) {
            for (int64_t k = e_indptr[i]; k < e_indptr[i + 1]; ++k) {
                const double sc = (edge_b_scale_e != nullptr) ? edge_b_scale_e[k] : 1.0;
                if (sc <= 0.0) {
                    continue;
                }
                const double w = (ce * sc) * we[k];
                const double *pj = P + e_indices[k] * k_macro;
                for (int64_t c = 0; c < k_macro; ++c) {
                    gi[c] += w * (pi[c] - pj[c]);
                }
            }
        }
        if (cs > 0.0) {
            for (int64_t k = s_indptr[i]; k < s_indptr[i + 1]; ++k) {
                const double sc = (edge_b_scale_s != nullptr) ? edge_b_scale_s[k] : 1.0;
                if (sc <= 0.0) {
                    continue;
                }
                const double w = (cs * sc) * ws[k];
                const double *pj = P + s_indices[k] * k_macro;
                for (int64_t c = 0; c < k_macro; ++c) {
                    gi[c] += w * (pi[c] - pj[c]);
                }
            }
        }
        const double ri = (rho_node != nullptr) ? rho_node[i] : 1.0;
        const double gi_eff = gamma * ri;
        double acc = 0.0;
        for (int64_t c = 0; c < k_macro; ++c) {
            const double pv = pi[c];
            const double pc = std::max(pv, 1e-12);
            acc += gi_eff * pv * di[c] + tau_p * pc * std::log(pc) + 0.5 * pv * gi[c];
        }
        total += acc;
    }
    return total;
}

void realm_macro_p_update_coupled_ext(int64_t n, int64_t k_macro, const double *d2_mat,
                                      const double *P_init, const double *rho_node,
                                      const int64_t *e_indptr, const int64_t *e_indices,
                                      const double *we, const double *edge_b_scale_e,
                                      const int64_t *s_indptr, const int64_t *s_indices,
                                      const double *ws, const double *edge_b_scale_s, double omega,
                                      double gamma, double tau_p, double b_e, double b_s,
                                      int32_t n_inner_steps, double *P_out) {
    const size_t nk = static_cast<size_t>(n) * static_cast<size_t>(k_macro);
    const double inv_tau = 1.0 / std::max(tau_p, 1e-10);
    const bool use_e = (b_e > 0.0 && e_indptr != nullptr && we != nullptr);
    const bool use_s = (omega > 0.0 && b_s > 0.0 && s_indptr != nullptr && ws != nullptr);
    const bool use_graph = (n_inner_steps > 0 && (use_e || use_s));

    if (!use_graph) {
#pragma omp parallel for schedule(static) if (n >= 2000)
        for (int64_t i = 0; i < n; ++i) {
            const double *di = d2_mat + i * k_macro;
            double *po = P_out + i * k_macro;
            const double ri = (rho_node != nullptr) ? rho_node[i] : 1.0;
            const double gi_eff = gamma * ri;
            double max_l = -1e300;
            for (int64_t c = 0; c < k_macro; ++c) {
                const double lg = -gi_eff * di[c] * inv_tau;
                po[c] = lg;
                if (lg > max_l) {
                    max_l = lg;
                }
            }
            double s = 0.0;
            for (int64_t c = 0; c < k_macro; ++c) {
                const double ev = std::exp(std::max(-50.0, po[c] - max_l));
                po[c] = ev;
                s += ev;
            }
            const double inv_s = 1.0 / (s + 1e-12);
            for (int64_t c = 0; c < k_macro; ++c) {
                po[c] *= inv_s;
            }
        }
        return;
    }

    std::vector<double> P_cur(P_init, P_init + nk);
    std::vector<double> grad_cur(nk, 0.0);
    std::vector<double> grad_try(nk, 0.0);
    std::vector<double> P_try(nk, 0.0);
    const double ce = use_e ? (2.0 * (1.0 - omega) * b_e) : 0.0;
    const double cs = use_s ? (2.0 * omega * b_s) : 0.0;

    double f_cur = eval_p_obj_and_grad(n, k_macro, d2_mat, P_cur.data(), rho_node, e_indptr,
                                       e_indices, we, edge_b_scale_e, s_indptr, s_indices, ws,
                                       edge_b_scale_s, ce, cs, gamma, tau_p, grad_cur.data());

    for (int32_t step = 0; step < n_inner_steps; ++step) {
        double alpha = 1.0;
        bool accepted = false;
        for (int bt = 0; bt < 6; ++bt) {
            const double om = 1.0 - alpha;
#pragma omp parallel for schedule(static) if (n >= 2000)
            for (int64_t i = 0; i < n; ++i) {
                const double *di = d2_mat + i * k_macro;
                const double *pi = P_cur.data() + i * k_macro;
                const double *gi = grad_cur.data() + i * k_macro;
                double *pt = P_try.data() + i * k_macro;
                const double ri = (rho_node != nullptr) ? rho_node[i] : 1.0;
                const double gi_eff = gamma * ri;
                double max_l = -1e300;
                for (int64_t c = 0; c < k_macro; ++c) {
                    const double tgt = -(gi_eff * di[c] + gi[c]) * inv_tau;
                    const double lg =
                        (bt == 0) ? tgt : (om * std::log(std::max(pi[c], 1e-12)) + alpha * tgt);
                    pt[c] = lg;
                    if (lg > max_l) {
                        max_l = lg;
                    }
                }
                double s = 0.0;
                for (int64_t c = 0; c < k_macro; ++c) {
                    const double ev = std::exp(std::max(-50.0, pt[c] - max_l));
                    pt[c] = ev;
                    s += ev;
                }
                const double inv_s = 1.0 / (s + 1e-12);
                for (int64_t c = 0; c < k_macro; ++c) {
                    pt[c] *= inv_s;
                }
            }
            const double f_try = eval_p_obj_and_grad(
                n, k_macro, d2_mat, P_try.data(), rho_node, e_indptr, e_indices, we, edge_b_scale_e,
                s_indptr, s_indices, ws, edge_b_scale_s, ce, cs, gamma, tau_p, grad_try.data());
            if (std::isfinite(f_try) && f_try <= f_cur + 1e-10) {
                P_cur.swap(P_try);
                grad_cur.swap(grad_try);
                f_cur = f_try;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            break;
        }
    }
    std::copy(P_cur.begin(), P_cur.end(), P_out);
}

void realm_macro_p_update_coupled(int64_t n, int64_t k_macro, const double *d2_mat,
                                  const double *P_init, const int64_t *e_indptr,
                                  const int64_t *e_indices, const double *we,
                                  const int64_t *s_indptr, const int64_t *s_indices,
                                  const double *ws, double omega, double gamma, double tau_p,
                                  double b_e, double b_s, int32_t n_inner_steps, double *P_out) {
    realm_macro_p_update_coupled_ext(n, k_macro, d2_mat, P_init, nullptr, e_indptr, e_indices, we,
                                     nullptr, s_indptr, s_indices, ws, nullptr, omega, gamma, tau_p,
                                     b_e, b_s, n_inner_steps, P_out);
}

double realm_macro_target_and_energy_ext(int64_t n, int64_t d, int64_t k_macro, int64_t r_max,
                                         const double *Z, const double *M, const double *V_all,
                                         const int32_t *r_effs, const double *P_macro,
                                         const double *rho_node, double *R_target) {
    double total_res = 0.0;
#pragma omp parallel reduction(+ : total_res) if (n >= 2000)
    {
        std::vector<double> diff(static_cast<size_t>(d), 0.0);
        std::vector<double> coef(static_cast<size_t>(r_max), 0.0);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const double *zi = Z + i * d;
            const double *p_row = P_macro + i * k_macro;
            const double ri = (rho_node != nullptr) ? rho_node[i] : 1.0;
            double *r_row = (R_target != nullptr) ? (R_target + i * d) : nullptr;
            if (r_row != nullptr) {
                for (int64_t j = 0; j < d; ++j) {
                    r_row[j] = 0.0;
                }
            }
            if (ri <= 0.0) {
                continue;
            }
            double node_res = 0.0;
            for (int64_t c = 0; c < k_macro; ++c) {
                const double pc = p_row[c];
                if (pc <= 1e-15) {
                    continue;
                }
                const double *mc = M + c * d;
                const double *vc = V_all + c * d * r_max;
                const int32_t r = r_effs[c];
                double norm2 = 0.0;
                for (int64_t j = 0; j < d; ++j) {
                    const double df = zi[j] - mc[j];
                    diff[static_cast<size_t>(j)] = df;
                    norm2 += df * df;
                }
                double proj2 = 0.0;
                for (int32_t q = 0; q < r; ++q) {
                    double dot = 0.0;
                    const double *vq = vc + static_cast<int64_t>(q) * d;
                    for (int64_t j = 0; j < d; ++j) {
                        dot += diff[static_cast<size_t>(j)] * vq[j];
                    }
                    coef[static_cast<size_t>(q)] = dot;
                    proj2 += dot * dot;
                }
                node_res += pc * std::max(0.0, norm2 - proj2);
                if (r_row != nullptr) {
                    for (int64_t j = 0; j < d; ++j) {
                        double pj = mc[j];
                        for (int32_t q = 0; q < r; ++q) {
                            pj +=
                                coef[static_cast<size_t>(q)] * vc[static_cast<int64_t>(q) * d + j];
                        }
                        r_row[j] += (ri * pc) * pj;
                    }
                }
            }
            total_res += ri * node_res;
        }
    }
    return total_res;
}

double realm_macro_target_and_energy(int64_t n, int64_t d, int64_t k_macro, int64_t r_max,
                                     const double *Z, const double *M, const double *V_all,
                                     const int32_t *r_effs, const double *P_macro,
                                     double *R_target) {
    return realm_macro_target_and_energy_ext(n, d, k_macro, r_max, Z, M, V_all, r_effs, P_macro,
                                             nullptr, R_target);
}

void realm_macro_subspace_eval(int64_t n, int64_t d, int64_t k_macro, int64_t r_max,
                               const double *Z, const double *M, const double *V_all,
                               const int32_t *r_effs, double gamma, double tau_p, double *P_new,
                               double *R_target, double *d2_gap_out) {
    std::vector<double> d2_mat(static_cast<size_t>(n) * static_cast<size_t>(k_macro), 0.0);
    realm_macro_eval_d2(n, d, k_macro, r_max, Z, M, V_all, r_effs, d2_mat.data(), d2_gap_out);
    realm_macro_p_update_coupled(n, k_macro, d2_mat.data(), nullptr, nullptr, nullptr, nullptr,
                                 nullptr, nullptr, nullptr, 0.0, gamma, tau_p, 0.0, 0.0, 0, P_new);
    realm_macro_target_and_energy(n, d, k_macro, r_max, Z, M, V_all, r_effs, P_new, R_target);
}

void realm_topk_update_block(int64_t b_rows, int64_t b_cols, int64_t row_offset, int64_t col_offset,
                             int32_t k, const float *dist_sq_block, float *best_d2,
                             int64_t *best_idx) {
#pragma omp parallel for schedule(static) if (b_rows >= 256)
    for (int64_t i = 0; i < b_rows; ++i) {
        const int64_t global_i = row_offset + i;
        const float *row = dist_sq_block + i * b_cols;
        float *bd = best_d2 + i * k;
        int64_t *bi = best_idx + i * k;
        int32_t max_pos = 0;
        float max_val = bd[0];
        for (int32_t t = 1; t < k; ++t) {
            if (bd[t] > max_val) {
                max_val = bd[t];
                max_pos = t;
            }
        }
        for (int64_t j = 0; j < b_cols; ++j) {
            const int64_t global_j = col_offset + j;
            if (global_j == global_i) {
                continue;
            }
            const float v = row[j];
            if (v < max_val) {
                bd[max_pos] = v;
                bi[max_pos] = global_j;
                max_pos = 0;
                max_val = bd[0];
                for (int32_t t = 1; t < k; ++t) {
                    if (bd[t] > max_val) {
                        max_val = bd[t];
                        max_pos = t;
                    }
                }
            }
        }
    }
}

static inline uint64_t splitmix64_next(uint64_t &state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline float dot_f32_unrolled(const float *__restrict a, const float *__restrict b,
                                     int64_t d) {
    if (d == 20) {
        float s = 0.0f;
#pragma omp simd reduction(+ : s)
        for (int64_t c = 0; c < 20; ++c) {
            s += a[c] * b[c];
        }
        return s;
    }
    if (d == 30) {
        float s = 0.0f;
#pragma omp simd reduction(+ : s)
        for (int64_t c = 0; c < 30; ++c) {
            s += a[c] * b[c];
        }
        return s;
    }
    float s = 0.0f;
#pragma omp simd reduction(+ : s)
    for (int64_t c = 0; c < d; ++c) {
        s += a[c] * b[c];
    }
    return s;
}

void realm_nndescent_knn(int64_t n, int64_t d, const float *X, int32_t k, int32_t max_iters,
                         uint64_t seed, int64_t *out_idx, float *out_dist) {
    const int32_t k_eff = std::min<int32_t>(k, static_cast<int32_t>(std::max<int64_t>(1, n - 1)));
    const int32_t max_rev = std::min<int32_t>(k_eff, 8);
    const int32_t max_deg = k_eff + max_rev;

    std::vector<float> norms2(static_cast<size_t>(n), 0.0f);
#pragma omp parallel for schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const float *xi = X + i * d;
        norms2[static_cast<size_t>(i)] = dot_f32_unrolled(xi, xi, d);
    }

    std::vector<int64_t> cur_idx(static_cast<size_t>(n) * static_cast<size_t>(k_eff), -1);
    std::vector<float> cur_d2(static_cast<size_t>(n) * static_cast<size_t>(k_eff),
                              std::numeric_limits<float>::infinity());
    std::vector<uint8_t> cur_new(static_cast<size_t>(n) * static_cast<size_t>(k_eff), 1);

#pragma omp parallel for schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        uint64_t rng = seed ^ (static_cast<uint64_t>(i + 1) * 0x9e3779b97f4a7c15ULL);
        int64_t *idxi = cur_idx.data() + i * k_eff;
        float *d2i = cur_d2.data() + i * k_eff;
        const float *xi = X + i * d;
        const float ni = norms2[static_cast<size_t>(i)];
        int32_t filled = 0;
        while (filled < k_eff) {
            const int64_t j = static_cast<int64_t>(splitmix64_next(rng) % static_cast<uint64_t>(n));
            if (j == i) {
                continue;
            }
            bool dup = false;
            for (int32_t t = 0; t < filled; ++t) {
                if (idxi[t] == j) {
                    dup = true;
                    break;
                }
            }
            if (dup) {
                continue;
            }
            const float *xj = X + j * d;
            float d2 = ni + norms2[static_cast<size_t>(j)] - 2.0f * dot_f32_unrolled(xi, xj, d);
            if (d2 < 0.0f) {
                d2 = 0.0f;
            }
            idxi[filled] = j;
            d2i[filled] = d2;
            filled += 1;
        }
    }

    std::vector<int64_t> fresh(static_cast<size_t>(n) * static_cast<size_t>(max_deg));
    std::vector<int32_t> fresh_len(static_cast<size_t>(n), 0);
    std::vector<int64_t> adj(static_cast<size_t>(n) * static_cast<size_t>(max_deg), -1);
    std::vector<uint8_t> adj_new(static_cast<size_t>(n) * static_cast<size_t>(max_deg), 0);
    std::vector<int32_t> adj_len(static_cast<size_t>(n), 0);
    std::vector<int64_t> next_idx(cur_idx.size());
    std::vector<float> next_d2(cur_d2.size());
    std::vector<uint8_t> next_new(cur_new.size(), 0);

    for (int32_t it = 0; it < max_iters; ++it) {
#pragma omp parallel for schedule(static) if (n >= 2000)
        for (int64_t i = 0; i < n; ++i) {
            const int64_t *idxi = cur_idx.data() + i * k_eff;
            const uint8_t *ni_f = cur_new.data() + i * k_eff;
            int64_t *ai = adj.data() + i * max_deg;
            uint8_t *an = adj_new.data() + i * max_deg;
            for (int32_t t = 0; t < k_eff; ++t) {
                ai[t] = idxi[t];
                an[t] = ni_f[t];
            }
            adj_len[static_cast<size_t>(i)] = k_eff;
        }
        for (int64_t i = 0; i < n; ++i) {
            const int64_t *idxi = cur_idx.data() + i * k_eff;
            const uint8_t *ni_f = cur_new.data() + i * k_eff;
            for (int32_t t = 0; t < k_eff; ++t) {
                const int64_t j = idxi[t];
                const int32_t len = adj_len[static_cast<size_t>(j)];
                if (len < max_deg) {
                    const size_t pos = static_cast<size_t>(j) * static_cast<size_t>(max_deg) +
                                       static_cast<size_t>(len);
                    adj[pos] = i;
                    adj_new[pos] = ni_f[t];
                    adj_len[static_cast<size_t>(j)] = len + 1;
                }
            }
        }

#pragma omp parallel for schedule(static) if (n >= 2000)
        for (int64_t i = 0; i < n; ++i) {
            int32_t count = 0;
            const int64_t *ai_src = adj.data() + i * max_deg;
            const uint8_t *an_src = adj_new.data() + i * max_deg;
            int64_t *fi_dst = fresh.data() + i * max_deg;
            const int32_t len_i = adj_len[static_cast<size_t>(i)];
            for (int32_t k_idx = 0; k_idx < len_i; ++k_idx) {
                if (an_src[k_idx]) {
                    fi_dst[count++] = ai_src[k_idx];
                }
            }
            fresh_len[static_cast<size_t>(i)] = count;
        }

        int64_t total_updates = 0;
#pragma omp parallel reduction(+ : total_updates) if (n >= 2000)
        {
            std::vector<int32_t> stamp(static_cast<size_t>(n), 0);
            int32_t mark = 0;
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n; ++i) {
                mark += 1;
                if (mark == 2000000000) {
                    std::fill(stamp.begin(), stamp.end(), 0);
                    mark = 1;
                }
                const float *xi = X + i * d;
                const float ni = norms2[static_cast<size_t>(i)];
                int64_t *bi = next_idx.data() + i * k_eff;
                float *bd = next_d2.data() + i * k_eff;
                uint8_t *bn = next_new.data() + i * k_eff;
                const int64_t *ci = cur_idx.data() + i * k_eff;
                const float *cd = cur_d2.data() + i * k_eff;
                int32_t max_pos = 0;
                float max_val = cd[0];
                stamp[static_cast<size_t>(i)] = mark;
                for (int32_t t = 0; t < k_eff; ++t) {
                    bi[t] = ci[t];
                    bd[t] = cd[t];
                    bn[t] = 0;
                    stamp[static_cast<size_t>(ci[t])] = mark;
                    if (bd[t] > max_val) {
                        max_val = bd[t];
                        max_pos = t;
                    }
                }
                int64_t upd = 0;
                const int64_t *ai = adj.data() + i * max_deg;
                const uint8_t *an = adj_new.data() + i * max_deg;
                const int32_t li = adj_len[static_cast<size_t>(i)];
                for (int32_t p = 0; p < li; ++p) {
                    const int64_t u = ai[p];
                    const uint8_t u_new = an[p];
                    if (stamp[static_cast<size_t>(u)] != mark) {
                        stamp[static_cast<size_t>(u)] = mark;
                        const float *xu = X + u * d;
                        float d2 = ni + norms2[static_cast<size_t>(u)] -
                                   2.0f * dot_f32_unrolled(xi, xu, d);
                        if (d2 < 0.0f) {
                            d2 = 0.0f;
                        }
                        if (d2 < max_val) {
                            bd[max_pos] = d2;
                            bi[max_pos] = u;
                            bn[max_pos] = 1;
                            upd += 1;
                            max_pos = 0;
                            max_val = bd[0];
                            for (int32_t t = 1; t < k_eff; ++t) {
                                if (bd[t] > max_val) {
                                    max_val = bd[t];
                                    max_pos = t;
                                }
                            }
                        }
                    }
                    const int64_t *au = (u_new ? adj.data() : fresh.data()) + u * max_deg;
                    const int32_t lu =
                        u_new ? adj_len[static_cast<size_t>(u)] : fresh_len[static_cast<size_t>(u)];
                    for (int32_t q = 0; q < lu; ++q) {
                        const int64_t v = au[q];
                        if (stamp[static_cast<size_t>(v)] == mark) {
                            continue;
                        }
                        stamp[static_cast<size_t>(v)] = mark;
                        const float *xv = X + v * d;
                        float d2 = ni + norms2[static_cast<size_t>(v)] -
                                   2.0f * dot_f32_unrolled(xi, xv, d);
                        if (d2 < 0.0f) {
                            d2 = 0.0f;
                        }
                        if (d2 < max_val) {
                            bd[max_pos] = d2;
                            bi[max_pos] = v;
                            bn[max_pos] = 1;
                            upd += 1;
                            max_pos = 0;
                            max_val = bd[0];
                            for (int32_t t = 1; t < k_eff; ++t) {
                                if (bd[t] > max_val) {
                                    max_val = bd[t];
                                    max_pos = t;
                                }
                            }
                        }
                    }
                }
                total_updates += upd;
            }
        }
        cur_idx.swap(next_idx);
        cur_d2.swap(next_d2);
        cur_new.swap(next_new);
        if (static_cast<double>(total_updates) <
            0.002 * static_cast<double>(n) * static_cast<double>(k_eff)) {
            break;
        }
    }

#pragma omp parallel for schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const int64_t *ci = cur_idx.data() + i * k_eff;
        const float *cd = cur_d2.data() + i * k_eff;
        int64_t *oi = out_idx + i * k_eff;
        float *od = out_dist + i * k_eff;
        int32_t ord[128];
        std::vector<int32_t> ord_vec;
        int32_t *op = ord;
        if (k_eff > 128) {
            ord_vec.resize(static_cast<size_t>(k_eff));
            op = ord_vec.data();
        }
        for (int32_t t = 0; t < k_eff; ++t) {
            op[t] = t;
        }
        std::sort(op, op + k_eff, [&](int32_t a, int32_t b) { return cd[a] < cd[b]; });
        for (int32_t t = 0; t < k_eff; ++t) {
            const int32_t src = op[t];
            oi[t] = ci[src];
            od[t] = std::sqrt(std::max(cd[src], 0.0f));
        }
    }
}

double realm_p_entropy(int64_t n, int64_t k_macro, const double *P) {
    const int64_t nk = n * k_macro;
    double acc = 0.0;
#pragma omp parallel for reduction(+ : acc) schedule(static) if (nk >= 20000)
    for (int64_t idx = 0; idx < nk; ++idx) {
        const double pc = std::max(P[idx], 1e-12);
        acc += pc * std::log(pc);
    }
    return acc;
}

int32_t realm_count_positive_components(int64_t n, const int64_t *indptr, const int64_t *indices,
                                        const double *data) {
    if (n <= 0) {
        return 0;
    }
    std::vector<int64_t> parent(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        parent[static_cast<size_t>(i)] = i;
    }
    auto find_root = [&](int64_t x) {
        int64_t r = x;
        while (parent[static_cast<size_t>(r)] != r) {
            r = parent[static_cast<size_t>(r)];
        }
        while (parent[static_cast<size_t>(x)] != r) {
            const int64_t nxt = parent[static_cast<size_t>(x)];
            parent[static_cast<size_t>(x)] = r;
            x = nxt;
        }
        return r;
    };
    int64_t comps = n;
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
            if (data[k] <= 0.0) {
                continue;
            }
            const int64_t j = indices[k];
            if (j <= i || j >= n) {
                continue;
            }
            const int64_t ri = find_root(i);
            const int64_t rj = find_root(j);
            if (ri != rj) {
                parent[static_cast<size_t>(rj)] = ri;
                comps -= 1;
            }
        }
    }
    return static_cast<int32_t>(comps);
}

int64_t realm_knn_to_undirected_edges(int64_t n, int32_t k_eff, const int64_t *idx_nbr,
                                      const double *d_nbr, double sigma, int64_t *out_edges,
                                      double *out_weights) {
    const double inv_sig2 = 1.0 / std::max(sigma * sigma, 1e-24);
    std::vector<int64_t> row_cnt(static_cast<size_t>(n), 0);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t *idxi = idx_nbr + i * k_eff;
        for (int32_t t = 0; t < k_eff; ++t) {
            const int64_t j = idxi[t];
            if (j == i || j < 0 || j >= n) {
                continue;
            }
            const int64_t u = (i < j) ? i : j;
            row_cnt[static_cast<size_t>(u)] += 1;
        }
    }
    std::vector<int64_t> offsets(static_cast<size_t>(n) + 1, 0);
    for (int64_t i = 0; i < n; ++i) {
        offsets[static_cast<size_t>(i + 1)] =
            offsets[static_cast<size_t>(i)] + row_cnt[static_cast<size_t>(i)];
    }
    const int64_t total_raw = offsets[static_cast<size_t>(n)];
    std::vector<int64_t> bucket_v(static_cast<size_t>(total_raw));
    std::vector<double> bucket_w(static_cast<size_t>(total_raw));
    std::vector<int64_t> cursor(offsets.begin(), offsets.begin() + static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const int64_t *idxi = idx_nbr + i * k_eff;
        const double *di = d_nbr + i * k_eff;
        for (int32_t t = 0; t < k_eff; ++t) {
            const int64_t j = idxi[t];
            if (j == i || j < 0 || j >= n) {
                continue;
            }
            const double dval = di[t];
            const double w = std::max(std::exp(-(dval * dval) * inv_sig2), 1e-12);
            const int64_t u = (i < j) ? i : j;
            const int64_t v = (i < j) ? j : i;
            const int64_t pos = cursor[static_cast<size_t>(u)]++;
            bucket_v[static_cast<size_t>(pos)] = v;
            bucket_w[static_cast<size_t>(pos)] = w;
        }
    }
    std::vector<int64_t> uniq_cnt(static_cast<size_t>(n), 0);
#pragma omp parallel if (n >= 2000)
    {
        std::vector<std::pair<int64_t, double>> loc;
#pragma omp for schedule(static)
        for (int64_t u = 0; u < n; ++u) {
            const int64_t lo = offsets[static_cast<size_t>(u)];
            const int64_t hi = offsets[static_cast<size_t>(u + 1)];
            const int64_t deg = hi - lo;
            if (deg <= 0) {
                uniq_cnt[static_cast<size_t>(u)] = 0;
                continue;
            }
            loc.resize(static_cast<size_t>(deg));
            for (int64_t t = 0; t < deg; ++t) {
                loc[static_cast<size_t>(t)] = {bucket_v[static_cast<size_t>(lo + t)],
                                               bucket_w[static_cast<size_t>(lo + t)]};
            }
            std::sort(loc.begin(), loc.end(),
                      [](const std::pair<int64_t, double> &a, const std::pair<int64_t, double> &b) {
                          return a.first < b.first;
                      });
            int64_t wpos = lo;
            int64_t idx = 0;
            while (idx < deg) {
                const int64_t v = loc[static_cast<size_t>(idx)].first;
                double wsum = loc[static_cast<size_t>(idx)].second;
                int32_t cnt = 1;
                ++idx;
                while (idx < deg && loc[static_cast<size_t>(idx)].first == v) {
                    wsum += loc[static_cast<size_t>(idx)].second;
                    cnt += 1;
                    ++idx;
                }
                bucket_v[static_cast<size_t>(wpos)] = v;
                bucket_w[static_cast<size_t>(wpos)] = wsum / static_cast<double>(cnt);
                ++wpos;
            }
            uniq_cnt[static_cast<size_t>(u)] = wpos - lo;
        }
    }
    std::vector<int64_t> out_off(static_cast<size_t>(n) + 1, 0);
    for (int64_t u = 0; u < n; ++u) {
        out_off[static_cast<size_t>(u + 1)] =
            out_off[static_cast<size_t>(u)] + uniq_cnt[static_cast<size_t>(u)];
    }
    const int64_t m_total = out_off[static_cast<size_t>(n)];
#pragma omp parallel for schedule(static) if (n >= 2000)
    for (int64_t u = 0; u < n; ++u) {
        const int64_t src_lo = offsets[static_cast<size_t>(u)];
        const int64_t dst_lo = out_off[static_cast<size_t>(u)];
        const int64_t cnt = uniq_cnt[static_cast<size_t>(u)];
        for (int64_t t = 0; t < cnt; ++t) {
            const int64_t out_i = dst_lo + t;
            out_edges[2 * out_i] = u;
            out_edges[2 * out_i + 1] = bucket_v[static_cast<size_t>(src_lo + t)];
            out_weights[out_i] = bucket_w[static_cast<size_t>(src_lo + t)];
        }
    }
    return m_total;
}

void realm_crossview_edge_gate_csr(int64_t n, int64_t d_z, int64_t d_v, const int64_t *indptr,
                                   const int64_t *indices, const double *w0, const double *Z_deg,
                                   const double *F1, const double *F2, double lam, double eta_m,
                                   double delta0, double delta1, double B, double *g_node_out,
                                   double *g_edge_out, double *w_min_out, double *w_max_out) {
    const double inv_eta = 1.0 / std::max(eta_m, 1e-8);
    const double half_lam = 0.5 * lam;
    const double span = std::max(delta1 - delta0, 1e-8);

#pragma omp parallel if (n >= 2000)
    {
        std::vector<double> q0;
        std::vector<double> qs;
        std::vector<double> d1;
        std::vector<double> d2;
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const int64_t rs = indptr[i];
            const int64_t re = indptr[i + 1];
            const int64_t deg = re - rs;
            if (deg <= 1) {
                g_node_out[i] = 0.0;
                continue;
            }
            if (static_cast<int64_t>(q0.size()) < deg) {
                q0.resize(static_cast<size_t>(deg));
                qs.resize(static_cast<size_t>(deg));
                d1.resize(static_cast<size_t>(deg));
                d2.resize(static_cast<size_t>(deg));
            }
            const double *zi = Z_deg + i * d_z;
            const double *f1i = F1 + i * d_v;
            const double *f2i = F2 + i * d_v;
            double sum0 = 0.0;
            double rmax = -1e30;
            for (int64_t t = 0; t < deg; ++t) {
                const int64_t k = rs + t;
                const int64_t j = indices[k];
                const double wv = std::max(w0[k], 1e-12);
                q0[static_cast<size_t>(t)] = wv;
                sum0 += wv;

                const double *zj = Z_deg + j * d_z;
                double dz2 = 0.0;
                for (int64_t c = 0; c < d_z; ++c) {
                    const double df = zi[c] - zj[c];
                    dz2 += df * df;
                }
                const double lw = std::log(wv) - (half_lam * dz2) * inv_eta;
                qs[static_cast<size_t>(t)] = lw;
                if (lw > rmax) {
                    rmax = lw;
                }

                const double *f1j = F1 + j * d_v;
                const double *f2j = F2 + j * d_v;
                double v1 = 0.0;
                double v2 = 0.0;
                for (int64_t c = 0; c < d_v; ++c) {
                    const double a1 = f1i[c] - f1j[c];
                    const double a2 = f2i[c] - f2j[c];
                    v1 += a1 * a1;
                    v2 += a2 * a2;
                }
                d1[static_cast<size_t>(t)] = v1;
                d2[static_cast<size_t>(t)] = v2;
            }
            const double inv0 = 1.0 / std::max(sum0, 1e-12);
            double sums = 0.0;
            for (int64_t t = 0; t < deg; ++t) {
                q0[static_cast<size_t>(t)] *= inv0;
                const double ev =
                    std::exp(std::max(-40.0, std::min(0.0, qs[static_cast<size_t>(t)] - rmax)));
                qs[static_cast<size_t>(t)] = ev;
                sums += ev;
            }
            const double invs = 1.0 / std::max(sums, 1e-12);
            double m1 = 0.0, m2 = 0.0, p1 = 0.0, p2 = 0.0;
            for (int64_t t = 0; t < deg; ++t) {
                const double a0 = q0[static_cast<size_t>(t)];
                const double as = qs[static_cast<size_t>(t)] * invs;
                m1 += a0 * d1[static_cast<size_t>(t)];
                m2 += a0 * d2[static_cast<size_t>(t)];
                p1 += as * d1[static_cast<size_t>(t)];
                p2 += as * d2[static_cast<size_t>(t)];
            }
            const double u1 = (m1 - p1) / (m1 + 1e-12);
            const double u2 = (m2 - p2) / (m2 + 1e-12);
            const double ui = std::min(u1, u2);
            const double gi = std::max(0.0, std::min(1.0, (ui - delta0) / span));
            g_node_out[i] = gi;
        }
    }

#pragma omp parallel for schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const double gi = g_node_out[i];
        for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
            const int64_t j = indices[k];
            const double gij = std::sqrt(gi * g_node_out[j]);
            if (g_edge_out != nullptr) {
                g_edge_out[k] = gij;
            }
            if (w_min_out != nullptr && w_max_out != nullptr) {
                const double mult = std::exp(B * gij);
                w_min_out[k] = std::max(1e-8, w0[k] / mult);
                w_max_out[k] = w0[k] * mult;
            }
        }
    }
}

void realm_csr_col_stats_f32(int64_t n, int64_t g, const int64_t *indptr, const int64_t *indices,
                             const float *data, double *col_sum_out, double *sum_sq_out) {
    std::fill(col_sum_out, col_sum_out + g, 0.0);
    const int nt = realm_get_max_threads();
    std::vector<double> tl(static_cast<size_t>(nt) * static_cast<size_t>(g), 0.0);
    double sq_total = 0.0;
#pragma omp parallel reduction(+ : sq_total) if (n >= 1024)
    {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        double *loc = tl.data() + static_cast<size_t>(tid) * static_cast<size_t>(g);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            double s_row = 0.0;
            for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
                const double v = static_cast<double>(data[k]);
                loc[indices[k]] += v;
                s_row += v * v;
            }
            sq_total += s_row;
        }
    }
    for (int t = 0; t < nt; ++t) {
        const double *loc = tl.data() + static_cast<size_t>(t) * static_cast<size_t>(g);
        for (int64_t j = 0; j < g; ++j) {
            col_sum_out[j] += loc[j];
        }
    }
    *sum_sq_out = sq_total;
}

void realm_csr_spmm_centered_f32(int64_t n, int64_t g, int64_t d, const int64_t *indptr,
                                 const int64_t *indices, const float *data, const double *col_mean,
                                 double inv_rms, const double *W, double *out) {
    std::vector<double> shift(static_cast<size_t>(d), 0.0);
    for (int64_t j = 0; j < g; ++j) {
        const double mj = col_mean[j];
        if (mj == 0.0) {
            continue;
        }
        const double *wj = W + j * d;
        for (int64_t c = 0; c < d; ++c) {
            shift[static_cast<size_t>(c)] += mj * wj[c];
        }
    }
    if (d <= 64) {
#pragma omp parallel if (n >= 1024)
        {
            double acc[64];
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n; ++i) {
                for (int64_t c = 0; c < d; ++c) {
                    acc[c] = -shift[static_cast<size_t>(c)];
                }
                for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
                    const double v = static_cast<double>(data[k]);
                    const double *wj = W + indices[k] * d;
                    for (int64_t c = 0; c < d; ++c) {
                        acc[c] += v * wj[c];
                    }
                }
                double *oi = out + i * d;
                for (int64_t c = 0; c < d; ++c) {
                    oi[c] = inv_rms * acc[c];
                }
            }
        }
    } else {
#pragma omp parallel if (n >= 1024)
        {
            std::vector<double> acc(static_cast<size_t>(d), 0.0);
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n; ++i) {
                for (int64_t c = 0; c < d; ++c) {
                    acc[static_cast<size_t>(c)] = -shift[static_cast<size_t>(c)];
                }
                for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
                    const double v = static_cast<double>(data[k]);
                    const double *wj = W + indices[k] * d;
                    for (int64_t c = 0; c < d; ++c) {
                        acc[static_cast<size_t>(c)] += v * wj[c];
                    }
                }
                double *oi = out + i * d;
                for (int64_t c = 0; c < d; ++c) {
                    oi[c] = inv_rms * acc[static_cast<size_t>(c)];
                }
            }
        }
    }
}

void realm_csr_t_spmm_centered_f32(int64_t n, int64_t g, int64_t d, const int64_t *indptr,
                                   const int64_t *indices, const float *data,
                                   const double *col_mean, double inv_rms, const double *Z,
                                   double *out) {
    const int nt = realm_get_max_threads();
    const size_t gd = static_cast<size_t>(g) * static_cast<size_t>(d);
    std::vector<double> tl_out(static_cast<size_t>(nt) * gd, 0.0);
    std::vector<double> tl_zsum(static_cast<size_t>(nt) * static_cast<size_t>(d), 0.0);
#pragma omp parallel if (n >= 1024)
    {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        double *lout = tl_out.data() + static_cast<size_t>(tid) * gd;
        double *lz = tl_zsum.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const double *zi = Z + i * d;
            for (int64_t c = 0; c < d; ++c) {
                lz[c] += zi[c];
            }
            for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
                const double v = static_cast<double>(data[k]);
                double *oj = lout + indices[k] * d;
                for (int64_t c = 0; c < d; ++c) {
                    oj[c] += v * zi[c];
                }
            }
        }
    }
    std::vector<double> zsum(static_cast<size_t>(d), 0.0);
    for (int t = 0; t < nt; ++t) {
        const double *lz = tl_zsum.data() + static_cast<size_t>(t) * static_cast<size_t>(d);
        for (int64_t c = 0; c < d; ++c) {
            zsum[static_cast<size_t>(c)] += lz[c];
        }
    }
#pragma omp parallel for schedule(static) if (g >= 512)
    for (int64_t j = 0; j < g; ++j) {
        const double mj = col_mean[j];
        double *oj = out + j * d;
        for (int64_t c = 0; c < d; ++c) {
            double s = 0.0;
            for (int t = 0; t < nt; ++t) {
                s += tl_out[static_cast<size_t>(t) * gd +
                            static_cast<size_t>(j) * static_cast<size_t>(d) +
                            static_cast<size_t>(c)];
            }
            oj[c] = inv_rms * (s - mj * zsum[static_cast<size_t>(c)]);
        }
    }
}

static inline double eval_p_obj_and_grad_union(int64_t n, int64_t k_macro, const double *d2_mat,
                                               const double *P, const int64_t *u_indptr,
                                               const int64_t *u_indices, const double *wp_u,
                                               const double *deg_p, double gamma, double tau_p,
                                               bool has_pre_ent, double pre_ent_val,
                                               double *grad_out) {
    double total = 0.0;
    if (k_macro <= 64) {
#pragma omp parallel reduction(+ : total) if (n >= 2000)
        {
            double acc[64];
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n; ++i) {
                const double *pi = P + i * k_macro;
                const double *di = d2_mat + i * k_macro;
                double *gi = grad_out + i * k_macro;
                for (int64_t c = 0; c < k_macro; ++c) {
                    acc[c] = 0.0;
                }
                const int64_t rs = u_indptr[i];
                const int64_t re = u_indptr[i + 1];
                for (int64_t k = rs; k < re; ++k) {
                    const double w = wp_u[k];
                    const double *pj = P + u_indices[k] * k_macro;
                    for (int64_t c = 0; c < k_macro; ++c) {
                        acc[c] += w * pj[c];
                    }
                }
                const double dp = deg_p[i];
                double row_tot = 0.0;
                if (has_pre_ent) {
                    for (int64_t c = 0; c < k_macro; ++c) {
                        const double pv = pi[c];
                        const double gv = dp * pv - acc[c];
                        gi[c] = gv;
                        row_tot += gamma * pv * di[c] + 0.5 * pv * gv;
                    }
                } else {
                    for (int64_t c = 0; c < k_macro; ++c) {
                        const double pv = pi[c];
                        const double gv = dp * pv - acc[c];
                        gi[c] = gv;
                        const double pc = std::max(pv, 1e-12);
                        row_tot += gamma * pv * di[c] + tau_p * pc * std::log(pc) + 0.5 * pv * gv;
                    }
                }
                total += row_tot;
            }
        }
    } else {
#pragma omp parallel reduction(+ : total) if (n >= 2000)
        {
            std::vector<double> acc(static_cast<size_t>(k_macro), 0.0);
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n; ++i) {
                const double *pi = P + i * k_macro;
                const double *di = d2_mat + i * k_macro;
                double *gi = grad_out + i * k_macro;
                std::fill(acc.begin(), acc.end(), 0.0);
                for (int64_t k = u_indptr[i]; k < u_indptr[i + 1]; ++k) {
                    const double w = wp_u[k];
                    const double *pj = P + u_indices[k] * k_macro;
                    for (int64_t c = 0; c < k_macro; ++c) {
                        acc[static_cast<size_t>(c)] += w * pj[c];
                    }
                }
                const double dp = deg_p[i];
                double row_tot = 0.0;
                if (has_pre_ent) {
                    for (int64_t c = 0; c < k_macro; ++c) {
                        const double pv = pi[c];
                        const double gv = dp * pv - acc[static_cast<size_t>(c)];
                        gi[c] = gv;
                        row_tot += gamma * pv * di[c] + 0.5 * pv * gv;
                    }
                } else {
                    for (int64_t c = 0; c < k_macro; ++c) {
                        const double pv = pi[c];
                        const double gv = dp * pv - acc[static_cast<size_t>(c)];
                        gi[c] = gv;
                        const double pc = std::max(pv, 1e-12);
                        row_tot += gamma * pv * di[c] + tau_p * pc * std::log(pc) + 0.5 * pv * gv;
                    }
                }
                total += row_tot;
            }
        }
    }
    return has_pre_ent ? (total + tau_p * pre_ent_val) : total;
}

double realm_macro_p_update_coupled_union(int64_t n, int64_t k_macro, const double *d2_mat,
                                          const double *P_init, const int64_t *u_indptr,
                                          const int64_t *u_indices, const int64_t *u_to_e,
                                          const double *we, const int64_t *u_to_s, const double *ws,
                                          double omega, double gamma, double tau_p, double b_e,
                                          double b_s, int32_t n_inner_steps, double *P_out,
                                          double *out_f_init) {
    const size_t nk = static_cast<size_t>(n) * static_cast<size_t>(k_macro);
    const double inv_tau = 1.0 / std::max(tau_p, 1e-10);
    const double ce = (b_e > 0.0 && we != nullptr) ? (2.0 * (1.0 - omega) * b_e) : 0.0;
    const double cs = (omega > 0.0 && b_s > 0.0 && ws != nullptr && u_to_s != nullptr)
                          ? (2.0 * omega * b_s)
                          : 0.0;
    const bool use_graph = (n_inner_steps > 0 && (ce > 0.0 || cs > 0.0));

    if (!use_graph) {
        realm_macro_p_update_coupled_ext(n, k_macro, d2_mat, P_init, nullptr, nullptr, nullptr,
                                         nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                         omega, gamma, tau_p, 0.0, 0.0, 0, P_out);
        if (out_f_init != nullptr)
            *out_f_init = 0.0;
        return 0.0;
    }

    const int64_t nnz_u = u_indptr[n];
    std::vector<double> wp_u(static_cast<size_t>(nnz_u), 0.0);
    std::vector<double> deg_p(static_cast<size_t>(n), 0.0);
#pragma omp parallel for schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        double ds = 0.0;
        for (int64_t k = u_indptr[i]; k < u_indptr[i + 1]; ++k) {
            double w = 0.0;
            const int64_t pe = u_to_e[k];
            if (pe >= 0 && ce > 0.0) {
                w += ce * we[pe];
            }
            if (cs > 0.0) {
                const int64_t ps = u_to_s[k];
                if (ps >= 0) {
                    w += cs * ws[ps];
                }
            }
            wp_u[static_cast<size_t>(k)] = w;
            ds += w;
        }
        deg_p[static_cast<size_t>(i)] = ds;
    }

    std::vector<double> P_cur(nk, 0.0);
    if (P_init != nullptr) {
        std::copy(P_init, P_init + nk, P_cur.begin());
    } else {
        const double uni = 1.0 / static_cast<double>(std::max<int64_t>(1, k_macro));
        std::fill(P_cur.begin(), P_cur.end(), uni);
    }
    std::vector<double> P_try(nk, 0.0);
    std::vector<double> grad_cur(nk, 0.0);
    std::vector<double> grad_try(nk, 0.0);

    double f_cur = eval_p_obj_and_grad_union(n, k_macro, d2_mat, P_cur.data(), u_indptr, u_indices,
                                             wp_u.data(), deg_p.data(), gamma, tau_p, false, 0.0,
                                             grad_cur.data());
    if (out_f_init != nullptr) {
        *out_f_init = f_cur;
    }
    constexpr double LOG_1E_12 = -27.631021115928547;

    for (int32_t step = 0; step < n_inner_steps; ++step) {
        double alpha = 1.0;
        bool accepted = false;
        for (int bt = 0; bt < 6; ++bt) {
            const double om = 1.0 - alpha;
            double ent_try = 0.0;
            if (k_macro <= 64) {
#pragma omp parallel reduction(+ : ent_try) if (n >= 2000)
                {
                    double xs[64];
#pragma omp for schedule(static)
                    for (int64_t i = 0; i < n; ++i) {
                        const double *di = d2_mat + i * k_macro;
                        const double *pi = P_cur.data() + i * k_macro;
                        const double *gi = grad_cur.data() + i * k_macro;
                        double *pt = P_try.data() + i * k_macro;
                        double max_l = -1e300;
                        for (int64_t c = 0; c < k_macro; ++c) {
                            const double tgt = -(gamma * di[c] + gi[c]) * inv_tau;
                            const double lg =
                                (bt == 0) ? tgt
                                          : (om * std::log(std::max(pi[c], 1e-12)) + alpha * tgt);
                            pt[c] = lg;
                            if (lg > max_l)
                                max_l = lg;
                        }
                        double s = 0.0;
                        for (int64_t c = 0; c < k_macro; ++c) {
                            const double x = std::max(-50.0, pt[c] - max_l);
                            xs[c] = x;
                            const double ev = std::exp(x);
                            pt[c] = ev;
                            s += ev;
                        }
                        const double s_safe = s + 1e-12;
                        const double inv_s = 1.0 / s_safe;
                        const double log_s = std::log(s_safe);
                        double ent_i = 0.0;
                        for (int64_t c = 0; c < k_macro; ++c) {
                            const double pv = pt[c] * inv_s;
                            pt[c] = pv;
                            if (pv > 1e-12) {
                                ent_i += pv * (xs[c] - log_s);
                            } else {
                                ent_i += 1e-12 * LOG_1E_12;
                            }
                        }
                        ent_try += ent_i;
                    }
                }
            } else {
#pragma omp parallel reduction(+ : ent_try) if (n >= 2000)
                {
                    std::vector<double> xs(static_cast<size_t>(k_macro));
#pragma omp for schedule(static)
                    for (int64_t i = 0; i < n; ++i) {
                        const double *di = d2_mat + i * k_macro;
                        const double *pi = P_cur.data() + i * k_macro;
                        const double *gi = grad_cur.data() + i * k_macro;
                        double *pt = P_try.data() + i * k_macro;
                        double max_l = -1e300;
                        for (int64_t c = 0; c < k_macro; ++c) {
                            const double tgt = -(gamma * di[c] + gi[c]) * inv_tau;
                            const double lg =
                                (bt == 0) ? tgt
                                          : (om * std::log(std::max(pi[c], 1e-12)) + alpha * tgt);
                            pt[c] = lg;
                            if (lg > max_l)
                                max_l = lg;
                        }
                        double s = 0.0;
                        for (int64_t c = 0; c < k_macro; ++c) {
                            const double x = std::max(-50.0, pt[c] - max_l);
                            xs[static_cast<size_t>(c)] = x;
                            const double ev = std::exp(x);
                            pt[c] = ev;
                            s += ev;
                        }
                        const double s_safe = s + 1e-12;
                        const double inv_s = 1.0 / s_safe;
                        const double log_s = std::log(s_safe);
                        double ent_i = 0.0;
                        for (int64_t c = 0; c < k_macro; ++c) {
                            const double pv = pt[c] * inv_s;
                            pt[c] = pv;
                            if (pv > 1e-12) {
                                ent_i += pv * (xs[static_cast<size_t>(c)] - log_s);
                            } else {
                                ent_i += 1e-12 * LOG_1E_12;
                            }
                        }
                        ent_try += ent_i;
                    }
                }
            }
            const double f_try = eval_p_obj_and_grad_union(
                n, k_macro, d2_mat, P_try.data(), u_indptr, u_indices, wp_u.data(), deg_p.data(),
                gamma, tau_p, true, ent_try, grad_try.data());
            if (std::isfinite(f_try) && f_try <= f_cur + 1e-10) {
                P_cur.swap(P_try);
                grad_cur.swap(grad_try);
                f_cur = f_try;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            break;
        }
    }
    std::copy(P_cur.begin(), P_cur.end(), P_out);
    return f_cur;
}

#include "realm_kernels.h"
}
