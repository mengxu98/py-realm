#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
constexpr int max_blocks = 8;

int reduction_blocks(bool parallel, size_t elements = 1) {
    constexpr size_t budget = 64 * 1024 * 1024 / sizeof(double);
    if (!parallel) return 1;
    const size_t capacity = budget / std::max<size_t>(1, elements);
    return static_cast<int>(std::clamp<size_t>(capacity, 1, max_blocks));
}

template <class F>
void for_blocks(int64_t n, int blocks, const F &work) {
#pragma omp parallel for schedule(static) if (blocks > 1)
    for (int block = 0; block < blocks; ++block) {
        const int64_t width = n / blocks;
        const int64_t extra = n % blocks;
        const int64_t first = block * width + std::min<int64_t>(block, extra);
        work(block, first, first + width + (block < extra));
    }
}

template <class F>
double block_sum(int64_t n, int blocks, const F &work) {
    double sums[max_blocks] = {};
    for_blocks(n, blocks, [&](int block, int64_t first, int64_t last) {
        sums[block] = work(block, first, last);
    });
    double sum = 0.0;
    for (int block = 0; block < blocks; ++block) sum += sums[block];
    return sum;
}
}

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
    const int blocks = reduction_blocks(n >= 1024, g);
    std::vector<double> tl(static_cast<size_t>(blocks) * static_cast<size_t>(g), 0.0);
    for_blocks(n, blocks, [&](int block, int64_t first, int64_t last) {
        double *loc = tl.data() + static_cast<size_t>(block) * static_cast<size_t>(g);
        for (int64_t i = first; i < last; ++i) {
            const float *row = X + i * g;
            for (int64_t j = 0; j < g; ++j) {
                loc[j] += static_cast<double>(row[j]);
            }
        }
    });
    for (int t = 0; t < blocks; ++t) {
        const double *loc = tl.data() + static_cast<size_t>(t) * static_cast<size_t>(g);
        for (int64_t j = 0; j < g; ++j) {
            col_sum_out[j] += loc[j];
        }
    }
}

double realm_f32_center_norm2(int64_t n, int64_t g, float *X, const float *col_mean) {
    const double sq_sum = block_sum(n, reduction_blocks(n >= 1024), [&](int, int64_t first, int64_t last) {
        double partial = 0.0;
        for (int64_t i = first; i < last; ++i) {
            float *row = X + i * g;
            double acc = 0.0;
            for (int64_t j = 0; j < g; ++j) {
                const float v = row[j] - col_mean[j];
                row[j] = v;
                const double vd = static_cast<double>(v);
                acc += vd * vd;
            }
            partial += acc;
        }
        return partial;
    });
    return sq_sum;
}

double realm_f32_scale_norm2(int64_t n, int64_t g, float *X, float scale) {
    const double sq_sum = block_sum(n, reduction_blocks(n >= 1024), [&](int, int64_t first, int64_t last) {
        double partial = 0.0;
        for (int64_t i = first; i < last; ++i) {
            float *row = X + i * g;
            double acc = 0.0;
            for (int64_t j = 0; j < g; ++j) {
                const float v = row[j] * scale;
                row[j] = v;
                const double vd = static_cast<double>(v);
                acc += vd * vd;
            }
            partial += acc;
        }
        return partial;
    });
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

    const int blocks = reduction_blocks(n >= 2000);
    std::vector<double> tl_b(static_cast<size_t>(blocks) * static_cast<size_t>(d), 0.0);
    std::vector<double> tl_r(static_cast<size_t>(blocks) * static_cast<size_t>(d), 0.0);
    std::vector<double> tl_rz(static_cast<size_t>(blocks) * static_cast<size_t>(d), 0.0);

    for_blocks(n, blocks, [&](int block, int64_t first, int64_t last) {
        double *lb = tl_b.data() + static_cast<size_t>(block) * static_cast<size_t>(d);
        double *lr = tl_r.data() + static_cast<size_t>(block) * static_cast<size_t>(d);
        double *lrz = tl_rz.data() + static_cast<size_t>(block) * static_cast<size_t>(d);
        for (int64_t i = first; i < last; ++i) {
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
    });

    int64_t active_count = 0;
    std::vector<double> tol2(static_cast<size_t>(d), 0.0);
    for (int64_t c = 0; c < d; ++c) {
        double bn = 0.0;
        double rn = 0.0;
        double rzv = 0.0;
        for (int t = 0; t < blocks; ++t) {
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

    std::vector<double> tl_pq(static_cast<size_t>(blocks) * static_cast<size_t>(d), 0.0);
    std::vector<double> alpha(static_cast<size_t>(d), 0.0);
    std::vector<double> beta(static_cast<size_t>(d), 0.0);

    for (int32_t it = 0; it < maxiter && active_count > 0; ++it) {
        std::fill(tl_pq.begin(), tl_pq.end(), 0.0);
        if (!use_biharm && d == 20 && (active_count == 20 || active_count >= 8)) {
            const double base_diag_h = diag_coeff - gamma;
            for_blocks(n, blocks, [&](int block, int64_t first, int64_t last) {
                double *lpq = tl_pq.data() + static_cast<size_t>(block) * 20;
                double acc[20];
                for (int64_t i = first; i < last; ++i) {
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
            });
        } else if (!use_biharm && active_count == d && d <= 64) {
            const double base_diag_h = diag_coeff - gamma;
            for_blocks(n, blocks, [&](int block, int64_t first, int64_t last) {
                double *lpq = tl_pq.data() + static_cast<size_t>(block) * static_cast<size_t>(d);
                double acc[64];
                for (int64_t i = first; i < last; ++i) {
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
            });
        } else if (!use_biharm && active_count <= 64) {
            const double base_diag_h = diag_coeff - gamma;
            const int64_t *acols = active_cols.data();
            for_blocks(n, blocks, [&](int block, int64_t first, int64_t last) {
                double *lpq = tl_pq.data() + static_cast<size_t>(block) * static_cast<size_t>(d);
                double acc[64];
                for (int64_t i = first; i < last; ++i) {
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
            });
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
            for_blocks(n, blocks, [&](int block, int64_t first, int64_t last) {
                double *lpq = tl_pq.data() + static_cast<size_t>(block) * static_cast<size_t>(d);
                for (int64_t i = first; i < last; ++i) {
                    const int64_t base = i * d;
                    for (int64_t a = 0; a < active_count; ++a) {
                        const int64_t c = active_cols[static_cast<size_t>(a)];
                        lpq[c] += P[base + c] * Q[base + c];
                    }
                }
            });
        }

        for (int64_t a = 0; a < active_count; ++a) {
            const int64_t c = active_cols[static_cast<size_t>(a)];
            double pq = 0.0;
            for (int t = 0; t < blocks; ++t) {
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
            for_blocks(n, blocks, [&](int block, int64_t first, int64_t last) {
                double *lr = tl_r.data() + static_cast<size_t>(block) * static_cast<size_t>(d);
                double *lrz = tl_rz.data() + static_cast<size_t>(block) * static_cast<size_t>(d);
                for (int64_t i = first; i < last; ++i) {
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
            });
        } else {
            for_blocks(n, blocks, [&](int block, int64_t first, int64_t last) {
                double *lr = tl_r.data() + static_cast<size_t>(block) * static_cast<size_t>(d);
                double *lrz = tl_rz.data() + static_cast<size_t>(block) * static_cast<size_t>(d);
                for (int64_t i = first; i < last; ++i) {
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
            });
        }

        active_cols.clear();
        for (int64_t c = 0; c < d; ++c) {
            if (!active[static_cast<size_t>(c)]) {
                beta[static_cast<size_t>(c)] = 0.0;
                continue;
            }
            double rn = 0.0;
            double rz_new = 0.0;
            for (int t = 0; t < blocks; ++t) {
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
    for_blocks(n, blocks, [&](int block, int64_t first, int64_t last) {
        double *lr = tl_r.data() + static_cast<size_t>(block) * static_cast<size_t>(d);
        for (int64_t i = first; i < last; ++i) {
            const int64_t base = i * d;
            for (int64_t c = 0; c < d; ++c) {
                const double diff = Q[base + c] - B[base + c];
                lr[c] += diff * diff;
            }
        }
    });

    double max_rel = 0.0;
    int32_t tot_it = 0;
    bool all_finite = true;
    for (int64_t c = 0; c < d; ++c) {
        double rn = 0.0;
        for (int t = 0; t < blocks; ++t) {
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

void realm_blend_weights_csr(int64_t nnz, const double *w_cur, const double *w_cand, double alpha,
                             double *w_out) {
    const double om = 1.0 - alpha;
#pragma omp parallel for schedule(static) if (nnz >= 20000)
    for (int64_t k = 0; k < nnz; ++k) {
        w_out[k] = std::max(om * w_cur[k] + alpha * w_cand[k], 1e-8);
    }
}

struct EdgeKL {
    double expression, spatial;
};

static EdgeKL edge_kl(int64_t n, const int64_t *e_indptr, const double *we, const double *we0,
                      const int64_t *s_indptr, const int64_t *s_indices, const double *ws,
                      const double *ws0, double omega, const double *node_temp_s) {
    const int64_t nnz_e = e_indptr[n];
    const double kl_e = block_sum(nnz_e, reduction_blocks(nnz_e >= 20000), [&](int, int64_t first, int64_t last) {
        double partial = 0.0;
        for (int64_t k = first; k < last; ++k) {
            const double w = std::max(we[k], 1e-12);
            const double w0 = std::max(we0[k], 1e-12);
            partial += w * std::log(w / w0) - w + w0;
        }
        return partial;
    });

    double kl_s = 0.0;
    if (ws != nullptr && ws0 != nullptr && s_indptr != nullptr && omega > 0.0) {
        if (node_temp_s != nullptr && s_indices != nullptr) {
            kl_s += block_sum(n, reduction_blocks(n >= 2000), [&](int, int64_t first, int64_t last) {
                double partial = 0.0;
                for (int64_t i = first; i < last; ++i) {
                    const double ti = node_temp_s[i];
                    for (int64_t k = s_indptr[i]; k < s_indptr[i + 1]; ++k) {
                        const double w = std::max(ws[k], 1e-12);
                        const double w0 = std::max(ws0[k], 1e-12);
                        partial +=
                            0.5 * (ti + node_temp_s[s_indices[k]]) * (w * std::log(w / w0) - w + w0);
                    }
                }
                return partial;
            });
        } else {
            const int64_t nnz_s = s_indptr[n];
            kl_s += block_sum(nnz_s, reduction_blocks(nnz_s >= 20000), [&](int, int64_t first, int64_t last) {
                double partial = 0.0;
                for (int64_t k = first; k < last; ++k) {
                    const double w = std::max(ws[k], 1e-12);
                    const double w0 = std::max(ws0[k], 1e-12);
                    partial += w * std::log(w / w0) - w + w0;
                }
                return partial;
            });
        }
    }

    return {kl_e, kl_s};
}

static double edge_energy_with_kl(int64_t n, int64_t d, int64_t k_macro, const int64_t *u_indptr,
                                 const int64_t *u_indices, const double *wu,
                                 const int64_t *e_indptr, const int64_t *e_indices,
                                 const double *we, const int64_t *s_indptr,
                                 const int64_t *s_indices, const double *ws,
                                 const double *Z, const double *P_macro, double omega, double lam,
                                 double eta_e, double eta_s, double b_e, double b_s,
                                 const double *edge_b_scale_e, const double *edge_b_scale_s,
                                 double kl_e, double kl_s) {
    std::vector<double> inv_sqrt_deg(static_cast<size_t>(n), 0.0);
#pragma omp parallel for schedule(static) if (n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        double deg = 0.0;
        for (int64_t k = u_indptr[i]; k < u_indptr[i + 1]; ++k) {
            deg += wu[k];
        }
        inv_sqrt_deg[static_cast<size_t>(i)] = (deg > 1e-12) ? (1.0 / std::sqrt(deg)) : 0.0;
    }

    const double sm_sum = block_sum(n, reduction_blocks(n >= 2000), [&](int, int64_t first, int64_t last) {
        double partial = 0.0;
        for (int64_t i = first; i < last; ++i) {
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
            partial += (zi2 - cross);
        }
        return partial;
    });

    double pc = 0.0;
    if (P_macro != nullptr && k_macro > 0 && (b_e > 0.0 || b_s > 0.0)) {
        if (b_e > 0.0) {
            const double p_e = block_sum(n, reduction_blocks(n >= 2000), [&](int, int64_t first, int64_t last) {
                double partial = 0.0;
                for (int64_t i = first; i < last; ++i) {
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
                        partial += (we[k] * sc) * dp2;
                    }
                }
                return partial;
            });
            pc += (1.0 - omega) * b_e * 0.5 * p_e;
        }
        if (ws != nullptr && s_indptr != nullptr && s_indices != nullptr && b_s > 0.0 &&
            omega > 0.0) {
            const double p_s = block_sum(n, reduction_blocks(n >= 2000), [&](int, int64_t first, int64_t last) {
                double partial = 0.0;
                for (int64_t i = first; i < last; ++i) {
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
                        partial += (ws[k] * sc) * dp2;
                    }
                }
                return partial;
            });
            pc += omega * b_s * 0.5 * p_s;
        }
    }

    return lam * sm_sum + (1.0 - omega) * eta_e * kl_e + omega * eta_s * kl_s + pc;
}

static inline double eval_macro_smoothness_scaled(int64_t n, int64_t k_macro, const int64_t *indptr,
                                                  const int64_t *indices, const double *w,
                                                  const double *edge_scale, const double *P_macro) {
    const double acc = block_sum(n, reduction_blocks(n >= 2000), [&](int, int64_t first, int64_t last) {
        double partial = 0.0;
        for (int64_t i = first; i < last; ++i) {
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
                partial += (w[k] * sc) * dp2;
            }
        }
        return partial;
    });
    return 0.5 * acc;
}

double realm_macro_p_obj_from_d2_ext(int64_t n, int64_t k_macro, const double *d2_mat,
                                     const double *P, const double *rho_node,
                                     const int64_t *e_indptr, const int64_t *e_indices,
                                     const double *we, const double *edge_b_scale_e,
                                     const int64_t *s_indptr, const int64_t *s_indices,
                                     const double *ws, const double *edge_b_scale_s, double omega,
                                     double gamma, double tau_p, double b_e, double b_s) {
    double base = block_sum(n, reduction_blocks(n >= 2000), [&](int, int64_t first, int64_t last) {
        double partial = 0.0;
        for (int64_t i = first; i < last; ++i) {
            const double *pi = P + i * k_macro;
            const double *di = d2_mat + i * k_macro;
            const double ri = (rho_node != nullptr) ? rho_node[i] : 1.0;
            const double gi_eff = gamma * ri;
            double acc = 0.0;
            for (int64_t c = 0; c < k_macro; ++c) {
                const double pc = std::max(pi[c], 1e-12);
                acc += gi_eff * pi[c] * di[c] + tau_p * pc * std::log(pc);
            }
            partial += acc;
        }
        return partial;
    });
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

static inline double eval_p_obj_and_grad(int64_t n, int64_t k_macro, const double *d2_mat,
                                         const double *P, const double *rho_node,
                                         const int64_t *e_indptr, const int64_t *e_indices,
                                         const double *we, const double *edge_b_scale_e,
                                         const int64_t *s_indptr, const int64_t *s_indices,
                                         const double *ws, const double *edge_b_scale_s, double ce,
                                         double cs, double gamma, double tau_p, double *grad_out) {
    const double total = block_sum(n, reduction_blocks(n >= 2000), [&](int, int64_t first, int64_t last) {
        double partial = 0.0;
        for (int64_t i = first; i < last; ++i) {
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
#pragma omp simd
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
#pragma omp simd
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
            partial += acc;
        }
        return partial;
    });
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

double realm_p_entropy(int64_t n, int64_t k_macro, const double *P) {
    const int64_t nk = n * k_macro;
    const double acc = block_sum(nk, reduction_blocks(nk >= 20000), [&](int, int64_t first, int64_t last) {
        double partial = 0.0;
        for (int64_t idx = first; idx < last; ++idx) {
            const double pc = std::max(P[idx], 1e-12);
            partial += pc * std::log(pc);
        }
        return partial;
    });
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

void realm_csr_col_stats_f32(int64_t n, int64_t g, const int64_t *indptr, const int64_t *indices,
                             const float *data, double *col_sum_out, double *sum_sq_out) {
    std::fill(col_sum_out, col_sum_out + g, 0.0);
    const int blocks = reduction_blocks(n >= 1024, g);
    std::vector<double> tl(static_cast<size_t>(blocks) * static_cast<size_t>(g), 0.0);
    const double sq_total = block_sum(n, blocks, [&](int block, int64_t first, int64_t last) {
        double partial = 0.0;
        double *loc = tl.data() + static_cast<size_t>(block) * static_cast<size_t>(g);
        for (int64_t i = first; i < last; ++i) {
            double s_row = 0.0;
            for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
                const double v = static_cast<double>(data[k]);
                loc[indices[k]] += v;
                s_row += v * v;
            }
            partial += s_row;
        }
        return partial;
    });
    for (int t = 0; t < blocks; ++t) {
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
    const int blocks = reduction_blocks(n >= 1024, static_cast<size_t>(g) * d);
    const size_t gd = static_cast<size_t>(g) * static_cast<size_t>(d);
    std::vector<double> tl_out(static_cast<size_t>(blocks) * gd, 0.0);
    std::vector<double> tl_zsum(static_cast<size_t>(blocks) * static_cast<size_t>(d), 0.0);
    for_blocks(n, blocks, [&](int block, int64_t first, int64_t last) {
        double *lout = tl_out.data() + static_cast<size_t>(block) * gd;
        double *lz = tl_zsum.data() + static_cast<size_t>(block) * static_cast<size_t>(d);
        for (int64_t i = first; i < last; ++i) {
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
    });
    std::vector<double> zsum(static_cast<size_t>(d), 0.0);
    for (int t = 0; t < blocks; ++t) {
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
            for (int t = 0; t < blocks; ++t) {
                s += tl_out[static_cast<size_t>(t) * gd +
                            static_cast<size_t>(j) * static_cast<size_t>(d) +
                            static_cast<size_t>(c)];
            }
            oj[c] = inv_rms * (s - mj * zsum[static_cast<size_t>(c)]);
        }
    }
}

#include "realm_kernels.h"
}

#include "realm_fit.h"
