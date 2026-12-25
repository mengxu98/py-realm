// ===== REALM C++17 Kernels =====
// 1. realm_block_pcg_csr_f32: Mixed-precision PCG (int32 indices + float32 SpMV, float64 dot products)
// 2. realm_fast_louvain_csr: Zero-copy level-0 multi-level deterministic weighted Louvain
// 3. realm_macro_stats_csr_v3: Row-parallel OpenMP macro mean + covariance
// 4. realm_nndescent_knn_v3: RP-tree seeded NN-Descent with hoisted stamp

int realm_block_pcg_csr_f32(
    int64_t n,
    int64_t d,
    const int64_t* indptr,
    const int32_t* indices32,
    const double* data_f64,
    double gamma,
    double lam,
    const double* B_f64,
    double* X_f64,
    double tol,
    int32_t maxiter,
    double* out_max_rel_res,
    int32_t* out_total_iters
) {
    if (d <= 0 || n <= 0) return -1;
    const int64_t nnz = indptr[n];
    std::vector<float> inv_sqrt_deg(static_cast<size_t>(n), 0.0f);
#pragma omp parallel for schedule(static) if(n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        double s = 0.0;
        for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) s += data_f64[k];
        inv_sqrt_deg[static_cast<size_t>(i)] = (s > 1e-12) ? static_cast<float>(1.0 / std::sqrt(s)) : 0.0f;
    }

    std::vector<float> w_norm(static_cast<size_t>(nnz), 0.0f);
    const float lam_f = static_cast<float>(lam);
#pragma omp parallel for schedule(static) if(n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const float si = lam_f * inv_sqrt_deg[static_cast<size_t>(i)];
        for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
            w_norm[static_cast<size_t>(k)] = si * static_cast<float>(data_f64[k]) * inv_sqrt_deg[static_cast<size_t>(indices32[k])];
        }
    }

    const float dc = static_cast<float>(1.0 + gamma + lam);
    const float inv_diag = 1.0f / std::max(dc, 1e-8f);
    const size_t nd = static_cast<size_t>(n) * static_cast<size_t>(d);

    std::vector<float> Xf(nd), Rf(nd), Pf(nd), Qf(nd);
#pragma omp parallel for schedule(static) if(n >= 2000)
    for (size_t idx = 0; idx < nd; ++idx) Xf[idx] = static_cast<float>(X_f64[idx]);

    // Initial Q = H X
    if (d == 20) {
#pragma omp parallel for schedule(static) if(n >= 2000)
        for (int64_t i = 0; i < n; ++i) {
            float acc[20] = {0};
            const int64_t rs = indptr[i], re = indptr[i + 1];
            for (int64_t k = rs; k < re; ++k) {
                const float w = w_norm[static_cast<size_t>(k)];
                const float* xj = Xf.data() + static_cast<size_t>(indices32[k]) * 20;
                for (int c = 0; c < 20; ++c) acc[c] += w * xj[c];
            }
            const float* xi = Xf.data() + static_cast<size_t>(i) * 20;
            float* qi = Qf.data() + static_cast<size_t>(i) * 20;
            for (int c = 0; c < 20; ++c) qi[c] = dc * xi[c] - acc[c];
        }
    } else {
#pragma omp parallel for schedule(static) if(n >= 2000)
        for (int64_t i = 0; i < n; ++i) {
            float* qi = Qf.data() + static_cast<size_t>(i) * static_cast<size_t>(d);
            const float* xi = Xf.data() + static_cast<size_t>(i) * static_cast<size_t>(d);
            for (int64_t c = 0; c < d; ++c) qi[c] = dc * xi[c];
            for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
                const float w = w_norm[static_cast<size_t>(k)];
                const float* xj = Xf.data() + static_cast<size_t>(indices32[k]) * static_cast<size_t>(d);
                for (int64_t c = 0; c < d; ++c) qi[c] -= w * xj[c];
            }
        }
    }

    const int n_threads = (n >= 2000) ? realm_get_max_threads() : 1;
    std::vector<double> tl_b(static_cast<size_t>(n_threads) * static_cast<size_t>(d), 0.0);
    std::vector<double> tl_r(static_cast<size_t>(n_threads) * static_cast<size_t>(d), 0.0);
    std::vector<double> tl_rz(static_cast<size_t>(n_threads) * static_cast<size_t>(d), 0.0);

#pragma omp parallel if(n >= 2000)
    {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        double* lb = tl_b.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
        double* lr = tl_r.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
        double* lrz = tl_rz.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const size_t base = static_cast<size_t>(i) * static_cast<size_t>(d);
            for (int64_t c = 0; c < d; ++c) {
                const double bv = B_f64[base + static_cast<size_t>(c)];
                const float rv = static_cast<float>(bv) - Qf[base + static_cast<size_t>(c)];
                const float zv = inv_diag * rv;
                Rf[base + static_cast<size_t>(c)] = rv;
                Pf[base + static_cast<size_t>(c)] = zv;
                lb[c] += bv * bv;
                lr[c] += static_cast<double>(rv) * static_cast<double>(rv);
                lrz[c] += static_cast<double>(rv) * static_cast<double>(zv);
            }
        }
    }

    std::vector<uint8_t> active(static_cast<size_t>(d), 1);
    std::vector<double> b_norm2(static_cast<size_t>(d), 0.0);
    std::vector<double> tol2(static_cast<size_t>(d), 0.0);
    std::vector<double> rz_old(static_cast<size_t>(d), 0.0);
    std::vector<int32_t> col_iters(static_cast<size_t>(d), 0);
    int64_t active_count = 0;
    for (int64_t c = 0; c < d; ++c) {
        double bn = 0.0, rn = 0.0, rzv = 0.0;
        for (int t = 0; t < n_threads; ++t) {
            const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(d) + static_cast<size_t>(c);
            bn += tl_b[idx]; rn += tl_r[idx]; rzv += tl_rz[idx];
        }
        b_norm2[static_cast<size_t>(c)] = bn;
        const double denom = std::sqrt(bn) + 1e-12;
        tol2[static_cast<size_t>(c)] = (tol * denom) * (tol * denom);
        rz_old[static_cast<size_t>(c)] = rzv;
        if (rn <= tol2[static_cast<size_t>(c)]) active[static_cast<size_t>(c)] = 0;
        else active_count += 1;
    }

    std::vector<double> tl_pq(static_cast<size_t>(n_threads) * static_cast<size_t>(d), 0.0);
    std::vector<float> alpha_f(static_cast<size_t>(d), 0.0f);
    std::vector<float> beta_f(static_cast<size_t>(d), 0.0f);

    for (int32_t it = 0; it < maxiter && active_count > 0; ++it) {
        std::fill(tl_pq.begin(), tl_pq.end(), 0.0);
        if (d == 20) {
#pragma omp parallel if(n >= 2000)
            {
                const int tid =
#ifdef _OPENMP
                    omp_get_thread_num();
#else
                    0;
#endif
                double* lpq = tl_pq.data() + static_cast<size_t>(tid) * 20;
                float acc[20];
#pragma omp for schedule(static)
                for (int64_t i = 0; i < n; ++i) {
                    const int64_t rs = indptr[i], re = indptr[i + 1];
                    const float* pi = Pf.data() + static_cast<size_t>(i) * 20;
                    float* qi = Qf.data() + static_cast<size_t>(i) * 20;
                    for (int c = 0; c < 20; ++c) acc[c] = 0.0f;
                    for (int64_t k = rs; k < re; ++k) {
                        const float w = w_norm[static_cast<size_t>(k)];
                        const float* pj = Pf.data() + static_cast<size_t>(indices32[k]) * 20;
                        for (int c = 0; c < 20; ++c) acc[c] += w * pj[c];
                    }
                    for (int c = 0; c < 20; ++c) {
                        const float qv = dc * pi[c] - acc[c];
                        qi[c] = qv;
                        lpq[c] += static_cast<double>(pi[c]) * static_cast<double>(qv);
                    }
                }
            }
        } else {
#pragma omp parallel if(n >= 2000)
            {
                const int tid =
#ifdef _OPENMP
                    omp_get_thread_num();
#else
                    0;
#endif
                double* lpq = tl_pq.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
                std::vector<float> acc(static_cast<size_t>(d), 0.0f);
#pragma omp for schedule(static)
                for (int64_t i = 0; i < n; ++i) {
                    const float* pi = Pf.data() + static_cast<size_t>(i) * static_cast<size_t>(d);
                    float* qi = Qf.data() + static_cast<size_t>(i) * static_cast<size_t>(d);
                    std::fill(acc.begin(), acc.end(), 0.0f);
                    for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
                        const float w = w_norm[static_cast<size_t>(k)];
                        const float* pj = Pf.data() + static_cast<size_t>(indices32[k]) * static_cast<size_t>(d);
                        for (int64_t c = 0; c < d; ++c) acc[static_cast<size_t>(c)] += w * pj[c];
                    }
                    for (int64_t c = 0; c < d; ++c) {
                        const float qv = dc * pi[c] - acc[static_cast<size_t>(c)];
                        qi[c] = qv;
                        lpq[c] += static_cast<double>(pi[c]) * static_cast<double>(qv);
                    }
                }
            }
        }

        for (int64_t c = 0; c < d; ++c) {
            if (!active[static_cast<size_t>(c)]) { alpha_f[static_cast<size_t>(c)] = 0.0f; continue; }
            double pq = 0.0;
            for (int t = 0; t < n_threads; ++t) pq += tl_pq[static_cast<size_t>(t) * static_cast<size_t>(d) + static_cast<size_t>(c)];
            if (pq <= 1e-20 || !std::isfinite(pq)) {
                active[static_cast<size_t>(c)] = 0;
                alpha_f[static_cast<size_t>(c)] = 0.0f;
            } else {
                alpha_f[static_cast<size_t>(c)] = static_cast<float>(rz_old[static_cast<size_t>(c)] / pq);
                col_iters[static_cast<size_t>(c)] += 1;
            }
        }

        std::fill(tl_r.begin(), tl_r.end(), 0.0);
        std::fill(tl_rz.begin(), tl_rz.end(), 0.0);
#pragma omp parallel if(n >= 2000)
        {
            const int tid =
#ifdef _OPENMP
                omp_get_thread_num();
#else
                0;
#endif
            double* lr = tl_r.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
            double* lrz = tl_rz.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n; ++i) {
                const size_t base = static_cast<size_t>(i) * static_cast<size_t>(d);
                for (int64_t c = 0; c < d; ++c) {
                    const float al = alpha_f[static_cast<size_t>(c)];
                    if (al == 0.0f) continue;
                    const size_t idx = base + static_cast<size_t>(c);
                    Xf[idx] += al * Pf[idx];
                    const float rv = Rf[idx] - al * Qf[idx];
                    Rf[idx] = rv;
                    const double rvd = static_cast<double>(rv);
                    lr[c] += rvd * rvd;
                    lrz[c] += rvd * static_cast<double>(inv_diag * rv);
                }
            }
        }

        active_count = 0;
        for (int64_t c = 0; c < d; ++c) {
            if (!active[static_cast<size_t>(c)]) { beta_f[static_cast<size_t>(c)] = 0.0f; continue; }
            double rn = 0.0, rz_new = 0.0;
            for (int t = 0; t < n_threads; ++t) {
                const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(d) + static_cast<size_t>(c);
                rn += tl_r[idx]; rz_new += tl_rz[idx];
            }
            if (rn <= tol2[static_cast<size_t>(c)] || rz_old[static_cast<size_t>(c)] <= 1e-24) {
                active[static_cast<size_t>(c)] = 0;
                beta_f[static_cast<size_t>(c)] = 0.0f;
            } else {
                beta_f[static_cast<size_t>(c)] = static_cast<float>(rz_new / rz_old[static_cast<size_t>(c)]);
                rz_old[static_cast<size_t>(c)] = rz_new;
                active_count += 1;
            }
        }

        if (active_count > 0) {
#pragma omp parallel for schedule(static) if(n >= 2000)
            for (int64_t i = 0; i < n; ++i) {
                const size_t base = static_cast<size_t>(i) * static_cast<size_t>(d);
                for (int64_t c = 0; c < d; ++c) {
                    if (!active[static_cast<size_t>(c)]) continue;
                    const size_t idx = base + static_cast<size_t>(c);
                    Pf[idx] = inv_diag * Rf[idx] + beta_f[static_cast<size_t>(c)] * Pf[idx];
                }
            }
        }
    }

#pragma omp parallel for schedule(static) if(n >= 2000)
    for (size_t idx = 0; idx < nd; ++idx) X_f64[idx] = static_cast<double>(Xf[idx]);

    int32_t tot_it = 0;
    double max_rel = 0.0;
    for (int64_t c = 0; c < d; ++c) {
        tot_it += col_iters[static_cast<size_t>(c)];
        double rn = 0.0;
        for (int t = 0; t < n_threads; ++t) rn += tl_r[static_cast<size_t>(t) * static_cast<size_t>(d) + static_cast<size_t>(c)];
        double rel = std::sqrt(rn) / (std::sqrt(b_norm2[static_cast<size_t>(c)]) + 1e-12);
        if (rel > max_rel) max_rel = rel;
    }
    if (out_max_rel_res) *out_max_rel_res = max_rel;
    if (out_total_iters) *out_total_iters = tot_it;
    return (active_count == 0) ? 0 : 1;
}

int32_t realm_fast_louvain_csr(
    int64_t n,
    const int64_t* indptr,
    const int64_t* indices,
    const double* data,
    double resolution,
    uint64_t seed,
    int64_t* labels_out
) {
    if (n <= 0) return 0;
    if (n == 1) { labels_out[0] = 0; return 1; }

    int64_t cur_n = n;
    const int64_t* p_indptr = indptr;
    const int64_t* p_indices = indices;
    const double* p_data = data;

    std::vector<int64_t> owned_indptr, owned_indices;
    std::vector<double> owned_data;
    std::vector<int64_t> orig_to_cur(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) orig_to_cur[static_cast<size_t>(i)] = i;

    std::vector<int64_t> comm, order, touched;
    std::vector<double> deg, comm_tot, comm_w;
    std::vector<int32_t> stamp;

    for (int level = 0; level < 4; ++level) {
        const int64_t cn = cur_n;
        deg.assign(static_cast<size_t>(cn), 0.0);
        double two_m = 0.0;
        for (int64_t i = 0; i < cn; ++i) {
            double s = 0.0;
            for (int64_t k = p_indptr[i]; k < p_indptr[i + 1]; ++k) s += p_data[k];
            deg[static_cast<size_t>(i)] = s;
            two_m += s;
        }
        if (two_m <= 1e-12) break;
        const double inv_two_m = 1.0 / two_m;

        comm.resize(static_cast<size_t>(cn));
        comm_tot.resize(static_cast<size_t>(cn));
        order.resize(static_cast<size_t>(cn));
        for (int64_t i = 0; i < cn; ++i) {
            comm[static_cast<size_t>(i)] = i;
            comm_tot[static_cast<size_t>(i)] = deg[static_cast<size_t>(i)];
            order[static_cast<size_t>(i)] = i;
        }
        uint64_t rng = seed ^ (static_cast<uint64_t>(level + 1) * 0x9e3779b97f4a7c15ULL);
        for (int64_t i = cn - 1; i > 0; --i) {
            int64_t j = static_cast<int64_t>(splitmix64_next(rng) % static_cast<uint64_t>(i + 1));
            std::swap(order[static_cast<size_t>(i)], order[static_cast<size_t>(j)]);
        }

        comm_w.assign(static_cast<size_t>(cn), 0.0);
        stamp.assign(static_cast<size_t>(cn), 0);
        touched.clear();
        int32_t mark = 0;

        bool any_level_move = false;
        const int max_sweeps = (level == 0 && cn > 30000) ? 2 : ((level == 0 && cn > 10000) ? 3 : 8);
        const double stop_frac = (level == 0 && cn > 20000) ? 0.015 : 0.003;
        for (int sweep = 0; sweep < max_sweeps; ++sweep) {
            int64_t n_moved = 0;
            for (int64_t oi = 0; oi < cn; ++oi) {
                const int64_t i = order[static_cast<size_t>(oi)];
                const int64_t c_old = comm[static_cast<size_t>(i)];
                const double ki = deg[static_cast<size_t>(i)];
                if (ki <= 0.0) continue;

                mark += 1;
                if (mark >= 2000000000) { std::fill(stamp.begin(), stamp.end(), 0); mark = 1; }
                touched.clear();
                for (int64_t k = p_indptr[i]; k < p_indptr[i + 1]; ++k) {
                    const int64_t j = p_indices[k];
                    if (j == i) continue;
                    const double w = p_data[k];
                    const int64_t cj = comm[static_cast<size_t>(j)];
                    if (stamp[static_cast<size_t>(cj)] != mark) {
                        stamp[static_cast<size_t>(cj)] = mark;
                        comm_w[static_cast<size_t>(cj)] = w;
                        touched.push_back(cj);
                    } else {
                        comm_w[static_cast<size_t>(cj)] += w;
                    }
                }
                if (stamp[static_cast<size_t>(c_old)] != mark) {
                    stamp[static_cast<size_t>(c_old)] = mark;
                    comm_w[static_cast<size_t>(c_old)] = 0.0;
                    touched.push_back(c_old);
                }

                comm_tot[static_cast<size_t>(c_old)] -= ki;
                const double res_ki = resolution * ki * inv_two_m;
                int64_t best_c = c_old;
                double best_gain = comm_w[static_cast<size_t>(c_old)] - res_ki * comm_tot[static_cast<size_t>(c_old)];
                for (int64_t c : touched) {
                    const double gain = comm_w[static_cast<size_t>(c)] - res_ki * comm_tot[static_cast<size_t>(c)];
                    if (gain > best_gain + 1e-12) { best_gain = gain; best_c = c; }
                }
                comm_tot[static_cast<size_t>(best_c)] += ki;
                if (best_c != c_old) { comm[static_cast<size_t>(i)] = best_c; n_moved += 1; }
            }
            if (n_moved > 0) any_level_move = true;
            if (static_cast<double>(n_moved) < stop_frac * static_cast<double>(cn)) break;
        }
        if (!any_level_move) break;

        std::vector<int64_t> remap(static_cast<size_t>(cn), -1);
        int64_t n_comm = 0;
        for (int64_t i = 0; i < cn; ++i) {
            const int64_t c = comm[static_cast<size_t>(i)];
            if (remap[static_cast<size_t>(c)] < 0) remap[static_cast<size_t>(c)] = n_comm++;
            comm[static_cast<size_t>(i)] = remap[static_cast<size_t>(c)];
        }
        for (int64_t i = 0; i < n; ++i) orig_to_cur[static_cast<size_t>(i)] = comm[static_cast<size_t>(orig_to_cur[static_cast<size_t>(i)])];
        if (n_comm >= cn || n_comm <= 1) break;

        std::vector<int64_t> mem_head(static_cast<size_t>(n_comm), -1);
        std::vector<int64_t> mem_next(static_cast<size_t>(cn), -1);
        for (int64_t i = 0; i < cn; ++i) {
            const int64_t c = comm[static_cast<size_t>(i)];
            mem_next[static_cast<size_t>(i)] = mem_head[static_cast<size_t>(c)];
            mem_head[static_cast<size_t>(c)] = i;
        }
        std::vector<int64_t> next_indptr(static_cast<size_t>(n_comm + 1), 0);
        std::vector<int64_t> next_indices;
        std::vector<double> next_data;
        next_indices.reserve(static_cast<size_t>(n_comm) * 24);
        next_data.reserve(next_indices.capacity());

        comm_w.assign(static_cast<size_t>(n_comm), 0.0);
        stamp.assign(static_cast<size_t>(n_comm), 0);
        mark = 0;
        for (int64_t c = 0; c < n_comm; ++c) {
            mark += 1;
            touched.clear();
            for (int64_t u = mem_head[static_cast<size_t>(c)]; u >= 0; u = mem_next[static_cast<size_t>(u)]) {
                for (int64_t k = p_indptr[u]; k < p_indptr[u + 1]; ++k) {
                    const int64_t cv = comm[static_cast<size_t>(p_indices[k])];
                    const double w = p_data[k];
                    if (stamp[static_cast<size_t>(cv)] != mark) {
                        stamp[static_cast<size_t>(cv)] = mark;
                        comm_w[static_cast<size_t>(cv)] = w;
                        touched.push_back(cv);
                    } else {
                        comm_w[static_cast<size_t>(cv)] += w;
                    }
                }
            }
            std::sort(touched.begin(), touched.end());
            for (int64_t cv : touched) {
                next_indices.push_back(cv);
                next_data.push_back(comm_w[static_cast<size_t>(cv)]);
            }
            next_indptr[static_cast<size_t>(c + 1)] = static_cast<int64_t>(next_indices.size());
        }
        cur_n = n_comm;
        owned_indptr.swap(next_indptr);
        owned_indices.swap(next_indices);
        owned_data.swap(next_data);
        p_indptr = owned_indptr.data();
        p_indices = owned_indices.data();
        p_data = owned_data.data();
    }

    std::vector<int64_t> counts(static_cast<size_t>(cur_n), 0);
    for (int64_t i = 0; i < n; ++i) counts[static_cast<size_t>(orig_to_cur[static_cast<size_t>(i)])] += 1;
    std::vector<int64_t> cid(static_cast<size_t>(cur_n));
    for (int64_t c = 0; c < cur_n; ++c) cid[static_cast<size_t>(c)] = c;
    std::stable_sort(cid.begin(), cid.end(), [&](int64_t a, int64_t b) { return counts[static_cast<size_t>(a)] > counts[static_cast<size_t>(b)]; });
    std::vector<int64_t> final_map(static_cast<size_t>(cur_n), -1);
    int32_t k_final = 0;
    for (int64_t c : cid) if (counts[static_cast<size_t>(c)] > 0) final_map[static_cast<size_t>(c)] = k_final++;
    for (int64_t i = 0; i < n; ++i) labels_out[i] = final_map[static_cast<size_t>(orig_to_cur[static_cast<size_t>(i)])];
    return k_final;
}

void realm_macro_stats_csr_v3(
    int64_t n, int64_t d, int64_t k_macro,
    const double* Z, const double* P_macro,
    double* M_out, double* cov_out, double* n_eff_out, int32_t* n_active_out
) {
    const int n_threads = (n >= 2000) ? realm_get_max_threads() : 1;
    const size_t kd = static_cast<size_t>(k_macro) * static_cast<size_t>(d);
    const size_t kdd = kd * static_cast<size_t>(d);

    std::vector<double> tl_wsum(static_cast<size_t>(n_threads) * static_cast<size_t>(k_macro), 0.0);
    std::vector<double> tl_w2sum(static_cast<size_t>(n_threads) * static_cast<size_t>(k_macro), 0.0);
    std::vector<int32_t> tl_act(static_cast<size_t>(n_threads) * static_cast<size_t>(k_macro), 0);
    std::vector<double> tl_mu(static_cast<size_t>(n_threads) * kd, 0.0);

#pragma omp parallel if(n >= 2000)
    {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        double* lw = tl_wsum.data() + static_cast<size_t>(tid) * static_cast<size_t>(k_macro);
        double* lw2 = tl_w2sum.data() + static_cast<size_t>(tid) * static_cast<size_t>(k_macro);
        int32_t* la = tl_act.data() + static_cast<size_t>(tid) * static_cast<size_t>(k_macro);
        double* lmu = tl_mu.data() + static_cast<size_t>(tid) * kd;
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const double* zi = Z + i * d;
            const double* pi = P_macro + i * k_macro;
            for (int64_t c = 0; c < k_macro; ++c) {
                const double w = pi[c];
                if (w <= 1e-12) continue;
                lw[c] += w; lw2[c] += w * w;
                if (w > 0.05) la[c] += 1;
                double* mc = lmu + c * d;
                for (int64_t j = 0; j < d; ++j) mc[j] += w * zi[j];
            }
        }
    }
    for (int64_t c = 0; c < k_macro; ++c) {
        double ws = 0.0, w2s = 0.0;
        int32_t act = 0;
        double* mc = M_out + c * d;
        std::fill(mc, mc + d, 0.0);
        for (int t = 0; t < n_threads; ++t) {
            ws += tl_wsum[static_cast<size_t>(t) * static_cast<size_t>(k_macro) + static_cast<size_t>(c)];
            w2s += tl_w2sum[static_cast<size_t>(t) * static_cast<size_t>(k_macro) + static_cast<size_t>(c)];
            act += tl_act[static_cast<size_t>(t) * static_cast<size_t>(k_macro) + static_cast<size_t>(c)];
            const double* lmc = tl_mu.data() + static_cast<size_t>(t) * kd + static_cast<size_t>(c) * static_cast<size_t>(d);
            for (int64_t j = 0; j < d; ++j) mc[j] += lmc[j];
        }
        const double inv_w = 1.0 / (ws + 1e-12);
        for (int64_t j = 0; j < d; ++j) mc[j] *= inv_w;
        n_eff_out[c] = (w2s > 1e-18) ? ((ws * ws) / w2s) : 0.0;
        n_active_out[c] = act;
    }

    std::vector<double> tl_cov(static_cast<size_t>(n_threads) * kdd, 0.0);
#pragma omp parallel if(n >= 2000)
    {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        double* lcov = tl_cov.data() + static_cast<size_t>(tid) * kdd;
        double diff_buf[64];
        std::vector<double> diff_vec;
        double* diff = diff_buf;
        if (d > 64) { diff_vec.resize(static_cast<size_t>(d)); diff = diff_vec.data(); }
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const double* zi = Z + i * d;
            const double* pi = P_macro + i * k_macro;
            for (int64_t c = 0; c < k_macro; ++c) {
                const double w = pi[c];
                if (w <= 1e-9) continue;
                const double* mc = M_out + c * d;
                for (int64_t j = 0; j < d; ++j) diff[j] = zi[j] - mc[j];
                double* cov = lcov + static_cast<size_t>(c) * static_cast<size_t>(d * d);
                for (int64_t r = 0; r < d; ++r) {
                    const double wdr = w * diff[r];
                    double* crow = cov + r * d;
                    for (int64_t s = r; s < d; ++s) crow[s] += wdr * diff[s];
                }
            }
        }
    }
    std::fill(cov_out, cov_out + kdd, 0.0);
    for (int t = 0; t < n_threads; ++t) {
        const double* lcov = tl_cov.data() + static_cast<size_t>(t) * kdd;
        for (size_t idx = 0; idx < kdd; ++idx) cov_out[idx] += lcov[idx];
    }
    for (int64_t c = 0; c < k_macro; ++c) {
        double* cov = cov_out + static_cast<size_t>(c) * static_cast<size_t>(d * d);
        for (int64_t r = 0; r < d; ++r) {
            for (int64_t s = 0; s < r; ++s) cov[r * d + s] = cov[s * d + r];
        }
    }
}

void realm_nndescent_knn_v3(
    int64_t n, int64_t d, const float* X,
    int32_t k, int32_t max_iters, uint64_t seed,
    int64_t* out_idx, float* out_dist
) {
    const int32_t k_eff = std::min<int32_t>(k, static_cast<int32_t>(std::max<int64_t>(1, n - 1)));
    const int32_t max_rev = std::min<int32_t>(k_eff, 6);
    const int32_t max_deg = k_eff + max_rev;

    std::vector<float> norms2(static_cast<size_t>(n), 0.0f);
#pragma omp parallel for schedule(static) if(n >= 2000)
    for (int64_t i = 0; i < n; ++i) norms2[static_cast<size_t>(i)] = dot_f32_unrolled(X + i * d, X + i * d, d);

    std::vector<int64_t> cur_idx(static_cast<size_t>(n) * static_cast<size_t>(k_eff), -1);
    std::vector<float> cur_d2(static_cast<size_t>(n) * static_cast<size_t>(k_eff), std::numeric_limits<float>::infinity());
    std::vector<uint8_t> cur_new(static_cast<size_t>(n) * static_cast<size_t>(k_eff), 1);

    const int n_trees = (n >= 512) ? 3 : 0;
    int depth = 0;
    { int64_t sz = n; while (sz > 64 && depth < 14) { sz >>= 1; depth += 1; } }
    const int64_t n_leaves = (depth > 0) ? (1LL << depth) : 1;
    std::vector<int64_t> tree_perm(static_cast<size_t>(n_trees) * static_cast<size_t>(n));
    std::vector<int64_t> leaf_start(static_cast<size_t>(n_trees) * static_cast<size_t>(n_leaves + 1), 0);
    std::vector<int32_t> node_leaf(static_cast<size_t>(n_trees) * static_cast<size_t>(n), 0);

    for (int tr = 0; tr < n_trees; ++tr) {
        uint64_t rng = seed ^ (static_cast<uint64_t>(tr + 17) * 0x517cc1b727220a95ULL);
        std::vector<float> planes(static_cast<size_t>(depth) * static_cast<size_t>(d));
        for (int lv = 0; lv < depth; ++lv) {
            float ns = 0.0f;
            for (int64_t j = 0; j < d; ++j) {
                float v = (static_cast<float>(splitmix64_next(rng) >> 40) * (1.0f / 8388608.0f)) - 1.0f;
                planes[static_cast<size_t>(lv) * static_cast<size_t>(d) + static_cast<size_t>(j)] = v;
                ns += v * v;
            }
            float inv = 1.0f / (std::sqrt(ns) + 1e-8f);
            for (int64_t j = 0; j < d; ++j) planes[static_cast<size_t>(lv) * static_cast<size_t>(d) + static_cast<size_t>(j)] *= inv;
        }
        std::vector<float> meds(static_cast<size_t>(depth), 0.0f), samp(512);
        for (int lv = 0; lv < depth; ++lv) {
            const float* pl = planes.data() + static_cast<size_t>(lv) * static_cast<size_t>(d);
            for (int s = 0; s < 512; ++s) {
                int64_t idx_s = static_cast<int64_t>(splitmix64_next(rng) % static_cast<uint64_t>(n));
                samp[static_cast<size_t>(s)] = dot_f32_unrolled(X + idx_s * d, pl, d);
            }
            std::nth_element(samp.begin(), samp.begin() + 256, samp.end());
            meds[static_cast<size_t>(lv)] = samp[256];
        }
        int32_t* nl = node_leaf.data() + static_cast<size_t>(tr) * static_cast<size_t>(n);
#pragma omp parallel for schedule(static) if(n >= 2000)
        for (int64_t i = 0; i < n; ++i) {
            const float* xi = X + i * d;
            int32_t code = 0;
            for (int lv = 0; lv < depth; ++lv) {
                code = (code << 1) | (dot_f32_unrolled(xi, planes.data() + static_cast<size_t>(lv) * static_cast<size_t>(d), d) >= meds[static_cast<size_t>(lv)] ? 1 : 0);
            }
            nl[i] = code;
        }
        int64_t* ls = leaf_start.data() + static_cast<size_t>(tr) * static_cast<size_t>(n_leaves + 1);
        std::vector<int64_t> cnt(static_cast<size_t>(n_leaves), 0);
        for (int64_t i = 0; i < n; ++i) cnt[static_cast<size_t>(nl[i])] += 1;
        ls[0] = 0;
        for (int64_t l = 0; l < n_leaves; ++l) ls[l + 1] = ls[l] + cnt[static_cast<size_t>(l)];
        std::vector<int64_t> cur_pos(ls, ls + n_leaves);
        int64_t* tp = tree_perm.data() + static_cast<size_t>(tr) * static_cast<size_t>(n);
        for (int64_t i = 0; i < n; ++i) tp[cur_pos[static_cast<size_t>(nl[i])]++] = i;
    }

#pragma omp parallel for schedule(static) if(n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        uint64_t rng = seed ^ (static_cast<uint64_t>(i + 1) * 0x9e3779b97f4a7c15ULL);
        int64_t* idxi = cur_idx.data() + i * k_eff;
        float* d2i = cur_d2.data() + i * k_eff;
        const float* xi = X + i * d;
        const float ni = norms2[static_cast<size_t>(i)];
        int32_t filled = 0, max_pos = 0;
        float max_val = -1.0f;

        auto try_add = [&](int64_t j) {
            if (j == i) return;
            for (int32_t t = 0; t < filled; ++t) if (idxi[t] == j) return;
            float d2 = ni + norms2[static_cast<size_t>(j)] - 2.0f * dot_f32_unrolled(xi, X + j * d, d);
            if (d2 < 0.0f) d2 = 0.0f;
            if (filled < k_eff) {
                idxi[filled] = j; d2i[filled] = d2;
                if (d2 > max_val) { max_val = d2; max_pos = filled; }
                filled += 1;
            } else if (d2 < max_val) {
                idxi[max_pos] = j; d2i[max_pos] = d2;
                max_pos = 0; max_val = d2i[0];
                for (int32_t t = 1; t < k_eff; ++t) if (d2i[t] > max_val) { max_val = d2i[t]; max_pos = t; }
            }
        };

        for (int tr = 0; tr < n_trees; ++tr) {
            const int32_t lf = node_leaf[static_cast<size_t>(tr) * static_cast<size_t>(n) + static_cast<size_t>(i)];
            const int64_t* ls = leaf_start.data() + static_cast<size_t>(tr) * static_cast<size_t>(n_leaves + 1);
            const int64_t* tp = tree_perm.data() + static_cast<size_t>(tr) * static_cast<size_t>(n);
            const int64_t s0 = ls[lf], s1 = ls[lf + 1], lsz = s1 - s0;
            if (lsz <= 24) { for (int64_t p = s0; p < s1; ++p) try_add(tp[p]); }
            else { for (int q = 0; q < 20; ++q) try_add(tp[s0 + static_cast<int64_t>(splitmix64_next(rng) % static_cast<uint64_t>(lsz))]); }
        }
        while (filled < k_eff) try_add(static_cast<int64_t>(splitmix64_next(rng) % static_cast<uint64_t>(n)));
    }

    std::vector<int64_t> fresh(static_cast<size_t>(n) * static_cast<size_t>(max_deg));
    std::vector<int32_t> fresh_len(static_cast<size_t>(n), 0);
    std::vector<int64_t> adj(static_cast<size_t>(n) * static_cast<size_t>(max_deg), -1);
    std::vector<uint8_t> adj_new(static_cast<size_t>(n) * static_cast<size_t>(max_deg), 0);
    std::vector<int32_t> adj_len(static_cast<size_t>(n), 0);
    std::vector<int64_t> next_idx(cur_idx.size());
    std::vector<float> next_d2(cur_d2.size());
    std::vector<uint8_t> next_new(cur_new.size(), 0);

    const int n_threads = (n >= 2000) ? realm_get_max_threads() : 1;
    std::vector<std::vector<int32_t>> stamps(static_cast<size_t>(n_threads), std::vector<int32_t>(static_cast<size_t>(n), 0));
    std::vector<int32_t> marks(static_cast<size_t>(n_threads), 0);

    for (int32_t it = 0; it < max_iters; ++it) {
#pragma omp parallel for schedule(static) if(n >= 2000)
        for (int64_t i = 0; i < n; ++i) {
            const int64_t* idxi = cur_idx.data() + i * k_eff;
            const uint8_t* ni_f = cur_new.data() + i * k_eff;
            int64_t* ai = adj.data() + i * max_deg;
            uint8_t* an = adj_new.data() + i * max_deg;
            for (int32_t t = 0; t < k_eff; ++t) { ai[t] = idxi[t]; an[t] = ni_f[t]; }
            adj_len[static_cast<size_t>(i)] = k_eff;
        }
        for (int64_t i = 0; i < n; ++i) {
            const int64_t* idxi = cur_idx.data() + i * k_eff;
            const uint8_t* ni_f = cur_new.data() + i * k_eff;
            for (int32_t t = 0; t < k_eff; ++t) {
                const int64_t j = idxi[t];
                const int32_t len = adj_len[static_cast<size_t>(j)];
                if (len < max_deg) {
                    const size_t pos = static_cast<size_t>(j) * static_cast<size_t>(max_deg) + static_cast<size_t>(len);
                    adj[pos] = i; adj_new[pos] = ni_f[t]; adj_len[static_cast<size_t>(j)] = len + 1;
                }
            }
        }
#pragma omp parallel for schedule(static) if(n >= 2000)
        for (int64_t i = 0; i < n; ++i) {
            int32_t count = 0;
            const int64_t* ai_src = adj.data() + i * max_deg;
            const uint8_t* an_src = adj_new.data() + i * max_deg;
            int64_t* fi_dst = fresh.data() + i * max_deg;
            const int32_t len_i = adj_len[static_cast<size_t>(i)];
            for (int32_t k_idx = 0; k_idx < len_i; ++k_idx) if (an_src[k_idx]) fi_dst[count++] = ai_src[k_idx];
            fresh_len[static_cast<size_t>(i)] = count;
        }

        int64_t total_updates = 0;
#pragma omp parallel reduction(+ : total_updates) if(n >= 2000)
        {
            const int tid =
#ifdef _OPENMP
                omp_get_thread_num();
#else
                0;
#endif
            auto& stamp = stamps[static_cast<size_t>(tid)];
            int32_t& mark = marks[static_cast<size_t>(tid)];
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n; ++i) {
                mark += 1;
                if (mark == 2000000000) { std::fill(stamp.begin(), stamp.end(), 0); mark = 1; }
                const float* xi = X + i * d;
                const float ni = norms2[static_cast<size_t>(i)];
                int64_t* bi = next_idx.data() + i * k_eff;
                float* bd = next_d2.data() + i * k_eff;
                uint8_t* bn = next_new.data() + i * k_eff;
                const int64_t* ci = cur_idx.data() + i * k_eff;
                const float* cd = cur_d2.data() + i * k_eff;
                int32_t max_pos = 0; float max_val = cd[0];
                stamp[static_cast<size_t>(i)] = mark;
                for (int32_t t = 0; t < k_eff; ++t) {
                    bi[t] = ci[t]; bd[t] = cd[t]; bn[t] = 0;
                    stamp[static_cast<size_t>(ci[t])] = mark;
                    if (bd[t] > max_val) { max_val = bd[t]; max_pos = t; }
                }
                int64_t upd = 0;
                const int64_t* ai = adj.data() + i * max_deg;
                const uint8_t* an = adj_new.data() + i * max_deg;
                const int32_t li = adj_len[static_cast<size_t>(i)];
                for (int32_t p = 0; p < li; ++p) {
                    const int64_t u = ai[p];
                    const uint8_t u_new = an[p];
                    if (stamp[static_cast<size_t>(u)] != mark) {
                        stamp[static_cast<size_t>(u)] = mark;
                        float d2 = ni + norms2[static_cast<size_t>(u)] - 2.0f * dot_f32_unrolled(xi, X + u * d, d);
                        if (d2 < 0.0f) d2 = 0.0f;
                        if (d2 < max_val) {
                            bd[max_pos] = d2; bi[max_pos] = u; bn[max_pos] = 1; upd += 1;
                            max_pos = 0; max_val = bd[0];
                            for (int32_t t = 1; t < k_eff; ++t) if (bd[t] > max_val) { max_val = bd[t]; max_pos = t; }
                        }
                    }
                    const int64_t* au = (u_new ? adj.data() : fresh.data()) + u * max_deg;
                    const int32_t lu = u_new ? adj_len[static_cast<size_t>(u)] : fresh_len[static_cast<size_t>(u)];
                    for (int32_t q = 0; q < lu; ++q) {
                        const int64_t v = au[q];
                        if (stamp[static_cast<size_t>(v)] == mark) continue;
                        stamp[static_cast<size_t>(v)] = mark;
                        float d2 = ni + norms2[static_cast<size_t>(v)] - 2.0f * dot_f32_unrolled(xi, X + v * d, d);
                        if (d2 < 0.0f) d2 = 0.0f;
                        if (d2 < max_val) {
                            bd[max_pos] = d2; bi[max_pos] = v; bn[max_pos] = 1; upd += 1;
                            max_pos = 0; max_val = bd[0];
                            for (int32_t t = 1; t < k_eff; ++t) if (bd[t] > max_val) { max_val = bd[t]; max_pos = t; }
                        }
                    }
                }
                total_updates += upd;
            }
        }
        cur_idx.swap(next_idx); cur_d2.swap(next_d2); cur_new.swap(next_new);
        if (static_cast<double>(total_updates) < 0.005 * static_cast<double>(n) * static_cast<double>(k_eff)) break;
    }

#pragma omp parallel for schedule(static) if(n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const int64_t* ci = cur_idx.data() + i * k_eff;
        const float* cd = cur_d2.data() + i * k_eff;
        int64_t* oi = out_idx + i * k_eff;
        float* od = out_dist + i * k_eff;
        int32_t ord[128];
        for (int32_t t = 0; t < k_eff; ++t) ord[t] = t;
        std::sort(ord, ord + k_eff, [&](int32_t a, int32_t b) { return cd[a] < cd[b]; });
        for (int32_t t = 0; t < k_eff; ++t) { oi[t] = ci[ord[t]]; od[t] = std::sqrt(std::max(cd[ord[t]], 0.0f)); }
    }
}

// 5. Direct C++ OpenMP Symmetric Gaussian-Kernel CSR Builder (eliminates 4x Python SciPy copies!)
// Input: n x k_eff neighbor indices (int64) and distances (float64), local_bandwidth=true
// Output: counts per row (first pass) then sorted symmetric doubly-normalized CSR (second pass)
int64_t realm_knn_sym_csr_count(
    int64_t n,
    int32_t k_eff,
    const int64_t* idx_nbr,
    int64_t* indptr_out
) {
    // Count upper-bound unique symmetric edges per row by building undirected adjacency counts
    std::vector<int64_t> deg(static_cast<size_t>(n), 0);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t* row = idx_nbr + i * k_eff;
        for (int32_t t = 0; t < k_eff; ++t) {
            const int64_t j = row[t];
            if (j >= 0 && j < n && j != i) {
                deg[static_cast<size_t>(i)] += 1;
                deg[static_cast<size_t>(j)] += 1;
            }
        }
    }
    indptr_out[0] = 0;
    for (int64_t i = 0; i < n; ++i) indptr_out[i + 1] = indptr_out[i] + deg[static_cast<size_t>(i)];
    return indptr_out[n];
}

int64_t realm_knn_sym_csr_build(
    int64_t n,
    int32_t k_eff,
    const int64_t* idx_nbr,
    const double* dist_nbr,
    double g_med,
    const int64_t* raw_indptr,
    int64_t* out_indptr,
    int64_t* out_indices,
    double* out_data
) {
    const int32_t k_loc = std::max(0, std::min(k_eff - 1, k_eff / 2));
    std::vector<double> sigma(static_cast<size_t>(n), g_med);
#pragma omp parallel for schedule(static) if(n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const double dv = dist_nbr[i * k_eff + k_loc];
        sigma[static_cast<size_t>(i)] = (dv > 1e-8) ? dv : g_med;
    }

    const int64_t raw_nnz = raw_indptr[n];
    std::vector<int64_t> raw_col(static_cast<size_t>(raw_nnz));
    std::vector<double> raw_val(static_cast<size_t>(raw_nnz));
    std::vector<int64_t> pos(raw_indptr, raw_indptr + n);

    for (int64_t i = 0; i < n; ++i) {
        const int64_t* row_i = idx_nbr + i * k_eff;
        const double* row_d = dist_nbr + i * k_eff;
        const double si = sigma[static_cast<size_t>(i)];
        for (int32_t t = 0; t < k_eff; ++t) {
            const int64_t j = row_i[t];
            if (j < 0 || j >= n || j == i) continue;
            const double d = row_d[t];
            const double denom = std::max(si * sigma[static_cast<size_t>(j)], 1e-16);
            const double w = 0.5 * std::max(std::exp(-(d * d) / denom), 1e-8);
            const int64_t pi = pos[static_cast<size_t>(i)]++;
            raw_col[static_cast<size_t>(pi)] = j;
            raw_val[static_cast<size_t>(pi)] = w;
            const int64_t pj = pos[static_cast<size_t>(j)]++;
            raw_col[static_cast<size_t>(pj)] = i;
            raw_val[static_cast<size_t>(pj)] = w;
        }
    }

    // Sort & deduplicate each row in parallel, compute row sums
    std::vector<int64_t> row_len(static_cast<size_t>(n), 0);
    std::vector<double> row_sum(static_cast<size_t>(n), 0.0);
#pragma omp parallel if(n >= 2000)
    {
        std::vector<std::pair<int64_t, double>> buf;
        buf.reserve(64);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const int64_t s0 = raw_indptr[i], s1 = raw_indptr[i + 1];
            buf.clear();
            for (int64_t p = s0; p < s1; ++p) buf.emplace_back(raw_col[static_cast<size_t>(p)], raw_val[static_cast<size_t>(p)]);
            std::sort(buf.begin(), buf.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            int64_t wpos = s0;
            double rs = 0.0;
            for (size_t b = 0; b < buf.size(); ) {
                const int64_t col = buf[b].first;
                double val = buf[b].second;
                size_t b2 = b + 1;
                while (b2 < buf.size() && buf[b2].first == col) { val += buf[b2].second; ++b2; }
                raw_col[static_cast<size_t>(wpos)] = col;
                raw_val[static_cast<size_t>(wpos)] = val;
                rs += val;
                wpos += 1;
                b = b2;
            }
            row_len[static_cast<size_t>(i)] = wpos - s0;
            row_sum[static_cast<size_t>(i)] = rs;
        }
    }

    // Compact into out_indptr / out_indices / out_data AND apply exact 0.5*(D^-1 A + A D^-1)
    out_indptr[0] = 0;
    for (int64_t i = 0; i < n; ++i) out_indptr[i + 1] = out_indptr[i] + row_len[static_cast<size_t>(i)];

    std::vector<double> inv_r(static_cast<size_t>(n), 0.0);
#pragma omp parallel for schedule(static) if(n >= 2000)
    for (int64_t i = 0; i < n; ++i) inv_r[static_cast<size_t>(i)] = (row_sum[static_cast<size_t>(i)] > 1e-12) ? (1.0 / row_sum[static_cast<size_t>(i)]) : 0.0;

#pragma omp parallel for schedule(static) if(n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const int64_t src0 = raw_indptr[i];
        const int64_t dst0 = out_indptr[i];
        const int64_t len = row_len[static_cast<size_t>(i)];
        const double iri = inv_r[static_cast<size_t>(i)];
        for (int64_t t = 0; t < len; ++t) {
            const int64_t j = raw_col[static_cast<size_t>(src0 + t)];
            const double w = raw_val[static_cast<size_t>(src0 + t)];
            out_indices[dst0 + t] = j;
            out_data[dst0 + t] = std::max(0.5 * w * (iri + inv_r[static_cast<size_t>(j)]), 1e-8);
        }
    }
    return out_indptr[n];
}

void realm_row_norm_spmv_f64(
    int64_t n, int64_t d,
    const int64_t* indptr, const int64_t* indices, const double* data,
    const double* X, double* Y_out
) {
#pragma omp parallel for schedule(static) if(n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const int64_t rs = indptr[i], re = indptr[i + 1];
        double ds = 0.0;
        for (int64_t k = rs; k < re; ++k) ds += data[k];
        const double inv_d = (ds > 1e-12) ? (1.0 / ds) : 0.0;
        double* yi = Y_out + i * d;
        for (int64_t c = 0; c < d; ++c) yi[c] = 0.0;
        for (int64_t k = rs; k < re; ++k) {
            const double w = data[k] * inv_d;
            const double* xj = X + indices[k] * d;
            for (int64_t c = 0; c < d; ++c) yi[c] += w * xj[c];
        }
    }
}

// ===== Adaptive Subspace, Spatial Gate and Workspace PCG Kernels =====
// 6. realm_macro_eb_eval_d2: OpenMP variational Empirical-Bayes ridge-subspace residuals
// 7. realm_macro_eb_target_and_energy: OpenMP EB ridge-subspace target R and residual sum
// 8. realm_fuse_union_per_cell: OpenMP symmetric per-cell spatial trust fusion A(w)
// 9. realm_per_cell_spatial_gate: OpenMP closed-form constrained Bernoulli-KL spatial gate
// 10. realm_row_dirichlet_energy: OpenMP row-average Dirichlet energy per node
// 11. realm_gemm_f32_xw / realm_gemm_f32_xtz: OpenMP multithreaded dense f32*f64 products
// 12. realm_block_pcg_csr_f32_ws: Zero-allocation workspace mixed-precision PCG

void realm_macro_eb_eval_d2(
    int64_t n,
    int64_t d,
    int64_t k_macro,
    int64_t r_max,
    const double* Z,
    const double* M,
    const double* V_all,
    const double* rho_all,
    const int32_t* r_effs,
    double* d2_out,
    double* gap_out
) {
#pragma omp parallel if(n >= 1024)
    {
        double diff_buf[64];
        std::vector<double> diff_vec;
        double* diff = diff_buf;
        if (d > 64) {
            diff_vec.resize(static_cast<size_t>(d));
            diff = diff_vec.data();
        }
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const double* zi = Z + i * d;
            double* di = d2_out + i * k_macro;
            double min1 = std::numeric_limits<double>::infinity();
            double min2 = std::numeric_limits<double>::infinity();
            for (int64_t c = 0; c < k_macro; ++c) {
                const double* mc = M + c * d;
                double norm2 = 0.0;
                for (int64_t j = 0; j < d; ++j) {
                    const double dv = zi[j] - mc[j];
                    diff[j] = dv;
                    norm2 += dv * dv;
                }
                const int32_t re = r_effs[c];
                const double* vc = V_all + c * r_max * d;
                const double* rhc = rho_all + c * r_max;
                double proj_red = 0.0;
                for (int32_t r = 0; r < re; ++r) {
                    const double rh = rhc[r];
                    if (rh <= 0.0) continue;
                    const double* vr = vc + static_cast<int64_t>(r) * d;
                    double dot = 0.0;
                    for (int64_t j = 0; j < d; ++j) dot += diff[j] * vr[j];
                    proj_red += rh * dot * dot;
                }
                double val = norm2 - proj_red;
                if (val < 0.0) val = 0.0;
                di[c] = val;
                if (val < min1) {
                    min2 = min1;
                    min1 = val;
                } else if (val < min2) {
                    min2 = val;
                }
            }
            if (gap_out) {
                gap_out[i] = (k_macro >= 2 && std::isfinite(min2)) ? (min2 - min1) : 0.0;
            }
        }
    }
}

double realm_macro_eb_target_and_energy(
    int64_t n,
    int64_t d,
    int64_t k_macro,
    int64_t r_max,
    const double* Z,
    const double* M,
    const double* V_all,
    const double* rho_all,
    const int32_t* r_effs,
    const double* P_macro,
    double* R_out
) {
    double total_res = 0.0;
#pragma omp parallel reduction(+ : total_res) if(n >= 1024)
    {
        double diff_buf[64];
        double r_buf[64];
        std::vector<double> diff_vec, r_vec;
        double* diff = diff_buf;
        double* rloc = r_buf;
        if (d > 64) {
            diff_vec.resize(static_cast<size_t>(d));
            r_vec.resize(static_cast<size_t>(d));
            diff = diff_vec.data();
            rloc = r_vec.data();
        }
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const double* zi = Z + i * d;
            const double* pi = P_macro + i * k_macro;
            if (R_out) {
                for (int64_t j = 0; j < d; ++j) rloc[j] = 0.0;
            }
            double res_i = 0.0;
            for (int64_t c = 0; c < k_macro; ++c) {
                const double w = pi[c];
                if (w <= 1e-12) continue;
                const double* mc = M + c * d;
                double norm2 = 0.0;
                for (int64_t j = 0; j < d; ++j) {
                    const double dv = zi[j] - mc[j];
                    diff[j] = dv;
                    norm2 += dv * dv;
                }
                const int32_t re = r_effs[c];
                const double* vc = V_all + c * r_max * d;
                const double* rhc = rho_all + c * r_max;
                double proj_red = 0.0;
                if (R_out) {
                    for (int64_t j = 0; j < d; ++j) rloc[j] += w * mc[j];
                }
                for (int32_t r = 0; r < re; ++r) {
                    const double rh = rhc[r];
                    if (rh <= 0.0) continue;
                    const double* vr = vc + static_cast<int64_t>(r) * d;
                    double dot = 0.0;
                    for (int64_t j = 0; j < d; ++j) dot += diff[j] * vr[j];
                    proj_red += rh * dot * dot;
                    if (R_out) {
                        const double coef = w * rh * dot;
                        for (int64_t j = 0; j < d; ++j) rloc[j] += coef * vr[j];
                    }
                }
                double d2c = norm2 - proj_red;
                if (d2c < 0.0) d2c = 0.0;
                res_i += w * d2c;
            }
            if (R_out) {
                double* ri = R_out + i * d;
                for (int64_t j = 0; j < d; ++j) ri[j] = rloc[j];
            }
            total_res += res_i;
        }
    }
    return total_res;
}

void realm_fuse_union_per_cell(
    int64_t n,
    const int64_t* u_indptr,
    const int32_t* u_indices32,
    const int64_t* u_to_e,
    const double* we,
    const int64_t* u_to_s,
    const double* ws,
    const double* w_cell,
    double* wu_out
) {
    const bool has_s = (u_to_s != nullptr && ws != nullptr);
#pragma omp parallel for schedule(static) if(n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const double wi = w_cell[i];
        const int64_t rs = u_indptr[i];
        const int64_t re = u_indptr[i + 1];
        for (int64_t k = rs; k < re; ++k) {
            const int32_t j = u_indices32[k];
            const double wij = 0.5 * (wi + w_cell[j]);
            double val = 0.0;
            const int64_t ie = u_to_e[k];
            if (ie >= 0) val += (1.0 - wij) * we[ie];
            if (has_s) {
                const int64_t is = u_to_s[k];
                if (is >= 0) val += wij * ws[is];
            }
            wu_out[k] = val;
        }
    }
}

void realm_row_dirichlet_energy(
    int64_t n,
    int64_t d,
    const int64_t* indptr,
    const int64_t* indices,
    const double* w,
    const double* Zd,
    double lam,
    double* e_row_out
) {
    const double half_lam = 0.5 * lam;
#pragma omp parallel for schedule(static) if(n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const double* zi = Zd + i * d;
        const int64_t rs = indptr[i];
        const int64_t re = indptr[i + 1];
        double num = 0.0;
        double den = 0.0;
        for (int64_t k = rs; k < re; ++k) {
            const double wk = w[k];
            const double* zj = Zd + indices[k] * d;
            double d2 = 0.0;
            for (int64_t c = 0; c < d; ++c) {
                const double dv = zi[c] - zj[c];
                d2 += dv * dv;
            }
            num += wk * half_lam * d2;
            den += wk;
        }
        e_row_out[i] = (den > 1e-12) ? (num / den) : 0.0;
    }
}

void realm_per_cell_spatial_gate(
    int64_t n,
    int64_t d,
    const int64_t* e_indptr,
    const int64_t* e_indices,
    const double* we,
    const int64_t* s_indptr,
    const int64_t* s_indices,
    const double* ws,
    const double* Zd,
    double lam,
    double omega_eff,
    double eta_w,
    double* w_cell_out
) {
    const double half_lam = 0.5 * lam;
    const double inv_eta = 1.0 / std::max(eta_w, 1e-12);
    const double om_c = std::min(std::max(omega_eff, 1e-12), 1.0 - 1e-12);
    const double logit_p = std::log(om_c / (1.0 - om_c));
#pragma omp parallel for schedule(static) if(n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const double* zi = Zd + i * d;
        double num_e = 0.0, den_e = 0.0;
        for (int64_t k = e_indptr[i]; k < e_indptr[i + 1]; ++k) {
            const double wk = we[k];
            const double* zj = Zd + e_indices[k] * d;
            double d2 = 0.0;
            for (int64_t c = 0; c < d; ++c) {
                const double dv = zi[c] - zj[c];
                d2 += dv * dv;
            }
            num_e += wk * half_lam * d2;
            den_e += wk;
        }
        const double ee = (den_e > 1e-12) ? (num_e / den_e) : 0.0;

        double num_s = 0.0, den_s = 0.0;
        for (int64_t k = s_indptr[i]; k < s_indptr[i + 1]; ++k) {
            const double wk = ws[k];
            const double* zj = Zd + s_indices[k] * d;
            double d2 = 0.0;
            for (int64_t c = 0; c < d; ++c) {
                const double dv = zi[c] - zj[c];
                d2 += dv * dv;
            }
            num_s += wk * half_lam * d2;
            den_s += wk;
        }
        const double es = (den_s > 1e-12) ? (num_s / den_s) : 0.0;

        double z_arg = -logit_p + (es - ee) * inv_eta;
        if (z_arg > 20.0) z_arg = 20.0;
        if (z_arg < -20.0) z_arg = -20.0;
        const double w_val = 1.0 / (1.0 + std::exp(z_arg));
        w_cell_out[i] = (w_val < omega_eff) ? w_val : omega_eff;
    }
}

void realm_gemm_f32_xw(
    int64_t n,
    int64_t g,
    int64_t d,
    const float* X,
    const double* W,
    double* out
) {
    // Transpose W (g x d) into f32 W_t (d x g) for unit-stride SIMD dot products
    std::vector<float> Wt(static_cast<size_t>(d) * static_cast<size_t>(g));
    for (int64_t c = 0; c < d; ++c) {
        float* wc = Wt.data() + static_cast<size_t>(c) * static_cast<size_t>(g);
        for (int64_t j = 0; j < g; ++j) {
            wc[j] = static_cast<float>(W[j * d + c]);
        }
    }
#pragma omp parallel for schedule(static) if(n * g >= 100000)
    for (int64_t i = 0; i < n; ++i) {
        const float* xi = X + static_cast<size_t>(i) * static_cast<size_t>(g);
        double* oi = out + static_cast<size_t>(i) * static_cast<size_t>(d);
        for (int64_t c = 0; c < d; ++c) {
            const float* wc = Wt.data() + static_cast<size_t>(c) * static_cast<size_t>(g);
            float acc = 0.0f;
            int64_t j = 0;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (; j + 3 < g; j += 4) {
                a0 += xi[j] * wc[j];
                a1 += xi[j + 1] * wc[j + 1];
                a2 += xi[j + 2] * wc[j + 2];
                a3 += xi[j + 3] * wc[j + 3];
            }
            acc = (a0 + a1) + (a2 + a3);
            for (; j < g; ++j) acc += xi[j] * wc[j];
            oi[c] = static_cast<double>(acc);
        }
    }
}

void realm_gemm_f32_xtz(
    int64_t n,
    int64_t g,
    int64_t d,
    const float* X,
    const double* Z,
    double* out
) {
    // Accumulate out (g x d) = X^T (g x n) @ Z (n x d) using OpenMP parallel reduction over rows
    const int n_threads = (n * g >= 100000) ? realm_get_max_threads() : 1;
    const size_t gd = static_cast<size_t>(g) * static_cast<size_t>(d);
    std::vector<double> tl(static_cast<size_t>(n_threads) * gd, 0.0);
#pragma omp parallel if(n * g >= 100000)
    {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        double* loc = tl.data() + static_cast<size_t>(tid) * gd;
        float z_row[64];
        std::vector<float> z_vec;
        float* zp = z_row;
        if (d > 64) { z_vec.resize(static_cast<size_t>(d)); zp = z_vec.data(); }
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const float* xi = X + static_cast<size_t>(i) * static_cast<size_t>(g);
            const double* zi = Z + static_cast<size_t>(i) * static_cast<size_t>(d);
            for (int64_t c = 0; c < d; ++c) zp[c] = static_cast<float>(zi[c]);
            for (int64_t j = 0; j < g; ++j) {
                const float xij = xi[j];
                if (xij == 0.0f) continue;
                double* oj = loc + static_cast<size_t>(j) * static_cast<size_t>(d);
                for (int64_t c = 0; c < d; ++c) {
                    oj[c] += static_cast<double>(xij * zp[c]);
                }
            }
        }
    }
    std::fill(out, out + gd, 0.0);
    for (int t = 0; t < n_threads; ++t) {
        const double* loc = tl.data() + static_cast<size_t>(t) * gd;
        for (size_t idx = 0; idx < gd; ++idx) out[idx] += loc[idx];
    }
}

int realm_block_pcg_csr_f32_ws(
    int64_t n,
    int64_t d,
    const int64_t* indptr,
    const int32_t* indices32,
    const double* data_f64,
    double gamma,
    double lam,
    const double* B_f64,
    double* X_f64,
    double tol,
    int32_t maxiter,
    double* out_max_rel_res,
    int32_t* out_total_iters,
    float* ws_inv_sqrt_deg,
    float* ws_w_norm,
    float* ws_Xf,
    float* ws_Rf,
    float* ws_Pf,
    float* ws_Qf
) {
    if (d <= 0 || n <= 0) return -1;
#pragma omp parallel for schedule(static) if(n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        double s = 0.0;
        for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) s += data_f64[k];
        ws_inv_sqrt_deg[i] = (s > 1e-12) ? static_cast<float>(1.0 / std::sqrt(s)) : 0.0f;
    }

    const float lam_f = static_cast<float>(lam);
#pragma omp parallel for schedule(static) if(n >= 2000)
    for (int64_t i = 0; i < n; ++i) {
        const float si = lam_f * ws_inv_sqrt_deg[i];
        for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
            ws_w_norm[k] = si * static_cast<float>(data_f64[k]) * ws_inv_sqrt_deg[indices32[k]];
        }
    }

    const float dc = static_cast<float>(1.0 + gamma + lam);
    const float inv_diag = 1.0f / std::max(dc, 1e-8f);
    const size_t nd = static_cast<size_t>(n) * static_cast<size_t>(d);

#pragma omp parallel for schedule(static) if(n >= 2000)
    for (size_t idx = 0; idx < nd; ++idx) ws_Xf[idx] = static_cast<float>(X_f64[idx]);

    if (d == 20) {
#pragma omp parallel for schedule(static) if(n >= 2000)
        for (int64_t i = 0; i < n; ++i) {
            float acc[20] = {0};
            const int64_t rs = indptr[i], re = indptr[i + 1];
            for (int64_t k = rs; k < re; ++k) {
                const float w = ws_w_norm[k];
                const float* xj = ws_Xf + static_cast<size_t>(indices32[k]) * 20;
                for (int c = 0; c < 20; ++c) acc[c] += w * xj[c];
            }
            const float* xi = ws_Xf + static_cast<size_t>(i) * 20;
            float* qi = ws_Qf + static_cast<size_t>(i) * 20;
            for (int c = 0; c < 20; ++c) qi[c] = dc * xi[c] - acc[c];
        }
    } else {
#pragma omp parallel for schedule(static) if(n >= 2000)
        for (int64_t i = 0; i < n; ++i) {
            float* qi = ws_Qf + static_cast<size_t>(i) * static_cast<size_t>(d);
            const float* xi = ws_Xf + static_cast<size_t>(i) * static_cast<size_t>(d);
            for (int64_t c = 0; c < d; ++c) qi[c] = dc * xi[c];
            for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
                const float w = ws_w_norm[k];
                const float* xj = ws_Xf + static_cast<size_t>(indices32[k]) * static_cast<size_t>(d);
                for (int64_t c = 0; c < d; ++c) qi[c] -= w * xj[c];
            }
        }
    }

    const int n_threads = (n >= 2000) ? realm_get_max_threads() : 1;
    std::vector<double> tl_b(static_cast<size_t>(n_threads) * static_cast<size_t>(d), 0.0);
    std::vector<double> tl_r(static_cast<size_t>(n_threads) * static_cast<size_t>(d), 0.0);
    std::vector<double> tl_rz(static_cast<size_t>(n_threads) * static_cast<size_t>(d), 0.0);

#pragma omp parallel if(n >= 2000)
    {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        double* lb = tl_b.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
        double* lr = tl_r.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
        double* lrz = tl_rz.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const size_t base = static_cast<size_t>(i) * static_cast<size_t>(d);
            for (int64_t c = 0; c < d; ++c) {
                const double bv = B_f64[base + static_cast<size_t>(c)];
                const float rv = static_cast<float>(bv) - ws_Qf[base + static_cast<size_t>(c)];
                const float zv = inv_diag * rv;
                ws_Rf[base + static_cast<size_t>(c)] = rv;
                ws_Pf[base + static_cast<size_t>(c)] = zv;
                lb[c] += bv * bv;
                lr[c] += static_cast<double>(rv) * static_cast<double>(rv);
                lrz[c] += static_cast<double>(rv) * static_cast<double>(zv);
            }
        }
    }

    std::vector<uint8_t> active(static_cast<size_t>(d), 1);
    std::vector<double> b_norm2(static_cast<size_t>(d), 0.0);
    std::vector<double> tol2(static_cast<size_t>(d), 0.0);
    std::vector<double> rz_old(static_cast<size_t>(d), 0.0);
    std::vector<int32_t> col_iters(static_cast<size_t>(d), 0);
    int64_t active_count = 0;
    for (int64_t c = 0; c < d; ++c) {
        double bn = 0.0, rn = 0.0, rzv = 0.0;
        for (int t = 0; t < n_threads; ++t) {
            const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(d) + static_cast<size_t>(c);
            bn += tl_b[idx]; rn += tl_r[idx]; rzv += tl_rz[idx];
        }
        b_norm2[static_cast<size_t>(c)] = bn;
        const double denom = std::sqrt(bn) + 1e-12;
        tol2[static_cast<size_t>(c)] = (tol * denom) * (tol * denom);
        rz_old[static_cast<size_t>(c)] = rzv;
        if (rn <= tol2[static_cast<size_t>(c)]) active[static_cast<size_t>(c)] = 0;
        else active_count += 1;
    }

    std::vector<double> tl_pq(static_cast<size_t>(n_threads) * static_cast<size_t>(d), 0.0);
    std::vector<float> alpha_f(static_cast<size_t>(d), 0.0f);
    std::vector<float> beta_f(static_cast<size_t>(d), 0.0f);

    for (int32_t it = 0; it < maxiter && active_count > 0; ++it) {
        std::fill(tl_pq.begin(), tl_pq.end(), 0.0);
        if (d == 20) {
#pragma omp parallel if(n >= 2000)
            {
                const int tid =
#ifdef _OPENMP
                    omp_get_thread_num();
#else
                    0;
#endif
                double* lpq = tl_pq.data() + static_cast<size_t>(tid) * 20;
                float acc[20];
#pragma omp for schedule(static)
                for (int64_t i = 0; i < n; ++i) {
                    const int64_t rs = indptr[i], re = indptr[i + 1];
                    const float* pi = ws_Pf + static_cast<size_t>(i) * 20;
                    float* qi = ws_Qf + static_cast<size_t>(i) * 20;
                    for (int c = 0; c < 20; ++c) acc[c] = 0.0f;
                    for (int64_t k = rs; k < re; ++k) {
                        const float w = ws_w_norm[k];
                        const float* pj = ws_Pf + static_cast<size_t>(indices32[k]) * 20;
                        for (int c = 0; c < 20; ++c) acc[c] += w * pj[c];
                    }
                    for (int c = 0; c < 20; ++c) {
                        const float qv = dc * pi[c] - acc[c];
                        qi[c] = qv;
                        lpq[c] += static_cast<double>(pi[c]) * static_cast<double>(qv);
                    }
                }
            }
        } else {
#pragma omp parallel if(n >= 2000)
            {
                const int tid =
#ifdef _OPENMP
                    omp_get_thread_num();
#else
                    0;
#endif
                double* lpq = tl_pq.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
                std::vector<float> acc(static_cast<size_t>(d), 0.0f);
#pragma omp for schedule(static)
                for (int64_t i = 0; i < n; ++i) {
                    const float* pi = ws_Pf + static_cast<size_t>(i) * static_cast<size_t>(d);
                    float* qi = ws_Qf + static_cast<size_t>(i) * static_cast<size_t>(d);
                    std::fill(acc.begin(), acc.end(), 0.0f);
                    for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
                        const float w = ws_w_norm[k];
                        const float* pj = ws_Pf + static_cast<size_t>(indices32[k]) * static_cast<size_t>(d);
                        for (int64_t c = 0; c < d; ++c) acc[static_cast<size_t>(c)] += w * pj[c];
                    }
                    for (int64_t c = 0; c < d; ++c) {
                        const float qv = dc * pi[c] - acc[static_cast<size_t>(c)];
                        qi[c] = qv;
                        lpq[c] += static_cast<double>(pi[c]) * static_cast<double>(qv);
                    }
                }
            }
        }

        for (int64_t c = 0; c < d; ++c) {
            if (!active[static_cast<size_t>(c)]) { alpha_f[static_cast<size_t>(c)] = 0.0f; continue; }
            double pq = 0.0;
            for (int t = 0; t < n_threads; ++t) pq += tl_pq[static_cast<size_t>(t) * static_cast<size_t>(d) + static_cast<size_t>(c)];
            if (pq <= 1e-20 || !std::isfinite(pq)) {
                active[static_cast<size_t>(c)] = 0;
                alpha_f[static_cast<size_t>(c)] = 0.0f;
            } else {
                alpha_f[static_cast<size_t>(c)] = static_cast<float>(rz_old[static_cast<size_t>(c)] / pq);
                col_iters[static_cast<size_t>(c)] += 1;
            }
        }

        std::fill(tl_r.begin(), tl_r.end(), 0.0);
        std::fill(tl_rz.begin(), tl_rz.end(), 0.0);
#pragma omp parallel if(n >= 2000)
        {
            const int tid =
#ifdef _OPENMP
                omp_get_thread_num();
#else
                0;
#endif
            double* lr = tl_r.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
            double* lrz = tl_rz.data() + static_cast<size_t>(tid) * static_cast<size_t>(d);
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n; ++i) {
                const size_t base = static_cast<size_t>(i) * static_cast<size_t>(d);
                for (int64_t c = 0; c < d; ++c) {
                    const float al = alpha_f[static_cast<size_t>(c)];
                    if (al == 0.0f) continue;
                    const size_t idx = base + static_cast<size_t>(c);
                    ws_Xf[idx] += al * ws_Pf[idx];
                    const float rv = ws_Rf[idx] - al * ws_Qf[idx];
                    ws_Rf[idx] = rv;
                    const double rvd = static_cast<double>(rv);
                    lr[c] += rvd * rvd;
                    lrz[c] += rvd * static_cast<double>(inv_diag * rv);
                }
            }
        }

        active_count = 0;
        for (int64_t c = 0; c < d; ++c) {
            if (!active[static_cast<size_t>(c)]) { beta_f[static_cast<size_t>(c)] = 0.0f; continue; }
            double rn = 0.0, rz_new = 0.0;
            for (int t = 0; t < n_threads; ++t) {
                const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(d) + static_cast<size_t>(c);
                rn += tl_r[idx]; rz_new += tl_rz[idx];
            }
            if (rn <= tol2[static_cast<size_t>(c)] || rz_old[static_cast<size_t>(c)] <= 1e-24) {
                active[static_cast<size_t>(c)] = 0;
                beta_f[static_cast<size_t>(c)] = 0.0f;
            } else {
                beta_f[static_cast<size_t>(c)] = static_cast<float>(rz_new / rz_old[static_cast<size_t>(c)]);
                rz_old[static_cast<size_t>(c)] = rz_new;
                active_count += 1;
            }
        }

        if (active_count > 0) {
#pragma omp parallel for schedule(static) if(n >= 2000)
            for (int64_t i = 0; i < n; ++i) {
                const size_t base = static_cast<size_t>(i) * static_cast<size_t>(d);
                for (int64_t c = 0; c < d; ++c) {
                    if (!active[static_cast<size_t>(c)]) continue;
                    const size_t idx = base + static_cast<size_t>(c);
                    ws_Pf[idx] = inv_diag * ws_Rf[idx] + beta_f[static_cast<size_t>(c)] * ws_Pf[idx];
                }
            }
        }
    }

#pragma omp parallel for schedule(static) if(n >= 2000)
    for (size_t idx = 0; idx < nd; ++idx) X_f64[idx] = static_cast<double>(ws_Xf[idx]);

    int32_t tot_it = 0;
    double max_rel = 0.0;
    for (int64_t c = 0; c < d; ++c) {
        tot_it += col_iters[static_cast<size_t>(c)];
        double rn = 0.0;
        for (int t = 0; t < n_threads; ++t) rn += tl_r[static_cast<size_t>(t) * static_cast<size_t>(d) + static_cast<size_t>(c)];
        double rel = std::sqrt(rn) / (std::sqrt(b_norm2[static_cast<size_t>(c)]) + 1e-12);
        if (rel > max_rel) max_rel = rel;
    }
    if (out_max_rel_res) *out_max_rel_res = max_rel;
    if (out_total_iters) *out_total_iters = tot_it;
    return (active_count == 0) ? 0 : 1;
}
