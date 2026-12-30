#pragma once
#define EIGEN_DONT_PARALLELIZE
#define EIGEN_DONT_VECTORIZE
#include <Eigen/Dense>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include "realm_api.h"

namespace realm_fit {
using M = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using View = Eigen::Map<const M>;
using V = Eigen::VectorXd;
using I = std::vector<int32_t>;
using F = std::vector<float>;
using D = std::vector<double>;
using L = std::vector<int64_t>;
using Options = std::map<std::string, double>;
using Seed = uint64_t;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::invalid_argument(message);
}
int integer(const Options &opts, const char *key, int low = 1) {
    double x = opts.at(key);
    require(x >= low && x <= INT32_MAX && x == std::floor(x), key);
    return static_cast<int>(x);
}
double median(D &a) {
    if (a.empty())
        return 1.;
    auto mid = a.begin() + a.size() / 2;
    std::nth_element(a.begin(), mid, a.end());
    return a.size() % 2 ? *mid : (*mid + *std::max_element(a.begin(), mid)) * .5;
}
I order(int n, Seed seed) {
    I a(n);
    std::iota(a.begin(), a.end(), 0);
    std::mt19937_64 rng(seed);
    for (int i = n - 1; i > 0; --i) {
        uint64_t bound = uint64_t(i) + 1, threshold = (-bound) % bound, x;
        do {
            x = rng();
        } while (x < threshold);
        std::swap(a[i], a[x % bound]);
    }
    return a;
}
M center(M x) {
    x.rowwise() -= x.colwise().mean().eval();
    return x;
}
M orth(const M &x) { return x.householderQr().householderQ() * M::Identity(x.rows(), x.cols()); }
using Spectrum = Eigen::SelfAdjointEigenSolver<M>;
M top(const M &g, int k) {
    Spectrum e(g);
    require(e.info() == Eigen::Success, "Spectral decomposition failed");
    return e.eigenvectors().rightCols(k).rowwise().reverse();
}
void signs(M &z, M *w = nullptr) {
    for (int j = 0; j < z.cols(); ++j) {
        Eigen::Index ix;
        z.col(j).cwiseAbs().maxCoeff(&ix);
        if (z(ix, j) < 0) {
            z.col(j) *= -1.;
            if (w)
                w->col(j) *= -1.;
        }
    }
}
struct PackedRows {
    const int32_t *offsets = nullptr, *indices = nullptr;
    const float *single = nullptr;
    const double *real = nullptr;
    F mean, zeros;
    D squared;
    float factor = 1.f;

    float value(int p) const {
        return single ? single[p] : static_cast<float>(real[p]);
    }
    void fill(int i, float *out) const {
        std::copy(zeros.begin(), zeros.end(), out);
        for (int p = offsets[i]; p < offsets[i + 1]; ++p) {
            int j = indices[p];
            out[j] = (value(p) - mean[j]) * factor;
        }
    }
    double normalize(int n, int g) {
        int blocks = reduction_blocks(n >= 1024, g);
        mean.resize(g);
        {
            D sums(size_t(blocks) * g);
            for_blocks(n, blocks, [&](int block, int64_t first, int64_t last) {
                double *dest = sums.data() + size_t(block) * g;
                for (int p = offsets[first]; p < offsets[last]; ++p)
                    dest[indices[p]] += value(p);
            });
            for (int j = 0; j < g; ++j) {
                double sum = 0.;
                for (int b = 0; b < blocks; ++b)
                    sum += sums[size_t(b) * g + j];
                mean[j] = static_cast<float>(sum / n);
            }
        }
        zeros.resize(g);
        squared.resize(n);
        auto norm = [&]() {
            for (int j = 0; j < g; ++j)
                zeros[j] = (0.f - mean[j]) * factor;
            return block_sum(n, reduction_blocks(n >= 1024), [&](int, int64_t first, int64_t last) {
                F row(g);
                double total = 0.;
                for (int i = first; i < last; ++i) {
                    fill(i, row.data());
                    double sum = 0.;
                    for (double v : row)
                        sum += v * v;
                    squared[i] = sum;
                    total += sum;
                }
                return total;
            });
        };
        const double sq = norm();
        factor = static_cast<float>(1. / (std::sqrt(sq / n) + 1e-12));
        return norm();
    }
};
struct Design {
    int n, g;
    F data;
    float *dense = nullptr;
    PackedRows packed;
    template <class Use>
    void panels(const Use &use) const {
        if (dense) {
            use(0, n, dense);
            return;
        }
        int width = std::max(1, (32 * 1024 * 1024 / int(sizeof(float))) / g);
        F buffer(size_t(std::min(n, width)) * g);
        for (int first = 0; first < n;) {
            int count = std::min(width, n - first);
#pragma omp parallel for schedule(static) if (count > 1)
            for (int i = 0; i < count; ++i)
                packed.fill(first + i, buffer.data() + size_t(i) * g);
            use(first, count, buffer.data());
            first += count;
        }
    }
    L ip, ix;
    D mu;
    double scale = 1., norm2 = 0.;
    M gram;
    template <class Scalar>
    Design(int n, int g, const Scalar *raw, bool column_major, const int32_t *rows,
           const int32_t *cols, float *workspace = nullptr)
        : n(n), g(g) {
        size_t size = size_t(n) * g;
        if (rows && size_t(rows[n]) * 4 < size) {
            ip.assign(rows, rows + n + 1);
            if (ip[n])
                ix.assign(cols, cols + ip[n]);
            if (ip[n])
                data.assign(raw, raw + ip[n]);
            mu.resize(g);
            double sq = 0;
            realm_csr_col_stats_f32(n, g, ip.data(), ix.data(), data.data(), mu.data(), &sq);
            double offset = 0;
            for (double &v : mu) {
                v /= n;
                offset += v * v;
            }
            double centered = std::max(0., sq - n * offset);
            scale = 1. / (std::sqrt(centered / n) + 1e-12);
            norm2 = centered * scale * scale;
        } else if (rows && size > 64 * 1024 * 1024) {
            packed.offsets = rows;
            packed.indices = cols;
            if constexpr (std::is_same_v<Scalar, float>)
                packed.single = raw;
            else
                packed.real = raw;
            norm2 = packed.normalize(n, g);
        } else {
            if (rows) {
                data.resize(size);
#pragma omp parallel for schedule(static) if (size >= 100000)
                for (int i = 0; i < n; ++i)
                    for (int j = rows[i]; j < rows[i + 1]; ++j)
                        data[size_t(i) * g + cols[j]] = raw[j];
            } else if (column_major) {
                data.resize(size);
#pragma omp parallel for schedule(static) if (size >= 100000)
                for (int i = 0; i < n; i += 64)
                    for (int j = 0; j < g; ++j)
                        for (int r = i; r < std::min(i + 64, n); ++r)
                            data[size_t(r) * g + j] = raw[size_t(j) * n + r];
            } else if (!workspace)
                data.assign(raw, raw + size);
            dense = workspace ? workspace : data.data();
            D sums(g);
            F means(g);
            realm_f32_col_sum(n, g, dense, sums.data());
            for (int j = 0; j < g; ++j)
                means[j] = sums[j] / n;
            double sq = realm_f32_center_norm2(n, g, dense, means.data());
            norm2 = realm_f32_scale_norm2(n, g, dense,
                                          static_cast<float>(1. / (std::sqrt(sq / n) + 1e-12)));
        }
        require(std::isfinite(norm2), "Non-finite expression matrix");
        if (g <= 512 && n >= 2 * g) {
            gram = M::Zero(g, g);
            if (ip.empty()) {
                panels([&](int, int count, const float *panel) {
#pragma omp parallel for schedule(static, 1) if (size_t(n) * g >= 100000)
                    for (int start = 0; start < g; start += 8) {
                        int end = std::min(start + 8, g);
                        for (int i = 0; i < count; ++i) {
                            const float *row = panel + size_t(i) * g;
                            for (int j = start; j < end; ++j) {
                                double *out = gram.data() + size_t(j) * g;
                                double v = row[j];
#pragma omp simd
                                for (int k = 0; k <= j; ++k)
                                    out[k] += v * row[k];
                            }
                        }
                    }
                });
            } else {
                for (int i = 0; i < n; ++i)
                    for (auto a = ip[i]; a < ip[i + 1]; ++a)
                        for (auto b = ip[i]; b <= a; ++b)
                            gram(ix[a], ix[b]) += double(data[a]) * data[b];
                for (int j = 0; j < g; ++j)
                    for (int k = 0; k <= j; ++k)
                        gram(j, k) = (gram(j, k) - n * mu[j] * mu[k]) * scale * scale;
            }
            for (int j = 0; j < g; ++j)
                for (int k = 0; k < j; ++k)
                    gram(k, j) = gram(j, k);
        }
    }
    M product(const M &w, bool transpose = false) const {
        M out(transpose ? g : n, w.cols());
        if (packed.offsets && transpose) {
            transpose_product(n, g, w.cols(), [&](int i, F &row) {
                row.resize(g);
                packed.fill(i, row.data());
                return row.data();
            }, w.data(), out.data());
        } else if (packed.offsets) {
            panels([&](int first, int count, const float *panel) {
                realm_gemm_f32_xw(count, g, w.cols(), panel, w.data(),
                                  out.data() + size_t(first) * w.cols());
            });
        } else if (ip.empty()) {
            (transpose ? realm_gemm_f32_xtz : realm_gemm_f32_xw)(n, g, w.cols(), dense,
                                                                 w.data(), out.data());
        } else {
            (transpose ? realm_csr_t_spmm_centered_f32 : realm_csr_spmm_centered_f32)(
                n, g, w.cols(), ip.data(), ix.data(), data.data(), mu.data(), scale, w.data(),
                out.data());
        }
        return out;
    }
    D row_norms() const {
        if (packed.offsets)
            return packed.squared;
        D out(n);
        double offset = 0;
        for (double m : mu)
            offset += m * m;
#pragma omp parallel for schedule(static) if (n >= 2000)
        for (int i = 0; i < n; ++i) {
            double sum = offset;
            if (ip.empty()) {
                for (int j = 0; j < g; ++j) {
                    double v = dense[size_t(i) * g + j];
                    sum += v * v;
                }
            } else
                for (auto p = ip[i]; p < ip[i + 1]; ++p) {
                    double v = data[p];
                    sum += v * (v - 2. * mu[ix[p]]);
                }
            out[i] = sum * scale * scale;
        }
        return out;
    }
    M project(int k, Seed seed, const I &cols, M *basis = nullptr) const {
        int m = cols.size();
        auto expand = [&](const M &v) {
            if (m == g)
                return M(v);
            M w = M::Zero(g, v.cols());
            for (int i = 0; i < m; ++i)
                w.row(cols[i]) = v.row(i);
            return w;
        };
        M w;
        if (gram.size()) {
            M c(m, m);
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < m; ++j)
                    c(i, j) = gram(cols[i], cols[j]);
            w = expand(top(c, k));
        } else {
            int l = std::min({k + 10, n, m});
            std::mt19937_64 rng(seed);
            auto uniform = [&]() { return ((rng() >> 11) + .5) * 0x1p-53; };
            M r(m, l);
            for (Eigen::Index j = 0; j < r.size(); j += 2) {
                double radius = std::sqrt(-2. * std::log(uniform())),
                       angle = 6.2831853071795864769 * uniform();
                r.data()[j] = radius * std::cos(angle);
                if (j + 1 < r.size())
                    r.data()[j + 1] = radius * std::sin(angle);
            }
            M q = orth(product(expand(r)));
            for (int it = 0; it <= 2; ++it) {
                M v = product(q, true);
                M b(m, l);
                for (int j = 0; j < m; ++j)
                    b.row(j) = v.row(cols[j]);
                if (it < 2)
                    q = orth(product(expand(orth(b))));
                else {
                    Eigen::JacobiSVD<M> svd(b, Eigen::ComputeThinU);
                    require(svd.info() == Eigen::Success, "Randomized SVD failed");
                    w = expand(svd.matrixU().leftCols(k));
                }
            }
        }
        M z = product(w);
        signs(z, &w);
        if (basis)
            *basis = std::move(w);
        return z;
    }
};
struct Neighbors {
    using Pair = std::pair<double, int>;
    const M &x;
    I tree;
    void split(int first, int last, int axis) {
        if (last - first <= 24)
            return;
        int mid = (first + last) / 2;
        std::nth_element(tree.begin() + first, tree.begin() + mid, tree.begin() + last,
                         [&](int a, int b) {
                             return x(a, axis) == x(b, axis) ? a < b : x(a, axis) < x(b, axis);
                         });
        int next = (axis + 1) % x.cols();
        split(first, mid, next);
        split(mid + 1, last, next);
    }
    void search(int i, int first, int last, int axis, int k, std::vector<Pair> &heap) const {
        if (last - first > 24) {
            int mid = (first + last) / 2, next = (axis + 1) % x.cols();
            double gap = x(i, axis) - x(tree[mid], axis);
            add(i, tree[mid], k, heap);
            search(i, gap < 0 ? first : mid + 1, gap < 0 ? mid : last, next, k, heap);
            if (int(heap.size()) < k || gap * gap <= heap.front().first)
                search(i, gap < 0 ? mid + 1 : first, gap < 0 ? last : mid, next, k, heap);
            return;
        }
        for (int a = first; a < last; ++a)
            add(i, tree[a], k, heap);
    }
    void add(int i, int j, int k, std::vector<Pair> &heap) const {
        if (i == j)
            return;
        const double *a = x.data() + i * x.cols(), *b = x.data() + j * x.cols();
        double d2 = 0.;
        for (int t = 0; t < x.cols(); ++t) {
            double diff = a[t] - b[t];
            d2 += diff * diff;
        }
        Pair item(d2, j);
        if (int(heap.size()) == k) {
            if (item >= heap.front())
                return;
            std::pop_heap(heap.begin(), heap.end());
            heap.pop_back();
        }
        heap.push_back(item);
        std::push_heap(heap.begin(), heap.end());
    }
    void run(int k, Seed seed, int steps, bool spatial, L &index, D &dist) {
        int n = x.rows();
        size_t count = size_t(n) * k;
        index.resize(count);
        dist.resize(count);
        if (n > 8192 && !spatial && x.cols() > 3 && k <= 128) {
            F a(x.data(), x.data() + x.size()), b(count);
            realm_nndescent_knn_v3(n, x.cols(), a.data(), k, steps, seed, index.data(), b.data());
            std::copy(b.begin(), b.end(), dist.begin());
            return;
        }
        if (spatial || x.cols() <= 3) {
            tree.resize(n);
            std::iota(tree.begin(), tree.end(), 0);
            split(0, n, 0);
        }
#pragma omp parallel if (n >= 1000)
        {
            std::vector<Pair> heap;
            heap.reserve(k);
#pragma omp for schedule(static)
            for (int i = 0; i < n; ++i) {
                heap.clear();
                if (tree.empty())
                    for (int j = 0; j < n; ++j)
                        add(i, j, k, heap);
                else
                    search(i, 0, n, 0, k, heap);
                std::sort_heap(heap.begin(), heap.end());
                for (int j = 0; j < k; ++j) {
                    index[size_t(i) * k + j] = heap[j].second;
                    dist[size_t(i) * k + j] = std::sqrt(heap[j].first);
                }
            }
        }
    }
};
struct Graph {
    L ip, ix, rev;
    D v;
    I ix32;
    double ratio = 0.;
    Graph() = default;
    Graph(const M &x, int requested, Seed seed, bool local = true, bool spatial = false,
          int steps = 5) {
        int n = x.rows(), k = std::min(requested, n - 1);
        require(k > 0 && x.cols() > 0 && x.allFinite(), "Invalid nearest-neighbor input");
        L idx;
        D dist;
        Neighbors{x, {}}.run(k, seed, steps, spatial, idx, dist);
        D pos;
        pos.reserve(dist.size());
        for (double z : dist)
            if (z > 0)
                pos.push_back(z);
        double bandwidth = std::max(median(pos), 1e-8);
        if (spatial && k >= 6) {
            D r(n);
            for (int i = 0; i < n; ++i)
                r[i] = dist[size_t(i) * k + 5] / std::max(dist[size_t(i) * k], 1e-12);
            ratio = median(r);
        }
        L raw(n + 1);
        ip.resize(n + 1);
        auto size = realm_knn_sym_csr_count(n, k, idx.data(), raw.data());
        ix.resize(size);
        v.resize(size);
        realm_knn_sym_csr_build(n, k, idx.data(), dist.data(), bandwidth, raw.data(), ip.data(),
                                ix.data(), v.data(), local);
        ix.resize(ip[n]);
        v.resize(ip[n]);
    }
    void reverse() {
        rev.resize(ix.size());
        realm_compute_rev_indices_csr(ip.size() - 1, ip.data(), ix.data(), rev.data());
    }
};
struct Fold {
    M pred, err;
    double r2;
    Fold(const M &a, M b, const I &rows) {
        int n = a.rows(), d = a.cols();
        for (int j = 0; j < d; ++j)
            b.col(j) /= std::max(1e-6, b.col(j).norm() / std::sqrt(double(n)));
        pred.resize(n, d);
        for (int f = 0; f < 2; ++f) {
            int start = f ? n / 2 : 0, stop = f ? n : n / 2, len = std::min(stop - start, 16384);
            M x(len, d), y(len, d);
            for (int i = 0; i < len; ++i) {
                x.row(i) = a.row(rows[start + i]);
                y.row(i) = b.row(rows[start + i]);
            }
            M g = x.transpose() * x;
            g.diagonal().array() += std::max(1e-6, .01 * g.trace() / d);
            M coef = g.llt().solve(x.transpose() * y);
#pragma omp parallel for schedule(static) if (n > 8192)
            for (int i = 0; i < n; ++i)
                if (i < start || i >= stop)
                    pred.row(rows[i]).noalias() = a.row(rows[i]) * coef;
        }
        err = b - pred;
        r2 = std::clamp(1. - err.squaredNorm() / err.size(), 0., 1.);
    }
    double score(const Graph &graph) const {
        M diff(pred.rows(), pred.cols());
        realm_row_norm_spmv_f64(pred.rows(), pred.cols(), graph.ip.data(), graph.ix.data(),
                                graph.v.data(), pred.data(), diff.data());
        diff -= pred;
        return std::clamp((diff.array() * err.array()).sum() / (diff.squaredNorm() + 1e-12), 0.,
                          1.);
    }
};
struct Calibration {
    double omega = 0., lam = 3.5, r2 = .5, alpha = 0.;
    int k = 6;
    Graph graph;
    Calibration(const Design &x, const M &xy, Seed seed, const Options &cfg) {
        int n = x.n, g = x.g;
        if (xy.size()) {
            bool automatic = cfg.at("k_spat") < 0;
            k = std::min(n - 1, automatic ? 6 : integer(cfg, "k_spat"));
            bool local = cfg.at("local_bandwidth");
            graph = Graph(xy, k, seed, local, true);
            bool compare = automatic && graph.ratio >= 1.65 && n >= 16;
            if (n >= 6 && g >= 4 &&
                (compare || cfg.at("omega") < 0 || cfg.at("lam") < 0 ||
                 cfg.at("spatial_gate_eta") > 0)) {
                int d = std::min({20, std::max(5, n / 50), n - 1, g / 2});
                auto genes = order(g, seed + 101), rows = order(n, seed + 77);
                M z1 = center(x.project(d, seed + 101, I(genes.begin(), genes.begin() + g / 2)));
                M z2 = center(x.project(d, seed + 202, I(genes.begin() + g / 2, genes.end())));
                Fold ab(z1, z2, rows), ba(z2, z1, rows);
                auto score = [&](const Graph &a) { return .5 * (ab.score(a) + ba.score(a)); };
                alpha = score(graph);
                if (compare) {
                    Graph other(xy, 15, seed, local, true);
                    double b = score(other);
                    if (b > alpha) {
                        alpha = b;
                        graph = std::move(other);
                        k = 15;
                    }
                }
                r2 = .5 * (ab.r2 + ba.r2);
                omega = std::min(.65, 2. * alpha / (1. + alpha));
                lam = std::clamp(3.5 * ((1. - r2) / .45), 2.5, 9.);
            }
            if (cfg.at("omega") >= 0)
                omega = cfg.at("omega");
        }
        if (cfg.at("lam") >= 0)
            lam = cfg.at("lam");
    }
};
M polar(const M &a) {
    Eigen::JacobiSVD<M> svd(a, Eigen::ComputeThinU | Eigen::ComputeThinV);
    require(svd.info() == Eigen::Success, "Polar decomposition failed");
    return svd.matrixU() * svd.matrixV().transpose();
}
M basis(const M &z) {
    M c = center(z);
    M g = c.transpose() * c;
    Eigen::LLT<M> factor(g);
    if (factor.info() != Eigen::Success || factor.rcond() < 1e-7)
        return orth(c);
    return factor.matrixL().solve(c.transpose()).transpose();
}
double penalty(const M &z, double p, double k, M *tangent) {
    if (k <= 0.)
        return 0.;
    M a = center(z);
    Spectrum e(a.transpose() * a);
    require(e.info() == Eigen::Success, "Dispersion eigensolver failed");
    V s = e.eigenvalues().cwiseMax(1e-18).cwiseSqrt(), m(s.size());
    double f = std::max(.03 * s[s.size() - 1], 1e-12), val = 0.;
    for (int i = 0; i < s.size(); ++i) {
        val += std::pow(s[i], p);
        m[i] = s[i] > f ? std::pow(s[i], p - 2.) : std::pow(f, p - 2.) * (s[i] / f);
    }
    if (tangent) {
        M b = e.eigenvectors() * m.asDiagonal() * e.eigenvectors().transpose();
        *tangent = (.5 * k * p) * (a * b);
    }
    return -k * val;
}
M readout(const M &a, const M &b, const D &weights, double alpha) {
    int n = a.rows(), d = a.cols(), width = b.size() ? 2 * d : d;
    M aug(n, width);
    auto put = [&](const M &view, int offset) {
        auto part = aug.middleCols(offset, d);
        part = view.rowwise() - view.colwise().mean();
        part /= part.norm() + 1e-12;
    };
    put(a, 0);
    if (b.size()) {
        put(b, d);
        for (int i = 0; i < n; ++i) {
            double t = std::clamp(weights[i] * .5, 0., .5);
            aug.row(i).head(d) *= std::sqrt(1. - t);
            aug.row(i).tail(d) *= std::sqrt(t);
        }
    }
    Spectrum e(aug.transpose() * aug);
    require(e.info() == Eigen::Success, "Readout eigensolver failed");
    M z = aug * e.eigenvectors().rightCols(d).rowwise().reverse();
    for (int i = 0; i < d; ++i)
        z.col(i) *= std::pow(std::sqrt(std::max(e.eigenvalues()[width - 1 - i], 1e-12)), -alpha);
    signs(z);
    z /= std::sqrt(z.squaredNorm() / z.size()) + 1e-12;
    return z;
}
M groups(const M &z, Seed seed, double resolution) {
    int n = z.rows();
    Graph g(z, 15, seed + 17, true, false, 3);
    L labels(n);
    int k = realm_fast_louvain_csr(n, g.ip.data(), g.ix.data(), g.v.data(), resolution, seed,
                                   labels.data());
    if (k < 2) {
        M c = center(z);
        V proj = c * top(c.transpose() * c, 1);
        D values(proj.data(), proj.data() + n);
        double mid = median(values);
        int count = 0;
        for (int i = 0; i < n; ++i) {
            labels[i] = proj[i] > mid;
            count += labels[i];
        }
        if (!count || count == n)
            for (int i = 0; i < n; ++i)
                labels[i] = i % 2;
        k = 2;
    }
    k = std::min(k, 32);
    M p = M::Constant(n, k, 1e-4 / k);
    for (int i = 0; i < n; ++i) {
        p(i, std::min<int>(k - 1, labels[i])) += 1.;
        p.row(i) /= p.row(i).sum();
    }
    return p;
}
struct Subspace {
    M mean, v, rho;
    I ranks;
    int r = 1;
    Subspace() = default;
    Subspace(const M &z, const M &p, const Options &cfg) {
        int n = z.rows(), d = z.cols(), k = p.cols();
        int rank = integer(cfg, "subspace_rank", 0);
        double shrink = cfg.at("eb_shrink");
        r = std::max(1, std::min(rank, d - 1));
        mean.resize(k, d);
        v = M::Zero(k * r, d);
        rho = M::Zero(k, r);
        ranks.resize(k);
        M cov(k, d * d);
        D ne(k);
        I na(k);
        realm_macro_stats_csr_v3(n, d, k, z.data(), p.data(), mean.data(), cov.data(), ne.data(),
                                 na.data());
        if (!rank)
            return;
        for (int j = 0; j < k; ++j) {
            View a(cov.row(j).data(), d, d);
            Spectrum e(a);
            require(e.info() == Eigen::Success, "Local eigensolver failed");
            int count = std::clamp(cfg.at("adaptive_rank") ? int(ne[j] / d) : na[j] - 1, 1, r);
            ranks[j] = count;
            double noise = d > count ? e.eigenvalues().head(d - count).cwiseMax(0.).mean() : 0.;
            for (int f = 0; f < count; ++f) {
                rho(j, f) = std::clamp(
                    1. - shrink * noise / std::max(e.eigenvalues()[d - 1 - f], 1e-12), 0., 1.);
                v.row(j * r + f) = e.eigenvectors().col(d - 1 - f).transpose();
            }
        }
    }
    M distances(const M &z, double *gap = nullptr) const {
        M a(z.rows(), mean.rows());
        realm_macro_eb_eval_d2(z.rows(), z.cols(), mean.rows(), r, z.data(), mean.data(), v.data(),
                               rho.data(), ranks.data(), a.data(), gap);
        return a;
    }
    double residual(const M &z, const M &p, M *target = nullptr) const {
        if (target)
            target->resizeLike(z);
        return realm_macro_eb_target_and_energy(z.rows(), z.cols(), mean.rows(), r, z.data(),
                                                mean.data(), v.data(), rho.data(), ranks.data(),
                                                p.data(), target ? target->data() : nullptr);
    }
};
struct Solver {
    bool mixed, converged = true;
    int iterations = 0, last = 0;
    double residual = 0;
    F inv, weights, xf, rf, pf, qf;
    D wr, wp, wq, ww;
    explicit Solver(bool mixed) : mixed(mixed) {}
    M solve(const Graph &g, const D &values, const M &rhs, const M *start, double gamma, double lam,
            double tol) {
        int n = rhs.rows(), d = rhs.cols(), rc;
        M z = start ? *start : M::Zero(n, d);
        if (mixed) {
            inv.resize(n);
            weights.resize(values.size());
            xf.resize(z.size());
            rf.resize(z.size());
            pf.resize(z.size());
            qf.resize(z.size());
            rc = realm_block_pcg_csr_f32_ws(n, d, g.ip.data(), g.ix32.data(), values.data(), gamma,
                                            lam, rhs.data(), z.data(), tol, 200, &residual, &last,
                                            inv.data(), weights.data(), xf.data(), rf.data(),
                                            pf.data(), qf.data());
        } else {
            wr.resize(z.size());
            wp.resize(z.size());
            wq.resize(z.size());
            ww.resize(values.size());
            rc = realm_block_pcg_csr_ext2(n, d, g.ip.data(), g.ix.data(), values.data(), gamma,
                                          nullptr, lam, rhs.data(), z.data(), tol, 300, &residual,
                                          &last, 0., nullptr, nullptr, nullptr, wr.data(),
                                          wp.data(), wq.data(), ww.data());
        }
        require(rc >= 0 && z.allFinite(), "Invalid conjugate gradient solution");
        iterations += last;
        converged = converged && rc == 0;
        return z;
    }
};
struct Weights {
    D expr, space, fused, trust;
    EdgeKL kl{};
};
struct Networks {
    Graph expr, space, combined;
    L to_e, to_s;
    int n, d;
    double omega, lam, eta_e = 1., eta_s = 1., be = 0., bs = 0., eta_w = 0.;
    D noise;
    Networks(Graph e, Calibration &cal, int d)
        : expr(std::move(e)), space(std::move(cal.graph)), n(expr.ip.size() - 1), d(d),
          omega(cal.omega), lam(cal.lam) {
        if (space.ip.empty())
            space.ip.resize(n + 1);
        expr.reverse();
        space.reverse();
        auto &u = combined;
        u.ip.resize(n + 1);
        realm_build_union_count_csr(n, expr.ip.data(), expr.ix.data(), space.ip.data(),
                                    space.ix.data(), u.ip.data());
        auto m = u.ip[n];
        u.ix.resize(m);
        to_e.resize(m);
        to_s.resize(m);
        realm_build_union_fill_csr(n, expr.ip.data(), expr.ix.data(), space.ip.data(),
                                   space.ix.data(), u.ip.data(), u.ix.data(), to_e.data(),
                                   to_s.data());
        u.ix32.assign(u.ix.begin(), u.ix.end());
        space.ix32.assign(space.ix.begin(), space.ix.end());
    }
    void combine(Weights &a) const {
        auto &u = combined;
        a.fused.resize(u.ix.size());
        a.kl = edge_kl(n, expr.ip.data(), a.expr.data(), expr.v.data(), space.ip.data(),
                       space.ix.data(), a.space.data(), space.v.data(), omega, noise.data());
        if (eta_w > 0)
            realm_fuse_union_per_cell(n, u.ip.data(), u.ix32.data(), to_e.data(), a.expr.data(),
                                      to_s.data(), a.space.data(), a.trust.data(), a.fused.data());
        else
            realm_fuse_union_gather(a.fused.size(), to_e.data(), a.expr.data(), to_s.data(),
                                    a.space.data(), omega, a.fused.data());
    }
    int components(const Weights &a) const {
        return realm_count_positive_components(n, combined.ip.data(), combined.ix.data(),
                                               a.fused.data());
    }
    M normalized(const Weights &a, const M &z) const {
        M zd(n, d);
        realm_degree_normalize_z(n, d, combined.ip.data(), a.fused.data(), z.data(), zd.data(),
                                 nullptr);
        return zd;
    }
    void temperatures(const Design &x, const M &z, const M &xw, const Weights &a, double r2,
                      const Options &cfg) {
        M zd = normalized(a, z);
        auto temperature = [&](const Graph &g, double scale) {
            D dist(g.ix.size());
            realm_edge_dist2_csr(n, d, g.ip.data(), g.ix.data(), zd.data(), dist.data());
            for (double &v : dist)
                v *= .5 * lam;
            return std::max(1e-6, scale * median(dist));
        };
        eta_e = temperature(expr, cfg.at("tilde_eta_e"));
        if (!space.v.empty())
            eta_s = temperature(space, cfg.at("tilde_eta_s"));
        if (cfg.at("use_macro")) {
            be = cfg.at("beta") * eta_e;
            if (!space.v.empty())
                bs = cfg.at("beta") * eta_s;
        }
        if (space.v.empty())
            return;
        double snr = std::clamp((r2 - .14) / .05, 0., 1.), k = cfg.at("spatial_noise_kappa");
        if (k > 0 && snr < 1. - 1e-12) {
            D r = x.row_norms();
            for (int i = 0; i < n; ++i)
                r[i] = std::max(0., r[i] - 2. * z.row(i).dot(xw.row(i)) + z.row(i).squaredNorm());
            D tmp = r;
            double mid = median(tmp);
            if (mid > 1e-12) {
                noise.resize(n);
                for (int i = 0; i < n; ++i)
                    noise[i] = 1. + k * (1. - snr) * std::clamp(r[i] / mid, .25, 3.);
            }
        }
        if (omega > 1e-6 && snr > 1e-3 && cfg.at("spatial_gate_eta") > 0) {
            D row(n);
            realm_row_dirichlet_energy(n, d, expr.ip.data(), expr.ix.data(), expr.v.data(),
                                       zd.data(), lam, row.data());
            eta_w = std::max(1e-6, (cfg.at("spatial_gate_eta") / snr) * median(row));
        }
    }
    double energy(const Weights &w, const M &z, const M &p) const {
        double edge = edge_energy_with_kl(
            n, d, p.cols(), combined.ip.data(), combined.ix.data(), w.fused.data(), expr.ip.data(),
            expr.ix.data(), w.expr.data(), space.ip.data(), space.ix.data(), w.space.data(),
            z.data(), p.data(), omega, lam, eta_e, eta_s, be, bs, nullptr, nullptr,
            w.kl.expression, w.kl.spatial);
        if (eta_w <= 0)
            return edge;
        double kl = 0., q = std::clamp(omega, 1e-12, 1. - 1e-12);
        for (double t : w.trust) {
            double v = std::clamp(t, 1e-12, 1. - 1e-12);
            kl += v * std::log(v / q) + (1. - v) * std::log((1. - v) / (1. - q));
        }
        return edge + eta_w * kl;
    }
    double update(const Weights &old, const M &z, const M &p, double before, Weights &next) const {
        M zd = normalized(old, z);
        auto gibbs = [&](const Graph &g, double b, double eta, const double *temp) {
            D v(g.ix.size());
            if (!v.empty())
                realm_gibbs_update_csr_ext(n, d, p.cols(), g.ip.data(), g.ix.data(), g.rev.data(),
                                           g.v.data(), zd.data(), p.data(), lam, b, eta, nullptr,
                                           nullptr, nullptr, temp, v.data());
            return v;
        };
        D e = gibbs(expr, be, eta_e, nullptr), s = gibbs(space, bs, eta_s, noise.data()), gate(n);
        if (eta_w > 0)
            realm_per_cell_spatial_gate(n, d, expr.ip.data(), expr.ix.data(), e.data(),
                                        space.ip.data(), space.ix.data(), s.data(), zd.data(), lam,
                                        omega, eta_w, gate.data());
        for (double alpha = 1.; alpha >= 1. / 32; alpha *= .5) {
            auto blend = [&](const D &a, const D &b, D &out) {
                out.resize(a.size());
                if (!a.empty())
                    realm_blend_weights_csr(a.size(), a.data(), b.data(), alpha, out.data());
            };
            blend(old.expr, e, next.expr);
            blend(old.space, s, next.space);
            if (eta_w > 0)
                blend(old.trust, gate, next.trust);
            else
                next.trust = old.trust;
            combine(next);
            double trial = energy(next, z, p);
            if (std::isfinite(trial) && trial <= before + 1e-8)
                return alpha;
        }
        return 0.;
    }
    M membership(const M &dist, const M &p, const Weights &w, double gamma, double tau, int steps,
                 int *source) const {
        M candidate(n, p.cols());
        realm_macro_p_update_coupled(n, p.cols(), dist.data(), p.data(), expr.ip.data(),
                                     expr.ix.data(), w.expr.data(), space.ip.data(),
                                     space.ix.data(), w.space.data(), omega, gamma, tau, be, bs,
                                     steps, candidate.data());
        if (!source)
            return candidate;
        auto objective = [&](const M &a) {
            return realm_macro_p_obj_from_d2(
                n, p.cols(), dist.data(), a.data(), expr.ip.data(), expr.ix.data(), w.expr.data(),
                space.ip.data(), space.ix.data(), w.space.data(), omega, gamma, tau, be, bs);
        };
        double limit = objective(p) + 1e-9;
        for (int i = 0; i < 6; ++i) {
            double trial = objective(candidate);
            if (std::isfinite(trial) && trial <= limit) {
                *source = i ? 2 : 1;
                return candidate;
            }
            candidate = .5 * (candidate + p);
        }
        return p;
    }
};
struct Output {
    M z, core, w, history, trust, stats;
    Graph graphs[3];
};
struct State {
    M z, w, xw, p, target, tangent;
    Subspace sub;
    double energy = 0., edge = 0.;
};
void fit(Output &out, const Design &x, Calibration &cal, Seed seed, const Options &cfg) {
    int n = x.n, g = x.g, d = std::min({integer(cfg, "d"), n - 1, g});
    bool edges = cfg.at("update_edges"), update_basis = cfg.at("update_basis"),
         macro = cfg.at("use_macro"), freeze = cfg.at("freeze_p");
    int rounds = edges || update_basis || macro ? integer(cfg, "max_iters") : 1;
    bool spatial = !cal.graph.v.empty(), inexact = cfg.at("inexact_cg");
    double lam = cal.lam, gamma = macro ? cfg.at("gamma") : 0., tol = cfg.at("cg_tol");
    int steps = integer(cfg, "p_inner_steps", 0);
    State a;
    I all(g);
    std::iota(all.begin(), all.end(), 0);
    M proj = x.project(std::min({std::max(20, d), n - 1, g}), seed, all, &a.w);
    a.w.conservativeResize(g, d);
    Networks net(Graph(proj, integer(cfg, "k_expr"), seed, cfg.at("local_bandwidth")), cal, d);
    proj.resize(0, 0);
    Weights weights{net.expr.v, net.space.v, {}, D(n, cal.omega)};
    net.combine(weights);
    Solver solver(cfg.at("mixed_precision_pcg"));
    a.z = solver.solve(net.combined, weights.fused, x.product(a.w), nullptr, 0., lam,
                       inexact && rounds > 1 ? std::max(tol, 5e-4) : tol);
    double sref = std::sqrt(center(a.z).squaredNorm() / d) + 1e-12;
    double power = cfg.at("schatten_p");
    double kappa =
        rounds > 1 ? cfg.at("schatten_kappa_lam") * lam * std::pow(sref, 2. - power) : 0.;
    a.w = polar(x.product(a.z, true));
    a.xw = x.product(a.w);
    if (edges && rounds > 1)
        net.temperatures(x, a.z, a.xw, weights, cal.r2, cfg);
    double tau = .05;
    if (macro) {
        a.p = groups(a.z, seed, cfg.at("macro_resolution"));
        a.sub = Subspace(a.z, a.p, cfg);
        D gap(n);
        M dist = a.sub.distances(a.z, gap.data());
        tau = std::max(cfg.at("tilde_tau") * gamma * (median(gap) + 1e-6), 1e-6);
        if (!freeze)
            a.p = net.membership(dist, a.p, weights, gamma, tau, steps, nullptr);
    }
    auto evaluate = [&](State &b, const Weights &w) {
        double recon = x.norm2 - 2. * (b.z.array() * b.xw.array()).sum() + b.z.squaredNorm();
        b.edge = net.energy(w, b.z, b.p);
        double cost = 0.;
        if (macro) {
            double res = b.sub.residual(b.z, b.p, &b.target);
            if (gamma > 0)
                cost = gamma * res + tau * realm_p_entropy(n, b.p.cols(), b.p.data());
        }
        b.energy = recon + penalty(b.z, power, kappa, &b.tangent) + b.edge + cost;
    };
    evaluate(a, weights);
    require(std::isfinite(a.energy), "Initial energy is not finite");
    M q = basis(a.z);
    int components = net.components(weights);
    std::vector<double> log;
    auto record = [&](double drop, double delta, int c, double proposal, double step, int src,
                      bool rollback) {
        log.insert(log.end(),
                   {double(log.size() / 11), a.energy, drop, delta, double(c), solver.residual,
                    double(solver.last), proposal, step, double(src), double(rollback)});
    };
    record(0., 0., components, a.energy, 0., 0, false);
    Weights candidate;
    for (int it = 1; it < rounds; ++it) {
        int source = 0;
        double step = edges ? net.update(weights, a.z, a.p, a.edge, candidate) : 0.;
        bool changed = step > 0.;
        auto &trial = changed ? candidate : weights;
        M rhs = a.xw;
        if (macro)
            rhs += gamma * a.target;
        if (a.tangent.size())
            rhs += a.tangent;
        State b;
        double cutoff = inexact && it < rounds - 1 ? std::max(tol, it <= 2 ? 2e-3 : 5e-4) : tol;
        b.z = solver.solve(net.combined, trial.fused, rhs, cfg.at("warm_start") ? &a.z : nullptr,
                           gamma, lam, cutoff);
        rhs.resize(0, 0);
        if (update_basis) {
            b.w = polar(x.product(b.z, true));
            b.xw = x.product(b.w);
        } else {
            b.w = a.w;
            b.xw = a.xw;
        }
        if (macro) {
            b.sub = Subspace(b.z, a.p, cfg);
            double residual = b.sub.residual(b.z, a.p);
            if (!std::isfinite(residual) || residual > a.sub.residual(b.z, a.p) + 1e-9)
                b.sub = a.sub;
            b.p = freeze ? a.p
                         : net.membership(b.sub.distances(b.z), a.p, trial, gamma, tau, steps,
                                          &source);
        }
        evaluate(b, trial);
        double prev = a.energy, delta = 0.;
        double proposal = b.energy;
        bool rollback = !std::isfinite(proposal) || proposal > prev + 1e-8;
        if (!rollback) {
            M next = basis(b.z);
            delta = std::sqrt(std::max(0., 1. - (next.transpose() * q).squaredNorm() / d));
            if (std::abs(delta - cfg.at("subspace_tol")) < 1e-7 || delta < 1e-6) {
                M qa = orth(center(a.z)), qb = orth(center(b.z));
                delta = std::sqrt(std::max(0., 1. - (qb.transpose() * qa).squaredNorm() / d));
            }
            q = std::move(next);
            a = std::move(b);
            if (changed)
                std::swap(weights, candidate);
        }
        double drop = (prev - a.energy) / (std::abs(prev) + 1e-12);
        record(drop, delta, cfg.at("check_connectivity") ? net.components(weights) : components,
               proposal, step, source, rollback);
        if (it >= 4 && std::abs(drop) < cfg.at("energy_tol") && delta < cfg.at("subspace_tol"))
            break;
    }
    candidate = Weights{};
    log[log.size() - 7] = net.components(weights);
    out.history = View(log.data(), log.size() / 11, 11);
    int groups_count = a.p.cols();
    a.p.resize(0, 0);
    a.target.resize(0, 0);
    a.tangent.resize(0, 0);
    q.resize(0, 0);
    int mode = int(cfg.at("dual_readout"));
    if (!mode)
        out.z = a.z;
    else if (spatial && cal.omega > 0) {
        double cutoff = inexact ? std::max(tol, 5e-4) : tol;
        M first = solver.solve(net.combined, weights.fused, a.z, &a.z, 0., .4 * lam, cutoff);
        M second =
            solver.solve(net.space, weights.space, mode == 2 ? a.xw : a.z, &a.z, 0., lam, cutoff);
        out.z = readout(first, second, weights.trust, cfg.at("alpha_temper"));
    } else
        out.z = readout(a.z, M(), {}, cfg.at("alpha_temper"));
    require(out.z.allFinite(), "Non-finite embedding");
    out.core = std::move(a.z);
    out.w = std::move(a.w);
    if (spatial)
        out.trust = View(weights.trust.data(), n, 1);
    out.stats(0, 5) = groups_count;
    out.stats(0, 6) = solver.iterations;
    out.stats(0, 7) = solver.converged;
    if (cfg.at("return_graphs")) {
        auto save = [&](int i, Graph &g, D &v) {
            out.graphs[i].ip = std::move(g.ip);
            out.graphs[i].ix = std::move(g.ix);
            out.graphs[i].v = std::move(v);
        };
        save(0, net.combined, weights.fused);
        save(1, net.expr, weights.expr);
        if (spatial)
            save(2, net.space, weights.space);
    }
}
}
extern "C" void *realm_fit_run(int mode, int n, int g, const void *input, int layout,
                               const int32_t *rows, const int32_t *cols, int ndim,
                               const double *coords, int count, const char **keys,
                               const double *values, char *error, int capacity) {
    using namespace realm_fit;
    try {
        require(mode >= 0 && mode <= 2, "Invalid operation mode");
        Options cfg;
        for (int j = 0; j < count; ++j) {
            require(std::isfinite(values[j]), "Options must be finite");
            cfg.emplace(keys[j], values[j]);
        }
        auto out = std::make_unique<Output>();
        Seed seed = integer(cfg, "seed", 0);
        require(n >= 2 && g > 0, "Expected at least two observations and one feature");
        require(layout >= REALM_ROW_F64 && layout <= REALM_INPLACE_F32, "Invalid input layout");
        const double *x = static_cast<const double *>(input);
        if (mode == 2) {
            require(layout <= REALM_COL_F64 && !rows, "Graph input must be dense double precision");
            M z;
            if (layout == REALM_COL_F64)
                z = View(x, g, n).transpose();
            else
                z = View(x, n, g);
            out->graphs[0] = Graph(z, integer(cfg, "k_expr"), seed, cfg.at("local_bandwidth"));
            return out.release();
        }
        require(n >= 3 && g >= 2, "Expected at least three observations and two features");
        for (const char *key : {"local_bandwidth", "adaptive_rank", "freeze_p", "update_edges",
                                "update_basis", "use_macro", "warm_start", "check_connectivity",
                                "return_graphs", "mixed_precision_pcg", "inexact_cg"})
            if (cfg.count(key))
                require(cfg.at(key) == 0. || cfg.at(key) == 1., key);
        for (const char *key : {"spatial_noise_kappa", "energy_tol", "subspace_tol", "eb_shrink",
                                "spatial_gate_eta", "schatten_kappa_lam", "gamma", "beta"})
            if (cfg.count(key))
                require(cfg.at(key) >= 0., key);
        if (mode == 0)
            require(cfg.at("cg_tol") > 0., "cg_tol");
        Design design = layout >= REALM_ROW_F32
                            ? Design(n, g, static_cast<const float *>(input), false, rows, cols,
                                     layout == REALM_INPLACE_F32 ? const_cast<float *>(static_cast<const float *>(input)) : nullptr)
                            : Design(n, g, x, layout == REALM_COL_F64, rows, cols);
        M xy;
        if (ndim && cfg.at("omega") != 0.)
            xy = View(coords, n, ndim);
        Calibration cal(design, xy, seed, cfg);
        out->stats.resize(1, 8);
        out->stats << cal.alpha, cal.r2, cal.omega, cal.lam, cal.k, 0., 0., 1.;
        if (mode == 0)
            fit(*out, design, cal, seed, cfg);
        return out.release();
    } catch (const std::exception &e) {
        std::snprintf(error, capacity, "%s", e.what());
    } catch (...) {
        std::snprintf(error, capacity, "Native fitting failed");
    }
    return nullptr;
}
extern "C" void realm_fit_free(void *handle) { delete static_cast<realm_fit::Output *>(handle); }
extern "C" const double *realm_fit_array(void *handle, int index, int *rows, int *cols) {
    auto &a = *static_cast<realm_fit::Output *>(handle);
    const realm_fit::M *fields[] = {&a.z, &a.w, &a.core, &a.trust, &a.history, &a.stats};
    const auto &m = *fields[index];
    *rows = m.rows();
    *cols = m.cols();
    return m.data();
}
extern "C" const double *realm_fit_graph(void *handle, int index, const int64_t **ip,
                                         const int64_t **ix) {
    auto &g = static_cast<realm_fit::Output *>(handle)->graphs[index];
    *ip = g.ip.data();
    *ix = g.ix.data();
    return g.v.data();
}
