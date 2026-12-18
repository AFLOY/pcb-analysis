#include "pcbcore/linalg/gmres.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace pcbcore::linalg {

void arnoldi_orthogonalize_cgs2(const std::complex<double>* const V, const std::int64_t count,
                                const std::int64_t n, std::complex<double>* const w,
                                std::complex<double>* const h_out, double& h0_out, double& h1_out,
                                const int threads) {
    using Complex = std::complex<double>;
    constexpr double kDgksEta = 0.7071067811865476;  // 1 / sqrt(2)
    constexpr std::int64_t kBlock = 4096;

    if (n <= 0) {
        for (std::int64_t k = 0; k < count; ++k) {
            h_out[k] = Complex(0.0, 0.0);
        }
        h0_out = 0.0;
        h1_out = 0.0;
        return;
    }

    // Fixed-size blocks summed in fixed block order make the reduction
    // bit-identical across every thread count (1, 2, 4, 8, 32, ...).
    const std::int64_t nblocks = (n + kBlock - 1) / kBlock;
    int team = 1;
#ifdef _OPENMP
    if (threads > 1 && nblocks > 1) {
        team = static_cast<int>(std::min<std::int64_t>(threads, nblocks));
        if (team < 1) {
            team = 1;
        }
    }
#else
    (void)threads;
#endif

    const auto stride = static_cast<std::size_t>(n);
    const auto cols = static_cast<std::size_t>(count);
    const auto nb = static_cast<std::size_t>(nblocks);
    std::vector<double> blk_re(nb * cols, 0.0);
    std::vector<double> blk_im(nb * cols, 0.0);
    std::vector<double> blk_nrm(nb, 0.0);
    std::vector<Complex> corr(cols, Complex(0.0, 0.0));
    double h0 = 0.0;
    double h1 = 0.0;

    for (std::size_t k = 0; k < cols; ++k) {
        h_out[k] = Complex(0.0, 0.0);
    }

#ifdef _OPENMP
#pragma omp parallel num_threads(team) if (team > 1)
#endif
    {
        // Pass 0 & 1a: ||w||_2 and h[k] = <V_k, w> per fixed block
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (std::int64_t b = 0; b < nblocks; ++b) {
            const std::int64_t i0 = b * kBlock;
            const std::int64_t i1 = std::min(i0 + kBlock, n);
            double n0 = 0.0;
            for (std::int64_t i = i0; i < i1; ++i) {
                const double wr = w[i].real();
                const double wi = w[i].imag();
                n0 += wr * wr + wi * wi;
            }
            blk_nrm[static_cast<std::size_t>(b)] = n0;

            double* const bre = blk_re.data() + static_cast<std::size_t>(b) * cols;
            double* const bim = blk_im.data() + static_cast<std::size_t>(b) * cols;
            for (std::int64_t k = 0; k < count; ++k) {
                const Complex* const vk = V + static_cast<std::size_t>(k) * stride;
                double sr = 0.0;
                double si = 0.0;
                for (std::int64_t i = i0; i < i1; ++i) {
                    const double vr = vk[i].real();
                    const double vi = vk[i].imag();
                    const double wr = w[i].real();
                    const double wi = w[i].imag();
                    sr += vr * wr + vi * wi;
                    si += vr * wi - vi * wr;
                }
                bre[static_cast<std::size_t>(k)] = sr;
                bim[static_cast<std::size_t>(k)] = si;
            }
        }

#ifdef _OPENMP
#pragma omp single
#endif
        {
            double s0 = 0.0;
            for (std::size_t b = 0; b < nb; ++b) {
                s0 += blk_nrm[b];
            }
            h0 = std::sqrt(s0);
            for (std::size_t k = 0; k < cols; ++k) {
                double sr = 0.0;
                double si = 0.0;
                for (std::size_t b = 0; b < nb; ++b) {
                    sr += blk_re[b * cols + k];
                    si += blk_im[b * cols + k];
                }
                h_out[k] = Complex(sr, si);
            }
        }

        // Pass 1b: w -= sum_k h[k] * V_k, then ||w||_2 per fixed block
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (std::int64_t b = 0; b < nblocks; ++b) {
            const std::int64_t i0 = b * kBlock;
            const std::int64_t i1 = std::min(i0 + kBlock, n);
            for (std::int64_t k = 0; k < count; ++k) {
                const double hr = h_out[k].real();
                const double hi = h_out[k].imag();
                const Complex* const vk = V + static_cast<std::size_t>(k) * stride;
                for (std::int64_t i = i0; i < i1; ++i) {
                    const double vr = vk[i].real();
                    const double vi = vk[i].imag();
                    w[i] = Complex(w[i].real() - (hr * vr - hi * vi), w[i].imag() - (hr * vi + hi * vr));
                }
            }
            double n1 = 0.0;
            for (std::int64_t i = i0; i < i1; ++i) {
                const double wr = w[i].real();
                const double wi = w[i].imag();
                n1 += wr * wr + wi * wi;
            }
            blk_nrm[static_cast<std::size_t>(b)] = n1;
        }

#ifdef _OPENMP
#pragma omp single
#endif
        {
            double s1 = 0.0;
            for (std::size_t b = 0; b < nb; ++b) {
                s1 += blk_nrm[b];
            }
            h1 = std::sqrt(s1);
        }

        // Pass 2 (DGKS selective reorthogonalization): only when cancellation occurred.
        if (h1 < kDgksEta * h0 && h1 > 0.0) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::int64_t b = 0; b < nblocks; ++b) {
                const std::int64_t i0 = b * kBlock;
                const std::int64_t i1 = std::min(i0 + kBlock, n);
                double* const bre = blk_re.data() + static_cast<std::size_t>(b) * cols;
                double* const bim = blk_im.data() + static_cast<std::size_t>(b) * cols;
                for (std::int64_t k = 0; k < count; ++k) {
                    const Complex* const vk = V + static_cast<std::size_t>(k) * stride;
                    double sr = 0.0;
                    double si = 0.0;
                    for (std::int64_t i = i0; i < i1; ++i) {
                        const double vr = vk[i].real();
                        const double vi = vk[i].imag();
                        const double wr = w[i].real();
                        const double wi = w[i].imag();
                        sr += vr * wr + vi * wi;
                        si += vr * wi - vi * wr;
                    }
                    bre[static_cast<std::size_t>(k)] = sr;
                    bim[static_cast<std::size_t>(k)] = si;
                }
            }
#ifdef _OPENMP
#pragma omp single
#endif
            {
                for (std::size_t k = 0; k < cols; ++k) {
                    double sr = 0.0;
                    double si = 0.0;
                    for (std::size_t b = 0; b < nb; ++b) {
                        sr += blk_re[b * cols + k];
                        si += blk_im[b * cols + k];
                    }
                    corr[k] = Complex(sr, si);
                    h_out[k] += corr[k];
                }
            }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::int64_t b = 0; b < nblocks; ++b) {
                const std::int64_t i0 = b * kBlock;
                const std::int64_t i1 = std::min(i0 + kBlock, n);
                for (std::int64_t k = 0; k < count; ++k) {
                    const double hr = corr[static_cast<std::size_t>(k)].real();
                    const double hi = corr[static_cast<std::size_t>(k)].imag();
                    const Complex* const vk = V + static_cast<std::size_t>(k) * stride;
                    for (std::int64_t i = i0; i < i1; ++i) {
                        const double vr = vk[i].real();
                        const double vi = vk[i].imag();
                        w[i] = Complex(w[i].real() - (hr * vr - hi * vi), w[i].imag() - (hr * vi + hi * vr));
                    }
                }
                double n2 = 0.0;
                for (std::int64_t i = i0; i < i1; ++i) {
                    const double wr = w[i].real();
                    const double wi = w[i].imag();
                    n2 += wr * wr + wi * wi;
                }
                blk_nrm[static_cast<std::size_t>(b)] = n2;
            }
#ifdef _OPENMP
#pragma omp single
#endif
            {
                double s2 = 0.0;
                for (std::size_t b = 0; b < nb; ++b) {
                    s2 += blk_nrm[b];
                }
                h1 = std::sqrt(s2);
            }
        }
    }

    h0_out = h0;
    h1_out = h1;
}

void combine_basis(const std::complex<double>* const V, const std::int64_t count, const std::int64_t n,
                   const std::complex<double>* const y, std::complex<double>* const x, const int threads) {
    using Complex = std::complex<double>;
    constexpr std::int64_t kBlock = 4096;
    if (n <= 0 || count <= 0) {
        return;
    }
    const std::int64_t nblocks = (n + kBlock - 1) / kBlock;
    int team = 1;
#ifdef _OPENMP
    if (threads > 1 && nblocks > 1) {
        team = static_cast<int>(std::min<std::int64_t>(threads, nblocks));
        if (team < 1) {
            team = 1;
        }
    }
#else
    (void)threads;
#endif
    const auto stride = static_cast<std::size_t>(n);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
#endif
    for (std::int64_t b = 0; b < nblocks; ++b) {
        const std::int64_t i0 = b * kBlock;
        const std::int64_t i1 = std::min(i0 + kBlock, n);
        for (std::int64_t k = 0; k < count; ++k) {
            const double yr = y[k].real();
            const double yi = y[k].imag();
            const Complex* const vk = V + static_cast<std::size_t>(k) * stride;
            for (std::int64_t i = i0; i < i1; ++i) {
                const double vr = vk[i].real();
                const double vi = vk[i].imag();
                x[i] = Complex(x[i].real() + (yr * vr - yi * vi), x[i].imag() + (yr * vi + yi * vr));
            }
        }
    }
}

}  // namespace pcbcore::linalg
