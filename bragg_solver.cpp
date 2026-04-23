#include "bragg_solver.hpp"
#include "PowersXV8as.hpp"

#include <cmath>
#include <algorithm>

#ifndef M_PI
#  define M_PI 3.14159265358979323846
#endif
#include <vector>
#include <utility>
#include <limits>

#ifdef _OPENMP
#  include <omp.h>
#endif

// ============================================================================
//  Utilidades locales
// ============================================================================

// Evaluación de polinomio en múltiples puntos (Horner row-major)
// coeffs: [a_n, a_{n-1}, ..., a_0]  (orden descendente = numpy/MATLAB polyval)
static void polyval_vec(const std::vector<double>& coeffs,
                         const std::vector<double>& xs,
                         std::vector<double>&        out)
{
    const int nc = static_cast<int>(coeffs.size());
    const int nx = static_cast<int>(xs.size());
    for (int j = 0; j < nx; ++j) {
        double v = 0.0;
        for (int i = 0; i < nc; ++i)
            v = v * xs[j] + coeffs[i];
        out[j] = v;
    }
}

// Raíz mediante interpolación lineal en el segmento [xs[i0], xs[i0+1]]
static double root_linear(const std::vector<double>& xs,
                           const std::vector<double>& ys,
                           int i0)
{
    double dx = xs[i0+1] - xs[i0];
    double dy = ys[i0+1] - ys[i0];
    return (std::abs(dy) > 0.0) ? xs[i0] - ys[i0] * dx / dy : 0.5*(xs[i0]+xs[i0+1]);
}

// Factoriales pequeños (m ≤ ~20 para modos LP típicos)
static double factorial_d(int n)
{
    double f = 1.0;
    for (int i = 2; i <= n; ++i) f *= i;
    return f;
}

// ============================================================================
//  Resultado de un Beta0
// ============================================================================
struct B0Result {
    std::vector<double>                                  ks;   // eigenvalores ordenados
    std::vector<int>                                     ms;   // orden m de cada modo
    std::vector<std::pair<int,std::vector<double>>>      psi;  // (m, Psi[n_pts])
};

// ============================================================================
//  Núcleo: procesa UN valor de Beta0
// ============================================================================
static B0Result compute_one(
    double beta0_val,
    const std::vector<double>& xfi,
    const std::vector<double>& n_prof,
    double a, double n1, double n2,
    int N, int NvaluesForK,
    double lambda_buscada,
    double psi_tol,
    const std::vector<int>& jumps)
{
    const int n_pts  = static_cast<int>(xfi.size());
    const int nK     = NvaluesForK - 1;       // puntos efectivos de CapitalK
    const int half   = N / 2;
    const double a2  = a * a;
    const double b2  = beta0_val * beta0_val;

    const double k0sq_min = b2 / (n1 * n1);
    const double k0sq_max = b2 / (n2 * n2);
    const double dK       = (k0sq_max - k0sq_min) / (NvaluesForK - 1);

    B0Result res;
    std::vector<std::pair<double,int>> all_modes;  // (k0, m)

    // Buffers reutilizados dentro del while
    std::vector<double> u0(n_pts), du0(n_pts), p(n_pts, 1.0), r0_vec(n_pts);
    std::vector<double> uTemp(n_pts), duTemp(n_pts);
    std::vector<double> CapitalK(nK), x_spline(nK), chareq_v(nK);
    std::vector<double> uAt1(nK), duAt1(nK);
    std::vector<double> uPoly(half+1), duPoly(half+1);

    int m = 0;
    bool keep_going = true;

    while (keep_going) {
        const double kStarSq  = k0sq_min;
        const double md       = static_cast<double>(m);

        // ---- u0, du0 -------------------------------------------------------
        for (int i = 0; i < n_pts; ++i) {
            const double xi = xfi[i];
            u0[i]  = (xi > 0.0) ? std::pow(xi, md + 0.5) : 0.0;
            du0[i] = (xi > 0.0) ? (md + 0.5) * std::pow(xi, md - 0.5) : 0.0;
        }

        // ---- r0 para la solución particular --------------------------------
        for (int i = 0; i < n_pts; ++i)
            r0_vec[i] = -a2 * (b2 - kStarSq * n_prof[i] * n_prof[i]);

        // ---- 1ª llamada PowersXV8as (solución particular) ------------------
        std::vector<double> Xtil =
            PowersXV8as(xfi, u0, md - 0.5, r0_vec, p, N, jumps);

        // ---- Esquema de Horner: uTemp (suma filas impares 1,3,...,N-1) -----
        std::fill(uTemp.begin(),  uTemp.end(),  0.0);
        std::fill(duTemp.begin(), duTemp.end(), 0.0);
        for (int row = 1; row < N; row += 2) {             // filas 1,3,...,N-1
            const double* rptr = Xtil.data() + row * n_pts;
            for (int i = 0; i < n_pts; ++i) uTemp[i] += rptr[i];
        }
        for (int i = 0; i < n_pts; ++i)
            uTemp[i] = u0[i] * (uTemp[i] + 1.0);

        // ---- Horner: duTemp (suma filas pares 0,2,...,N-2) -----------------
        for (int row = 0; row < N; row += 2) {
            const double* rptr = Xtil.data() + row * n_pts;
            for (int i = 0; i < n_pts; ++i) duTemp[i] += rptr[i];
        }
        duTemp[0] = 0.0;
        for (int i = 1; i < n_pts; ++i)
            duTemp[i] = (u0[i] != 0.0)
                        ? (du0[i] * uTemp[i] - duTemp[i] / p[i]) / u0[i]
                        : 0.0;

        // u0/du0 ← solución particular
        std::copy(uTemp.begin(),  uTemp.end(),  u0.begin());
        std::copy(duTemp.begin(), duTemp.end(), du0.begin());

        // ---- CapitalK: linspace(0, k0sq_max-k0sq_min, NvaluesForK)[:-1] ---
        for (int j = 0; j < nK; ++j)
            CapitalK[j] = j * dK;

        // ---- r0 = n^2 (para búsqueda de autovalores) -----------------------
        for (int i = 0; i < n_pts; ++i)
            r0_vec[i] = n_prof[i] * n_prof[i];

        // ---- 2ª llamada PowersXV8as (autovalores) --------------------------
        Xtil = PowersXV8as(xfi, u0, md - 0.5, r0_vec, p, N, jumps);

        // ---- Coeficientes del polinomio uPoly / duPoly ---------------------
        const double u0_end  = u0[n_pts-1];
        const double du0_end = du0[n_pts-1];
        uPoly[half]  = u0_end;
        duPoly[half] = du0_end;
        for (int c2 = 1; c2 <= half; ++c2) {
            const double x_even = Xtil[(2*c2-1)*n_pts + (n_pts-1)];  // fila 2c2-1
            const double x_odd  = Xtil[(2*c2-2)*n_pts + (n_pts-1)];  // fila 2c2-2
            uPoly[half - c2]  = u0_end * x_even;
            duPoly[half - c2] = du0_end * x_even
                                - x_odd / p[n_pts-1] / u0_end;
        }

        // ---- Evaluar polinomios sobre el eje K -----------------------------
        std::vector<double> a2K(nK);
        for (int j = 0; j < nK; ++j) a2K[j] = a2 * CapitalK[j];
        polyval_vec(uPoly,  a2K, uAt1);
        polyval_vec(duPoly, a2K, duAt1);

        // ---- Ecuación característica ---------------------------------------
        const double n_end = n_prof[n_pts-1];
        for (int j = 0; j < nK; ++j) {
            const double k0sq = kStarSq + CapitalK[j];
            const double arg2_sq = std::max(b2 - k0sq * n2 * n2, 0.0);
            const double arg2    = a * std::sqrt(arg2_sq);

            x_spline[j] = k0sq;

            double BKm, BKm1;
            if (arg2 == 0.0) {
                BKm  = std::numeric_limits<double>::infinity();
                BKm1 = std::numeric_limits<double>::infinity();
            } else {
                BKm  = std::cyl_bessel_k(md,       arg2);
                BKm1 = std::cyl_bessel_k(md + 1.0, arg2);
            }

            double term = 0.0;
            if (std::isfinite(BKm) && BKm != 0.0 && std::isfinite(BKm1))
                term = arg2 * BKm1 / BKm;
            else if (arg2 > 0.0)
                term = arg2;   // fallback: ratio → 1 para arg grande

            chareq_v[j] = 2.0 * duAt1[j]
                          - ((1.0 + 2.0*md) - 2.0 * term) * uAt1[j];
        }

        // ---- Detección de ceros (cambio de signo + interpolación lineal) --
        std::vector<double> Kzeros;
        for (int j = 0; j + 1 < nK; ++j) {
            if (!std::isfinite(chareq_v[j]) || !std::isfinite(chareq_v[j+1]))
                continue;
            if ((chareq_v[j] > 0.0) != (chareq_v[j+1] > 0.0)) {
                double k0sq_root = root_linear(x_spline, chareq_v, j);
                if (k0sq_root > 0.0)
                    Kzeros.push_back(std::sqrt(k0sq_root));
            }
        }

        const int FoundModes = static_cast<int>(Kzeros.size());

        if (FoundModes > 0) {
            for (double k0 : Kzeros)
                all_modes.push_back({k0, m});

            // ---- Perfil de campo para modos en lambda_buscada ----
            for (double k0 : Kzeros) {
                const double lam = 2.0 * M_PI / k0;
                if (std::abs(lam - lambda_buscada) < psi_tol) {
                    const double mu = a2 * (k0*k0 - kStarSq);

                    // PsiDeR = u0 * (1 + sum_k mu^k * Xtil[2k-1, :])
                    std::vector<double> PsiDeR(n_pts, 1.0);
                    double mupow = 1.0;
                    for (int kp = 1; kp <= half; ++kp) {
                        mupow *= mu;
                        const double* rptr = Xtil.data() + (2*kp-1)*n_pts;
                        for (int i = 0; i < n_pts; ++i)
                            PsiDeR[i] += mupow * rptr[i];
                    }
                    for (int i = 0; i < n_pts; ++i)
                        PsiDeR[i] *= u0[i];

                    // Psi = PsiDeR / sqrt(r),  r = linspace(0, a, n_pts)
                    std::vector<double> Psi(n_pts, 0.0);
                    const double dr = a / (n_pts - 1);
                    for (int i = 1; i < n_pts; ++i)
                        Psi[i] = PsiDeR[i] / std::sqrt(i * dr);
                    Psi[0] = Psi[1];

                    res.psi.push_back({m, std::move(Psi)});
                }
            }
            ++m;
        } else {
            keep_going = false;
        }
    }

    // Ordenar modos por k0
    std::sort(all_modes.begin(), all_modes.end(),
              [](const auto& a, const auto& b){ return a.first < b.first; });
    for (auto& [k0, mo] : all_modes) {
        res.ks.push_back(k0);
        res.ms.push_back(mo);
    }
    return res;
}

// ============================================================================
//  API pública: loop paralelo sobre Beta0 + merge de resultados
// ============================================================================
int solve_bragg_fiber(
    const std::vector<double>& beta0,
    const std::vector<double>& xfi,
    const std::vector<double>& n_profile,
    double a, double n1, double n2,
    int N, int NvaluesForK,
    double lambda_buscada,
    double psi_tol,
    const std::vector<int>&    jumps,
    std::vector<double>&       ks_flat,
    std::vector<int>&          ms_flat,
    std::vector<int>&          n_modes,
    int                        max_modes,
    std::vector<double>&       psi_flat,
    std::vector<int>&          psi_ms,
    int                        psi_max)
{
    const int B = static_cast<int>(beta0.size());
    const int n_pts = static_cast<int>(xfi.size());

    // Cada índice de Beta0 tendrá su propio resultado
    std::vector<B0Result> results(B);

    // ── Bucle paralelo ──────────────────────────────────────────────────────
#ifdef _OPENMP
#   pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int b = 0; b < B; ++b) {
        results[b] = compute_one(
            beta0[b], xfi, n_profile,
            a, n1, n2, N, NvaluesForK,
            lambda_buscada, psi_tol, jumps);
    }

    // ── Merge secuencial (mantiene orden de Beta0) ──────────────────────────
    int psi_count = 0;
    for (int b = 0; b < B; ++b) {
        const B0Result& r  = results[b];
        const int      nc  = static_cast<int>(r.ks.size());
        n_modes[b] = std::min(nc, max_modes);

        // ks / ms
        double* ks_row = ks_flat.data() + b * max_modes;
        int*    ms_row = ms_flat.data() + b * max_modes;
        for (int c = 0; c < n_modes[b]; ++c) {
            ks_row[c] = r.ks[c];
            ms_row[c] = r.ms[c];
        }
        for (int c = n_modes[b]; c < max_modes; ++c) {
            ks_row[c] = 0.0;
            ms_row[c] = 0;
        }

        // Psi entries
        for (const auto& [mo, psi] : r.psi) {
            if (psi_count >= psi_max) break;
            double* dst = psi_flat.data() + psi_count * n_pts;
            for (int i = 0; i < n_pts; ++i) dst[i] = psi[i];
            psi_ms[psi_count] = mo;
            ++psi_count;
        }
    }
    return psi_count;
}
