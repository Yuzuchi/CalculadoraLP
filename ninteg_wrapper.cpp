// ninteg_wrapper.cpp
// Interfaz C (extern "C") sobre las funciones C++ de ninteg.cpp y PowersXV8as.cpp
// Compilar como biblioteca compartida para ser cargado con ctypes desde Python.
//
// clang++ (LLVM):
//   clang++ -O2 -shared ninteg.cpp PowersXV8as.cpp ninteg_wrapper.cpp -o ninteg.dll -std=c++17
// MSVC (cl.exe):
//   cl /LD /O2 /std:c++17 ninteg.cpp PowersXV8as.cpp ninteg_wrapper.cpp /Fe:ninteg.dll
// GCC (si disponible):
//   g++ -O2 -shared ninteg.cpp PowersXV8as.cpp ninteg_wrapper.cpp -o ninteg.dll -std=c++17

#include "ninteg.hpp"
#include "PowersXV8as.hpp"
#include "bragg_solver.hpp"
#include <vector>

// Exportación explícita de símbolos en Windows (necesaria para MSVC y Clang/MSVC)
#if defined(_WIN32) || defined(_WIN64)
#  define NINTEG_EXPORT extern "C" __declspec(dllexport)
#else
#  define NINTEG_EXPORT extern "C"
#endif

/**
 * ninteg_c
 * Wrapper de ninteg() con tipos planos compatibles con ctypes.
 */
NINTEG_EXPORT void ninteg_c(const double* dat, int n, double bminusa,
                             double* result_out)
{
    const std::vector<double> dat_vec(dat, dat + n);
    const std::vector<double> result = ninteg(dat_vec, bminusa);
    for (int i = 0; i < n; ++i)
        result_out[i] = result[i];
}

/**
 * nintegPW_c
 * Wrapper de nintegPW() con tipos planos compatibles con ctypes.
 * indices: índices de corte en convención MATLAB 1-based.
 */
NINTEG_EXPORT void nintegPW_c(const double* x, const double* dat, int n,
                               const int* indices, int num_indices,
                               double* result_out)
{
    const std::vector<double> x_vec(x, x + n);
    const std::vector<double> dat_vec(dat, dat + n);
    const std::vector<int>    indices_vec(indices, indices + num_indices);
    const std::vector<double> result = nintegPW(x_vec, dat_vec, indices_vec);
    for (int i = 0; i < n; ++i)
        result_out[i] = result[i];
}

/**
 * PowersXV8as_c
 * Wrapper de PowersXV8as() con tipos planos compatibles con ctypes.
 *
 * @param x1          Coordenadas normalizadas (n doubles)
 * @param u01         Solución particular base u0(x) (n doubles)
 * @param n           Número de puntos
 * @param ell         Exponente m-1/2
 * @param r0          Perfil n(x)^2 o término fuente (n doubles)
 * @param p1          Parámetro p (n doubles)
 * @param N1          Número de iteraciones (orden de la serie)
 * @param jump_pos    Índices de corte MATLAB 1-based (num_jumps ints)
 * @param num_jumps   Número de índices de corte
 * @param result_out  Salida pre-asignada N1*n doubles, orden row-major:
 *                    result_out[k*n + i] = Xtilpval[k][i]
 */
NINTEG_EXPORT void PowersXV8as_c(
    const double* x1, const double* u01, int n,
    double ell,
    const double* r0, const double* p1,
    int N1,
    const int* jump_pos, int num_jumps,
    double* result_out)
{
    const std::vector<double> x1_v (x1,  x1  + n);
    const std::vector<double> u01_v(u01, u01 + n);
    const std::vector<double> r0_v (r0,  r0  + n);
    const std::vector<double> p1_v (p1,  p1  + n);
    const std::vector<int>    jp_v (jump_pos, jump_pos + num_jumps);

    const std::vector<double> result = PowersXV8as(x1_v, u01_v, ell, r0_v, p1_v, N1, jp_v);

    const int total = N1 * n;
    for (int i = 0; i < total; ++i)
        result_out[i] = result[i];
}

/**
 * solve_bragg_fiber_c
 * -------------------
 * Resuelve todos los modos LP de la fibra de Bragg para todos los Beta0.
 * Loop paralelo con OpenMP sobre el eje Beta0.
 *
 * Salidas pre-asignadas por Python (row-major):
 *   ks_out        [beta0_steps × max_modes]  eigenvalores k0   (double, 0-pad)
 *   ms_out        [beta0_steps × max_modes]  órdenes m          (int,    0-pad)
 *   n_modes_out   [beta0_steps]              modos por Beta0    (int)
 *   psi_out       [psi_max × n_pts]          perfiles de campo  (double)
 *   psi_ms_out    [psi_max]                  orden m de cada Psi (int)
 *
 * Retorna el número real de perfiles Psi escritos en psi_out.
 */
NINTEG_EXPORT int solve_bragg_fiber_c(
    const double* beta0,    int beta0_steps,
    const double* xfi,      const double* n_profile,  int n_pts,
    double a,  double n1,   double n2,
    int    N,  int    NvaluesForK,
    double lambda_buscada,  double psi_tol,
    const int* jumps,       int num_jumps,
    int    max_modes,
    double* ks_out,   int* ms_out,   int* n_modes_out,
    double* psi_out,  int* psi_ms_out, int psi_max)
{
    std::vector<double> beta0_v (beta0,   beta0    + beta0_steps);
    std::vector<double> xfi_v   (xfi,     xfi      + n_pts);
    std::vector<double> nprof_v (n_profile, n_profile + n_pts);
    std::vector<int>    jumps_v (jumps,   jumps    + num_jumps);

    std::vector<double> ks_flat (beta0_steps * max_modes, 0.0);
    std::vector<int>    ms_flat (beta0_steps * max_modes, 0);
    std::vector<int>    nm_v    (beta0_steps, 0);
    std::vector<double> psi_flat(psi_max * n_pts, 0.0);
    std::vector<int>    psi_ms_v(psi_max, 0);

    int psi_count = solve_bragg_fiber(
        beta0_v, xfi_v, nprof_v,
        a, n1, n2, N, NvaluesForK,
        lambda_buscada, psi_tol, jumps_v,
        ks_flat, ms_flat, nm_v, max_modes,
        psi_flat, psi_ms_v, psi_max);

    const int km = beta0_steps * max_modes;
    for (int i = 0; i < km; ++i)   { ks_out[i]  = ks_flat[i]; ms_out[i] = ms_flat[i]; }
    for (int b = 0; b < beta0_steps; ++b) n_modes_out[b] = nm_v[b];
    const int pm = psi_count * n_pts;
    for (int i = 0; i < pm; ++i)   psi_out[i]    = psi_flat[i];
    for (int i = 0; i < psi_count; ++i) psi_ms_out[i] = psi_ms_v[i];

    return psi_count;
}
