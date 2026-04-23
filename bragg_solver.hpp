#pragma once
#include <vector>

/**
 * solve_bragg_fiber
 * -----------------
 * Resuelve TODOS los valores de Beta0 en paralelo (OpenMP).
 * Cada hilo procesa un Beta0 independiente: búsqueda de modos LP completa,
 * incluyendo series de potencias, ecuación característica y perfiles de campo.
 *
 * Salidas (arrays pre-asignados por el llamador):
 *   ks_flat    [beta0_steps × max_modes]  eigenvalores k0 (row-major, 0-pad)
 *   ms_flat    [beta0_steps × max_modes]  órdenes m  (row-major, 0-pad)
 *   n_modes    [beta0_steps]              modos encontrados por Beta0
 *   psi_flat   [psi_max × n_pts]          perfiles de campo (row-major)
 *   psi_ms     [psi_max]                  orden m de cada perfil
 *
 * Retorna el número real de perfiles Psi encontrados (<= psi_max).
 */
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
    int                        psi_max
);
