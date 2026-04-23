#pragma once
#include <vector>

/**
 * PowersXV8as
 * -----------
 * Transpilación de PowersXV8as.m → C++
 *
 * Construye iterativamente la matriz de coeficientes Xtilpval (N1 × n) de la
 * solución en series de potencias formales para la ecuación de modos LP en
 * fibra de Bragg.
 *
 * Parámetros
 * ----------
 * x1      : coordenadas normalizadas (longitud n)
 * u01     : solución particular base u0(x) (longitud n)
 * ell     : exponente m-1/2 de la ecuación diferencial
 * r0      : perfil n(x)^2 o término fuente (longitud n)
 * p1      : parámetro p (normalmente todos 1.0, longitud n)
 * N1      : número de iteraciones (orden de la serie)
 * JumpPos : índices de corte del perfil de índice, convención MATLAB 1-based
 *
 * Retorna
 * -------
 * Vector plano de tamaño N1*n en orden row-major:
 *   result[k * n + i]  ==  Xtilpval[k][i]   (k = 0..N1-1, i = 0..n-1)
 */
std::vector<double> PowersXV8as(
    const std::vector<double>& x1,
    const std::vector<double>& u01,
    double                     ell,
    const std::vector<double>& r0,
    const std::vector<double>& p1,
    int                        N1,
    const std::vector<int>&    JumpPos
);
