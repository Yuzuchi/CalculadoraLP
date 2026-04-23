#pragma once
#include <vector>
#include <stdexcept>
#include <string>

/**
 * ninteg
 * ------
 * Integración numérica mediante polinomio interpolante de 5 puntos
 * (Newton-Cotes de quinto orden / Regla de Boole generalizada).
 *
 * Aplica la fórmula en bloques de 5 sub-intervalos consecutivos:
 *   puntos [0:5], [5:10], [10:15], ...
 * Equivalente exacto de la función MATLAB ninteg(dat, bminusa).
 *
 * Convención de índices:
 *   - Los datos de entrada son 0-based (C++ estándar).
 *   - result[0] es siempre 0 (integral desde el inicio hasta el inicio).
 *
 * @param dat      Valores del integrando en n puntos igualmente espaciados.
 * @param bminusa  Longitud total del intervalo (b - a).
 * @return         Vector de tamaño n con la integral acumulada en cada punto.
 *                 Lanza std::invalid_argument si n < 6.
 */
std::vector<double> ninteg(const std::vector<double>& dat, double bminusa);

/**
 * nintegPW
 * --------
 * Integración numérica por tramos (PieceWise).
 *
 * Divide el dominio en segmentos en los índices indicados, integra cada
 * segmento de forma independiente con ninteg, y acumula los resultados.
 * Equivalente exacto de la función MATLAB nintegPW(x, dat, indices).
 *
 * Convención de índices para 'indices':
 *   - Se usan índices en base-1 al estilo MATLAB (igual que JumpsForIntegration
 *     en el script principal). Por ejemplo, si indices = {100, 200} y n = 300,
 *     los segmentos son [0, 99], [100, 199], [200, 299] (0-based inclusivo).
 *   - Internamente se convierte a rangos [start, end) de C++.
 *
 * @param x        Coordenadas x del dominio (tamaño n).
 * @param dat      Valores del integrando en cada punto x (tamaño n).
 * @param indices  Posiciones de corte en convención MATLAB 1-based.
 * @return         Vector de tamaño n con la integral acumulada por tramos.
 */
std::vector<double> nintegPW(const std::vector<double>& x,
                             const std::vector<double>& dat,
                             const std::vector<int>&    indices);
