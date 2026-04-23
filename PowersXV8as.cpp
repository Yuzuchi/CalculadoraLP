#include "PowersXV8as.hpp"
#include "ninteg.hpp"      // nintegPW

#include <cmath>
#include <algorithm>
#include <vector>

// ============================================================================
//  PowersXV8as  —  transpilación de PowersXV8as.m
//
//  Loop principal: N1 iteraciones alternando casos PAR e IMPAR.
//  Toda la lógica de indexación sigue la convención 0-based de C++.
//  Los comentarios MATLAB indican la línea equivalente del original.
// ============================================================================

std::vector<double> PowersXV8as(
    const std::vector<double>& x1,
    const std::vector<double>& u01,
    double                     ell,
    const std::vector<double>& r0,
    const std::vector<double>& p1,
    int                        N1,
    const std::vector<int>&    JumpPos)
{
    const int n = static_cast<int>(x1.size());

    // Resultado plano row-major: Xtilpval[k*n + i] = coef k, punto i
    std::vector<double> Xtilpval(N1 * n, 0.0);

    // MATLAB: XtilMenos1 = ones(1, length(x1))
    std::vector<double> XtilMenos1(n, 1.0);

    // Buffers reutilizables para evitar allocaciones en cada iteración
    std::vector<double> dat(n);
    std::vector<double> integrand(n);

    for (int cont = 1; cont <= N1; ++cont) {

        if (cont % 2 == 0) {
            // ================================================================
            // CASO PAR: integral de  X~^(cont-1) / (u0^2 · p)
            //
            // MATLAB:
            //   n      = cont/2 - 1
            //   cAsympt = (-1)^n * rValAt0^(n+1) / 2^(2n+1)
            //             / gamma(n+1) / gamma(n+1+ell+3/2) * gamma(ell+3/2)
            //   range  = 2:(length(x1)/100)          [MATLAB 1-based]
            //   ind    = max(6, find(|X~/asym| < 2, 5) último encontrado)
            //   dat    = [0, cAsympt*x1(2:ind)^exp, X~(ind+1:end)]
            //   Xtilp  = nintegPW(x1, dat .* [0, 1/I1(2:end)], JumpPos)
            // ================================================================
            const int    nn      = cont / 2 - 1;          // MATLAB n = cont/2-1
            const double rValAt0 = r0[0];
            const double cCutOff = 2.0;
            const double exp_pw  = 2.0 * nn + 3.0 + 2.0 * ell;

            // cAsympt usando tgamma (estable para nn <= ~49 con double)
            const double cAsympt = (rValAt0 != 0.0)
                ? ( std::pow(-1.0, nn)
                  * std::pow(rValAt0, nn + 1)
                  / std::pow(2.0, 2 * nn + 1)
                  / std::tgamma(nn + 1)
                  / std::tgamma(nn + 1 + ell + 1.5)
                  * std::tgamma(ell + 1.5) )
                : 0.0;

            // Buscar ind: iterar sub-array [1, range_end) buscando hasta 5
            // elementos donde |X~/asym| < cCutOff.
            // MATLAB range = 2:(len/100)  →  C++ 0-based: sub_idx ∈ [0, range_end-2]
            //   donde el índice real en x1 es  i = sub_idx + 1
            // MATLAB ind = max(6, último_encontrado_1based)
            //   En C++: último_encontrado_1based = sub_idx + 1  (ver nota abajo)
            //
            // Nota de conversión:
            //   Python: found_0based son índices en range_idx (0-based en sub-array)
            //           ind = max(6, found_0based[-1] + 1)
            //   C++:    sub_idx es el mismo índice 0-based en sub-array
            //           ind = max(6, sub_idx + 1)   ← mismo resultado
            const int range_end = std::max(2, n / 100);  // número de elementos en sub-array
            int ind        = 6;
            int found_cnt  = 0;

            if (cAsympt != 0.0) {
                for (int sub_idx = 0; sub_idx < range_end - 1 && found_cnt < 5; ++sub_idx) {
                    const int    i     = sub_idx + 1;    // índice real en x1 (0-based)
                    const double denom = cAsympt * std::pow(x1[i], exp_pw);
                    if (denom != 0.0 &&
                        std::abs(XtilMenos1[i] / denom) < cCutOff)
                    {
                        ind = std::max(6, sub_idx + 1);  // +1: equiv. MATLAB 1-based
                        ++found_cnt;
                    }
                }
            }

            // MATLAB: dat = [0, cAsympt*x1(2:ind)^exp, X~(ind+1:end)]
            // C++ 0-based: x1[1..ind-1] usan asintótico; x1[ind..n-1] usan X~
            dat[0] = 0.0;
            for (int i = 1; i < ind && i < n; ++i)
                dat[i] = cAsympt * std::pow(x1[i], exp_pw);
            for (int i = ind; i < n; ++i)
                dat[i] = XtilMenos1[i];

            // MATLAB: Integrand1 = -u01.^2 .* p1
            // MATLAB: Xtilp = nintegPW(x1, dat .* [0, 1./Integrand1(2:end)], JumpPos)
            integrand[0] = 0.0;
            for (int i = 1; i < n; ++i) {
                const double I1 = -u01[i] * u01[i] * p1[i];
                integrand[i] = (I1 != 0.0) ? dat[i] / I1 : 0.0;
            }

        } else {
            // ================================================================
            // CASO IMPAR: integral de  X~^(cont-1) · p · u0 · r0 · u0
            //
            // MATLAB:
            //   Integrand2 = p1 .* u01 .* r0 .* u01
            //   Xtilp = nintegPW(x1, X~ .* [0, Integrand2(2:end)], JumpPos)
            // ================================================================
            integrand[0] = 0.0;
            for (int i = 1; i < n; ++i) {
                const double I2 = p1[i] * u01[i] * r0[i] * u01[i];
                integrand[i] = XtilMenos1[i] * I2;
            }
        }

        // Integrar por tramos y guardar en Xtilpval fila (cont-1)
        XtilMenos1 = nintegPW(x1, integrand, JumpPos);

        // MATLAB: Xtilpval(cont,:) = XtilMenos1
        double* row = Xtilpval.data() + (cont - 1) * n;
        for (int i = 0; i < n; ++i)
            row[i] = XtilMenos1[i];
    }

    return Xtilpval;
}
