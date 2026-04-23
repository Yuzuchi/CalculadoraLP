#include "ninteg.hpp"

// ============================================================================
//  ninteg
//  Transpilación de ninteg.m → C++
//  Lógica original: integración con polinomio de 5 puntos (tipo Boole).
//
//  La matriz de pesos W (5 × 6) codifica las fórmulas de cuadratura:
//    Fila 0 → integral hasta 1/5 del bloque
//    Fila 1 → integral hasta 2/5 del bloque
//    Fila 2 → integral hasta 3/5 del bloque
//    Fila 3 → integral hasta 4/5 del bloque
//    Fila 4 → integral completa del bloque (equivale a Regla de Boole)
// ============================================================================
std::vector<double> ninteg(const std::vector<double>& dat, double bminusa)
{
    const int n = static_cast<int>(dat.size());
    if (n < 6)
        throw std::invalid_argument(
            "ninteg: requires at least 6 data points, received " + std::to_string(n));

    // n2: puntos del segmento inicial (0‥4), n1: tamaño del bloque principal
    const int    n2      = (n - 1) % 5;
    const int    n1      = n - n2;
    const int    numCols = (n1 - 1) / 5;   // número de bloques de 5 sub-intervalos
    const double h       = bminusa / (n - 1);

    // -----------------------------------------------------------------------
    // Matriz de pesos W (5 × 6), pre-multiplicada por h.
    // Fuente MATLAB:
    //   [475,1427,-798,482,-173,27]/1440
    //   [28,129,14,14,-6,1]/90
    //   3*[17,73,38,38,-7,1]/160
    //   2*[7,32,12,32,7,0]/45
    //   5*[19,75,50,50,75,19]/288
    // -----------------------------------------------------------------------
    const double W[5][6] = {
        {  475.0/1440*h,  1427.0/1440*h,  -798.0/1440*h,   482.0/1440*h,  -173.0/1440*h,   27.0/1440*h },
        {   28.0/90  *h,   129.0/90  *h,    14.0/90  *h,    14.0/90  *h,    -6.0/90  *h,    1.0/90  *h },
        { 3*17.0/160 *h,  3*73.0/160 *h,  3*38.0/160 *h,  3*38.0/160 *h,  -3*7.0/160 *h,  3*1.0/160*h },
        { 2* 7.0/45  *h,  2*32.0/45  *h,  2*12.0/45  *h,  2*32.0/45  *h,   2*7.0/45  *h,          0.0 },
        { 5*19.0/288 *h,  5*75.0/288 *h,  5*50.0/288 *h,  5*50.0/288 *h,  5*75.0/288 *h, 5*19.0/288*h }
    };

    // Producto W × col6 → out[5]
    auto matvec6 = [&](const double col[6], double out[5]) {
        for (int i = 0; i < 5; ++i) {
            out[i] = 0.0;
            for (int j = 0; j < 6; ++j)
                out[i] += W[i][j] * col[j];
        }
    };

    std::vector<double> result(n, 0.0);  // result[0] = 0 siempre
    double inval = 0.0;                  // integral acumulada antes del bloque principal

    // -----------------------------------------------------------------------
    // Parte 1 – segmento inicial (n2 puntos, puede ser 0)
    //
    // MATLAB:
    //   mdat = reshape(dat(1:5), 5, 1);
    //   row_n = [row_n(2:end), dat(6)];   → row_n = [dat(6)]  (row_n era 1×1)
    //   mdat = [mdat', row_n']';           → vector columna de 6 elementos
    //   m1 = intmat * mdat;
    //   result = reshape(m1,1,5);
    //   tresult = result(1:n2);
    //   inval = tresult(end);
    //
    // Observación: con una sola columna el offset acumulado (incr) es cero,
    // por lo que m1 no se modifica antes de asignarlo.
    // -----------------------------------------------------------------------
    if (n2 > 0) {
        const double col6[6] = { dat[0], dat[1], dat[2], dat[3], dat[4], dat[5] };
        double m1[5];
        matvec6(col6, m1);

        // result[1..n2] ← primeros n2 valores de integración
        for (int i = 0; i < n2; ++i)
            result[i + 1] = m1[i];

        inval = result[n2];   // último valor del segmento inicial → carry al bloque principal
    }

    // -----------------------------------------------------------------------
    // Parte 2 – bloque principal (numCols grupos de 5 sub-intervalos)
    //
    // MATLAB:
    //   mdat = reshape(dat(n2+1:n-1), 5, numCols);
    //   row_n = [mdat(1, 2:end), dat(n)];
    //   mdat = [mdat', row_n']';          → 6 × numCols
    //   m1 = intmat * mdat;               → 5 × numCols
    //   incr = cumsum([0, m1(5, 1:end-1)]);
    //   m1 = m1 + incr + inval;
    //   result = [0, tresult, reshape(m1, 1, n1-1)];
    //
    // Para el bloque j (0-based), los 6 puntos son dat[n2+5j] … dat[n2+5j+5].
    // El último elemento del último bloque coincide con dat[n-1] porque:
    //   n2 + 5*(numCols-1) + 5 = n2 + 5*numCols = n2 + (n1-1) = n-1  ✓
    // -----------------------------------------------------------------------

    // Almacenamiento plano de m1: m1_flat[j*5 + i] = m1[i][j]
    std::vector<double> m1_flat(5 * numCols, 0.0);

    for (int j = 0; j < numCols; ++j) {
        double col6[6];
        for (int k = 0; k < 6; ++k)
            col6[k] = dat[n2 + 5 * j + k];
        double m1[5];
        matvec6(col6, m1);
        for (int i = 0; i < 5; ++i)
            m1_flat[j * 5 + i] = m1[i];
    }

    // Aplicar offset acumulado entre bloques + inval
    // incr[j] = suma de m1_flat[j'*5+4]  para  j' < j  (en crudo, sin offset)
    // Se itera de izquierda a derecha guardando el valor raw antes de modificarlo.
    double cumIncr = 0.0;
    for (int j = 0; j < numCols; ++j) {
        const double rawFull = m1_flat[j * 5 + 4];   // integral cruda del bloque j
        for (int i = 0; i < 5; ++i)
            m1_flat[j * 5 + i] += cumIncr + inval;
        cumIncr += rawFull;
    }

    // Aplanar m1_flat en result con orden column-major (igual que MATLAB reshape)
    // result = [0, tresult(n2 valores), m1_col0_fila0..4, m1_col1_fila0..4, ...]
    int idx = n2 + 1;
    for (int j = 0; j < numCols; ++j)
        for (int i = 0; i < 5; ++i)
            result[idx++] = m1_flat[j * 5 + i];

    return result;   // tamaño n, result[0] = 0  ✓
}


// ============================================================================
//  nintegPW
//  Transpilación de nintegPW.m → C++
// ============================================================================
std::vector<double> nintegPW(const std::vector<double>& x,
                             const std::vector<double>& dat,
                             const std::vector<int>&    indices)
{
    const int n       = static_cast<int>(dat.size());
    const int numSegs = static_cast<int>(indices.size()) + 1;

    std::vector<double> result(n, 0.0);
    double cumulative = 0.0;

    for (int seg = 0; seg < numSegs; ++seg) {
        // -----------------------------------------------------------------------
        // Conversión de índices MATLAB 1-based a C++ 0-based [start, end):
        //
        //  seg | MATLAB startind          | MATLAB endind      | C++ start    | C++ end (excl.)
        //  ----+-------------------------+--------------------+--------------+----------------
        //   0  | 1                       | indices(1)         | 0            | indices[0]
        //   k  | indices(k-1)+1          | indices(k)         | indices[k-1] | indices[k]
        //  last| indices(end)+1          | length(dat)        | indices.back()| n
        //
        // El valor numérico de endind MATLAB 1-based == C++ end 0-based exclusivo
        // porque MATLAB [1..e] inclusivo ≡ C++ [0, e) exclusivo.
        // -----------------------------------------------------------------------
        const int start = (seg == 0)
                            ? 0
                            : indices[seg - 1];                             // 0-based inclusivo

        const int end   = (seg < static_cast<int>(indices.size()))
                            ? indices[seg]                                  // 0-based exclusivo
                            : n;

        // Segmento de datos [start, end)
        const std::vector<double> subdat(dat.cbegin() + start,
                                         dat.cbegin() + end);

        // Longitud del intervalo para este segmento
        const double interval = x[end - 1] - x[start];

        // Integrar el segmento y desplazar por el acumulado
        const std::vector<double> sub_result = ninteg(subdat, interval);

        for (int k = 0; k < static_cast<int>(sub_result.size()); ++k)
            result[start + k] = sub_result[k] + cumulative;

        // Actualizar acumulado: último valor del segmento actual
        cumulative = result[end - 1];
    }

    return result;
}
