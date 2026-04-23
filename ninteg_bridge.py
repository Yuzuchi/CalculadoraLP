"""
ninteg_bridge.py
Carga la biblioteca compartida ninteg.(dll|so) con ctypes y expone
las funciones ninteg(), nintegPW() y PowersXV8as() como funciones Python
que operan sobre arrays NumPy.

Compilar primero con:
    python build_shared.py
"""

import ctypes
import numpy as np
import os
import sys
import platform

# ---------------------------------------------------------------------------
# Cargar la biblioteca compartida
# ---------------------------------------------------------------------------
def _lib_base():
    """Devuelve el directorio donde vive ninteg.dll / libninteg.so.
    - Ejecucion normal  : mismo directorio que este .py
    - PyInstaller onefile: sys._MEIPASS (directorio de extraccion temporal)
    """
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))

_BASE = _lib_base()
_LIB_PATH = os.path.join(_BASE, "ninteg.dll" if platform.system() == "Windows"
                                              else "libninteg.so")

if not os.path.exists(_LIB_PATH):
    raise FileNotFoundError(
        f"Biblioteca no encontrada: {_LIB_PATH}\n"
        "Ejecuta primero:  python build_shared.py"
    )

_lib = ctypes.CDLL(_LIB_PATH)

# ---------------------------------------------------------------------------
# Firmas de las funciones C
# ---------------------------------------------------------------------------
_dptr = ctypes.POINTER(ctypes.c_double)
_iptr = ctypes.POINTER(ctypes.c_int)

_lib.ninteg_c.argtypes  = [_dptr, ctypes.c_int, ctypes.c_double, _dptr]
_lib.ninteg_c.restype   = None

_lib.nintegPW_c.argtypes = [_dptr, _dptr, ctypes.c_int, _iptr, ctypes.c_int, _dptr]
_lib.nintegPW_c.restype  = None

_lib.PowersXV8as_c.argtypes = [
    _dptr, _dptr, ctypes.c_int,   # x1, u01, n
    ctypes.c_double,               # ell
    _dptr, _dptr,                  # r0, p1
    ctypes.c_int,                  # N1
    _iptr, ctypes.c_int,           # jump_pos, num_jumps
    _dptr,                         # result_out (N1*n, row-major)
]
_lib.PowersXV8as_c.restype = None


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------

def ninteg(dat: np.ndarray, bminusa: float) -> np.ndarray:
    """
    Integración numérica de 5 puntos (Boole generalizado).
    Equivale a ninteg(dat, bminusa) de MATLAB.

    Parámetros
    ----------
    dat      : array 1-D de n ≥ 6 valores igualmente espaciados.
    bminusa  : longitud del intervalo (b - a).

    Retorna
    -------
    Array de tamaño n con la integral acumulada; result[0] == 0.
    """
    dat = np.ascontiguousarray(dat, dtype=np.float64)
    n   = len(dat)
    out = np.empty(n, dtype=np.float64)
    _lib.ninteg_c(
        dat.ctypes.data_as(_dptr),
        ctypes.c_int(n),
        ctypes.c_double(bminusa),
        out.ctypes.data_as(_dptr),
    )
    return out


def nintegPW(x: np.ndarray, dat: np.ndarray, indices) -> np.ndarray:
    """
    Integración numérica por tramos (PieceWise).
    Equivale a nintegPW(x, dat, indices) de MATLAB.

    Parámetros
    ----------
    x       : array de coordenadas x (tamaño n).
    dat     : array de valores del integrando (tamaño n).
    indices : índices de corte en convención MATLAB 1-based (puede ser
              list, ndarray o array vacío).

    Retorna
    -------
    Array de tamaño n con la integral acumulada por tramos.
    """
    x   = np.ascontiguousarray(x,   dtype=np.float64)
    dat = np.ascontiguousarray(dat, dtype=np.float64)
    n   = len(dat)

    if len(indices) == 0:
        idx_arr = np.empty(0, dtype=np.int32)
    else:
        idx_arr = np.ascontiguousarray(indices, dtype=np.int32)

    out = np.empty(n, dtype=np.float64)
    _lib.nintegPW_c(
        x.ctypes.data_as(_dptr),
        dat.ctypes.data_as(_dptr),
        ctypes.c_int(n),
        idx_arr.ctypes.data_as(_iptr),
        ctypes.c_int(len(idx_arr)),
        out.ctypes.data_as(_dptr),
    )
    return out


def PowersXV8as(x1: np.ndarray, u01: np.ndarray, ell: float,
                r0: np.ndarray, p1: np.ndarray, N1: int,
                JumpPos) -> np.ndarray:
    """
    Series de potencias formales para modos LP en fibra de Bragg.
    Equivale a PowersXV8as(x1,u01,ell,r0,p1,N1,JumpPos) de MATLAB.
    Implementación en C++ — sin overhead de ctypes por iteración interna.

    Retorna
    -------
    Array (N1, n) con los coeficientes de la serie de potencias.
    Xtilpval[k, i] = coeficiente k en el punto i.
    """
    x1  = np.ascontiguousarray(x1,  dtype=np.float64)
    u01 = np.ascontiguousarray(u01, dtype=np.float64)
    r0  = np.ascontiguousarray(r0,  dtype=np.float64)
    p1  = np.ascontiguousarray(p1,  dtype=np.float64)
    n   = len(x1)

    jp_arr = (np.ascontiguousarray(JumpPos, dtype=np.int32)
              if len(JumpPos) > 0 else np.empty(0, dtype=np.int32))

    out = np.empty(N1 * n, dtype=np.float64)
    _lib.PowersXV8as_c(
        x1.ctypes.data_as(_dptr),
        u01.ctypes.data_as(_dptr),
        ctypes.c_int(n),
        ctypes.c_double(ell),
        r0.ctypes.data_as(_dptr),
        p1.ctypes.data_as(_dptr),
        ctypes.c_int(N1),
        jp_arr.ctypes.data_as(_iptr),
        ctypes.c_int(len(jp_arr)),
        out.ctypes.data_as(_dptr),
    )
    return out.reshape(N1, n)


def solve_bragg_fiber(
        beta0:          np.ndarray,
        xfi:            np.ndarray,
        n_profile:      np.ndarray,
        a:              float,
        n1:             float,
        n2:             float,
        N:              int,
        NvaluesForK:    int,
        lambda_buscada: float,
        jumps,
        psi_tol:        float = 1e-11,
        max_modes:      int   = 100,
        psi_max:        int   = 500,
) -> dict:
    """
    Resuelve TODOS los modos LP de la fibra de Bragg en C++ con OpenMP.
    Python solo llama esta función y recibe los resultados listos para graficar.

    Retorna un dict con:
        'ks'        : ndarray (Beta0Steps, max_modes)  — eigenvalores k0
        'ms'        : ndarray (Beta0Steps, max_modes)  — órdenes m (int)
        'n_modes'   : ndarray (Beta0Steps,)            — modos encontrados
        'psi_total' : ndarray (psi_count, n_pts)       — perfiles de campo
        'psi_ms'    : ndarray (psi_count,)             — orden m de cada Psi
        'psi_count' : int
    """
    _lib.solve_bragg_fiber_c.argtypes = [
        _dptr, ctypes.c_int,
        _dptr, _dptr, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double,
        _iptr, ctypes.c_int,
        ctypes.c_int,
        _dptr, _iptr, _iptr,
        _dptr, _iptr, ctypes.c_int,
    ]
    _lib.solve_bragg_fiber_c.restype = ctypes.c_int

    beta0     = np.ascontiguousarray(beta0,     dtype=np.float64)
    xfi       = np.ascontiguousarray(xfi,       dtype=np.float64)
    n_profile = np.ascontiguousarray(n_profile, dtype=np.float64)
    B         = len(beta0)
    n_pts     = len(xfi)

    jp_arr = (np.ascontiguousarray(jumps, dtype=np.int32)
              if len(jumps) > 0 else np.empty(0, dtype=np.int32))

    ks_flat     = np.zeros(B * max_modes,    dtype=np.float64)
    ms_flat     = np.zeros(B * max_modes,    dtype=np.int32)
    n_modes_arr = np.zeros(B,                dtype=np.int32)
    psi_flat    = np.zeros(psi_max * n_pts,  dtype=np.float64)
    psi_ms_arr  = np.zeros(psi_max,          dtype=np.int32)

    psi_count = _lib.solve_bragg_fiber_c(
        beta0.ctypes.data_as(_dptr),     ctypes.c_int(B),
        xfi.ctypes.data_as(_dptr),
        n_profile.ctypes.data_as(_dptr), ctypes.c_int(n_pts),
        ctypes.c_double(a),
        ctypes.c_double(n1),
        ctypes.c_double(n2),
        ctypes.c_int(N),
        ctypes.c_int(NvaluesForK),
        ctypes.c_double(lambda_buscada),
        ctypes.c_double(psi_tol),
        jp_arr.ctypes.data_as(_iptr),    ctypes.c_int(len(jp_arr)),
        ctypes.c_int(max_modes),
        ks_flat.ctypes.data_as(_dptr),
        ms_flat.ctypes.data_as(_iptr),
        n_modes_arr.ctypes.data_as(_iptr),
        psi_flat.ctypes.data_as(_dptr),
        psi_ms_arr.ctypes.data_as(_iptr),
        ctypes.c_int(psi_max),
    )

    return {
        'ks':        ks_flat.reshape(B, max_modes),
        'ms':        ms_flat.reshape(B, max_modes),
        'n_modes':   n_modes_arr,
        'psi_total': psi_flat[:psi_count * n_pts].reshape(psi_count, n_pts),
        'psi_ms':    psi_ms_arr[:psi_count],
        'psi_count': psi_count,
    }
