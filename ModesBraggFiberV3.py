"""
ModesBraggFiberV3.py
Transpilacion de ModesBraggFiberV3FieldIntensity.m -> Python

Calcula los modos LP de una fibra de Bragg usando series de potencias
formales. Genera curvas de dispersion (b vs V), perfiles de intensidad
modal y distribuciones 2-D del campo Ez.

Dependencias:
    Python  : numpy, scipy, matplotlib
    C++     : ninteg.dll / libninteg.so  (compilar con build_shared.py)
    Python  : ninteg_bridge.py, config.py
"""

import time
import math
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.optimize import brentq
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize

from ninteg_bridge import solve_bragg_fiber
import config as cfg

# Resolucion global de figuras
plt.rcParams['figure.dpi'] = cfg.fig_dpi

# ===========================================================================
# PERFIL DE INDICE DE REFRACCION
# ===========================================================================

def _profile_from_layers(layers, n_clad, n_pts):
    """Construye xForIntegral, n_profile y JumpsForIntegration desde capas."""
    valid = [L for L in layers if L and L.get("width_um", 0) > 0]
    widths   = [L["width_um"] for L in valid]
    total_um = sum(widths)

    x = np.linspace(0.0, 1.0, n_pts)
    n = np.full(n_pts, n_clad, dtype=float)

    r0_norm = 0.0
    jumps   = []
    for i, L in enumerate(valid):
        W_norm = L["width_um"] / total_um
        r1_norm = r0_norm + W_norm
        mask = (x >= r0_norm) & (x < r1_norm if i < len(valid)-1 else x <= r1_norm + 1e-12)
        if mask.any():
            t  = (x[mask] - r0_norm) / W_norm
            nl = float(L["n_left"])
            nr = float(L.get("n_right", nl))
            pt = L.get("profile", "Escalonado")
            if pt == "Escalonado":
                n[mask] = nl
            elif pt == "Lineal":
                n[mask] = nl + (nr - nl) * t
            elif pt == "Parabolico":
                n[mask] = np.sqrt(np.maximum(nl**2 - (nl**2 - nr**2) * t**2, 1e-12))
            else:
                a = max(float(L.get("alpha", 2.0)), 0.01)
                n[mask] = np.sqrt(np.maximum(nl**2 - (nl**2 - nr**2) * t**a, 1e-12))
        if i < len(valid) - 1:
            jumps.append(int(round(r1_norm * (n_pts - 1))))
        r0_norm = r1_norm

    return x, n, jumps


if hasattr(cfg, "profile_layers") and cfg.profile_layers:
    # Perfil diseñado en fiber_designer.py
    xForIntegral, n_profile, JumpsForIntegration = _profile_from_layers(
        cfg.profile_layers, cfg.n_cladding, cfg.NumberOfPoints)
    a    = cfg.Radious
    Radii = np.array([cfg.Radious])
else:
    # Modelo original de capas alternas iguales
    LayerWidth = cfg.Radious / (cfg.NumberLayers - 0.5)
    Radii      = np.arange(LayerWidth / 2,
                           cfg.Radious + LayerWidth / 2,
                           LayerWidth)[:cfg.NumberLayers]

    RefrIndexes = np.empty(cfg.NumberLayers)
    if cfg.NumberLayers % 2 == 0:
        RefrIndexes[0::2] = cfg.n2_idx
        RefrIndexes[1::2] = cfg.n1
    else:
        RefrIndexes[0::2] = cfg.n1
        if cfg.NumberLayers > 1:
            RefrIndexes[1::2] = cfg.n2_idx

    x             = np.linspace(0, 1, cfg.NumberOfPoints)
    JumpPositions = np.round(Radii * cfg.NumberOfPoints / Radii[-1]).astype(int)

    xForIntegral = x[:JumpPositions[0]]
    n_profile    = RefrIndexes[0] * np.ones(JumpPositions[0])
    for cont in range(cfg.NumberLayers - 1):
        xForIntegral = np.concatenate([
            xForIntegral,
            x[JumpPositions[cont]:JumpPositions[cont + 1]]])
        n_profile = np.concatenate([
            n_profile,
            RefrIndexes[cont + 1] * np.ones(
                JumpPositions[cont + 1] - JumpPositions[cont])])

    a = Radii[-1]
    JumpsForIntegration = (
        (JumpPositions[:-1] + np.arange(len(JumpPositions) - 1)).tolist()
        if cfg.NumberLayers > 1 else []
    )

# ===========================================================================
# INDICES EFECTIVOS — derivados del perfil real, no de constantes fijas
# n_max_eff : maximo indice dentro de la fibra  → cota superior de Beta0
# n_clad_eff: indice del revestimiento exterior → cota inferior de Beta0
# ===========================================================================
if hasattr(cfg, "profile_layers") and cfg.profile_layers:
    n_clad_eff = float(cfg.n_cladding)
    n_max_eff  = float(np.max(n_profile))
else:
    n_clad_eff = float(cfg.n2_idx)
    n_max_eff  = float(cfg.n1)

# Grafica del perfil de indice
fig_n, ax_n = plt.subplots(figsize=(7, 4))
dx = xForIntegral[-1] - xForIntegral[-2] if len(xForIntegral) > 1 else 1e-4
ExtraX = np.linspace(xForIntegral[-1], xForIntegral[-1] + 2000 * dx, 200)
Xtotal = np.concatenate([xForIntegral, ExtraX])
nTotal = np.concatenate([n_profile,   np.full(len(ExtraX), n_clad_eff)])
ax_n.plot(Xtotal, nTotal, 'b', linewidth=1.8)
ax_n.axhline(n_clad_eff, color='orange', lw=0.9, ls='--', alpha=0.7,
             label=f'n_clad = {n_clad_eff:.4f}')
_fname = getattr(cfg, "fiber_name", "Fibra")
ax_n.set_title(f'Perfil de indice — {_fname}')
ax_n.set_xlabel('x Radio normalizado')
ax_n.set_ylabel('n(x)')
ax_n.legend(fontsize=9)
ax_n.grid(True, alpha=0.3)

# ===========================================================================
# PARAMETROS DE LA ECUACION CARACTERISTICA
# ===========================================================================
k01 = 2 * np.pi / cfg.lambda1
k02 = 2 * np.pi / cfg.lambda2
Beta0 = np.linspace(
    np.sqrt(k02**2 * n_clad_eff**2),
    np.sqrt(k01**2 * n_max_eff**2),
    cfg.Beta0Steps + 2)[1:-1]

NA = np.sqrt(max(n_max_eff**2 - n_clad_eff**2, 0.0))

# ===========================================================================
# FUNCION AUXILIAR (usada en visualizacion)
# ===========================================================================

def _spline_zeros(x_data, y_data, k=5, n_eval=8000):
    spl    = make_interp_spline(x_data, y_data, k=k)
    x_eval = np.linspace(x_data[0], x_data[-1], n_eval)
    y_eval = spl(x_eval)
    sign_changes = np.where(np.diff(np.sign(y_eval)) != 0)[0]
    roots = []
    for i in sign_changes:
        try:
            roots.append(brentq(spl, x_eval[i], x_eval[i + 1],
                                xtol=1e-15, maxiter=200))
        except ValueError:
            x0, x1_ = x_eval[i], x_eval[i + 1]
            y0, y1_ = y_eval[i], y_eval[i + 1]
            if y1_ != y0:
                roots.append(x0 - y0 * (x1_ - x0) / (y1_ - y0))
    return np.array(roots)


# ===========================================================================
# COMPUTO COMPLETO EN C++ (paralelo con OpenMP)
# ===========================================================================
t_start = time.time()
sol = solve_bragg_fiber(
    Beta0, xForIntegral, n_profile,
    a, n_max_eff, n_clad_eff,
    cfg.N, cfg.NvaluesForK,
    cfg.LambdaBuscada,
    JumpsForIntegration,
    psi_tol   = cfg.psi_tol,
    max_modes = cfg.max_modes,
    psi_max   = cfg.psi_max,
)
print(f"Tiempo de computo: {time.time() - t_start:.2f} s")

Ks_matrix       = sol['ks']
n_modes_arr     = sol['n_modes']
PsiTotal        = sol['psi_total']
CorrespondingMs = sol['psi_ms']
ContadorDeModos = sol['psi_count']
max_modes_found = Ks_matrix.shape[1]

# ===========================================================================
# CURVAS DE DISPERSION b vs V
# ===========================================================================
b_mat     = np.zeros((cfg.Beta0Steps, max_modes_found))
Lambdas_m = np.zeros((cfg.Beta0Steps, max_modes_found))
Vs_mat    = np.zeros((cfg.Beta0Steps, max_modes_found))

for i, b0 in enumerate(Beta0):
    nc = n_modes_arr[i]
    if nc == 0:
        continue
    Ks_row = Ks_matrix[i, :nc]
    b_mat[i, :nc]     = ((b0 / Ks_row)**2 - n_clad_eff**2) / (n_max_eff**2 - n_clad_eff**2)
    Lambdas_m[i, :nc] = 2 * np.pi / Ks_row
    Vs_mat[i, :nc]    = 2 * np.pi * a * NA / Lambdas_m[i, :nc]

fig_bv, ax_bv = plt.subplots(figsize=(7, 5))
for col in range(max_modes_found):
    mask = Vs_mat[:, col] > 0
    if mask.any():
        ax_bv.plot(Vs_mat[mask, col], b_mat[mask, col])
ax_bv.set_title(f'Modos LP — {_fname}')
ax_bv.set_xlabel('V')
ax_bv.set_ylabel('b')
ax_bv.grid(True, linestyle='--', alpha=0.5)

# ===========================================================================
# PERFILES DE INTENSIDAD MODAL
# ===========================================================================
if ContadorDeModos > 0:
    fig_psi, ax_psi = plt.subplots(figsize=(7, 5))
    ax_psi.plot(xForIntegral, PsiTotal.T)
    ax_psi.set_title(f'Perfiles de modo — {_fname}')
    ax_psi.grid(True)
    ax_psi.set_xlabel('Radio normalizado')
    ax_psi.set_ylabel('Intensidad [u.a.]')

    # =========================================================================
    # DISTRIBUCIONES 2-D DEL CAMPO Ez
    # =========================================================================
    _gs = cfg.Ez_grid_size
    _xy = np.linspace(-1, 1, _gs)
    Xc, Yc = np.meshgrid(_xy, _xy)
    Rc     = np.sqrt(Xc**2 + Yc**2)
    Theta  = np.arctan2(Yc, Xc)

    # Mapa azul-blanco-rojo (igual que MATLAB original)
    c1, c2, c3 = np.array([0,0,1]), np.array([1,1,1]), np.array([1,0,0])
    t = np.linspace(0, 1, 256)
    cmap_data = np.stack([
        np.where(t < 0.5,
                 c1[k] + 2*t*(c2[k]-c1[k]),
                 c2[k] + 2*(t-0.5)*(c3[k]-c2[k]))
        for k in range(3)
    ], axis=1)
    custom_cmap = ListedColormap(cmap_data)
    norm_field  = Normalize(vmin=-1, vmax=1)

    valid_modes = []
    x_u, idx_u = np.unique(xForIntegral, return_index=True)
    for mode_idx in range(ContadorDeModos):
        IntMax = np.max(np.abs(PsiTotal[mode_idx]))
        if IntMax == 0:
            continue
        y_u     = PsiTotal[mode_idx, idx_u] / IntMax
        Fspline = make_interp_spline(x_u, y_u,
                                     k=min(cfg.SplOrder - 1, len(x_u) - 1))
        r_clip = np.clip(Rc, x_u[0], x_u[-1])
        Ez = Fspline(r_clip) * np.cos(CorrespondingMs[mode_idx] * Theta)
        Ez[Rc > 1.0] = 0.0
        valid_modes.append((CorrespondingMs[mode_idx], Ez))

    COLS     = 3
    ROWS     = 2
    PER_PAGE = COLS * ROWS
    n_pages  = math.ceil(len(valid_modes) / PER_PAGE)
    fsz      = cfg.Ez_fig_size

    for page in range(n_pages):
        batch = valid_modes[page * PER_PAGE : (page + 1) * PER_PAGE]
        fig_ez, axes = plt.subplots(ROWS, COLS,
                                    figsize=(fsz * COLS, fsz * ROWS),
                                    squeeze=False)
        fig_ez.suptitle(f'Campo Ez — {_fname}  (pag. {page+1}/{n_pages})',
                        fontsize=12)

        for k_sub, (m_order, Ez) in enumerate(batch):
            ax   = axes[k_sub // COLS][k_sub % COLS]
            mesh = ax.pcolormesh(Xc, Yc, Ez,
                                 cmap=custom_cmap, norm=norm_field,
                                 shading='auto')
            ax.set_aspect('equal')
            ax.set_title(f'l = {m_order}', fontsize=10)
            ax.set_xlabel('x'); ax.set_ylabel('y')
            ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
            fig_ez.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)

        for k_empty in range(len(batch), PER_PAGE):
            axes[k_empty // COLS][k_empty % COLS].set_visible(False)

        fig_ez.tight_layout()

plt.show()
