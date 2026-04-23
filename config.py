"""
config.py
=========
Parametros del solver de modos LP en fibra optica.
Generado por fiber_designer.py — edita aqui o vuelve a exportar desde la GUI.

PERFIL: si hay 'profile_layers' (Opcion B) tiene prioridad sobre
los parametros simples NumberLayers/n1/n2_idx (Opcion A).
"""

# ---------------------------------------------------------------------------
# Identificacion
# ---------------------------------------------------------------------------
fiber_name = 'Modos'

# ---------------------------------------------------------------------------
# Longitudes de onda
# ---------------------------------------------------------------------------
lambda1       = 4.15e-07    # Extremo inferior del barrido [m]
lambda2       = 4.2e-07    # Extremo superior del barrido [m]
LambdaBuscada = 4.1844e-07  # Lambda para perfiles de campo [m]

# ---------------------------------------------------------------------------
# Resolucion del solver
# ---------------------------------------------------------------------------
Beta0Steps     = 300     # Puntos de Beta0
NvaluesForK    = 1300    # Puntos de k0 por cada Beta0
N              = 100     # Orden de la serie de potencias
NumberOfPoints = 3000    # Puntos de discretizacion del perfil

# ---------------------------------------------------------------------------
# Busqueda de modos
# ---------------------------------------------------------------------------
SplOrder  = 6       # Grado de la spline (grado = SplOrder - 1)
psi_tol   = 1e-11 # Tolerancia |lambda - LambdaBuscada| [m]
max_modes = 100     # Maximo de modos almacenados por Beta0
psi_max   = 500     # Maximo total de perfiles Psi

# ---------------------------------------------------------------------------
# Graficas
# ---------------------------------------------------------------------------
fig_dpi      = 150   # DPI de todas las figuras
Ez_grid_size = 400   # Resolucion Ez [pixeles por lado]
Ez_fig_size  = 3     # Tamano de cada subplot [pulgadas]

# ---------------------------------------------------------------------------
# PERFIL DE FIBRA
# ---------------------------------------------------------------------------
# Opcion A: capas alternas simples (activa solo si no hay profile_layers)
NumberLayers = 1
n1           = 1.4420
n2_idx       = 1.4400
Radious      = 1.000000e-05

# Opcion B: perfil personalizado — tiene prioridad sobre Opcion A
profile_layers = [
    {'width_um': 10.0, 'n_left': 1.442, 'n_right': 1.44, 'profile': 'Potencia', 'alpha': 6.0},
]
n_cladding = 1.44
Radious    = 1.000000e-05
