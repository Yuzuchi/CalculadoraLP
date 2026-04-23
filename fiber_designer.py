"""
fiber_designer.py
=================
GUI para disenar perfiles de fibra optica, configurar la simulacion y
visualizar los resultados directamente.

Pestanas izquierda : "Perfil de Fibra" | "Simulacion"
Pestanas derecha   : "Perfil" | "Dispersion b-V" | "Modos" | "Campo Ez"

Requisitos:
    pip install customtkinter matplotlib numpy scipy
    Compilar ninteg.dll con:  python build_shared.py
"""

import os, sys, importlib, time, math, threading
import customtkinter as ctk
import numpy as np
import matplotlib; matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import ListedColormap, Normalize
from scipy.interpolate import make_interp_spline

# ── Intentar cargar el solver C++ ─────────────────────────────────────────────
try:
    from ninteg_bridge import solve_bragg_fiber as _cpp_solver
    _SOLVER_OK = True
except Exception as _solver_exc:
    _SOLVER_OK = False
    _solver_exc_msg = str(_solver_exc)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

def _app_dir():
    """Directorio donde reside el .exe (frozen) o el .py (desarrollo)."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))

CONFIG_PATH = os.path.join(_app_dir(), "config.py")

# Asegurar que config.py sea importable desde su directorio real
_cfg_dir = _app_dir()
if _cfg_dir not in sys.path:
    sys.path.insert(0, _cfg_dir)
PROFILE_TYPES = ["Escalonado", "Lineal", "Parabolico", "Potencia"]
N_PTS_PREVIEW = 2000
EZ_ROWS, EZ_COLS = 2, 3

# ── Mapa azul-blanco-rojo (igual que MATLAB) ──────────────────────────────────
def _bwr():
    c1, c2, c3 = np.array([0,0,1.]), np.array([1.,1.,1.]), np.array([1.,0.,0.])
    t = np.linspace(0, 1, 256)
    d = np.stack([np.where(t<.5, c1[k]+2*t*(c2[k]-c1[k]),
                           c2[k]+2*(t-.5)*(c3[k]-c2[k])) for k in range(3)], 1)
    return ListedColormap(d)
BWR  = _bwr()
NORM = Normalize(vmin=-1, vmax=1)

# ── Construccion del perfil (visualizacion) ───────────────────────────────────
def build_profile(layers, n_clad, n_pts=N_PTS_PREVIEW):
    """Devuelve (r_um, n_arr, jump_idx, total_r_m) — coordenada en micrometros."""
    valid = [L for L in layers if L and L.get("width_um", 0) > 0]
    if not valid:
        r = np.linspace(0, 10., n_pts)
        return r, np.full(n_pts, n_clad), [], 10e-6
    widths, total_um = [L["width_um"] for L in valid], sum(L["width_um"] for L in valid)
    r_um = np.linspace(0., total_um, n_pts)
    n    = np.full(n_pts, n_clad, dtype=float)
    r0, jumps = 0., []
    for i, L in enumerate(valid):
        W  = L["width_um"]; r1 = r0 + W
        mk = (r_um >= r0) & (r_um < r1 if i < len(valid)-1 else r_um <= r1+1e-12)
        if mk.any():
            t  = (r_um[mk]-r0)/W
            nl, nr = float(L["n_left"]), float(L.get("n_right", L["n_left"]))
            pt = L.get("profile","Escalonado")
            if   pt == "Escalonado": n[mk] = nl
            elif pt == "Lineal":     n[mk] = nl+(nr-nl)*t
            elif pt == "Parabolico": n[mk] = np.sqrt(np.maximum(nl**2-(nl**2-nr**2)*t**2, 1e-12))
            else:
                a = max(float(L.get("alpha",2.0)),0.01)
                n[mk] = np.sqrt(np.maximum(nl**2-(nl**2-nr**2)*t**a, 1e-12))
        if i < len(valid)-1:
            jumps.append(int(round(r1/total_um*(n_pts-1))))
        r0 = r1
    return r_um, n, jumps, total_um*1e-6

# ── Construccion del perfil (solver — coordenada normalizada [0,1]) ───────────
def build_profile_solver(layers, n_clad, n_pts):
    """Devuelve (x_norm, n_arr, jump_idx) compatible con solve_bragg_fiber."""
    valid = [L for L in layers if L and L.get("width_um",0) > 0]
    if not valid:
        return np.linspace(0,1,n_pts), np.full(n_pts, n_clad), []
    total = sum(L["width_um"] for L in valid)
    x = np.linspace(0.,1.,n_pts); n = np.full(n_pts, n_clad, dtype=float)
    r0, jumps = 0., []
    for i, L in enumerate(valid):
        W  = L["width_um"]/total; r1 = r0+W
        mk = (x >= r0) & (x < r1 if i < len(valid)-1 else x <= r1+1e-12)
        if mk.any():
            t  = (x[mk]-r0)/W
            nl, nr = float(L["n_left"]), float(L.get("n_right", L["n_left"]))
            pt = L.get("profile","Escalonado")
            if   pt == "Escalonado": n[mk] = nl
            elif pt == "Lineal":     n[mk] = nl+(nr-nl)*t
            elif pt == "Parabolico": n[mk] = np.sqrt(np.maximum(nl**2-(nl**2-nr**2)*t**2,1e-12))
            else:
                a = max(float(L.get("alpha",2.0)),0.01)
                n[mk] = np.sqrt(np.maximum(nl**2-(nl**2-nr**2)*t**a,1e-12))
        if i < len(valid)-1:
            jumps.append(int(round(r1*(n_pts-1))))
        r0 = r1
    return x, n, jumps

# ── LayerRow ──────────────────────────────────────────────────────────────────
class LayerRow(ctk.CTkFrame):
    def __init__(self, parent, index, on_change, on_delete, on_move_up, on_move_down):
        super().__init__(parent, corner_radius=8, border_width=1, border_color="#3a3a5a")
        self._index = index
        self._on_change, self._on_delete = on_change, on_delete
        self._on_move_up, self._on_move_down = on_move_up, on_move_down
        self._build()

    def _build(self):
        # Fila 1: titulo / tipo / botones
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.pack(fill="x", padx=8, pady=(7,2))
        self._lbl = ctk.CTkLabel(top, text=self._title(),
                                  font=ctk.CTkFont(weight="bold"), width=56, anchor="w")
        self._lbl.pack(side="left")
        self._type_var = ctk.StringVar(value="Escalonado")
        ctk.CTkOptionMenu(top, values=PROFILE_TYPES, variable=self._type_var,
                          command=self._on_type_change, width=128, height=28,
                          dynamic_resizing=False).pack(side="left", padx=(4,0))
        for txt, cmd in (("✕",self._on_delete),("▼",self._on_move_down),("▲",self._on_move_up)):
            fc = "#7a1a1a" if txt=="✕" else "#2a2a4a"
            hc = "#c0392b" if txt=="✕" else "#4a4a8a"
            ctk.CTkButton(top, text=txt, width=28, height=26, fg_color=fc,
                          hover_color=hc, command=cmd).pack(side="right", padx=1)

        # Fila 2: W µm + n₁ (siempre)
        self._mid = ctk.CTkFrame(self, fg_color="transparent")
        self._mid.pack(fill="x", padx=8, pady=(0,7))
        self._width_var = self._entry(self._mid, "W µm", "5.0",  70)
        self._n1_var    = self._entry(self._mid, "n₁",   "1.442", 88)

        # Fila 3: n₂ + α (solo para perfiles graduados)
        self._grad_row    = ctk.CTkFrame(self, fg_color="transparent")
        self._n2_var      = self._entry(self._grad_row, "n₂", "1.440", 88)
        self._alpha_lbl   = ctk.CTkLabel(self._grad_row, text="α", width=22, anchor="e")
        self._alpha_var   = ctk.StringVar(value="2.0")
        self._alpha_entry = ctk.CTkEntry(self._grad_row, textvariable=self._alpha_var,
                                         width=70, height=26)
        self._alpha_var.trace_add("write", lambda *_: self._on_change())
        self._on_type_change("Escalonado")

    def _entry(self, parent, lbl, default, width):
        ctk.CTkLabel(parent, text=lbl, width=28, anchor="e").pack(side="left")
        var = ctk.StringVar(value=default)
        ctk.CTkEntry(parent, textvariable=var, width=width, height=26
                     ).pack(side="left", padx=(0,6))
        var.trace_add("write", lambda *_: self._on_change())
        return var

    def _title(self): return f"Capa {self._index+1}"

    def _on_type_change(self, val):
        is_graded = val in ("Lineal","Parabolico","Potencia")
        if is_graded:
            self._mid.pack(fill="x", padx=8, pady=(0,2))
            self._grad_row.pack(fill="x", padx=8, pady=(0,7))
        else:
            self._mid.pack(fill="x", padx=8, pady=(0,7))
            self._grad_row.pack_forget()
        self._alpha_lbl.pack_forget(); self._alpha_entry.pack_forget()
        if val == "Potencia":
            self._alpha_lbl.pack(side="left")
            self._alpha_entry.pack(side="left", padx=(0,6))
        self._on_change()

    def set_index(self, idx):
        self._index = idx; self._lbl.configure(text=self._title())

    def get_data(self):
        try:
            return {"width_um": float(self._width_var.get()),
                    "n_left"  : float(self._n1_var.get()),
                    "n_right" : float(self._n2_var.get()),
                    "profile" : self._type_var.get(),
                    "alpha"   : float(self._alpha_var.get()),
                    "valid"   : True}
        except ValueError:
            return {"valid": False}

    def set_data(self, d):
        self._width_var.set(str(d.get("width_um",5.0)))
        self._n1_var.set(str(d.get("n_left",1.442)))
        self._n2_var.set(str(d.get("n_right",1.440)))
        p = d.get("profile","Escalonado")
        self._type_var.set(p); self._alpha_var.set(str(d.get("alpha",2.0)))
        self._on_type_change(p)

# ── Aplicacion principal ──────────────────────────────────────────────────────
class FiberDesigner(ctk.CTk):

    _SIM_PARAMS = [
        ("_sec_","Identificacion","",""),
        ("fiber_name",    "Nombre de la fibra",    "",   "Mi Fibra"),
        ("_sec_","Longitudes de onda","",""),
        ("lambda1",       "lambda1",               "m",  "0.415e-6"),
        ("lambda2",       "lambda2",               "m",  "0.420e-6"),
        ("LambdaBuscada", "Lambda buscada",        "m",  "0.41844e-6"),
        ("_sec_","Resolucion del solver","",""),
        ("Beta0Steps",    "Pasos Beta0",           "",   "300"),
        ("NvaluesForK",   "Puntos k0 por Beta0",   "",   "1300"),
        ("N",             "Orden serie potencias", "",   "100"),
        ("NumberOfPoints","Puntos discretizacion", "",   "3000"),
        ("_sec_","Busqueda de modos","",""),
        ("SplOrder",      "Orden spline",          "",   "6"),
        ("psi_tol",       "Tolerancia psi",        "m",  "1e-11"),
        ("max_modes",     "Max modos por Beta0",   "",   "100"),
        ("psi_max",       "Max perfiles Psi",      "",   "500"),
        ("_sec_","Graficas","",""),
        ("fig_dpi",       "DPI figuras",           "",   "150"),
        ("Ez_grid_size",  "Resolucion Ez",         "px", "400"),
        ("Ez_fig_size",   "Tamano subplot",        "in", "4"),
    ]

    def __init__(self):
        super().__init__()
        self.title("Disenador de Fibra Optica")
        self.geometry("1280x760"); self.minsize(1000, 640)

        self._rows: list[LayerRow] = []
        self._debounce_id  = None
        self._sim_vars     = {}

        # Estado de simulacion
        self._sim_running    = False
        self._sim_result     = None
        self._sim_extra      = None
        self._sim_start_time = 0.
        self._ez_valid_modes = []
        self._ez_current_page= 0
        self._ez_total_pages = 0

        self._build_ui()
        self._load_config_values()
        self._preset_step()

    # ── construccion UI ───────────────────────────────────────────────────
    def _build_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Panel izquierdo
        lp = ctk.CTkFrame(self, width=395, corner_radius=0)
        lp.grid(row=0, column=0, sticky="nsew")
        lp.grid_propagate(False)
        lp.grid_rowconfigure(0, weight=1)
        lp.grid_columnconfigure(0, weight=1)

        self._tabs = ctk.CTkTabview(lp, anchor="nw")
        self._tabs.grid(row=0, column=0, sticky="nsew", padx=4, pady=(4,0))
        self._build_profile_tab(self._tabs.add("  Perfil de Fibra  "))
        self._build_sim_tab(   self._tabs.add("  Simulacion  "))

        # Botones inferiores
        btn_f = ctk.CTkFrame(lp, fg_color="transparent")
        btn_f.grid(row=1, column=0, sticky="ew", padx=10, pady=(4,2))
        btn_f.grid_columnconfigure((0,1), weight=1)

        ctk.CTkButton(btn_f, text="Exportar config.py",
                      command=self._export, height=34,
                      fg_color="#1a5c38", hover_color="#27ae60",
                      font=ctk.CTkFont(size=12, weight="bold")
                      ).grid(row=0, column=0, sticky="ew", padx=(0,3))

        self._run_btn = ctk.CTkButton(
            btn_f, text="▶  Correr", command=self._run_simulation,
            height=34, fg_color="#1a3a6e", hover_color="#2563ae",
            font=ctk.CTkFont(size=12, weight="bold"),
            state="normal" if _SOLVER_OK else "disabled")
        self._run_btn.grid(row=0, column=1, sticky="ew", padx=(3,0))

        self._status_var = ctk.StringVar(
            value="" if _SOLVER_OK else "! Compila ninteg.dll primero")
        ctk.CTkLabel(lp, textvariable=self._status_var,
                     font=ctk.CTkFont(size=10), text_color="#aaaaaa"
                     ).grid(row=2, column=0, pady=(2,8))

        # Panel derecho
        rp = ctk.CTkFrame(self, fg_color="transparent", corner_radius=0)
        rp.grid(row=0, column=1, sticky="nsew")
        rp.grid_rowconfigure(0, weight=1)
        rp.grid_rowconfigure(1, weight=0)
        rp.grid_columnconfigure(0, weight=1)

        self._result_tabs = ctk.CTkTabview(rp, anchor="nw")
        self._result_tabs.grid(row=0, column=0, sticky="nsew", padx=8, pady=(8,2))

        self._build_canvas_perfil( self._result_tabs.add("  Perfil  "))
        self._build_canvas_disp(   self._result_tabs.add("  Dispersion b-V  "))
        self._build_canvas_modos(  self._result_tabs.add("  Modos  "))
        self._build_canvas_ez(     self._result_tabs.add("  Campo Ez  "))

        # Barra de informacion
        ib = ctk.CTkFrame(rp, fg_color="transparent", height=32)
        ib.grid(row=1, column=0, sticky="ew", padx=14, pady=(0,6))
        self._lbl_r  = ctk.CTkLabel(ib, text="Radio: —",  font=ctk.CTkFont(size=11))
        self._lbl_r.pack(side="left", padx=10)
        self._lbl_na = ctk.CTkLabel(ib, text="NA: —",     font=ctk.CTkFont(size=11))
        self._lbl_na.pack(side="left", padx=10)
        self._lbl_v  = ctk.CTkLabel(ib, text="V: —",      font=ctk.CTkFont(size=11))
        self._lbl_v.pack(side="left", padx=10)
        self._lbl_nc = ctk.CTkLabel(ib, text="Capas: 0",  font=ctk.CTkFont(size=11))
        self._lbl_nc.pack(side="right", padx=10)

    # ── canvases del panel derecho ────────────────────────────────────────
    def _make_fig_canvas(self, parent):
        parent.grid_rowconfigure(0, weight=1)
        parent.grid_columnconfigure(0, weight=1)
        fig = Figure(facecolor="#0f0f1e")
        fig.patch.set_facecolor("#0f0f1e")
        can = FigureCanvasTkAgg(fig, master=parent)
        can.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        return fig, can

    def _build_canvas_perfil(self, parent):
        self._fig_p, self._canvas_p = self._make_fig_canvas(parent)
        self._ax_p = self._fig_p.add_subplot(111)

    def _build_canvas_disp(self, parent):
        self._fig_d, self._canvas_d = self._make_fig_canvas(parent)
        self._ax_d = self._fig_d.add_subplot(111)
        self._placeholder(self._ax_d, self._canvas_d)

    def _build_canvas_modos(self, parent):
        self._fig_m, self._canvas_m = self._make_fig_canvas(parent)
        self._ax_m = self._fig_m.add_subplot(111)
        self._placeholder(self._ax_m, self._canvas_m)

    def _build_canvas_ez(self, parent):
        parent.grid_rowconfigure(0, weight=1)
        parent.grid_rowconfigure(1, weight=0)
        parent.grid_columnconfigure(0, weight=1)

        ez_f = ctk.CTkFrame(parent, fg_color="transparent")
        ez_f.grid(row=0, column=0, sticky="nsew")
        ez_f.grid_rowconfigure(0, weight=1)
        ez_f.grid_columnconfigure(0, weight=1)

        self._fig_ez = Figure(facecolor="#0f0f1e")
        self._fig_ez.patch.set_facecolor("#0f0f1e")
        self._canvas_ez = FigureCanvasTkAgg(self._fig_ez, master=ez_f)
        self._canvas_ez.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        # Navegacion de paginas
        nav = ctk.CTkFrame(parent, fg_color="transparent", height=36)
        nav.grid(row=1, column=0, sticky="ew", padx=8, pady=(2,4))
        nav.grid_columnconfigure(1, weight=1)
        self._ez_prev_btn = ctk.CTkButton(nav, text="◀", width=36, height=28,
                                           command=self._ez_prev_page, state="disabled")
        self._ez_prev_btn.grid(row=0, column=0, padx=(0,4))
        self._ez_page_lbl = ctk.CTkLabel(nav, text="—", font=ctk.CTkFont(size=11))
        self._ez_page_lbl.grid(row=0, column=1)
        self._ez_next_btn = ctk.CTkButton(nav, text="▶", width=36, height=28,
                                           command=self._ez_next_page, state="disabled")
        self._ez_next_btn.grid(row=0, column=2, padx=(4,0))

        # Placeholder inicial
        ax = self._fig_ez.add_subplot(111)
        self._placeholder(ax, self._canvas_ez)

    def _placeholder(self, ax, canvas):
        ax.cla(); ax.set_facecolor("#0f0f1e")
        for sp in ax.spines.values(): sp.set_edgecolor("#1e1e3e")
        ax.tick_params(colors="#1e1e3e"); ax.set_xticks([]); ax.set_yticks([])
        ax.text(0.5, 0.5, "Corre la simulacion\npara ver los resultados",
                ha="center", va="center", transform=ax.transAxes,
                color="#555577", fontsize=13)
        try: ax.get_figure().tight_layout(pad=1.0)
        except Exception: pass
        canvas.draw_idle()

    # ── tab Perfil de Fibra ───────────────────────────────────────────────
    def _build_profile_tab(self, parent):
        parent.grid_rowconfigure(2, weight=1)
        parent.grid_columnconfigure(0, weight=1)
        cf = ctk.CTkFrame(parent, fg_color="transparent")
        cf.grid(row=0, column=0, sticky="ew", padx=8, pady=(8,4))
        ctk.CTkLabel(cf, text="n cladding (exterior):").pack(side="left")
        self._n_clad_var = ctk.StringVar(value="1.440")
        ctk.CTkEntry(cf, textvariable=self._n_clad_var, width=92, height=28
                     ).pack(side="left", padx=8)
        self._n_clad_var.trace_add("write", lambda *_: self._schedule_update())
        ctk.CTkLabel(parent, text="Capas (nucleo → exterior):",
                     font=ctk.CTkFont(size=12, weight="bold")
                     ).grid(row=1, column=0, sticky="w", padx=8, pady=(4,2))
        self._scroll = ctk.CTkScrollableFrame(parent, fg_color="#1a1a2e")
        self._scroll.grid(row=2, column=0, sticky="nsew", padx=4, pady=4)
        self._scroll.grid_columnconfigure(0, weight=1)
        ctk.CTkButton(parent, text="＋  Agregar capa",
                      command=self._add_layer, height=30
                      ).grid(row=3, column=0, sticky="ew", padx=8, pady=(2,4))
        ctk.CTkFrame(parent, height=2, fg_color="#333355"
                     ).grid(row=4, column=0, sticky="ew", padx=8, pady=4)
        ctk.CTkLabel(parent, text="Presets:",
                     font=ctk.CTkFont(size=12)
                     ).grid(row=5, column=0, sticky="w", padx=8)
        pf = ctk.CTkFrame(parent, fg_color="transparent")
        pf.grid(row=6, column=0, padx=6, pady=(2,6), sticky="ew")
        for i in range(5): pf.grid_columnconfigure(i, weight=1)
        for col, (lbl, cmd) in enumerate([
            ("Step",    self._preset_step),
            ("Bragg",   self._preset_bragg),
            ("GRIN",    self._preset_grin),
            ("W-fiber", self._preset_wfiber),
            ("SMF-28",  self._preset_smf28),
        ]):
            ctk.CTkButton(pf, text=lbl, command=cmd, height=28
                          ).grid(row=0, column=col, padx=2, sticky="ew")

    # ── tab Simulacion ────────────────────────────────────────────────────
    def _build_sim_tab(self, parent):
        parent.grid_rowconfigure(0, weight=1)
        parent.grid_columnconfigure(0, weight=1)
        scroll = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        scroll.grid(row=0, column=0, sticky="nsew")
        scroll.grid_columnconfigure(0, weight=1)
        for key, label, unit, default in self._SIM_PARAMS:
            if key == "_sec_":
                hdr = ctk.CTkFrame(scroll, fg_color="#1e2040", corner_radius=6)
                hdr.pack(fill="x", padx=4, pady=(10,2))
                ctk.CTkLabel(hdr, text=label,
                             font=ctk.CTkFont(weight="bold", size=12),
                             anchor="w").pack(fill="x", padx=10, pady=5)
                continue
            row = ctk.CTkFrame(scroll, fg_color="transparent")
            row.pack(fill="x", padx=8, pady=3)
            row.grid_columnconfigure(0, weight=1)
            ctk.CTkLabel(row, text=label+(f"  [{unit}]" if unit else ""),
                         anchor="w", font=ctk.CTkFont(size=11)
                         ).grid(row=0, column=0, sticky="w")
            var = ctk.StringVar(value=default)
            self._sim_vars[key] = var
            ctk.CTkEntry(row, textvariable=var, width=130, height=26
                         ).grid(row=0, column=1, sticky="e")

    # ── cargar config ─────────────────────────────────────────────────────
    def _load_config_values(self):
        try:
            if "config" in sys.modules:
                importlib.reload(sys.modules["config"])
            import config as _cfg
            for key, var in self._sim_vars.items():
                val = getattr(_cfg, key, None)
                if val is not None: var.set(str(val))
            if hasattr(_cfg, "n_cladding"):
                self._n_clad_var.set(str(_cfg.n_cladding))
            elif hasattr(_cfg, "n2_idx"):
                self._n_clad_var.set(str(_cfg.n2_idx))
            if hasattr(_cfg, "profile_layers") and _cfg.profile_layers:
                self._clear_layers()
                for ld in _cfg.profile_layers:
                    self._add_layer(ld)
        except Exception:
            pass

    # ── gestion de capas ──────────────────────────────────────────────────
    def _make_row(self, data=None):
        ref = [None]
        row = LayerRow(self._scroll, len(self._rows),
                       on_change    = self._schedule_update,
                       on_delete    = lambda: self._delete_layer(ref[0]),
                       on_move_up   = lambda: self._move_layer(ref[0], -1),
                       on_move_down = lambda: self._move_layer(ref[0], +1))
        ref[0] = row
        if data: row.set_data(data)
        row.grid(row=len(self._rows), column=0, sticky="ew", padx=4, pady=3)
        self._rows.append(row)

    def _add_layer(self, data=None):
        self._make_row(data); self._schedule_update()

    def _delete_layer(self, row):
        if len(self._rows) <= 1: return
        idx = self._rows.index(row)
        row.grid_forget(); row.destroy(); self._rows.pop(idx)
        self._reindex(); self._schedule_update()

    def _move_layer(self, row, d):
        idx = self._rows.index(row); nxt = idx+d
        if nxt < 0 or nxt >= len(self._rows): return
        a, b = self._rows[idx].get_data(), self._rows[nxt].get_data()
        self._rows[idx].set_data(b); self._rows[nxt].set_data(a)
        self._schedule_update()

    def _reindex(self):
        for i, row in enumerate(self._rows):
            row.set_index(i)
            row.grid(row=i, column=0, sticky="ew", padx=4, pady=3)

    def _clear_layers(self):
        for row in self._rows: row.grid_forget(); row.destroy()
        self._rows.clear()

    # ── actualizacion del perfil (canvas izquierdo) ───────────────────────
    def _schedule_update(self):
        if self._debounce_id: self.after_cancel(self._debounce_id)
        self._debounce_id = self.after(180, self._update_profile_plot)

    def _update_profile_plot(self):
        self._debounce_id = None
        try: n_clad = float(self._n_clad_var.get())
        except ValueError: return
        layer_data = [row.get_data() for row in self._rows]
        r_um, n_arr, _, total_m = build_profile(layer_data, n_clad)
        total_um = total_m*1e6
        ax = self._ax_p; ax.cla()
        ax.set_facecolor("#0f0f1e"); self._fig_p.patch.set_facecolor("#0f0f1e")
        ext = max(total_um*0.20, 1.5)
        ax.plot(np.concatenate([r_um,[total_um,total_um+ext]]),
                np.concatenate([n_arr,[n_clad,n_clad]]),
                color="#4fc3f7", lw=2.4, zorder=3)
        palette = ["#162440","#241635","#142818","#302010","#2a1428","#103030"]
        r0 = 0.
        valid_layers = [L for L in layer_data if L and L.get("valid")]
        for i, L in enumerate(valid_layers):
            r1 = r0+L["width_um"]
            ax.axvspan(r0, r1, alpha=0.32, color=palette[i%len(palette)], zorder=1)
            ax.axvline(r1, color="#555580", lw=0.9, ls="--", zorder=2)
            ax.text((r0+r1)/2, n_clad+(np.max(n_arr)-n_clad)*0.06,
                    f"C{i+1}", ha="center", color="#aaaacc", fontsize=8)
            r0 = r1
        ax.axhline(n_clad, color="#ff8a65", lw=1., ls=":", alpha=0.8)
        ax.text(total_um+ext*0.05, n_clad, f" n={n_clad:.4f}",
                va="bottom", color="#ff8a65", fontsize=8)
        fname = self._sim_vars.get("fiber_name")
        ax.set_title(fname.get() if fname else "Perfil",
                     color="#ffffff", fontsize=11, fontweight="bold")
        ax.set_xlabel("Radio r [µm]", color="#cccccc", fontsize=10)
        ax.set_ylabel("n(r)", color="#cccccc", fontsize=10)
        ax.tick_params(colors="#aaaaaa", labelsize=9)
        for sp in ax.spines.values(): sp.set_edgecolor("#333355")
        ax.set_xlim(0, total_um+ext)
        margin = (np.max(n_arr)-np.min(n_arr))*0.15+1e-4
        ax.set_ylim(np.min(n_arr)-margin, np.max(n_arr)+margin*2)
        ax.grid(True, color="#1e1e3e", alpha=0.8, lw=0.8)
        try: self._fig_p.tight_layout(pad=1.5)
        except Exception: pass
        self._canvas_p.draw_idle()
        # Info bar
        try: lam = float(self._sim_vars["LambdaBuscada"].get())
        except Exception: lam = 0.41844e-6
        n_core = float(np.max(n_arr))
        na = float(np.sqrt(max(n_core**2-n_clad**2, 0.)))
        V  = 2*np.pi*total_m*na/lam if total_m > 0 else 0.
        self._lbl_r.configure( text=f"Radio: {total_um:.2f} µm")
        self._lbl_na.configure(text=f"NA: {na:.4f}")
        self._lbl_v.configure( text=f"V ({lam*1e9:.0f}nm): {V:.2f}")
        self._lbl_nc.configure(text=f"Capas: {len(valid_layers)}")

    # ── presets ───────────────────────────────────────────────────────────
    def _preset_step(self):
        self._clear_layers(); self._n_clad_var.set("1.440")
        self._add_layer({"width_um":10.,"n_left":1.442,"n_right":1.442,"profile":"Escalonado"})
    def _preset_bragg(self):
        self._clear_layers(); self._n_clad_var.set("1.440")
        for i in range(5):
            n = 1.480 if i%2==0 else 1.460
            self._add_layer({"width_um":2.,"n_left":n,"n_right":n,"profile":"Escalonado"})
    def _preset_grin(self):
        self._clear_layers(); self._n_clad_var.set("1.440")
        self._add_layer({"width_um":10.,"n_left":1.480,"n_right":1.440,"profile":"Parabolico"})
    def _preset_wfiber(self):
        self._clear_layers(); self._n_clad_var.set("1.440")
        self._add_layer({"width_um":5.,"n_left":1.460,"n_right":1.460,"profile":"Escalonado"})
        self._add_layer({"width_um":4.,"n_left":1.434,"n_right":1.434,"profile":"Escalonado"})
    def _preset_smf28(self):
        self._clear_layers(); self._n_clad_var.set("1.4440")
        self._add_layer({"width_um":4.15,"n_left":1.4677,"n_right":1.4677,"profile":"Escalonado"})

    # ── simulacion ────────────────────────────────────────────────────────
    def _sv(self, key, default):
        """Leer un sim_var casteando al tipo de default."""
        v = self._sim_vars.get(key)
        if v is None: return default
        try: return type(default)(v.get())
        except Exception: return default

    def _run_simulation(self):
        if self._sim_running: return
        layers = [d for d in (r.get_data() for r in self._rows) if d.get("valid")]
        if not layers: return
        try: n_clad = float(self._n_clad_var.get())
        except ValueError: return

        n_pts   = self._sv("NumberOfPoints", 3000)
        xfi, n_prof, jumps = build_profile_solver(layers, n_clad, n_pts)
        total_m = sum(L["width_um"] for L in layers)*1e-6
        n_max   = float(np.max(n_prof))

        lam1 = self._sv("lambda1", 0.415e-6)
        lam2 = self._sv("lambda2", 0.420e-6)
        k01, k02 = 2*np.pi/lam1, 2*np.pi/lam2
        beta0_steps = self._sv("Beta0Steps", 300)
        Beta0 = np.linspace(np.sqrt(k02**2*n_clad**2),
                            np.sqrt(k01**2*n_max**2),
                            beta0_steps+2)[1:-1]

        params = dict(
            beta0=Beta0, xfi=xfi, n_prof=n_prof,
            a=total_m, n_max=n_max, n_clad=n_clad,
            N            = self._sv("N", 100),
            NvaluesForK  = self._sv("NvaluesForK", 1300),
            LambdaBuscada= self._sv("LambdaBuscada", 0.41844e-6),
            psi_tol      = self._sv("psi_tol", 1e-11),
            max_modes    = self._sv("max_modes", 100),
            psi_max      = self._sv("psi_max", 500),
            SplOrder     = self._sv("SplOrder", 6),
            lambda1=lam1, lambda2=lam2,
            Beta0Steps=beta0_steps, jumps=jumps,
        )

        self._sim_running = True
        self._sim_start_time = time.time()
        self._run_btn.configure(state="disabled", text="Corriendo...")
        self._status_var.set("Iniciando...")
        self.after(250, self._tick_timer)
        threading.Thread(target=self._sim_worker, args=(params,), daemon=True).start()

    def _tick_timer(self):
        if self._sim_running:
            self._status_var.set(f"Corriendo...  {time.time()-self._sim_start_time:.1f}s")
            self.after(250, self._tick_timer)

    def _sim_worker(self, p):
        try:
            sol = _cpp_solver(p['beta0'], p['xfi'], p['n_prof'],
                              p['a'], p['n_max'], p['n_clad'],
                              p['N'], p['NvaluesForK'], p['LambdaBuscada'],
                              p['jumps'], psi_tol=p['psi_tol'],
                              max_modes=p['max_modes'], psi_max=p['psi_max'])
            self._sim_result = sol
            self._sim_extra  = p
            self.after(0, self._on_sim_done)
        except Exception as e:
            self._sim_error = str(e)
            self.after(0, self._on_sim_error)

    def _on_sim_done(self):
        elapsed = time.time()-self._sim_start_time
        self._sim_running = False
        sol, p = self._sim_result, self._sim_extra
        n_modos = int(sol['psi_count'])
        self._status_var.set(
            f"Listo en {elapsed:.1f}s  —  {n_modos} modos en λ={p['LambdaBuscada']*1e9:.2f}nm")
        self._run_btn.configure(state="normal", text="▶  Correr")
        self._draw_dispersion(sol, p)
        self._draw_modos(sol, p)
        self._prepare_ez(sol, p)
        self._result_tabs.set("  Dispersion b-V  ")

    def _on_sim_error(self):
        self._sim_running = False
        self._run_btn.configure(state="normal", text="▶  Correr")
        self._status_var.set(f"Error: {self._sim_error}")

    # ── dibujo de resultados ──────────────────────────────────────────────
    def _style_ax(self, ax, title="", xlabel="", ylabel=""):
        ax.set_facecolor("#0f0f1e")
        ax.tick_params(colors="#aaaaaa", labelsize=9)
        for sp in ax.spines.values(): sp.set_edgecolor("#333355")
        ax.grid(True, color="#1e1e3e", alpha=0.8, lw=0.8)
        if title:  ax.set_title(title,  color="#ffffff",  fontsize=11, fontweight="bold")
        if xlabel: ax.set_xlabel(xlabel, color="#cccccc", fontsize=10)
        if ylabel: ax.set_ylabel(ylabel, color="#cccccc", fontsize=10)

    def _draw_dispersion(self, sol, p):
        Ks    = sol['ks']; nm = sol['n_modes']; a = p['a']
        beta0 = p['beta0']; n_max = p['n_max']; n_clad = p['n_clad']
        NA    = np.sqrt(max(n_max**2-n_clad**2, 0.))
        B     = len(beta0); M = Ks.shape[1]
        b_mat = np.zeros((B,M)); Vs_mat = np.zeros((B,M))
        for i, b0 in enumerate(beta0):
            nc = nm[i]
            if nc == 0: continue
            Kr = Ks[i,:nc]
            b_mat[i,:nc]  = ((b0/Kr)**2-n_clad**2)/(n_max**2-n_clad**2)
            lam = 2*np.pi/Kr
            Vs_mat[i,:nc] = 2*np.pi*a*NA/lam

        fname = self._sim_vars.get("fiber_name")
        name  = fname.get() if fname else "Fibra"

        ax = self._ax_d; ax.cla(); ax.set_facecolor("#0f0f1e")
        self._fig_d.patch.set_facecolor("#0f0f1e")
        colors = plt_cycle()
        for col in range(M):
            mk = Vs_mat[:,col] > 0
            if mk.any():
                ax.plot(Vs_mat[mk,col], b_mat[mk,col], color=next(colors), lw=1.5)
        self._style_ax(ax, f"Modos LP — {name}", "V", "b")
        try: self._fig_d.tight_layout(pad=1.5)
        except Exception: pass
        self._canvas_d.draw_idle()

    def _draw_modos(self, sol, p):
        if sol['psi_count'] == 0:
            self._placeholder(self._ax_m, self._canvas_m); return
        PsiTotal = sol['psi_total']; xfi = p['xfi']
        ms = sol['psi_ms']; cnt = sol['psi_count']
        fname = self._sim_vars.get("fiber_name")
        name  = fname.get() if fname else "Fibra"

        ax = self._ax_m; ax.cla(); ax.set_facecolor("#0f0f1e")
        self._fig_m.patch.set_facecolor("#0f0f1e")
        colors = plt_cycle()
        for idx in range(cnt):
            mx = np.max(np.abs(PsiTotal[idx]))
            if mx == 0: continue
            ax.plot(xfi, PsiTotal[idx]/mx, color=next(colors), lw=1.4,
                    label=f"l={ms[idx]}")
        self._style_ax(ax, f"Perfiles de modo — {name}",
                       "Radio normalizado", "Intensidad [u.a.]")
        if cnt <= 12:
            ax.legend(facecolor="#1a1a2e", edgecolor="#333355",
                      labelcolor="#cccccc", fontsize=8, ncol=2)
        try: self._fig_m.tight_layout(pad=1.5)
        except Exception: pass
        self._canvas_m.draw_idle()

    def _prepare_ez(self, sol, p):
        if sol['psi_count'] == 0:
            self._ez_valid_modes = []
            self._ez_total_pages = 0
            self._ez_page_lbl.configure(text="Sin modos")
            for btn in (self._ez_prev_btn, self._ez_next_btn):
                btn.configure(state="disabled")
            return

        PsiTotal = sol['psi_total']; ms = sol['psi_ms']
        cnt = sol['psi_count']; xfi = p['xfi']
        spl_k = min(int(self._sv("SplOrder",6))-1, 5)
        gs    = int(self._sv("Ez_grid_size", 400))
        xy    = np.linspace(-1, 1, gs)
        Xc, Yc = np.meshgrid(xy, xy)
        Rc  = np.sqrt(Xc**2+Yc**2)
        Th  = np.arctan2(Yc, Xc)
        x_u, idx_u = np.unique(xfi, return_index=True)

        self._ez_valid_modes = []
        for idx in range(cnt):
            mx = np.max(np.abs(PsiTotal[idx]))
            if mx == 0: continue
            y_u = PsiTotal[idx, idx_u]/mx
            Fs  = make_interp_spline(x_u, y_u, k=min(spl_k, len(x_u)-1))
            rc  = np.clip(Rc, x_u[0], x_u[-1])
            Ez  = Fs(rc)*np.cos(ms[idx]*Th)
            Ez[Rc > 1.0] = 0.
            self._ez_valid_modes.append((int(ms[idx]), Ez))

        PER = EZ_ROWS*EZ_COLS
        self._ez_total_pages  = math.ceil(len(self._ez_valid_modes)/PER)
        self._ez_current_page = 0
        self._draw_ez_page(0)
        for btn in (self._ez_prev_btn, self._ez_next_btn):
            btn.configure(state="normal")

    def _draw_ez_page(self, page):
        PER   = EZ_ROWS*EZ_COLS
        batch = self._ez_valid_modes[page*PER:(page+1)*PER]
        fname = self._sim_vars.get("fiber_name")
        name  = fname.get() if fname else "Fibra"

        fig = self._fig_ez; fig.clf()
        fig.patch.set_facecolor("#0f0f1e")
        gs    = int(self._sv("Ez_grid_size", 400))
        xy    = np.linspace(-1, 1, gs)
        Xc, Yc = np.meshgrid(xy, xy)

        axes = fig.subplots(EZ_ROWS, EZ_COLS, squeeze=False)
        fig.suptitle(f"Campo Ez — {name}  (pag. {page+1}/{self._ez_total_pages})",
                     color="#ffffff", fontsize=11, fontweight="bold")

        for k, (m_order, Ez) in enumerate(batch):
            ax = axes[k//EZ_COLS][k%EZ_COLS]
            mesh = ax.pcolormesh(Xc, Yc, Ez, cmap=BWR, norm=NORM, shading="auto")
            ax.set_aspect("equal")
            ax.set_title(f"l = {m_order}", color="#cccccc", fontsize=9)
            ax.set_xlabel("x", color="#aaaaaa", fontsize=8)
            ax.set_ylabel("y", color="#aaaaaa", fontsize=8)
            ax.tick_params(colors="#888888", labelsize=7)
            for sp in ax.spines.values(): sp.set_edgecolor("#333355")
            ax.set_xlim(-1,1); ax.set_ylim(-1,1)
            ax.set_facecolor("#0f0f1e")
            fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)

        for k in range(len(batch), PER):
            axes[k//EZ_COLS][k%EZ_COLS].set_visible(False)

        try: fig.tight_layout(rect=[0, 0, 1, 0.95])
        except Exception: pass
        self._canvas_ez.draw_idle()

        # Navegacion
        self._ez_page_lbl.configure(
            text=f"Pag. {page+1} / {self._ez_total_pages}  "
                 f"({len(self._ez_valid_modes)} modos)")
        self._ez_prev_btn.configure(state="normal" if page > 0 else "disabled")
        self._ez_next_btn.configure(
            state="normal" if page < self._ez_total_pages-1 else "disabled")

    def _ez_prev_page(self):
        if self._ez_current_page > 0:
            self._ez_current_page -= 1
            self._draw_ez_page(self._ez_current_page)
            self._result_tabs.set("  Campo Ez  ")

    def _ez_next_page(self):
        if self._ez_current_page < self._ez_total_pages-1:
            self._ez_current_page += 1
            self._draw_ez_page(self._ez_current_page)
            self._result_tabs.set("  Campo Ez  ")

    # ── exportar ─────────────────────────────────────────────────────────
    def _export(self):
        layers = [d for d in (r.get_data() for r in self._rows) if d.get("valid")]
        if not layers: return
        try: n_clad = float(self._n_clad_var.get())
        except ValueError: return
        total_m = sum(L["width_um"] for L in layers)*1e-6
        n_max   = max(max(L["n_left"],L.get("n_right",L["n_left"])) for L in layers)
        def sv(k, d=""):
            v = self._sim_vars.get(k); return v.get() if v else str(d)
        rows_s = "[\n"
        for L in layers:
            rows_s += (f"    {{'width_um':{L['width_um']},'n_left':{L['n_left']},"
                       f"'n_right':{L.get('n_right',L['n_left'])},"
                       f"'profile':'{L['profile']}','alpha':{L.get('alpha',2.0)}}},\n")
        rows_s += "]"
        content = f'''\
"""
config.py
=========
Generado por fiber_designer.py — edita aqui o vuelve a exportar desde la GUI.
Si hay 'profile_layers' (Opcion B) tiene prioridad sobre NumberLayers/n1/n2_idx.
"""

fiber_name = {repr(sv("fiber_name","Mi Fibra"))}

lambda1       = {sv("lambda1",       "0.415e-6")}
lambda2       = {sv("lambda2",       "0.420e-6")}
LambdaBuscada = {sv("LambdaBuscada", "0.41844e-6")}

Beta0Steps     = {sv("Beta0Steps",    300)}
NvaluesForK    = {sv("NvaluesForK",   1300)}
N              = {sv("N",             100)}
NumberOfPoints = {sv("NumberOfPoints",3000)}

SplOrder  = {sv("SplOrder",  6)}
psi_tol   = {sv("psi_tol",   "1e-11")}
max_modes = {sv("max_modes", 100)}
psi_max   = {sv("psi_max",   500)}

fig_dpi      = {sv("fig_dpi",      150)}
Ez_grid_size = {sv("Ez_grid_size", 400)}
Ez_fig_size  = {sv("Ez_fig_size",  4)}

# Opcion A (fallback)
NumberLayers = 1
n1           = {n_max:.4f}
n2_idx       = {n_clad:.4f}
Radious      = {total_m:.6e}

# Opcion B — tiene prioridad
profile_layers = {rows_s}
n_cladding = {n_clad}
Radious    = {total_m:.6e}
'''
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            f.write(content)
        dlg = ctk.CTkToplevel(self); dlg.title("Exportado")
        dlg.geometry("380x110"); dlg.grab_set()
        ctk.CTkLabel(dlg,
                     text=f'"{sv("fiber_name","Mi Fibra")}" exportado a config.py\n'
                          f'{len(layers)} capa(s)  |  radio={total_m*1e6:.2f}µm',
                     justify="center").pack(pady=20, padx=14)
        ctk.CTkButton(dlg, text="OK", command=dlg.destroy, width=90).pack()


# ── paleta de colores ciclica ─────────────────────────────────────────────────
def plt_cycle():
    """Generador infinito de colores para curvas."""
    palette = ["#4fc3f7","#81c784","#ffb74d","#f06292","#ce93d8",
               "#80deea","#a5d6a7","#fff176","#ff8a65","#90caf9"]
    i = 0
    while True:
        yield palette[i % len(palette)]; i += 1


# ── punto de entrada ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = FiberDesigner()
    app.mainloop()
