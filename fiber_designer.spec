# -*- mode: python ; coding: utf-8 -*-
"""
fiber_designer.spec
===================
Modo --onefile: genera un unico FiberDesigner.exe autoextraible.
Al ejecutarse descomprime todo en %TEMP%\\_MEIxxxxxx y arranca.

Uso:
    pyinstaller fiber_designer.spec   (o:  python build_exe.py)

Resultado:  dist/FiberDesigner.exe   +   dist/config.py  (junto al exe)
"""

import os
from PyInstaller.utils.hooks import collect_data_files, collect_all

ROOT = os.path.dirname(os.path.abspath(SPEC))

ctk_datas, ctk_binaries, ctk_hiddenimports = collect_all("customtkinter")
mpl_datas = collect_data_files("matplotlib")

extra_binaries = [
    (os.path.join(ROOT, "ninteg.dll"), "."),
    (r"C:\Windows\System32\libomp140.x86_64.dll", "."),
]

a = Analysis(
    [os.path.join(ROOT, "fiber_designer.py")],
    pathex=[ROOT],
    binaries=ctk_binaries + extra_binaries,
    datas=ctk_datas + mpl_datas,
    hiddenimports=ctk_hiddenimports + [
        "customtkinter",
        "matplotlib.backends.backend_tkagg",
        "scipy.interpolate",
        "scipy.interpolate._bsplines",
        "scipy.interpolate._fitpack2",
        "numpy",
        "tkinter",
        "tkinter.ttk",
        "PIL",
        "PIL._tkinter_finder",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest"],
    noarchive=False,
    optimize=1,
)

pyz = PYZ(a.pure)

# ── onefile: todo dentro del exe ──────────────────────────────────────────────
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,      # <-- binarios dentro del exe
    a.datas,         # <-- datos dentro del exe
    name="FiberDesigner",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    console=False,
    icon=None,
    onefile=True,
)
