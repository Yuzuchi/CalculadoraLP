"""
build_exe.py
============
Empaqueta fiber_designer como aplicacion portable de Windows.

Uso:
    python build_exe.py

Resultado:
    dist/fiber_designer/FiberDesigner.exe   <- ejecutable principal
    dist/fiber_designer/ninteg.dll          <- solver C++ (incluido por spec)
    dist/fiber_designer/config.py           <- parametros editables por el usuario
"""

import os
import sys
import shutil
import subprocess

ROOT   = os.path.dirname(os.path.abspath(__file__))
DIST   = os.path.join(ROOT, "dist")          # onefile: el exe queda en dist/
SPEC   = os.path.join(ROOT, "fiber_designer.spec")

# ── 1. Verificar que ninteg.dll existe ───────────────────────────────────────
dll = os.path.join(ROOT, "ninteg.dll")
if not os.path.exists(dll):
    print("[ERROR] ninteg.dll no encontrada.")
    print("        Ejecuta primero:  python build_shared.py")
    sys.exit(1)

# ── 2. Ejecutar PyInstaller ───────────────────────────────────────────────────
print("=" * 60)
print("  Empaquetando con PyInstaller...")
print("=" * 60)
ret = subprocess.call([sys.executable, "-m", "PyInstaller",
                       "--noconfirm", SPEC])
if ret != 0:
    print("\n[ERROR] PyInstaller termino con codigo", ret)
    sys.exit(ret)

# ── 3. Copiar config.py junto al .exe ────────────────────────────────────────
cfg_src = os.path.join(ROOT, "config.py")
cfg_dst = os.path.join(DIST, "config.py")
if os.path.exists(cfg_src):
    shutil.copy2(cfg_src, cfg_dst)
    print(f"[OK] config.py copiado a {cfg_dst}")
else:
    # Crear un config.py minimo si no existe
    with open(cfg_dst, "w", encoding="utf-8") as f:
        f.write("# config.py — edita aqui o usa 'Exportar' en la GUI\n")
        f.write("fiber_name = 'Mi Fibra'\n")
        f.write("lambda1 = 4.15e-7\nlambda2 = 4.20e-7\nLambdaBuscada = 4.1844e-7\n")
    print(f"[OK] config.py minimo creado en {cfg_dst}")

# ── 4. Resumen ────────────────────────────────────────────────────────────────
exe_path = os.path.join(DIST, "FiberDesigner.exe")
if os.path.exists(exe_path):
    size_mb = os.path.getsize(exe_path) / 1e6
    total_mb = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, _, fs in os.walk(DIST) for f in fs
    ) / 1e6

    print()
    print("=" * 60)
    print("  Build exitoso!")
    print(f"  Ejecutable : {exe_path}")
    print(f"  Tam exe    : {size_mb:.1f} MB")
    print(f"  Tam carpeta: {total_mb:.1f} MB")
    print()
    print("  Para distribuir, comprime la carpeta completa:")
    print(f"    {DIST}")
    print("=" * 60)
else:
    print("[ERROR] El .exe no fue generado. Revisa los mensajes de PyInstaller.")
    sys.exit(1)
