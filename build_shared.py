"""
build_shared.py
Compila ninteg.cpp + ninteg_wrapper.cpp como biblioteca compartida (DLL/SO).
Detecta automáticamente el compilador disponible en este orden:
    1. clang++   (LLVM — incluye instalaciones de VS, LLVM standalone, etc.)
    2. cl        (MSVC — Visual Studio)
    3. g++       (GCC / MinGW)

Uso:
    python build_shared.py
"""

import subprocess
import platform
import shutil
import sys
import os

BASE = os.path.dirname(os.path.abspath(__file__))
SRC  = [os.path.join(BASE, "ninteg.cpp"),
        os.path.join(BASE, "PowersXV8as.cpp"),
        os.path.join(BASE, "bragg_solver.cpp"),
        os.path.join(BASE, "ninteg_wrapper.cpp")]

IS_WIN = platform.system() == "Windows"
OUT    = os.path.join(BASE, "ninteg.dll" if IS_WIN else "libninteg.so")


def try_compiler(name: str) -> str | None:
    """Devuelve la ruta completa del compilador si está disponible."""
    path = shutil.which(name)
    if path:
        print(f"  Encontrado: {name}  ->  {path}")
    return path


def build_clangpp(compiler: str) -> list[str]:
    cmd = [compiler, "-O3", "-shared", "-std=c++17", "-fopenmp"]
    if not IS_WIN:
        cmd.append("-fPIC")
    cmd += SRC + ["-o", OUT]
    return cmd


def build_msvc(compiler: str) -> list[str]:
    # cl.exe usa convenciones distintas:
    #   /LD    → crear DLL
    #   /Fe:   → nombre del ejecutable/DLL de salida
    #   /Fo:   → directorio de objetos
    #   /openmp → habilitar OpenMP
    return [
        compiler,
        "/nologo", "/O2", "/LD", "/std:c++17", "/openmp",
        f"/Fe:{OUT}",
        f"/Fo:{BASE}\\",
    ] + SRC


def run(cmd: list[str]) -> bool:
    print("Ejecutando:", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=BASE)
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr)
    return result.returncode == 0


# ---------------------------------------------------------------------------
# Detectar compilador
# ---------------------------------------------------------------------------
print("Buscando compilador C++...")

compilers_to_try = [
    ("clang++", build_clangpp),
    ("clang",   build_clangpp),   # en algunos setups solo existe 'clang'
    ("cl",      build_msvc),
    ("g++",     build_clangpp),
]

built = False
for name, cmd_builder in compilers_to_try:
    path = try_compiler(name)
    if path is None:
        continue
    print(f"\nIntentando compilar con {name}...")
    cmd = cmd_builder(path)
    if run(cmd):
        print(f"\nBiblioteca generada exitosamente: {OUT}")
        built = True
        break
    else:
        print(f"  {name} falló, probando el siguiente...")

if not built:
    print(
        "\nERROR: No se encontró ningún compilador C++ (clang++, cl, g++).\n"
        "Opciones para instalar:\n"
        "  • LLVM/Clang: https://github.com/llvm/llvm-project/releases\n"
        "    (descarga el instalador Windows .exe, marca 'Add to PATH')\n"
        "  • Visual Studio Build Tools: https://visualstudio.microsoft.com/downloads/\n"
        "    (instala 'Herramientas de compilación de C++' y ejecuta este script\n"
        "     desde el 'Developer Command Prompt')\n"
        "  • MinGW-w64 (GCC): https://www.mingw-w64.org/"
    )
    sys.exit(1)
