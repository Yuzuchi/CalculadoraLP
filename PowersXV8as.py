"""
PowersXV8as.py
Re-exporta PowersXV8as desde el bridge C++ (ninteg_bridge.py).

La implementación completa vive ahora en PowersXV8as.cpp y se llama
con una sola llamada ctypes, eliminando el overhead de 100 llamadas
internas a nintegPW desde Python.
"""

from ninteg_bridge import PowersXV8as  # noqa: F401  (re-export)
