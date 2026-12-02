"""Rutas, configuración y utilidades compartidas.

Importa el paquete `protocolo` de la cátedra agregando `2026/tp` al path, así
el código de la entrega vive en su propia carpeta y no toca el repo del curso.
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import numpy as np

# Carpeta `2026/tp` del repo de la cátedra, de donde salen los datos y el
# protocolo. Se indica con la variable de entorno TP_DIR; por defecto se busca
# el repo clonado al lado de esta carpeta.
_POR_DEFECTO = Path(__file__).resolve().parents[2] / "AprendizajePorRefuerzos" / "2026" / "tp"
TP_DIR = Path(os.environ.get("TP_DIR", _POR_DEFECTO)).resolve()

if not (TP_DIR / "protocolo").is_dir():
    raise SystemExit(
        f"No encuentro el protocolo en {TP_DIR}.\n"
        "Cloná https://github.com/DiploDatos/AprendizajePorRefuerzos y definí\n"
        "  export TP_DIR=/ruta/al/repo/2026/tp"
    )

if str(TP_DIR) not in sys.path:
    sys.path.insert(0, str(TP_DIR))

# Carpeta de salidas de la entrega (checkpoints, csv, figuras).
SALIDAS = Path(os.environ.get("TP_SALIDAS", Path(__file__).resolve().parents[1] / "outputs"))
SALIDAS.mkdir(parents=True, exist_ok=True)

DATASET = "netflix"
HORIZON = 20

# Hilos de torch. Con 2 núcleos conviene 1 hilo por proceso cuando se corren
# dos entrenamientos en paralelo (TP_HILOS=1).
HILOS = int(os.environ.get("TP_HILOS", "2"))


def fijar_semilla(seed: int) -> None:
    """Semilla de random, numpy y torch. Se llama al inicio de cada corrida."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cargar_particiones(dataset: str = DATASET):
    """Devuelve (train, val, test, n_items) con la partición oficial por usuario."""
    from protocolo.datos import load_test, load_train, num_items, split_by_user

    train, val = split_by_user(load_train(dataset))
    return train, val, load_test(dataset), num_items(dataset)
