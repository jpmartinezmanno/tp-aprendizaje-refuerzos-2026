"""Experimento de return conditioning en test (sección 4 de la consigna).

Uso:
    python -m tp_rl.return_conditioning --logs random --semilla 0 --retornos 46 57 65

Para cada retorno pedido corre el protocolo en las dos condiciones sin warm-up
y guarda una fila por sesión en outputs/rc/<logs>_s<semilla>/r<retorno>.csv.
Así después se puede agregar por grupo además del agregado.

Se usa una sola semilla de evaluación porque con warm-up 0 las semillas son
redundantes (ver tp_rl.evaluacion_final).
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from .comun import HILOS, SALIDAS, cargar_particiones
from .dt import DTPolicy
from .evaluar import cargar_dt, evaluar_politica

CONDICIONES = [(0, True), (0, False)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", default="random")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--retornos", type=float, nargs="+", required=True)
    args = ap.parse_args()

    torch.set_num_threads(HILOS)
    _train, _val, test, n_items = cargar_particiones()

    carpeta_modelo = SALIDAS / "dt" / f"dt_{args.logs}_s{args.semilla}"
    cfg = json.loads((carpeta_modelo / "config.json").read_text())
    modelo = cargar_dt(carpeta_modelo / "modelo.pt", n_items, cfg)

    destino = SALIDAS / "rc" / f"{args.logs}_s{args.semilla}"
    destino.mkdir(parents=True, exist_ok=True)

    for objetivo in args.retornos:
        ruta = destino / f"r{objetivo:g}.csv.gz"
        if ruta.exists():
            print(f"salteo {ruta.name}")
            continue
        t0 = time.time()
        df = evaluar_politica(lambda: DTPolicy(modelo, objetivo), test, n_items,
                              CONDICIONES, seeds=(0,))
        df.assign(retorno_pedido=objetivo).to_csv(ruta, index=False)
        print(f"retorno pedido {objetivo:g}: "
              f"obtenido {df['full_return'].mean():.1f}, "
              f"normalizado {df['normalized'].mean():.3f} "
              f"[{(time.time()-t0)/60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
