"""Selección de hiperparámetros en validación, con el protocolo.

Nunca con las pérdidas: el criterio es el `normalized` medio que da el
protocolo sobre los usuarios de validación (catálogo restringido a los ítems
que cada usuario valoró).

Uso:
    python -m tp_rl.validacion iql --paso 4
    python -m tp_rl.validacion dt  --paso 4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from .comun import HILOS, HORIZON, SALIDAS, cargar_particiones
from .dt import DTPolicy
from .evaluar import barrido_retorno, cargar_dt, evaluar_politica, normalizado_por_condicion
from .iql import IQLPolicy, ModeloIQL

CONDICIONES_VAL = [(0, True), (0, False)]


def cargar_iql(carpeta: Path, n_items: int) -> tuple[ModeloIQL, dict]:
    cfg = json.loads((carpeta / "config.json").read_text())
    modelo = ModeloIQL(n_items, HORIZON, cfg.get("d_model", 128), cfg.get("dropout", 0.1))
    modelo.load_state_dict(torch.load(carpeta / "modelo.pt", weights_only=True))
    return modelo.eval(), cfg


def validar_iql(usuarios, n_items, logs="random") -> pd.DataFrame:
    filas = []
    for carpeta in sorted((SALIDAS / "iql").glob(f"iql_{logs}_*_s0")):
        modelo, cfg = cargar_iql(carpeta, n_items)
        for modo in ("pi", "q"):
            t0 = time.time()
            df = evaluar_politica(lambda: IQLPolicy(modelo, modo), usuarios, n_items,
                                  CONDICIONES_VAL, seeds=(0,))
            r = normalizado_por_condicion(df)
            filas.append({"corrida": carpeta.name, "tau": cfg["tau"], "beta": cfg["beta"],
                          "gamma": cfg["gamma"], "modo": modo,
                          "pasos": cfg["pasos_hechos"], **r.to_dict(),
                          "minutos": round((time.time() - t0) / 60, 2)})
            print(f"{carpeta.name} modo={modo}: " +
                  " ".join(f"{k}={v:.3f}" for k, v in r.items()), flush=True)
    return pd.DataFrame(filas)


def validar_dt(usuarios, n_items, retornos, logs="random") -> pd.DataFrame:
    partes = []
    for carpeta in sorted((SALIDAS / "dt").glob(f"dt_{logs}_s0")):
        cfg = json.loads((carpeta / "config.json").read_text())
        modelo = cargar_dt(carpeta / "modelo.pt", n_items, cfg)
        tab = barrido_retorno(modelo, usuarios, n_items, retornos, CONDICIONES_VAL, seeds=(0,))
        partes.append(tab.assign(corrida=carpeta.name))
        print(tab.round(3).to_string(index=False), flush=True)
    return pd.concat(partes, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("que", choices=["dt", "iql"])
    ap.add_argument("--logs", default="random")
    ap.add_argument("--paso", type=int, default=4, help="submuestreo de usuarios de validación")
    ap.add_argument("--retornos", type=float, nargs="+",
                    default=[46, 57, 65, 73, 81, 89, 95, 100])
    args = ap.parse_args()

    torch.set_num_threads(HILOS)
    _train, val, _test, n_items = cargar_particiones()
    usuarios = val[:: args.paso]
    print(f"usuarios de validación usados: {len(usuarios)} (de {len(val)})")

    destino = SALIDAS / "validacion"
    destino.mkdir(parents=True, exist_ok=True)
    if args.que == "iql":
        tab = validar_iql(usuarios, n_items, args.logs)
        tab.to_csv(destino / f"iql_{args.logs}.csv", index=False)
    else:
        tab = validar_dt(usuarios, n_items, args.retornos, args.logs)
        tab.to_csv(destino / f"dt_{args.logs}.csv", index=False)
    print(f"\n-> {destino}")


if __name__ == "__main__":
    main()
