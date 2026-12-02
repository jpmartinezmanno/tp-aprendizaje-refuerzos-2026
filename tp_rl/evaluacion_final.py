"""Evaluación final en test, con el protocolo común.

Uso:
    python -m tp_rl.evaluacion_final baselines --logs random
    python -m tp_rl.evaluacion_final dt  --logs random --retorno 95 --semillas 0 1 2
    python -m tp_rl.evaluacion_final iql --logs random --semillas 0 1 2

Cada corrida escribe `outputs/test/<nombre>/sesiones.csv.gz` (una fila por sesión)
y se saltea si el archivo ya existe, así la evaluación se puede partir en
varias tandas.

Semillas de evaluación: 3 en las condiciones con warm-up (donde los 5 ítems
iniciales los sortea el protocolo) y 1 en las condiciones sin warm-up. Con
warm-up 0 y políticas deterministas, el único azar del protocolo es el
desempate entre puntajes exactamente iguales, que con puntajes continuos no
ocurre; `verificar_semillas_redundantes` lo comprueba.
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import pandas as pd
import torch

from .comun import HILOS, HORIZON, SALIDAS, cargar_particiones
from .dt import DTPolicy
from .evaluar import cargar_dt
from .iql import IQLPolicy
from .validacion import cargar_iql

SIN_WARMUP = [(0, True), (0, False)]
CON_WARMUP = [(5, True), (5, False)]
DESTINO = SALIDAS / "test"


def evaluar_completo(factory, usuarios, n_items) -> pd.DataFrame:
    """Las 4 condiciones: 1 semilla sin warm-up, 3 con warm-up."""
    from .evaluar import evaluar_politica

    partes = [
        evaluar_politica(factory, usuarios, n_items, SIN_WARMUP, seeds=(0,)),
        evaluar_politica(factory, usuarios, n_items, CON_WARMUP, seeds=(0, 1, 2)),
    ]
    return pd.concat(partes, ignore_index=True)


def guardar(df: pd.DataFrame, nombre: str) -> Path:
    carpeta = DESTINO / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    df.to_csv(carpeta / "sesiones.csv.gz", index=False)
    return carpeta


def ya_esta(nombre: str) -> bool:
    carpeta = DESTINO / nombre
    return (carpeta / "sesiones.csv.gz").exists() or (carpeta / "sesiones.csv").exists()


def verificar_semillas_redundantes(factory, usuarios, n_items, n: int = 40) -> None:
    """Comprueba en una submuestra que, con warm-up 0, cambiar la semilla de
    evaluación no cambia el retorno de la sesión."""
    from .evaluar import evaluar_politica

    df = evaluar_politica(factory, usuarios[:n], n_items, [(0, True)], seeds=(0, 1, 2))
    por_usuario = df.groupby("user_id")["return"].nunique()
    iguales = int((por_usuario == 1).sum())
    print(f"semillas redundantes con warm-up 0: {iguales}/{len(por_usuario)} usuarios "
          f"con retorno idéntico en las 3 semillas")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("que", choices=["baselines", "dt", "iql", "verificar"])
    ap.add_argument("--logs", default="random", choices=["random", "mixto", "experto"])
    ap.add_argument("--retorno", type=float, default=95.0, help="retorno pedido al DT")
    ap.add_argument("--semillas", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--modos", nargs="+", default=["pi", "q"])
    args = ap.parse_args()

    torch.set_num_threads(HILOS)
    train, _val, test, n_items = cargar_particiones()
    DESTINO.mkdir(parents=True, exist_ok=True)

    if args.que == "baselines":
        from protocolo.evaluar import baseline_factories
        from protocolo.logs import PRESETS, PreviousSystem, logged_episodes
        import numpy as np

        if args.logs == "random":
            factories = baseline_factories(train, n_items)
        else:
            cache = SALIDAS / "logs" / f"netflix_{args.logs}_train.npz"
            logged = logged_episodes(args.logs, train, train, n_items, HORIZON, seed=0, cache=cache)
            factories = baseline_factories(logged.logged_users(), n_items)
            _eps, temperatura = PRESETS[args.logs]
            factories["sistema_anterior_eps0"] = lambda: PreviousSystem.fit(
                train, n_items, 0.0, temperatura, np.random.default_rng(0))
        for nombre, make in factories.items():
            etiqueta = f"baseline_{args.logs}_{nombre}"
            if ya_esta(etiqueta):
                print(f"salteo {etiqueta}")
                continue
            t0 = time.time()
            df = evaluar_completo(make, test, n_items).assign(
                politica=nombre, modelo="baseline", logs=args.logs, semilla_modelo=-1)
            guardar(df, etiqueta)
            print(f"{etiqueta}: {(time.time()-t0)/60:.1f} min", flush=True)

    elif args.que == "dt":
        for s in args.semillas:
            carpeta = SALIDAS / "dt" / f"dt_{args.logs}_s{s}"
            etiqueta = f"dt_{args.logs}_s{s}"
            if ya_esta(etiqueta):
                print(f"salteo {etiqueta}")
                continue
            cfg = json.loads((carpeta / "config.json").read_text())
            modelo = cargar_dt(carpeta / "modelo.pt", n_items, cfg)
            t0 = time.time()
            df = evaluar_completo(lambda: DTPolicy(modelo, args.retorno), test, n_items).assign(
                politica="DT", modelo="dt", logs=args.logs, semilla_modelo=s,
                retorno_pedido=args.retorno)
            guardar(df, etiqueta)
            print(f"{etiqueta}: {(time.time()-t0)/60:.1f} min", flush=True)

    elif args.que == "iql":
        for s in args.semillas:
            patron = str(SALIDAS / "iql" / f"iql_{args.logs}_t0.9_b3_g0_s{s}")
            carpetas = glob.glob(patron)
            if not carpetas:
                print(f"falta {patron}")
                continue
            modelo, cfg = cargar_iql(Path(carpetas[0]), n_items)
            for modo in args.modos:
                etiqueta = f"iql_{args.logs}_{modo}_s{s}"
                if ya_esta(etiqueta):
                    print(f"salteo {etiqueta}")
                    continue
                t0 = time.time()
                df = evaluar_completo(lambda: IQLPolicy(modelo, modo), test, n_items).assign(
                    politica=f"IQL {'π' if modo == 'pi' else 'máx Q'}", modelo=f"iql_{modo}",
                    logs=args.logs, semilla_modelo=s, tau=cfg["tau"], beta=cfg["beta"],
                    gamma=cfg["gamma"])
                guardar(df, etiqueta)
                print(f"{etiqueta}: {(time.time()-t0)/60:.1f} min", flush=True)

    else:  # verificar
        carpeta = SALIDAS / "dt" / f"dt_{args.logs}_s0"
        cfg = json.loads((carpeta / "config.json").read_text())
        modelo = cargar_dt(carpeta / "modelo.pt", n_items, cfg)
        verificar_semillas_redundantes(lambda: DTPolicy(modelo, args.retorno), test, n_items)


if __name__ == "__main__":
    main()
