"""Evaluación con el protocolo común de la cátedra.

Envoltorios finos sobre `protocolo.evaluar`: no reimplementan nada del
protocolo, sólo arman las grillas de condiciones y las tablas del reporte.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import torch

from .comun import HORIZON, SALIDAS
from .dt import DecisionTransformer, DTPolicy

CONDICIONES = [(0, True), (0, False), (5, True), (5, False)]
ETIQUETA_CONDICION = {
    (0, True): "visible",
    (0, False): "oculto",
    (5, True): "warmup5_visible",
    (5, False): "warmup5_oculto",
}


def evaluar_politica(
    factory: Callable[[], object],
    usuarios: list,
    n_items: int,
    condiciones: Iterable[tuple[int, bool]] = CONDICIONES,
    seeds: Iterable[int] = (0, 1, 2),
) -> pd.DataFrame:
    """Una fila por sesión, con columnas warmup y group_visible."""
    from protocolo.evaluar import evaluate
    from protocolo.simulador import SessionConfig

    partes = []
    for warmup, visible in condiciones:
        cfg = SessionConfig(horizon=HORIZON, warmup=warmup, group_visible=visible)
        df = evaluate(factory(), usuarios, n_items, cfg, seeds)
        partes.append(df.assign(warmup=warmup, group_visible=visible))
    return pd.concat(partes, ignore_index=True)


def resumen(df: pd.DataFrame) -> pd.DataFrame:
    """Media e IC 95 % por usuario, por condición (usa protocolo.metricas)."""
    from protocolo.metricas import summarize

    return summarize(df, by=["warmup", "group_visible"])


def normalizado_por_condicion(df: pd.DataFrame) -> pd.Series:
    """`normalized` medio por condición, con etiquetas legibles."""
    r = resumen(df)[("normalized", "mean")]
    r.index = [ETIQUETA_CONDICION[(w, v)] for w, v in r.index]
    return r.rename("normalized")


def cargar_dt(ruta: Path, n_items: int, config: dict) -> DecisionTransformer:
    modelo = DecisionTransformer(
        n_items, HORIZON, config.get("d_model", 128), config.get("capas", 3),
        config.get("heads", 4), config.get("dropout", 0.1),
    )
    modelo.load_state_dict(torch.load(ruta, weights_only=True))
    return modelo.eval()


def barrido_retorno(
    modelo: DecisionTransformer,
    usuarios: list,
    n_items: int,
    retornos: Iterable[float],
    condiciones: Iterable[tuple[int, bool]] = ((0, True), (0, False)),
    seeds: Iterable[int] = (0,),
) -> pd.DataFrame:
    """Para cada retorno pedido, el normalizado y el retorno obtenido."""
    filas = []
    for objetivo in retornos:
        df = evaluar_politica(lambda o=objetivo: DTPolicy(modelo, o), usuarios, n_items,
                              condiciones, seeds)
        for (warmup, visible), sub in df.groupby(["warmup", "group_visible"]):
            por_usuario = sub.groupby("user_id")[["normalized", "return", "full_return"]].mean()
            filas.append({
                "retorno_pedido": objetivo,
                "condicion": ETIQUETA_CONDICION[(warmup, visible)],
                "warmup": warmup,
                "group_visible": visible,
                "normalized": por_usuario["normalized"].mean(),
                "retorno_obtenido": por_usuario["full_return"].mean(),
                "retorno_controlado": por_usuario["return"].mean(),
            })
    return pd.DataFrame(filas)


def guardar(df: pd.DataFrame, carpeta: str, nombre: str) -> Path:
    destino = SALIDAS / carpeta
    destino.mkdir(parents=True, exist_ok=True)
    ruta = destino / f"{nombre}.csv"
    df.to_csv(ruta, index=False)
    return ruta
