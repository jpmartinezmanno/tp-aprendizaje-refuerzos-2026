"""Construcción de los episodios de entrenamiento, con logs de distinta calidad."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .comun import HORIZON, SALIDAS
from .dt import GRUPO_DESCONOCIDO, estado_rating_previo


def episodios(logs: str, usuarios, referencia, n_items: int, split: str, dataset: str,
              horizon: int = HORIZON, seed: int = 0):
    """Episodios de `usuarios` bajo el preset de logs indicado.

    `logs="random"` son los logs originales (política de registro uniforme).
    Los presets se generan con el código de la cátedra y se cachean en
    outputs/logs/.
    """
    from protocolo.logs import logged_episodes

    cache = None if logs == "random" else SALIDAS / "logs" / f"{dataset}_{logs}_{split}.npz"
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
    datos = logged_episodes(logs, usuarios, referencia, n_items, horizon, seed=seed, cache=cache)
    return datos


def a_tensores(ep) -> dict[str, torch.Tensor]:
    """Episodios -> tensores listos para el DT y para IQL."""
    items = torch.as_tensor(ep.items, dtype=torch.long)
    ratings = torch.as_tensor(ep.ratings, dtype=torch.float32)
    rtg = torch.as_tensor(np.ascontiguousarray(ep.returns_to_go()), dtype=torch.float32)
    grupos = torch.as_tensor(ep.groups, dtype=torch.long)
    return {
        "items": items,
        "ratings": ratings,
        "rtg": rtg,
        "grupos": grupos,
        "rating_previo": estado_rating_previo(ratings),
    }


def lotes(tensores: dict[str, torch.Tensor], batch_size: int, generador: torch.Generator,
          p_grupo_oculto: float = 0.3, mezclar: bool = True):
    """Itera lotes. Con probabilidad `p_grupo_oculto` reemplaza el grupo por el
    token "desconocido", para que el modelo sepa qué hacer en cold-start
    estricto (sección 4.4 de la guía)."""
    n = tensores["items"].shape[0]
    orden = torch.randperm(n, generator=generador) if mezclar else torch.arange(n)
    for inicio in range(0, n, batch_size):
        idx = orden[inicio: inicio + batch_size]
        lote = {k: v[idx] for k, v in tensores.items()}
        if p_grupo_oculto > 0:
            oculto = torch.rand(len(idx), generator=generador) < p_grupo_oculto
            lote["grupos"] = torch.where(oculto, torch.full_like(lote["grupos"], GRUPO_DESCONOCIDO),
                                         lote["grupos"])
        yield lote
