"""Implicit Q-Learning para recomendaciones (sección 5 de la guía).

Tres componentes:

* V(s): regresión de expectil sobre Q̄(s, a) de las acciones registradas.
* Q(s, a): diferencias temporales contra r + γ·V(s'), con V(s') sin gradiente y
  sin bootstrapping en el último paso del episodio (es terminal).
* π(a | s): regresión ponderada por ventaja (AWR), o sea cross-entropy de la
  acción registrada con peso exp(β·(Q̄(s,a) − V(s))) truncado.

Decisiones de diseño declaradas en el reporte:

* El estado es el historial de la sesión, codificado con una GRU causal sobre
  los pares (ítem mostrado, rating revelado), con el embedding del grupo (o del
  token "desconocido") como estado inicial y el embedding del paso sumado a la
  salida. Sólo usa lo observable en la sesión.
* El codificador devuelve T + 1 estados: s_0 (historial vacío) hasta s_T, que
  se necesita para V(s') del último paso.
* Q, V y π tienen **cada uno su propio codificador**: así cada pérdida entrena
  sólo su red y no hay que decidir qué pérdida entrena un codificador
  compartido. Q̄ es una copia completa de la red Q (codificador incluido).
* La recompensa se centra: r = (rating − 3) / 2, en [−1, 1]. No cambia qué
  acción es mejor, pero deja las ventajas en una escala donde β ∈ {3, 10} es
  razonable.
* Al extraer π y al tomar el máximo de Q se enmascaran los ítems ya mostrados,
  igual que hace el protocolo.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dt import GRUPO_DESCONOCIDO, N_GRUPOS, mascara_ya_mostrados, ratings_a_indices


def centrar_recompensa(ratings: torch.Tensor) -> torch.Tensor:
    """(rating − 3) / 2 -> recompensas en [−1, 1]."""
    return (ratings - 3.0) / 2.0


class CodificadorHistorial(nn.Module):
    """GRU causal sobre (ítem, rating) que devuelve T + 1 estados."""

    def __init__(self, n_items: int, horizon: int = 20, d_model: int = 128, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.emb_item = nn.Embedding(n_items, d_model)
        self.emb_rating = nn.Embedding(6, d_model)  # 1..5; el 0 no se usa acá
        self.emb_grupo = nn.Embedding(N_GRUPOS + 1, d_model)
        self.emb_paso = nn.Embedding(horizon + 1, d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.norma = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        for modulo in self.modules():
            if isinstance(modulo, nn.Embedding):
                nn.init.normal_(modulo.weight, std=0.02)

    def forward(self, items: torch.Tensor, ratings: torch.Tensor, grupos: torch.Tensor) -> torch.Tensor:
        """(B, T) ítems y ratings observados -> (B, T + 1, d) estados s_0 .. s_T.

        s_0 depende sólo del grupo (historial vacío). s_{t+1} ya vio
        (a_0, r_0) … (a_t, r_t), que es exactamente lo observable antes de
        elegir a_{t+1}.
        """
        T = items.shape[1]
        h0 = self.emb_grupo(grupos).unsqueeze(0).contiguous()  # (1, B, d)
        h = h0.transpose(0, 1)                                 # (B, 1, d) -> s_0
        if T > 0:
            entrada = self.emb_item(items) + self.emb_rating(ratings_a_indices(ratings))
            salida, _ = self.gru(self.drop(entrada), h0)        # (B, T, d) -> s_1 .. s_T
            h = torch.cat([h, salida], dim=1)
        pasos = torch.arange(h.shape[1], device=items.device)
        return self.norma(h + self.emb_paso(pasos).unsqueeze(0))


class RedQ(nn.Module):
    def __init__(self, n_items: int, horizon: int = 20, d_model: int = 128, dropout: float = 0.1):
        super().__init__()
        self.cod = CodificadorHistorial(n_items, horizon, d_model, dropout)
        self.cabeza = nn.Linear(d_model, n_items)
        nn.init.normal_(self.cabeza.weight, std=0.02)
        nn.init.zeros_(self.cabeza.bias)

    def forward(self, items, ratings, grupos) -> torch.Tensor:
        """(B, T + 1, n_items): Q(s, ·) en cada estado."""
        return self.cabeza(self.cod(items, ratings, grupos))


class RedV(nn.Module):
    def __init__(self, n_items: int, horizon: int = 20, d_model: int = 128, dropout: float = 0.1):
        super().__init__()
        self.cod = CodificadorHistorial(n_items, horizon, d_model, dropout)
        self.cabeza = nn.Linear(d_model, 1)
        nn.init.normal_(self.cabeza.weight, std=0.02)
        nn.init.zeros_(self.cabeza.bias)

    def forward(self, items, ratings, grupos) -> torch.Tensor:
        """(B, T + 1): V(s) en cada estado."""
        return self.cabeza(self.cod(items, ratings, grupos)).squeeze(-1)


class ModeloIQL(nn.Module):
    def __init__(self, n_items: int, horizon: int = 20, d_model: int = 128, dropout: float = 0.1):
        super().__init__()
        self.n_items = n_items
        self.horizon = horizon
        self.q = RedQ(n_items, horizon, d_model, dropout)
        self.v = RedV(n_items, horizon, d_model, dropout)
        self.pi = RedQ(n_items, horizon, d_model, dropout)  # misma forma: logits por ítem
        self.q_objetivo = copy.deepcopy(self.q)
        for p in self.q_objetivo.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def actualizar_objetivo(self, lam: float = 0.005) -> None:
        """Promedio de Polyak: Q̄ <- (1 − λ) Q̄ + λ Q."""
        for destino, origen in zip(self.q_objetivo.parameters(), self.q.parameters()):
            destino.mul_(1 - lam).add_(origen, alpha=lam)
        for destino, origen in zip(self.q_objetivo.buffers(), self.q.buffers()):
            destino.copy_(origen)


def perdida_expectil(diff: torch.Tensor, tau: float) -> torch.Tensor:
    """L_τ(u) = |τ − 1(u < 0)| · u², con u = Q̄(s, a) − V(s).

    Con τ > 0,5 quedarse por debajo cuesta más que pasarse, así que V se corre
    hacia los valores altos de Q entre las acciones **registradas**.
    """
    peso = torch.where(diff < 0, 1.0 - tau, tau)
    return (peso * diff.pow(2)).mean()


def perdidas_iql(
    modelo: ModeloIQL,
    lote: dict[str, torch.Tensor],
    gamma: float,
    tau: float,
    beta: float,
    peso_max: float = 100.0,
) -> dict[str, torch.Tensor]:
    items, ratings, grupos = lote["items"], lote["ratings"], lote["grupos"]
    B, T = items.shape
    r = centrar_recompensa(ratings)                      # (B, T)
    no_terminal = torch.ones_like(r)
    no_terminal[:, -1] = 0.0                             # el último paso es terminal

    def en_accion(todos: torch.Tensor) -> torch.Tensor:
        """De (B, T + 1, n_items) a (B, T): el valor del ítem registrado en s_t."""
        return todos[:, :T].gather(-1, items.unsqueeze(-1)).squeeze(-1)

    with torch.no_grad():
        q_obj = en_accion(modelo.q_objetivo(items, ratings, grupos))   # Q̄(s_t, a_t)

    v_todos = modelo.v(items, ratings, grupos)           # (B, T + 1)
    perdida_v = perdida_expectil(q_obj - v_todos[:, :T], tau)

    q = en_accion(modelo.q(items, ratings, grupos))
    objetivo_td = (r + gamma * no_terminal * v_todos[:, 1:].detach())
    perdida_q = F.mse_loss(q, objetivo_td)

    with torch.no_grad():
        ventaja = q_obj - v_todos[:, :T]
        pesos = torch.exp(beta * ventaja).clamp(max=peso_max)

    logits = modelo.pi(items, ratings, grupos)[:, :T]
    logits = logits.masked_fill(mascara_ya_mostrados(items, modelo.n_items), float("-inf"))
    ce = F.cross_entropy(logits.reshape(-1, modelo.n_items), items.reshape(-1), reduction="none")
    perdida_pi = (pesos.reshape(-1) * ce).mean()

    return {"v": perdida_v, "q": perdida_q, "pi": perdida_pi,
            "peso_medio": pesos.mean().detach(), "frac_truncados": (pesos >= peso_max).float().mean().detach(),
            "ventaja_media": ventaja.mean().detach(), "ventaja_std": ventaja.std().detach(),
            "q_medio": q.mean().detach(), "v_medio": v_todos.mean().detach()}


class IQLPolicy:
    """Dos formas de recomendar con el mismo modelo entrenado.

    * `modo="pi"`: ordena por las logits de la política extraída con AWR. Es lo
      que propone IQL.
    * `modo="q"`: ordena por Q(s, a) entre los ítems disponibles. Es el máximo
      de Q que IQL evita al entrenar, aplicado al recomendar.
    """

    def __init__(self, modelo: ModeloIQL, modo: str = "pi"):
        if modo not in {"pi", "q"}:
            raise ValueError("modo debe ser 'pi' o 'q'")
        self.modelo = modelo.eval()
        self.modo = modo
        self.grupo_idx = GRUPO_DESCONOCIDO

    def reset(self, group: int | None, horizon: int) -> None:
        self.grupo_idx = GRUPO_DESCONOCIDO if group is None else int(group)

    @torch.no_grad()
    def scores(self, items_seen: np.ndarray, ratings_seen: np.ndarray) -> np.ndarray:
        t = len(items_seen)
        items = torch.as_tensor(np.asarray(items_seen, dtype=np.int64), dtype=torch.long).view(1, t)
        ratings = torch.as_tensor(np.asarray(ratings_seen, dtype=np.float64), dtype=torch.float32).view(1, t)
        grupos = torch.tensor([self.grupo_idx], dtype=torch.long)

        red = self.modelo.pi if self.modo == "pi" else self.modelo.q
        valores = red(items, ratings, grupos)[0, t].clone()   # estado actual s_t
        if t:
            valores[items[0]] = float("-inf")
        return valores.numpy().astype(np.float64)
