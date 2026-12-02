"""Decision Transformer para recomendaciones (sección 4 de la guía).

Decisiones de diseño, todas declaradas en el reporte:

* Tokens intercalados por paso: (R̂_t, s_t, a_t). La secuencia de un episodio de
  T pasos tiene 3T tokens y se procesa con máscara causal.
* a_t se predice **desde la salida del token s_t**, que vio R̂_{<=t}, s_{<=t} y
  a_{<t} pero no a_t. El test `test_sin_fuga` lo verifica.
* s_t = embedding del grupo (o del token "desconocido") + embedding del rating
  del paso anterior. r_t NO entra en s_t: se revela después de mostrar a_t.
* El token de R̂ se arma con dos features y una capa lineal: R̂_t / 100 y
  R̂_t / (pasos restantes) / 5, es decir el rating medio que hay que conseguir
  de acá al final. La segunda es la que de verdad ordena los ítems: con R̂ sola,
  el modelo tendría que combinar el token de R̂ con el embedding del paso para
  reconstruirla.
* A los tres tokens del paso t se les suma un embedding de t y un embedding de
  tipo (R̂ / s / a).
* La capa de salida comparte pesos con la tabla de embeddings de ítems.
* Los ítems ya mostrados en el episodio se enmascaran con −inf, al entrenar y
  al recomendar.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_GRUPOS = 8
GRUPO_DESCONOCIDO = N_GRUPOS  # índice del token "grupo oculto"
SIN_RATING_PREVIO = 0  # índice 0 del embedding de rating; 1..5 son los ratings
ESCALA_RTG = 100.0


def ratings_a_indices(ratings: torch.Tensor) -> torch.Tensor:
    """Ratings continuos o enteros -> índices 1..5 del embedding."""
    return ratings.round().clamp(1, 5).long()


def estado_rating_previo(ratings: torch.Tensor) -> torch.Tensor:
    """(B, T) índices del rating del paso anterior; 0 en el paso 0.

    `ratings[:, t]` es la recompensa del paso t, que la política no conoce al
    elegir a_t. Por eso el estado del paso t usa `ratings[:, t-1]`.
    """
    idx = ratings_a_indices(ratings)
    previo = torch.full_like(idx, SIN_RATING_PREVIO)
    previo[:, 1:] = idx[:, :-1]
    return previo


def mascara_ya_mostrados(items: torch.Tensor, n_items: int) -> torch.Tensor:
    """(B, T, n_items) True si el ítem ya se mostró **antes** del paso t."""
    onehot = F.one_hot(items, n_items).to(torch.float32)  # (B, T, n_items)
    acumulado = onehot.cumsum(dim=1)
    desplazado = torch.zeros_like(acumulado)
    desplazado[:, 1:] = acumulado[:, :-1]
    return desplazado > 0


class DecisionTransformer(nn.Module):
    def __init__(
        self,
        n_items: int,
        horizon: int = 20,
        d_model: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_items = n_items
        self.horizon = horizon
        self.d_model = d_model

        self.emb_item = nn.Embedding(n_items, d_model)
        self.emb_grupo = nn.Embedding(N_GRUPOS + 1, d_model)
        self.emb_rating = nn.Embedding(6, d_model)  # 0 = sin rating previo
        self.emb_paso = nn.Embedding(horizon, d_model)
        self.emb_tipo = nn.Embedding(3, d_model)  # 0 = R̂, 1 = s, 2 = a
        self.proy_rtg = nn.Linear(2, d_model)
        self.norma_entrada = nn.LayerNorm(d_model)

        capa = nn.TransformerEncoderLayer(
            d_model, n_heads, 4 * d_model, dropout=dropout,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(capa, n_layers)
        self.norma_salida = nn.LayerNorm(d_model)
        self.sesgo_salida = nn.Parameter(torch.zeros(n_items))

        self.register_buffer(
            "mascara_causal",
            torch.triu(torch.ones(3 * horizon, 3 * horizon, dtype=torch.bool), diagonal=1),
            persistent=False,
        )
        self.apply(self._init_pesos)

    @staticmethod
    def _init_pesos(modulo: nn.Module) -> None:
        """Init chica (std 0,02) como en GPT. Con pesos compartidos entre la
        salida y el embedding de ítems, una init grande arranca con logits
        enormes y la cross-entropy inicial queda muy por encima de log(n_items)."""
        if isinstance(modulo, nn.Embedding):
            nn.init.normal_(modulo.weight, std=0.02)
        elif isinstance(modulo, nn.Linear):
            nn.init.normal_(modulo.weight, std=0.02)
            if modulo.bias is not None:
                nn.init.zeros_(modulo.bias)

    def logits_items(self, h: torch.Tensor) -> torch.Tensor:
        """Pesos compartidos con la tabla de embeddings de ítems."""
        return h @ self.emb_item.weight.T + self.sesgo_salida

    def forward(
        self,
        rtg: torch.Tensor,        # (B, T) retorno pendiente
        items: torch.Tensor,      # (B, T) acciones registradas
        rating_previo: torch.Tensor,  # (B, T) índices 0..5
        grupos: torch.Tensor,     # (B,) 0..8 (8 = oculto)
    ) -> torch.Tensor:
        """Logits (B, T, n_items) de a_t, calculados desde el token s_t."""
        B, T = items.shape
        pasos = torch.arange(T, device=items.device)
        e_paso = self.emb_paso(pasos).unsqueeze(0)              # (1, T, d)
        e_grupo = self.emb_grupo(grupos).unsqueeze(1)           # (B, 1, d)

        # Pasos que faltan en la sesión: se calcula con el horizonte, no con el
        # largo de la secuencia, porque al recomendar la secuencia mide t + 1.
        restantes = (self.horizon - pasos).clamp(min=1).view(1, T, 1).float()
        rtg_f = rtg.unsqueeze(-1).float()
        tok_rtg = self.proy_rtg(torch.cat([rtg_f / ESCALA_RTG, rtg_f / restantes / 5.0], dim=-1))
        tok_estado = e_grupo + self.emb_rating(rating_previo)
        tok_accion = self.emb_item(items)

        tok_rtg = tok_rtg + e_paso + self.emb_tipo.weight[0]
        tok_estado = tok_estado + e_paso + self.emb_tipo.weight[1]
        tok_accion = tok_accion + e_paso + self.emb_tipo.weight[2]

        # Intercalado: R̂_0, s_0, a_0, R̂_1, s_1, a_1, ...
        secuencia = torch.stack([tok_rtg, tok_estado, tok_accion], dim=2).reshape(B, 3 * T, -1)
        secuencia = self.norma_entrada(secuencia)

        salida = self.transformer(secuencia, mask=self.mascara_causal[: 3 * T, : 3 * T])
        h_estado = self.norma_salida(salida[:, 1::3])            # salidas de los tokens s_t
        return self.logits_items(h_estado)


def perdida_dt(modelo: DecisionTransformer, lote: dict[str, torch.Tensor]) -> torch.Tensor:
    """Cross-entropy del ítem registrado, con los ya mostrados enmascarados."""
    logits = modelo(lote["rtg"], lote["items"], lote["rating_previo"], lote["grupos"])
    logits = logits.masked_fill(mascara_ya_mostrados(lote["items"], modelo.n_items), float("-inf"))
    return F.cross_entropy(logits.reshape(-1, modelo.n_items), lote["items"].reshape(-1))


# ---------------------------------------------------------------------------
# Test obligatorio de no fuga (sección 4.4 de la guía)
# ---------------------------------------------------------------------------

def test_sin_fuga(modelo: DecisionTransformer, lote: dict[str, torch.Tensor], t: int = 7) -> None:
    """Cambiar a_t, R̂_{>t} y s_{>t} no debe cambiar las logits del paso t."""
    modelo.eval()
    with torch.no_grad():
        base = modelo(lote["rtg"], lote["items"], lote["rating_previo"], lote["grupos"])[:, t]

        items2 = lote["items"].clone()
        items2[:, t:] = torch.randint(0, modelo.n_items, items2[:, t:].shape)
        rtg2 = lote["rtg"].clone()
        rtg2[:, t + 1:] = 0.0
        estado2 = lote["rating_previo"].clone()
        estado2[:, t + 1:] = torch.randint(0, 6, estado2[:, t + 1:].shape)

        otro = modelo(rtg2, items2, estado2, lote["grupos"])[:, t]
    assert torch.allclose(base, otro, atol=1e-5), "fuga: la predicción de a_t depende de a_t o del futuro"


# ---------------------------------------------------------------------------
# Política para el protocolo
# ---------------------------------------------------------------------------

class DTPolicy:
    """Usa el DT de forma autorregresiva pidiendo un retorno objetivo.

    En el paso t: R̂_t = objetivo − suma de los ratings ya revelados (incluidos
    los del warm-up). El objetivo se refiere a los `horizon` pasos de la sesión
    completa.
    """

    def __init__(self, modelo: DecisionTransformer, retorno_objetivo: float):
        self.modelo = modelo.eval()
        self.objetivo = float(retorno_objetivo)
        self.grupo_idx = GRUPO_DESCONOCIDO

    def reset(self, group: int | None, horizon: int) -> None:
        self.grupo_idx = GRUPO_DESCONOCIDO if group is None else int(group)
        self.horizon = horizon

    @torch.no_grad()
    def scores(self, items_seen: np.ndarray, ratings_seen: np.ndarray) -> np.ndarray:
        t = len(items_seen)
        T = t + 1  # pasos 0..t; a_t todavía no existe

        items = torch.zeros(1, T, dtype=torch.long)
        if t:
            items[0, :t] = torch.as_tensor(items_seen, dtype=torch.long)
        # items[0, t] queda en 0: es relleno, la salida de s_t no lo ve.

        ratings = torch.zeros(1, T, dtype=torch.float32)
        if t:
            ratings[0, :t] = torch.as_tensor(np.asarray(ratings_seen), dtype=torch.float32)

        # R̂_k = objetivo − suma de los ratings anteriores a k
        acumulado = torch.cumsum(ratings, dim=1)
        rtg = torch.full((1, T), self.objetivo)
        rtg[0, 1:] -= acumulado[0, :-1]

        rating_previo = torch.zeros(1, T, dtype=torch.long)
        if t:
            rating_previo[0, 1:] = ratings_a_indices(ratings[0, :t]).unsqueeze(0)

        grupos = torch.tensor([self.grupo_idx], dtype=torch.long)
        logits = self.modelo(rtg, items, rating_previo, grupos)[0, t]

        if t:
            logits = logits.clone()
            logits[torch.as_tensor(items_seen, dtype=torch.long)] = float("-inf")
        return logits.numpy().astype(np.float64)
