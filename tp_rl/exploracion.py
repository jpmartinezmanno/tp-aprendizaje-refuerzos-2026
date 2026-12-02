"""Sección 1: exploración de los datos y chequeo de la política de registro.

Uso:
    python -m tp_rl.exploracion

Escribe tablas en outputs/exploracion/ y figuras en outputs/figuras/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .comun import DATASET, HORIZON, SALIDAS, cargar_particiones

SAL = SALIDAS / "exploracion"
FIG = SALIDAS / "figuras"


def tabla_larga(users) -> pd.DataFrame:
    """Una fila por interacción: (grupo, posición en la trayectoria, ítem, rating)."""
    filas = [
        (u.user_id, u.group, pos, int(item), float(r))
        for u in users
        for pos, (item, r) in enumerate(zip(u.items, u.ratings))
    ]
    return pd.DataFrame(filas, columns=["user_id", "group", "pos", "item", "rating"])


def main() -> None:
    SAL.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    from protocolo.datos import make_episodes

    train, val, test, n_items = cargar_particiones(DATASET)
    print(f"dataset={DATASET}  n_items={n_items}")
    print(f"usuarios: train={len(train)}  val={len(val)}  test={len(test)}")

    df = tabla_larga(train)
    print(f"interacciones en train: {len(df)}")

    # --- 1. Distribución de ratings, global y por grupo ---------------------
    dist = df.rating.value_counts(normalize=True).sort_index().rename("frac")
    dist.to_csv(SAL / "dist_ratings.csv")
    por_grupo = df.groupby("group").rating.agg(["mean", "std", "count"])
    por_grupo.to_csv(SAL / "ratings_por_grupo.csv")
    print("\nDistribución de ratings (train):")
    print(dist.round(3).to_string())
    print("\nRating medio por grupo:")
    print(por_grupo.round(3).to_string())

    # --- 2. Ítems por usuario ----------------------------------------------
    n_por_usuario = df.groupby("user_id").size()
    print("\nÍtems valorados por usuario: min=%d p25=%d p50=%d p75=%d max=%d" % (
        n_por_usuario.min(), *np.percentile(n_por_usuario, [25, 50, 75]).astype(int),
        n_por_usuario.max()))

    # --- 3. ¿La política de registro es aleatoria? -------------------------
    # (a) el rating medio no debería depender de la posición en la trayectoria
    cortes = [0, 10, 25, 50, 100, 200]
    por_pos = df.groupby(pd.cut(df.pos, cortes, right=False), observed=True).rating.mean()
    print("\nRating medio por tramo de posición (si la política fuera buena, subiría):")
    print(por_pos.round(3).to_string())

    # (b) la frecuencia de un ítem no debería correlacionar con su rating medio
    por_item = df.groupby("item").rating.agg(["mean", "count"])
    corr_pop = float(por_item["mean"].corr(por_item["count"]))
    print(f"\ncorr(rating medio del ítem, veces que aparece) = {corr_pop:.4f}")
    por_item.to_csv(SAL / "por_item.csv")

    # --- 4. Qué tan distintos son los grupos -------------------------------
    medias = (df.pivot_table(index="item", columns="group", values="rating", aggfunc="mean")
                .reindex(range(n_items)))
    corr_grupos = medias.corr()
    corr_grupos.to_csv(SAL / "corr_entre_grupos.csv")
    fuera_diag = corr_grupos.values[~np.eye(len(corr_grupos), dtype=bool)]
    print("\nCorrelación entre las medias por ítem de pares de grupos: "
          f"min={fuera_diag.min():.3f} media={fuera_diag.mean():.3f} max={fuera_diag.max():.3f}")

    # --- 5. Episodios y retorno --------------------------------------------
    ep_tr = make_episodes(train, HORIZON)
    ep_va = make_episodes(val, HORIZON)
    rtg = ep_tr.returns_to_go()
    retornos = rtg[:, 0]
    pcts = [10, 25, 50, 75, 90, 99]
    tabla_ret = pd.Series(np.percentile(retornos, pcts), index=[f"p{p}" for p in pcts])
    tabla_ret["min"] = retornos.min()
    tabla_ret["max"] = retornos.max()
    tabla_ret["media"] = retornos.mean()
    tabla_ret.round(2).to_csv(SAL / "retornos_episodio.csv")
    print(f"\nEpisodios de {HORIZON} pasos: train={len(retornos)}  val={len(ep_va.groups)}")
    print("Retorno por episodio de train:")
    print(tabla_ret.round(2).to_string())

    # chequeo de la identidad R̂_{t+1} = R̂_t - r_t
    assert np.allclose(rtg[:, 1:], rtg[:, :-1] - ep_tr.ratings[:, :-1]), "RTG mal calculado"
    print("OK: R̂_{t+1} = R̂_t − r_t en todos los episodios")

    # --- 6. Test: rangos y escala ------------------------------------------
    r_test = np.concatenate([u.ratings for u in test[:200]])
    enteros = bool(np.allclose(r_test, np.round(r_test)))
    print(f"\nTest: ratings en [{r_test.min():.2f}, {r_test.max():.2f}], enteros={enteros}, "
          f"ítems por usuario={len(test[0].items)}")

    # --- Figuras ------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].bar(dist.index, dist.values, color="#4C78A8")
    ax[0].set_title("Distribución de ratings (train)")
    ax[0].set_xlabel("rating")
    ax[0].set_ylabel("frecuencia")

    ax[1].hist(retornos, bins=40, color="#4C78A8")
    for p in (10, 50, 90, 99):
        ax[1].axvline(np.percentile(retornos, p), color="#E45756", lw=1, ls="--")
    ax[1].set_title(f"Retorno de episodios de {HORIZON} pasos\n(líneas: p10, p50, p90, p99)")
    ax[1].set_xlabel("retorno")

    im = ax[2].imshow(corr_grupos.values, vmin=0, vmax=1, cmap="viridis")
    ax[2].set_title("corr. entre grupos\n(medias por ítem)")
    ax[2].set_xlabel("grupo")
    ax[2].set_ylabel("grupo")
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIG / "exploracion.png", dpi=130)
    print(f"\nFiguras en {FIG / 'exploracion.png'}")

    # --- Resumen para el reporte -------------------------------------------
    resumen = pd.Series({
        "n_items": n_items,
        "usuarios_train": len(train),
        "usuarios_val": len(val),
        "usuarios_test": len(test),
        "interacciones_train": len(df),
        "episodios_train": len(retornos),
        "episodios_val": len(ep_va.groups),
        "rating_medio_train": df.rating.mean(),
        "corr_popularidad_rating": corr_pop,
        "corr_grupos_media": fuera_diag.mean(),
        "retorno_medio_episodio": retornos.mean(),
        "retorno_max_episodio": retornos.max(),
    })
    resumen.to_csv(SAL / "resumen.csv")
    print(f"\nTablas en {SAL}")


if __name__ == "__main__":
    main()
