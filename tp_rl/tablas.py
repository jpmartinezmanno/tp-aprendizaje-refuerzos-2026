"""Tablas y figuras del reporte, a partir de outputs/test/ y outputs/rc/.

Uso:
    python -m tp_rl.tablas

Separa las dos fuentes de variabilidad que pide la consigna:

* **IC 95 % por usuario**: lo calcula `protocolo.metricas.summarize`, que
  promedia primero las semillas de evaluación de cada usuario. Mide cuánto
  cambiaría el resultado con otros usuarios.
* **Dispersión entre semillas de entrenamiento**: desvío del `normalized` medio
  entre los modelos reentrenados con otra semilla. Mide cuánto cambia al
  reentrenar. Una diferencia menor que esta dispersión no es una mejora.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .comun import SALIDAS
from .evaluar import ETIQUETA_CONDICION

TEST = SALIDAS / "test"
TABLAS = SALIDAS / "tablas"
FIG = SALIDAS / "figuras"

ORDEN = ["random", "popularity", "item_mean", "group_mean", "group_posterior",
         "sistema_anterior_eps0", "DT", "IQL π", "IQL máx Q"]
ORDEN_COND = ["visible", "oculto", "warmup5_visible", "warmup5_oculto"]


def cargar_sesiones(logs: str) -> pd.DataFrame:
    partes = []
    for carpeta in sorted(TEST.iterdir()):
        ruta = carpeta / "sesiones.csv.gz"
        if not ruta.exists():
            ruta = carpeta / "sesiones.csv"
        if not ruta.exists():
            continue
        df = pd.read_csv(ruta)
        if str(df["logs"].iloc[0]) != logs:
            continue
        partes.append(df)
    if not partes:
        raise FileNotFoundError(f"no hay sesiones de test con logs={logs}")
    datos = pd.concat(partes, ignore_index=True)
    datos["condicion"] = [ETIQUETA_CONDICION[(w, v)]
                          for w, v in zip(datos["warmup"], datos["group_visible"])]
    return datos


def tabla_principal(datos: pd.DataFrame, metrica: str = "normalized") -> pd.DataFrame:
    """Media sobre semillas de entrenamiento, con IC por usuario y dispersión
    entre semillas, por política y condición."""
    # por semilla de entrenamiento: primero promedio las semillas de evaluación
    # de cada usuario (como summarize), después promedio usuarios
    por_usuario = (datos.groupby(["politica", "condicion", "semilla_modelo", "user_id"],
                                 as_index=False)[metrica].mean())
    por_semilla = (por_usuario.groupby(["politica", "condicion", "semilla_modelo"])[metrica]
                   .agg(["mean", "std", "count"]).reset_index())
    por_semilla["ic95"] = 1.96 * por_semilla["std"] / np.sqrt(por_semilla["count"])

    filas = []
    for (politica, condicion), sub in por_semilla.groupby(["politica", "condicion"]):
        filas.append({
            "politica": politica,
            "condicion": condicion,
            metrica: sub["mean"].mean(),
            "ic95_usuarios": sub["ic95"].mean(),
            "disp_semillas": sub["mean"].std(ddof=1) if len(sub) > 1 else np.nan,
            "n_semillas": len(sub),
            "n_usuarios": int(sub["count"].iloc[0]),
        })
    tab = pd.DataFrame(filas)
    tab["orden"] = tab["politica"].apply(lambda p: ORDEN.index(p) if p in ORDEN else 99)
    return tab.sort_values(["orden", "condicion"]).drop(columns="orden")


def pivote(tab: pd.DataFrame, metrica: str = "normalized") -> pd.DataFrame:
    p = tab.pivot(index="politica", columns="condicion", values=metrica)
    p = p.reindex([x for x in ORDEN if x in p.index])
    return p[[c for c in ORDEN_COND if c in p.columns]]


def tabla_por_grupo(datos: pd.DataFrame, metrica: str = "normalized") -> pd.DataFrame:
    por_usuario = (datos.groupby(["politica", "condicion", "group", "semilla_modelo", "user_id"],
                                 as_index=False)[metrica].mean())
    por_semilla = (por_usuario.groupby(["politica", "condicion", "group", "semilla_modelo"])
                   [metrica].mean().reset_index())
    return (por_semilla.groupby(["politica", "condicion", "group"])[metrica].mean()
            .reset_index())


def tabla_return_conditioning(logs: str = "random", semilla: int = 0) -> pd.DataFrame:
    carpeta = SALIDAS / "rc" / f"{logs}_s{semilla}"
    partes = [pd.read_csv(p) for p in sorted(carpeta.glob("r*.csv*"))]
    datos = pd.concat(partes, ignore_index=True)
    datos["condicion"] = np.where(datos["group_visible"], "visible", "oculto")
    agg = (datos.groupby(["retorno_pedido", "condicion"])
           .agg(retorno_obtenido=("full_return", "mean"),
                normalized=("normalized", "mean"),
                ic95=("normalized", lambda s: 1.96 * s.std(ddof=1) / np.sqrt(len(s))))
           .reset_index().sort_values(["condicion", "retorno_pedido"]))
    por_grupo = (datos.groupby(["retorno_pedido", "condicion", "group"])
                 .agg(retorno_obtenido=("full_return", "mean"),
                      normalized=("normalized", "mean")).reset_index())
    return agg, por_grupo


def figura_return_conditioning(agg: pd.DataFrame, por_grupo: pd.DataFrame,
                               max_train: float, p99_train: float) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for cond, color in [("visible", "#4C78A8"), ("oculto", "#E45756")]:
        sub = agg[agg.condicion == cond]
        ax[0].plot(sub.retorno_pedido, sub.retorno_obtenido, "o-", color=color, label=cond)
        ax[1].errorbar(sub.retorno_pedido, sub.normalized, yerr=sub.ic95, fmt="o-",
                       color=color, label=cond, capsize=3)
    lim = [agg.retorno_pedido.min(), agg.retorno_pedido.max()]
    ax[0].plot(lim, lim, "k--", lw=1, label="diagonal")
    for a in ax[:2]:
        a.axvline(max_train, color="gray", ls=":", lw=1.5)
        a.annotate("máx. de train", (max_train, a.get_ylim()[0]), rotation=90,
                   va="bottom", ha="right", fontsize=8, color="gray")
        a.set_xlabel("retorno pedido")
        a.legend(fontsize=8)
    ax[0].set_ylabel("retorno obtenido")
    ax[0].set_title("Pedido vs obtenido (test)")
    ax[1].axhline(0, color="gray", lw=0.8)
    ax[1].set_ylabel("retorno normalizado")
    ax[1].set_title("Normalizado vs retorno pedido")

    sub = por_grupo[por_grupo.condicion == "visible"]
    for g, s in sub.groupby("group"):
        ax[2].plot(s.retorno_pedido, s.normalized, "o-", lw=1, ms=3, label=f"g{g}")
    ax[2].axvline(max_train, color="gray", ls=":", lw=1.5)
    ax[2].axhline(0, color="gray", lw=0.8)
    ax[2].set_xlabel("retorno pedido")
    ax[2].set_title("Por grupo (grupo visible)")
    ax[2].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "return_conditioning.png", dpi=130)


def figura_curvas() -> None:
    """Curvas de entrenamiento del DT (cross-entropy) y de IQL (pérdidas y AWR)."""
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for logs, color in [("random", "#4C78A8"), ("mixto", "#E45756")]:
        ruta = SALIDAS / "dt" / f"dt_{logs}_s0" / "curvas.csv"
        if not ruta.exists():
            continue
        c = pd.read_csv(ruta)
        ax[0].plot(c.paso, c.train_ce, color=color, alpha=0.5, label=f"train ({logs})")
        v = c.dropna(subset=["val_ce"])
        ax[0].plot(v.paso, v.val_ce, "o-", color=color, label=f"val ({logs})")
    ax[0].axhline(np.log(752), color="k", ls="--", lw=1, label="uniforme log(752)")
    ax[0].set_xlabel("paso")
    ax[0].set_ylabel("cross-entropy")
    ax[0].set_title("DT: imitación de los logs")
    ax[0].legend(fontsize=7)

    # Curva de diagnóstico: misma configuración que el modelo final (τ=0,9,
    # β=3, γ=0, semilla 0) pero corrida de un tirón y con registro cada 25
    # pasos, para que las curvas tengan resolución. El modelo que se evaluó en
    # test se entrenó en dos tandas (ver BITACORA.md), así que su curvas.csv
    # tiene sólo los puntos de cada tanda.
    ruta = SALIDAS / "iql" / "curvas_diagnostico_random_t0.9_b3_g0.csv"
    if ruta.exists():
        c = pd.read_csv(ruta)
        ax[1].plot(c.paso, c.v, label="L_V (expectil)")
        ax[1].plot(c.paso, c.q, label="L_Q (TD)")
        ax[1].set_xlabel("paso")
        ax[1].set_title("IQL: pérdidas de V y Q")
        ax[1].legend(fontsize=8)
        ax[2].plot(c.paso, c.peso_medio, label="peso medio AWR")
        ax[2].plot(c.paso, c.ventaja_std, label="desvío de la ventaja")
        ax[2].plot(c.paso, c.frac_truncados, label="fracción truncada")
        ax[2].set_xlabel("paso")
        ax[2].set_title("IQL: pesos de AWR")
        ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "curvas.png", dpi=130)


def main() -> None:
    TABLAS.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200, "display.precision", 3)

    for logs in ("random", "mixto"):
        datos = cargar_sesiones(logs)
        for metrica in ("normalized", "hit_rate", "ndcg@10"):
            tab = tabla_principal(datos, metrica)
            tab.to_csv(TABLAS / f"test_{logs}_{metrica.replace('@','')}.csv", index=False)
            if metrica == "normalized":
                print(f"\n===== TEST, logs={logs} — retorno normalizado =====")
                print(pivote(tab, metrica).to_string())
                print("\ndispersión entre semillas de entrenamiento:")
                print(tab.pivot(index="politica", columns="condicion", values="disp_semillas")
                      .reindex([x for x in ORDEN if x in tab.politica.unique()])
                      .to_string())
                print("\nIC 95 % por usuario:")
                print(tab.pivot(index="politica", columns="condicion", values="ic95_usuarios")
                      .reindex([x for x in ORDEN if x in tab.politica.unique()])
                      .to_string())
            else:
                print(f"\n----- TEST, logs={logs} — {metrica} -----")
                print(pivote(tab, metrica).to_string())
        pg = tabla_por_grupo(datos)
        pg.to_csv(TABLAS / f"test_{logs}_por_grupo.csv", index=False)
        print(f"\nTEST logs={logs} — normalizado por grupo (condición: grupo visible)")
        print(pg[pg.condicion == "visible"].pivot(index="politica", columns="group",
                                                  values="normalized")
              .reindex([x for x in ORDEN if x in pg.politica.unique()]).to_string())

    agg, por_grupo = tabla_return_conditioning()
    agg.to_csv(TABLAS / "return_conditioning.csv", index=False)
    por_grupo.to_csv(TABLAS / "return_conditioning_por_grupo.csv", index=False)
    print("\n===== RETURN CONDITIONING (test, DT con logs random, semilla 0) =====")
    print(agg.to_string(index=False))

    retornos_train = pd.read_csv(SALIDAS / "exploracion" / "retornos_episodio.csv", index_col=0)
    max_train = float(retornos_train.loc["max"].iloc[0])
    p99_train = float(retornos_train.loc["p99"].iloc[0])
    figura_return_conditioning(agg, por_grupo, max_train, p99_train)
    figura_curvas()
    print(f"\nFiguras en {FIG}; tablas en {TABLAS}")


if __name__ == "__main__":
    main()
