"""Entrenamiento del Decision Transformer.

Uso:
    python -m tp_rl.entrenar_dt --seed 0 --logs random --pasos 900

El entrenamiento se mide en pasos de optimización (no en épocas) para que una
corrida larga pueda cortarse y reanudarse con `--reanudar` sin romper el
scheduler. Guarda checkpoint, configuración y curvas en outputs/dt/<nombre>/.

La pérdida de validación sólo elige el checkpoint; la calidad de recomendación
se mide con el protocolo (ver tp_rl.evaluar).
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import islice

import numpy as np
import pandas as pd
import torch

from .comun import DATASET, HILOS, HORIZON, SALIDAS, cargar_particiones, fijar_semilla
from .datos_entrenamiento import a_tensores, episodios, lotes
from .dt import DecisionTransformer, perdida_dt, test_sin_fuga


def nombre_corrida(logs: str, seed: int) -> str:
    return f"dt_{logs}_s{seed}"


def flujo_lotes(tensores, batch_size, generador, p_grupo_oculto):
    """Lotes indefinidos, remezclando en cada pasada por los datos."""
    while True:
        yield from lotes(tensores, batch_size, generador, p_grupo_oculto)


@torch.no_grad()
def perdida_validacion(modelo, tensores, batch_size, generador) -> float:
    modelo.eval()
    total, n = 0.0, 0
    for lote in lotes(tensores, batch_size, generador, p_grupo_oculto=0.0, mezclar=False):
        total += perdida_dt(modelo, lote).item() * len(lote["items"])
        n += len(lote["items"])
    modelo.train()
    return total / n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--logs", default="random", choices=["random", "mixto", "experto"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pasos", type=int, default=1400)
    ap.add_argument("--val-cada", type=int, default=350)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--capas", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--p-grupo-oculto", type=float, default=0.3)
    ap.add_argument("--max-min", type=float, default=8.5,
                    help="corta al superar estos minutos; se reanuda con --reanudar")
    ap.add_argument("--reanudar", action="store_true")
    args = ap.parse_args()

    fijar_semilla(args.seed)
    torch.set_num_threads(HILOS)

    train, val, _test, n_items = cargar_particiones(args.dataset)
    ep_tr = episodios(args.logs, train, train, n_items, "train", args.dataset, HORIZON, seed=0).episodes
    ep_va = episodios(args.logs, val, train, n_items, "val", args.dataset, HORIZON, seed=1).episodes
    t_tr, t_va = a_tensores(ep_tr), a_tensores(ep_va)
    print(f"episodios: train={t_tr['items'].shape[0]}  val={t_va['items'].shape[0]}")

    modelo = DecisionTransformer(n_items, HORIZON, args.d_model, args.capas, args.heads, args.dropout)
    n_par = sum(p.numel() for p in modelo.parameters())
    print(f"parámetros: {n_par/1e6:.2f} M")

    gen = torch.Generator().manual_seed(args.seed)
    lote_test = next(iter(lotes(t_va, 32, gen, p_grupo_oculto=0.0, mezclar=False)))
    test_sin_fuga(modelo, lote_test)
    print("OK test de no fuga (modelo sin entrenar)")

    opt = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.pasos,
                                                pct_start=0.1)

    salida = SALIDAS / "dt" / nombre_corrida(args.logs, args.seed)
    salida.mkdir(parents=True, exist_ok=True)
    estado_path = salida / "estado.pt"

    curvas, mejor, paso0 = [], float("inf"), 0
    if args.reanudar and estado_path.exists():
        est = torch.load(estado_path, weights_only=False)
        modelo.load_state_dict(est["modelo"])
        opt.load_state_dict(est["opt"])
        sched.load_state_dict(est["sched"])
        paso0, mejor, curvas = est["paso"], est["mejor"], est["curvas"]
        print(f"reanudado en el paso {paso0} (mejor val_ce {mejor:.4f})")

    uniforme = float(np.log(n_items))
    print(f"referencia: cross-entropy de una predicción uniforme = log({n_items}) = {uniforme:.3f}",
          flush=True)

    flujo = flujo_lotes(t_tr, args.batch, gen, args.p_grupo_oculto)
    modelo.train()
    t0, acum, n_acum, paso = time.time(), 0.0, 0, paso0
    for lote in islice(flujo, args.pasos - paso0):
        perdida = perdida_dt(modelo, lote)
        opt.zero_grad(set_to_none=True)
        perdida.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        opt.step()
        sched.step()
        paso += 1
        acum += perdida.item()
        n_acum += 1

        if paso % 100 == 0:
            print(f"  paso {paso}/{args.pasos} train_ce={acum/n_acum:.4f} "
                  f"({(time.time()-t0)/60:.1f} min)", flush=True)
            curvas.append({"paso": paso, "train_ce": acum / n_acum, "val_ce": np.nan})
            acum, n_acum = 0.0, 0

        if paso % args.val_cada == 0 or paso == args.pasos:
            val_ce = perdida_validacion(modelo, t_va, 256, gen)
            print(f"  paso {paso}: val_ce={val_ce:.4f}", flush=True)
            curvas.append({"paso": paso, "train_ce": np.nan, "val_ce": val_ce})
            if val_ce < mejor:
                mejor = val_ce
                torch.save(modelo.state_dict(), salida / "modelo.pt")

        if (time.time() - t0) / 60 > args.max_min and paso < args.pasos:
            print(f"corte por tiempo en el paso {paso}; reanudar con --reanudar")
            break

    torch.save({"modelo": modelo.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "paso": paso, "mejor": mejor, "curvas": curvas}, estado_path)
    if not (salida / "modelo.pt").exists():
        torch.save(modelo.state_dict(), salida / "modelo.pt")

    test_sin_fuga(modelo, lote_test)
    print("OK test de no fuga (modelo entrenado)")

    pd.DataFrame(curvas).to_csv(salida / "curvas.csv", index=False)
    config = {**vars(args), "n_items": n_items, "horizon": HORIZON,
              "episodios_train": int(t_tr["items"].shape[0]),
              "episodios_val": int(t_va["items"].shape[0]),
              "parametros": int(n_par), "val_ce_mejor": mejor, "ce_uniforme": uniforme,
              "pasos_hechos": paso, "completado": paso >= args.pasos,
              "minutos_ultima_corrida": (time.time() - t0) / 60}
    (salida / "config.json").write_text(json.dumps(config, indent=2, default=str))
    print(f"\nmejor val_ce={mejor:.4f} (uniforme={uniforme:.3f}) -> {salida}")


if __name__ == "__main__":
    main()
