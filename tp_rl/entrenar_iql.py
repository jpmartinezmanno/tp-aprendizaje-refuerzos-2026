"""Entrenamiento de IQL.

Uso:
    python -m tp_rl.entrenar_iql --seed 0 --logs random --tau 0.9 --beta 3 --gamma 0.9

Igual que el DT, el entrenamiento se mide en pasos y se puede reanudar.
Las pérdidas de Q y π pueden SUBIR mientras la política mejora (sección 5.6 de
la guía): los hiperparámetros se eligen con el protocolo en validación, nunca
con las pérdidas. Lo que sí se monitorea acá es el peso medio de AWR y la
fracción de pesos truncados, que dicen si β está en escala.
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import islice

import pandas as pd
import torch

from .comun import DATASET, HILOS, HORIZON, SALIDAS, cargar_particiones, fijar_semilla
from .datos_entrenamiento import a_tensores, episodios, lotes
from .entrenar_dt import flujo_lotes
from .iql import ModeloIQL, perdidas_iql


def nombre_corrida(logs: str, seed: int, tau: float, beta: float, gamma: float) -> str:
    return f"iql_{logs}_t{tau:g}_b{beta:g}_g{gamma:g}_s{seed}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--logs", default="random", choices=["random", "mixto", "experto"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tau", type=float, default=0.9, help="expectil de V")
    ap.add_argument("--beta", type=float, default=3.0, help="temperatura de AWR")
    ap.add_argument("--gamma", type=float, default=0.9)
    ap.add_argument("--peso-max", type=float, default=100.0)
    ap.add_argument("--polyak", type=float, default=0.005)
    ap.add_argument("--pasos", type=int, default=1400)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--p-grupo-oculto", type=float, default=0.3)
    ap.add_argument("--log-cada", type=int, default=100)
    ap.add_argument("--max-min", type=float, default=7.5)
    ap.add_argument("--reanudar", action="store_true")
    args = ap.parse_args()

    fijar_semilla(args.seed)
    torch.set_num_threads(HILOS)

    train, val, _test, n_items = cargar_particiones(args.dataset)
    ep_tr = episodios(args.logs, train, train, n_items, "train", args.dataset, HORIZON, seed=0).episodes
    t_tr = a_tensores(ep_tr)
    print(f"episodios de train: {t_tr['items'].shape[0]}")

    modelo = ModeloIQL(n_items, HORIZON, args.d_model, args.dropout)
    n_par = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    print(f"parámetros entrenables: {n_par/1e6:.2f} M")

    # Un optimizador por red: cada pérdida sólo llega a su propia red.
    opt_v = torch.optim.AdamW(modelo.v.parameters(), lr=args.lr, weight_decay=0.01)
    opt_q = torch.optim.AdamW(modelo.q.parameters(), lr=args.lr, weight_decay=0.01)
    opt_pi = torch.optim.AdamW(modelo.pi.parameters(), lr=args.lr, weight_decay=0.01)
    opts = {"v": opt_v, "q": opt_q, "pi": opt_pi}
    scheds = {k: torch.optim.lr_scheduler.OneCycleLR(o, max_lr=args.lr, total_steps=args.pasos,
                                                     pct_start=0.1) for k, o in opts.items()}

    salida = SALIDAS / "iql" / nombre_corrida(args.logs, args.seed, args.tau, args.beta, args.gamma)
    salida.mkdir(parents=True, exist_ok=True)
    estado_path = salida / "estado.pt"

    curvas, paso0 = [], 0
    if args.reanudar and estado_path.exists():
        est = torch.load(estado_path, weights_only=False)
        modelo.load_state_dict(est["modelo"])
        for k in opts:
            opts[k].load_state_dict(est["opts"][k])
            scheds[k].load_state_dict(est["scheds"][k])
        paso0, curvas = est["paso"], est["curvas"]
        print(f"reanudado en el paso {paso0}")

    gen = torch.Generator().manual_seed(args.seed)
    flujo = flujo_lotes(t_tr, args.batch, gen, args.p_grupo_oculto)
    modelo.train()
    t0, paso, acum = time.time(), paso0, []
    for lote in islice(flujo, args.pasos - paso0):
        p = perdidas_iql(modelo, lote, args.gamma, args.tau, args.beta, args.peso_max)
        total = p["v"] + p["q"] + p["pi"]
        for o in opts.values():
            o.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_([q for q in modelo.parameters() if q.requires_grad], 1.0)
        for k in opts:
            opts[k].step()
            scheds[k].step()
        modelo.actualizar_objetivo(args.polyak)
        paso += 1
        acum.append({k: float(v) for k, v in p.items()})

        if paso % args.log_cada == 0:
            m = pd.DataFrame(acum).mean()
            acum = []
            fila = {"paso": paso, **{k: float(v) for k, v in m.items()},
                    "minutos": (time.time() - t0) / 60}
            curvas.append(fila)
            print(f"  paso {paso}/{args.pasos} L_v={fila['v']:.4f} L_q={fila['q']:.4f} "
                  f"L_pi={fila['pi']:.3f} peso={fila['peso_medio']:.2f} "
                  f"trunc={fila['frac_truncados']:.3f} A_std={fila['ventaja_std']:.3f} "
                  f"({fila['minutos']:.1f} min)", flush=True)

        if (time.time() - t0) / 60 > args.max_min and paso < args.pasos:
            print(f"corte por tiempo en el paso {paso}; reanudar con --reanudar")
            break

    torch.save(modelo.state_dict(), salida / "modelo.pt")
    torch.save({"modelo": modelo.state_dict(),
                "opts": {k: o.state_dict() for k, o in opts.items()},
                "scheds": {k: s.state_dict() for k, s in scheds.items()},
                "paso": paso, "curvas": curvas}, estado_path)
    pd.DataFrame(curvas).to_csv(salida / "curvas.csv", index=False)
    config = {**vars(args), "n_items": n_items, "horizon": HORIZON,
              "episodios_train": int(t_tr["items"].shape[0]), "parametros": int(n_par),
              "pasos_hechos": paso, "completado": paso >= args.pasos,
              "minutos_ultima_corrida": (time.time() - t0) / 60}
    (salida / "config.json").write_text(json.dumps(config, indent=2, default=str))
    print(f"\n-> {salida}")


if __name__ == "__main__":
    main()
