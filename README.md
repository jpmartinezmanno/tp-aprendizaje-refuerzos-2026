# TP Aprendizaje por Refuerzos 2026 — Decision Transformer e IQL

Resolución del trabajo práctico único de la materia Aprendizaje por Refuerzos, Diplomatura en Ciencia de Datos, Aprendizaje Automático y sus Aplicaciones (FaMAF, 2026).

**Grupo 2** — Bobone, Nicolás · Martinez, Juan Pablo · Solis, Joaquín.

**Consigna y protocolo:** [DiploDatos/AprendizajePorRefuerzos](https://github.com/DiploDatos/AprendizajePorRefuerzos/tree/master/2026/tp).
**Dataset elegido:** Netflix (752 ítems, 8 grupos).

## Qué leer

| Archivo | Qué contiene |
|---|---|
| **[REPORTE.md](REPORTE.md)** | El reporte del TP: datos y MDP, protocolo, diseño de DT e IQL, resultados en test, return conditioning, calidad de los logs, comparación y límites |
| **[EXPLICACION_INDIVIDUAL_MARTINEZ.md](EXPLICACION_INDIVIDUAL_MARTINEZ.md)** | Martinez: γ = 0 en IQL, y la saturación del return conditioning |
| **[EXPLICACION_INDIVIDUAL_BOBONE.md](EXPLICACION_INDIVIDUAL_BOBONE.md)** | Bobone: la escala de la recompensa con τ y β, y π contra el máximo de Q |
| **[EXPLICACION_INDIVIDUAL_SOLIS.md](EXPLICACION_INDIVIDUAL_SOLIS.md)** | Solis: la recompensa centrada de IQL, y el efecto de la calidad de los logs |
| **[BITACORA.md](BITACORA.md)** | Decisiones de modelado, qué comprobamos antes de confiar en los resultados, uso de IA y qué salió mal en el camino |

## Resultado en una tabla

Retorno normalizado en test, media sobre 3 semillas de entrenamiento, logs originales:

| Política | Grupo visible | Grupo oculto |
|---|---:|---:|
| `item_mean` (línea base) | 0,689 | 0,689 |
| `group_posterior` (línea base) | **0,742** | **0,707** |
| Decision Transformer (R̂ = 95) | 0,665 | 0,646 |
| IQL, política extraída (π) | 0,708 | 0,669 |
| IQL, máximo de Q | 0,725 | 0,644 |

Ninguno de los dos modelos supera a las mejores líneas base con los logs originales. Con los logs `mixto`, generados por un recomendador y no al azar, el DT sube a 0,728 y IQL π a 0,734, y los dos quedan por encima del sistema que generó sus datos (0,592). El detalle y la interpretación están en el reporte.

## Estructura

```
tp_rl/       código
outputs/     resultados crudos: checkpoints, configuraciones, curvas,
             una fila por sesión de cada evaluación, tablas y figuras
```

| Módulo | Qué hace |
|---|---|
| `tp_rl/comun.py` | Rutas, semillas, carga de particiones. Importa `protocolo` desde `TP_DIR` |
| `tp_rl/exploracion.py` | Exploración, chequeo de la política de registro, distribución de retornos |
| `tp_rl/datos_entrenamiento.py` | Episodios (logs originales o presets de `logs.py`) y armado de lotes |
| `tp_rl/dt.py` | Decision Transformer, máscaras, pérdida, test de no fuga y `DTPolicy` |
| `tp_rl/iql.py` | Codificador del historial, V/Q/π, pérdida de expectil, AWR, red objetivo y `IQLPolicy` |
| `tp_rl/entrenar_dt.py`, `tp_rl/entrenar_iql.py` | Entrenamiento, por pasos y reanudable con `--reanudar` |
| `tp_rl/evaluar.py` | Envoltorios finos sobre `protocolo.evaluar`; barrido de retorno pedido |
| `tp_rl/validacion.py` | Selección de hiperparámetros en validación, con el protocolo |
| `tp_rl/evaluacion_final.py` | Evaluación en test, una carpeta por política y semilla |
| `tp_rl/return_conditioning.py` | Experimento de retorno pedido contra obtenido, en test |
| `tp_rl/tablas.py` | Arma todas las tablas y figuras del reporte desde los CSV guardados |

## Instalación

Este repo **no duplica los datos del TP**: los lee del repo de la cátedra. Hay que clonarlo aparte e indicar dónde está la carpeta `2026/tp`:

```bash
git clone https://github.com/DiploDatos/AprendizajePorRefuerzos
export TP_DIR=$PWD/AprendizajePorRefuerzos/2026/tp

python3 -m venv .venv && source .venv/bin/activate   # usamos Python 3.13.18
pip install -r requirements.txt
```

Chequeo previo, que debe reproducir la tabla de referencia de `protocolo/PROTOCOLO.md`:

```bash
cd $TP_DIR && python -m pytest protocolo/tests && cd -
python -m tp_rl.exploracion
```

## Reproducir todo

```bash
# Entrenamiento (3 semillas con los logs originales, 2 con los logs mixto)
for s in 0 1 2; do python -m tp_rl.entrenar_dt  --seed $s --logs random; done
for s in 0 1 2; do python -m tp_rl.entrenar_iql --seed $s --logs random --tau 0.9 --beta 3 --gamma 0; done
for s in 0 1;   do python -m tp_rl.entrenar_dt  --seed $s --logs mixto; done
for s in 0 1;   do python -m tp_rl.entrenar_iql --seed $s --logs mixto --tau 0.9 --beta 3 --gamma 0; done

# Barridos en validación (sólo semilla 0)
python -m tp_rl.validacion dt
python -m tp_rl.validacion iql

# Evaluación final en test
python -m tp_rl.evaluacion_final baselines --logs random
python -m tp_rl.evaluacion_final baselines --logs mixto
python -m tp_rl.evaluacion_final dt  --logs random --retorno 95 --semillas 0 1 2
python -m tp_rl.evaluacion_final iql --logs random --semillas 0 1 2
python -m tp_rl.evaluacion_final dt  --logs mixto  --retorno 98 --semillas 0 1
python -m tp_rl.evaluacion_final iql --logs mixto  --semillas 0 1

# Return conditioning y tablas
python -m tp_rl.return_conditioning --logs random --semilla 0 --retornos 46 57 65 73 81 89 95 103 110
python -m tp_rl.tablas
```

Las evaluaciones se saltean si el archivo de salida ya existe, así que la secuencia se puede cortar y retomar. Cada corrida guarda su `config.json` con los hiperparámetros y la semilla, sus curvas en `curvas.csv` y su checkpoint en `modelo.pt`.

### Notas de cómputo

Todo se corrió en **CPU con 2 núcleos**. Tiempos aproximados: DT 1.400 pasos ≈ 11 min; IQL 1.400 pasos ≈ 5 min; evaluación completa en test de una política neuronal ≈ 4-6 min. Para correr dos entrenamientos en paralelo en una máquina de 2 núcleos conviene `TP_HILOS=1 OMP_NUM_THREADS=1`. Con GPU, subir `--pasos` es lo primero que mejoraría los resultados (ver sección 9 del reporte).

### Hiperparámetros de los modelos finales

| | DT | IQL |
|---|---|---|
| Arquitectura | transformer, d=96, 2 capas, 4 cabezas, dropout 0,1 | GRU d=128 × 3 codificadores (Q, V, π) + copia objetivo de Q |
| Parámetros | 0,30 M | 0,79 M entrenables |
| Optimizador | AdamW lr 2e-3, OneCycle, clip 1,0, batch 256 | ídem, un optimizador por red |
| Pasos | 1.400 (≈ 4,9 épocas) | 1.400 |
| Propios | R̂ pedido 95 (`random`) / 98 (`mixto`); 30 % de episodios con grupo oculto | τ = 0,9, β = 3, γ = 0, peso máx. 100, Polyak 0,005, recompensa `(r−3)/2` |
