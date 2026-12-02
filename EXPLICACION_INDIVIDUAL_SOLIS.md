# Explicación individual

**Autor:** Solis, Joaquín — Grupo 2, Aprendizaje por Refuerzos, DiploDatos 2026.

La consigna pide centrarse en una decisión de modelado y un resultado de evaluación. Los números de abajo salen de una corrida completa que hice. Seguí la secuencia del README: exploración, 3 semillas de DT e IQL con los logs originales, 2 con los logs `mixto`, validación, test, return conditioning y tablas. Cada entrenamiento llegó a 1.400 pasos de una sola vez (`completado: true` en los diez `config.json`). Antes de entrenar, `pytest protocolo/tests` dio 19 tests pasando.

---

## 1. Decisión de modelado: centrar la recompensa de IQL

**¿Qué decisión es?**

En IQL la recompensa que entra a Q no es el rating. Es `r = (rating − 3) / 2`, o sea un número en [−1, 1]. Está en `centrar_recompensa` (`tp_rl/iql.py`). No cambia qué ítem es mejor que otro: un 5 sigue siendo mejor que un 4. Cambia la escala de la ventaja `Q(s,a) − V(s)`, y el peso de AWR es `exp(β · ventaja)`, truncado en 100.

**¿Con qué evidencia?**

Miré las curvas del modelo final (τ = 0,9, β = 3, γ = 0), semilla 0, logs originales:

| Paso | L_V | peso medio de AWR | fracción truncada | desvío de la ventaja |
|---:|---:|---:|---:|---:|
| 100 | 0,012 | 0,72 | 0 | 0,213 |
| 1.400 | 0,031 | 0,69 | 0 | 0,381 |

En las otras dos semillas el final es el mismo: peso medio 0,69 y truncamiento 0. La ventaja se mueve en décimas, que es la escala en la que β = 3 tiene sentido. Si la ventaja estuviera en la escala del rating crudo (diferencias de 1 o 2 puntos), `exp(3 · ventaja)` se iría a decenas o cientos y el tope de 100 se comería casi todos los pesos. En esta corrida eso no pasa.

La otra cosa que se ve en la misma tabla es que **L_V sube**, de 0,012 a 0,031, mientras el peso se queda quieto. Por eso no uso la pérdida para decir si el modelo recomienda bien. La pérdida de V crece porque V va incorporando valor y el objetivo se mueve. La decisión de quedarme con esta escala la apoyo en el peso y en el truncamiento, y la calidad de la política la mido después con el protocolo.

**¿Por qué me parece la decisión correcta?**

El rating medio de train es 3,21. Restar 3 deja la recompensa típica cerca de 0 y divide por 2 para que un rating extremo no pese el doble. Q aprende a predecir esa recompensa centrada, no "cuántas estrellas". Como el protocolo evalúa la suma de ratings sin descontar, el centrado es sólo una reparametrización del entrenamiento: el orden de las acciones se conserva.

**¿Qué me queda sin resolver?**

En esta secuencia no reentrené el mismo modelo con el rating crudo. La comparación contra β = 10 con rating sin centrar, donde casi todos los pesos quedaban truncados, está en la bitácora del grupo y yo no la repetí. Lo que sí medí es el lado que quedó elegido: con la recompensa centrada y β = 3, AWR no trunca nada durante los 1.400 pasos.

---

## 2. Resultado de evaluación: los dos modelos dependen de quién generó los logs

**¿Qué medí?**

Entrené las dos arquitecturas, sin cambiar hiperparámetros, una vez con los logs originales (registro uniforme, retorno medio de episodio 64,3) y otra con los logs `mixto` (un sistema anterior que ya elegía qué mostrar). Evalué en los 1.600 usuarios de test. Retorno normalizado, media sobre las semillas de entrenamiento. El intervalo de 95 % por usuario es 0,005 en las filas de los modelos.

Grupo visible, sin warm-up:

| Política | Logs originales | Logs `mixto` |
|---|---:|---:|
| `popularity` | −0,058 | **0,688** |
| `item_mean` | 0,689 | 0,672 |
| `group_posterior` | **0,742** | **0,741** |
| Sistema anterior (ε = 0) | — | 0,592 |
| Decision Transformer | 0,664 | **0,727** |
| IQL, política π | 0,708 | **0,732** |
| IQL, máximo de Q | 0,726 | 0,722 |

**¿Qué veo?**

- **Con los logs originales, ninguno de los dos modelos le gana a** `group_posterior`**.** IQL π (0,708) sí queda arriba de `item_mean` (0,689). La diferencia es 0,019, más grande que la dispersión entre las tres semillas de π (0,003) y que el intervalo por usuario (0,005), así que la tomo como real, aunque chica. El DT (0,664) queda abajo de `item_mean`. Me cierra con la pérdida: la cross-entropy de validación del DT baja de log(752) = 6,623 a 6,588. Son 0,035 nats. Con una política de registro uniforme el próximo ítem es casi impredecible, y la pérdida mide imitación, no recomendación.
- **Con los logs** `mixto` **los dos modelos superan al sistema que generó sus datos** (0,727 y 0,732 contra 0,592) y se acercan a `group_posterior` (0,741), sin pasarlo. La pérdida del DT en esos logs baja a 6,136: ahí sí hay una política para imitar, y condicionado a un retorno alto el DT se queda con la parte buena de la mezcla. IQL hace lo mismo por otro camino, reponderando con la ventaja las acciones mejores que el promedio.
- `popularity` **es la que más se mueve** (−0,058 → 0,688). Con logs uniformes, que un ítem aparezca mucho no dice nada de su rating (en la exploración la correlación dio −0,042). Con logs `mixto` la frecuencia hereda el ranking del sistema anterior. `item_mean` empeora un poco (0,689 → 0,672): cada ítem se mostró más a los grupos que lo valoran, así que la media observada queda sesgada. `group_posterior` casi no se mueve (0,742 → 0,741).

El punto que más me llamó la atención está en el grupo oculto con logs `mixto`. El máximo de Q cae a 0,565, y las dos semillas dan 0,596 y 0,534 (dispersión 0,044). π en la misma celda da 0,646, con dispersión 0,006. Es la única celda donde mi corrida no reproduce la del grupo, que dio 0,461 con semillas 0,593 y 0,330 (está anotado en `BITACORA.md`). Las dos corridas muestran lo mismo —el máximo de Q se derrumba acá y cambia mucho según la semilla— pero el valor puntual no se sostiene de una corrida a la otra, así que lo leo como dirección y no como número. Con logs concentrados, muchos pares (estado de cold-start, ítem) casi no aparecen. Q los estima mal y el máximo elige justo los errores optimistas. π, por construcción, se queda cerca de las acciones que sí están en los datos. Con logs uniformes esa diferencia era chica y al revés en grupo visible: máximo de Q 0,726 contra π 0,708.

**Una limitación de esta medición**

En grupo oculto con logs originales, el DT no es estable entre semillas: 0,643, 0,636 y 0,607. La media queda en 0,629 y la dispersión en 0,019, más grande que el intervalo por usuario. No usaría esa celda para afirmar que el DT cold-start es peor que en el reporte del grupo; diría que con 1.400 pasos y tres semillas esa condición todavía se mueve al reentrenar. En `mixto` sólo hay dos semillas, así que la caída del máximo de Q en cold-start la leo como dirección, no como un número fino.

---

## Qué comprobé y qué no

Usé un asistente para lanzar la secuencia y para ordenar esta redacción. Lo que contrasté contra el código y contra los CSV de `outputs_corrida/`, y no contra el asistente, fue: los 19 tests del protocolo, la exploración (retorno medio 64,3, máximo 97, rating plano por posición), el test de no fuga que corre antes y después de cada DT, que los diez entrenamientos llegaron a 1.400 pasos, y las tablas de test de arriba. No elegí hiperparámetros nuevos: corrí la configuración final del grupo (τ = 0,9, β = 3, γ = 0, retorno pedido 95 en logs originales y 98 en `mixto`).
