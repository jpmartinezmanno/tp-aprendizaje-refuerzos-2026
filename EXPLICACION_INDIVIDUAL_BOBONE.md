# Explicación individual

**Autor:** Bobone, Nicolás — Grupo 2, TP único, Aprendizaje por Refuerzos, DiploDatos 2026.

La consigna pide centrarse en una decisión de modelado y un resultado de evaluación. Elegí los dos del lado de IQL, en la misma configuración final que usamos (γ = 0), pero sobre una pregunta distinta a la de la explicación de Juan Pablo: **qué tan conservador es el modelo**. En clase se planteó como la decisión principal de cualquier método de RL offline: cuál es el expectil y cuánto se concentran los pesos de imitación al extraer la política.

---

## 1. Decisión de modelado: centrar la recompensa y elegir τ = 0,9 y β = 3

**¿Qué decidimos?**

IQL tiene dos hiperparámetros que controlan cuánto se aleja el modelo de lo que hay en los datos:

- **τ, el expectil de V.** `V(s)` se ajusta con un error cuadrático asimétrico, `L_τ(u) = |τ − 1(u < 0)|·u²`. Con τ = 0,5 aprende la media de Q sobre las acciones registradas; al acercar τ a 1 se corre hacia la mejor acción **que aparece en los datos**, sin preguntar nunca por ítems no observados.
- **β, la temperatura de AWR.** La política π se entrena como un behavior cloning ponderado: cada acción registrada pesa `exp(β·(Q(s,a) − V(s)))`. Con β cerca de 0 todos los pesos son iguales y π copia los logs; con β grande casi todo el peso va a la mejor acción de los datos.

Antes de elegirlos tomamos una decisión previa: **usar la recompensa centrada `r = (rating − 3)/2`** en lugar del rating crudo de 1 a 5. Con la recompensa centrada barrimos τ ∈ {0,7; 0,9} y β ∈ {3; 10}, y nos quedamos con **τ = 0,9 y β = 3**.

**¿Por qué centrar la recompensa?**

La guía lo aclara: centrar no cambia qué acción es mejor, pero cambia la escala de Q, V y las ventajas, y por lo tanto el efecto de β. Lo que me ayudó a entenderlo fue hacer la cuenta. Con γ = 0, Q estima la recompensa esperada de cada acción. Si la recompensa pasa de `rating` a `(rating − 3)/2`, Q y V se transforman de la misma forma (el expectil respeta las transformaciones lineales), así que la ventaja queda dividida por 2:

```
A_centrada = A_cruda / 2   →   exp(β · A_cruda) = exp(2β · A_centrada)
```

O sea que **β = 10 con el rating crudo equivale a β = 20 con la recompensa centrada**. Los valores de β que propone la guía (3 y 10) están pensados para ventajas de orden 1. Con la recompensa centrada la ventaja tiene un desvío de alrededor de 0,38 (columna `ventaja_std` de las curvas), así que esos β quedan en escala. Con el rating crudo, el mismo β se comporta como si fuera el doble, y los pesos se truncan mucho antes.

**¿Con qué evidencia elegimos τ y β?**

Normalizado en validación, con el protocolo (grupo oculto / grupo visible). El barrido se hizo con γ = 0,9; γ se eligió después, con τ y β ya fijos:

| | β = 3 | β = 10 |
|---|---|---|
| **τ = 0,7** | 0,556 / 0,630 | 0,560 / 0,628 |
| **τ = 0,9** | 0,551 / 0,626 | 0,558 / 0,627 |

Las cuatro combinaciones dan prácticamente lo mismo: el rango completo es 0,009, menos que el intervalo de confianza por usuario. **El protocolo no las distingue**, y la consigna pide elegir con el protocolo y no con las pérdidas. Así que desempatamos con un diagnóstico que no es una pérdida: cómo quedan los pesos de AWR al final del entrenamiento (`outputs/iql/*/curvas.csv`, paso 1.400):

| τ | β | Peso medio | % truncado en 100 | Ventaja media |
|---:|---:|---:|---:|---:|
| 0,7 | 10 | 10,20 | **4,6 %** | −0,13 |
| 0,9 | 10 | 2,90 | 0,6 % | −0,31 |
| 0,7 | 3 | 1,23 | 0 % | −0,13 |
| **0,9** | **3** | **0,71** | **0 %** | −0,31 |

Con τ = 0,7 y β = 10, el 4,6 % de los ejemplos queda truncado: unos pocos ejemplos con ventaja alta dominan el gradiente de π, que es lo que la guía pide evitar. τ = 0,9 y β = 3 es la combinación sin ningún truncamiento.

**¿Por qué cambia tanto el peso medio con τ?**

Me costó verlo, y me parece lo más interesante de la tabla. Con τ = 0,9, `V(s)` se acerca a las mejores acciones del estado, así que la mayoría de las acciones registradas queda **por debajo** de V: la ventaja media pasa de −0,13 a −0,31. Eso achica todos los pesos y hace que π se concentre en las pocas acciones que superan a V. τ y β no son independientes: τ decide contra qué se compara cada acción, y β cuánto se premia superarla.

**¿Qué me queda sin resolver?**

Reconozco que la elección es bastante arbitraria: el desempate por truncamiento es razonable, pero el protocolo dice que las cuatro son equivalentes. Tampoco exploramos β > 10 ni τ > 0,9, que es justamente donde el modelo se vuelve menos conservador y donde las diferencias podrían aparecer. Lo dejamos declarado como límite en el reporte.

---

## 2. Resultado de evaluación: la política π contra el máximo de Q

**¿Qué medí?**

Un modelo IQL entrenado permite recomendar de dos formas, y la consigna pide comparar las dos:

- **π:** ordenar los ítems por las logits de la política extraída con AWR. Es lo que propone IQL.
- **máximo de Q:** ordenar por `Q(s, a)` sobre todos los ítems disponibles. Es justamente el máximo que IQL evita al entrenar, aplicado recién al recomendar.

Normalizado en test, con warm-up 0, para los dos tipos de logs:

| Logs | Condición | IQL π | IQL máx Q |
|---|---|---:|---:|
| `random` (3 semillas) | grupo visible | 0,708 | **0,725** |
| `random` (3 semillas) | grupo oculto | **0,669** | 0,644 |
| `mixto` (2 semillas) | grupo visible | **0,734** | 0,723 |
| `mixto` (2 semillas) | grupo oculto | **0,644** | **0,461** |

Para la última fila separé las semillas, recalculando desde `outputs/test/iql_mixto_*/sesiones.csv.gz`:

| Semilla | IQL π, oculto | IQL máx Q, oculto |
|---:|---:|---:|
| 0 | 0,646 | 0,593 |
| 1 | 0,642 | **0,330** |

**¿Qué veo?**

- **Con logs uniformes y grupo visible, el máximo de Q gana** (0,725 contra 0,708), y la diferencia supera la dispersión entre semillas (0,001 y 0,003). Con un registro al azar, cada ítem aparece muchas veces en cada grupo: Q está bien estimada en todo el catálogo, así que tomar el máximo casi no tiene riesgo. π con β = 3, en cambio, sigue siendo una imitación ponderada y no se concentra del todo en la mejor acción.
- **Con grupo oculto el orden se invierte** (0,644 contra 0,669). El cold-start es el estado menos representado en los datos: el grupo aparece como "desconocido" en sólo el 30 % de los episodios de entrenamiento. Ahí Q tiene más error de estimación, y el máximo elige precisamente los ítems cuyo error es optimista.
- **Con logs `mixto` y grupo oculto, el máximo de Q se derrumba** a 0,461 de media, y lo que más me llamó la atención es que **depende de la semilla**: 0,593 con una y 0,330 con la otra. π, con los mismos modelos, da 0,646 y 0,642. Es la única celda de todo el TP donde reentrenar cambia el resultado de forma grosera.

**¿Cómo lo interpreto?**

Es el **error de extrapolación** que vimos en clase como el problema central del RL offline basado en valores. El sistema anterior que generó los logs `mixto` conoce el grupo y muestra sobre todo los ítems que ese grupo valora bien. Entonces hay muchos pares (estado, ítem) que casi no aparecen en los datos, sobre todo en los estados de cold-start. Q no tiene con qué estimarlos y les asigna valores que dependen más de la inicialización que de los datos. Si alguno de esos errores es optimista, el máximo lo elige. Por eso el resultado cambia con la semilla: lo que varía es qué ítems quedaron sobreestimados.

π no tiene ese problema por construcción: se entrena sólo con acciones registradas, así que se queda dentro del soporte de los datos. Ese es el sentido del diseño de IQL: aprender V por expectil sobre las acciones registradas y extraer π con AWR, sin evaluar nunca Q en acciones que no están en los datos.

**¿Qué conclusión saco?**

El máximo de Q no es "mejor" o "peor" que π: depende de cuánto cubren los datos el estado en el que se recomienda. Con logs uniformes y un estado frecuente, tomar el máximo rinde un poco más. Con logs sesgados y un estado poco cubierto, es inestable y puede ser mucho peor que la política. Si tuviera que poner uno de los dos en producción usaría **π**: pierde 0,017 en el mejor caso del máximo de Q, pero nunca se rompe, y en un recomendador real los logs siempre vienen de un sistema anterior que elegía, como en `mixto`, y no del azar.

**Limitaciones de esta medición**

- El experimento con logs `mixto` tiene **2 semillas en lugar de 3**, así que con la dispersión de 0,186 no puedo decir cuál es el valor "típico" del máximo de Q en cold-start; sólo que es inestable.
- La explicación por extrapolación encaja con los números, pero no la testeamos de forma aislada. Una forma de hacerlo sería contar cuántas veces aparece cada ítem en estados de cold-start en los logs `mixto` y ver si los ítems que elige el máximo de Q son los menos representados.
