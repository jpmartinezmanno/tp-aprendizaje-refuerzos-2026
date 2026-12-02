# Decision Transformer e IQL para recomendaciones

**Grupo 2** — TP único, Aprendizaje por Refuerzos, DiploDatos 2026. Dataset: **Netflix** (752 ítems, 8 grupos).
Integrantes: Bobone, Nicolás · Martinez, Juan Pablo · Solis, Joaquín.
Código en `tp_rl/`, resultados crudos en `outputs/`, instrucciones en `README.md`.

---

## 1. Los datos y la formulación del problema

**El conjunto de datos.** 16.000 usuarios de train (1.615.959 interacciones) y 1.600 de test, en 8 grupos. Cada usuario de train tiene entre 25 y 200 ítems valorados de 1 a 5, en el orden registrado; cada usuario de test tiene la valoración de los 752 ítems. Usamos la partición oficial por usuario (`split_by_user`, semilla 0): 14.400 para ajustar y 1.600 para validación.

Los grupos tienen gustos distintos pero no opuestos: la correlación entre sus ratings medios por ítem va de 0,33 a 0,81 (media 0,58). También difieren en nivel: el rating medio del grupo 7 es **2,12** y el del grupo 4 es **4,16**. Entendemos que por eso la métrica se normaliza por usuario.

**Cómo se registraron los datos.** En RL offline la política que generó los logs determina qué se puede aprender de ellos, así que lo verificamos antes de modelar:

| Chequeo | Resultado | Qué indica |
|---|---|---|
| Rating medio por tramo de posición (0-10, 10-25, 25-50, 50-100, 100-200) | 3,226 / 3,215 / 3,216 / 3,217 / 3,209 | No mejora con el tiempo: quien eligió qué mostrar no estaba aprendiendo |
| corr(rating medio del ítem, veces que aparece) | **−0,042** | Que un ítem aparezca mucho no dice nada sobre su calidad |

Los dos son consistentes con un registro uniforme. Si qué ítems aparecen es independiente de cuánto los valora el usuario, la información sobre qué ítem es bueno está en los ratings y no en las frecuencias. Eso explicaría por qué `popularity` rinde peor que el azar (−0,058), y nos hizo sospechar desde el principio que al DT le iba a costar.

**El MDP.**

| Elemento | En este TP |
|---|---|
| Estado `s_t` | Lo observado hasta t: grupo (o token "desconocido"), ítems mostrados, ratings revelados y número de paso |
| Acción `a_t` | El ítem que se muestra, entre los que todavía no se mostraron |
| Recompensa `r_t` | El rating que el usuario le da a `a_t`, revelado recién después de mostrarlo |
| Transición | Se agrega `(a_t, r_t)` al historial |
| Horizonte | 20 pasos; el último es terminal |
| Descuento γ | Hiperparámetro de IQL; el retorno que se evalúa es la suma sin descontar |

Un punto que nos costó: **el estado no es el usuario**, porque el usuario no es observable. Es lo que la política sabe de él. Con grupo oculto y warm-up 0 el estado inicial está vacío.

**Episodios y retorno pendiente.** `make_episodes(usuarios, 20)` corta cada trayectoria en tramos consecutivos de 20 pasos: quedan **73.827 episodios de train** y 8.275 de validación. R̂ se calcula dentro de cada episodio y no sobre la trayectoria completa, para que su escala coincida con la de una sesión evaluada; verificamos con un assert la identidad `R̂_{t+1} = R̂_t − r_t`. Retorno por episodio: mín 26, p10 46, p25 57, **p50 65**, p75 73, p90 81, p99 89, **máx 97**, media 64,3. Estos percentiles son los que después le pedimos al DT.

![Exploración](outputs/figuras/exploracion.png)

---

## 2. El protocolo de evaluación

Usamos `protocolo/` tal cual. Antes de empezar corrimos `pytest protocolo/tests` (19 tests pasan) y las líneas base, que reproducen la tabla de referencia de `PROTOCOLO.md` (`item_mean` 0,689; `group_mean` 0,742/0,689; `group_posterior` 0,742/0,707; `popularity` −0,058).

Métrica principal: retorno normalizado entre política aleatoria y oráculo; secundarias, hit rate y NDCG@10 del primer paso. El protocolo sortea los ítems del warm-up y los desempates; con warm-up 0 y puntajes continuos no debería haber empates, y lo chequeamos antes de asumirlo (40 de 40 usuarios dieron el mismo retorno con 3 semillas), así que evaluamos con **1 semilla sin warm-up y 3 con warm-up**. Todos los hiperparámetros se eligieron con el protocolo sobre validación; test se corrió una sola vez al final. No comparamos validación con test, porque el catálogo de validación está restringido a los ítems que cada usuario valoró.

---

## 3. Decision Transformer

**Diseño.** Secuencia de 3T tokens intercalados `R̂_0, s_0, a_0, R̂_1, s_1, a_1, …` con máscara causal, prediciendo `a_t` desde la salida del token `s_t`, que vio `R̂_≤t`, `s_≤t` y `a_<t` pero no `a_t`.

- **`s_t`** = embedding del grupo (o del token "desconocido") + embedding del rating del paso anterior. `r_t` no entra en `s_t`: se revela después de mostrar `a_t`.
- **Token de R̂**: capa lineal sobre `R̂_t / 100` y `R̂_t / (pasos restantes) / 5`, que es el rating medio que falta conseguir. Al principio usamos sólo R̂ cruda, como sugiere la guía, y el modelo no aprendía nada útil. Agregamos la segunda pensando que así no tiene que reconstruirla combinando el token de R̂ con el embedding del paso; no sabemos si es la única explicación del cambio, pero mejoró bastante.
- A los tres tokens del paso les sumamos un embedding de `t` y uno de tipo; la salida comparte pesos con el embedding de ítems.
- **Ítems ya mostrados**: logits enmascaradas con −∞ al entrenar y al recomendar.
- **Grupo oculto** en el 30 % de los episodios de train, para que el modelo haya visto ese caso antes del cold-start.

**Test de no fuga.** Cambiar `a_t`, `R̂_{>t}` y `s_{>t}` no cambia las logits del paso t (`torch.allclose`, atol 1e-5). Corre antes y después de cada entrenamiento y pasa siempre.

**Entrenamiento.** d_model 96, 2 capas, 4 cabezas, dropout 0,1 (**0,30 M parámetros**). AdamW, lr 2e-3 con OneCycle, clip 1,0, batch 256, **1.400 pasos** (≈ 4,9 épocas), 3 semillas.

**Cómo leer la pérdida.** La cross-entropy uniforme es log(752) = **6,623** y el DT llega a **6,589**: baja 0,034 nats. Al principio lo tomamos como un error de implementación. Esa pérdida mide qué tan bien el modelo **imita los logs**, no qué tan bien recomienda, y con registro uniforme el próximo ítem es casi impredecible. Lo que nos convenció fue el experimento de la sección 7: con los logs `mixto` la misma arquitectura llega a **6,136**.

**Qué aprendió.** Correlación entre las logits del primer paso y las medias reales por grupo (`mu_netflix8.csv`, usado sólo para analizar, nunca para construir políticas):

| Retorno pedido | grupo 0 | grupo 4 | grupo 7 |
|---:|---:|---:|---:|
| 40 | −0,85 | −0,70 | −0,57 |
| 64 (media de train) | −0,76 | −0,66 | +0,75 |
| 95 | **+0,81** | +0,32 | +0,74 |

Pedirle poco ordena los ítems al revés; pedirle mucho los ordena bien. Nos sirvió como diagnóstico: en una primera versión la correlación era 0,02 y el normalizado daba 0, y así vimos que el modelo estaba subentrenado y le faltaba la feature de R̂ por paso restante. Con la pérdida sola no lo habríamos notado, porque bajaba igual.

**Elección del retorno pedido (en validación).**

| Retorno pedido | 46 | 57 | 65 | 73 | 81 | 89 | 95 | 100 | 105 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Normalizado (visible) | −0,50 | −0,28 | −0,07 | 0,15 | 0,35 | 0,51 | 0,547 | 0,553 | 0,554 |

La curva se aplana a partir de 95. Elegimos **R̂ = 95**: es el valor más alto dentro del soporte de train (máximo 97) y más allá la diferencia es de milésimas. Con logs `mixto` el mismo barrido dio 98.

---

## 4. IQL

**Diseño.**

- **Codificador del estado**: GRU causal sobre los pares (ítem mostrado, rating revelado), con el embedding del grupo como estado inicial y el embedding del paso sumado a la salida (d = 128). Devuelve T + 1 estados, porque el objetivo del paso t necesita `V(s_{t+1})`.
- **Tres codificadores separados**, uno por red (Q, V, π), más una copia de Q como red objetivo. Es más caro que compartir uno, pero no teníamos criterio para decidir qué pérdida debía entrenar un codificador compartido. **0,79 M parámetros** entrenables.
- **Recompensa centrada**: `r = (rating − 3) / 2`. No cambia qué acción es mejor, pero deja las ventajas en una escala donde los β de la guía tienen sentido; con rating crudo, β = 10 truncaba casi todos los pesos.
- **Último paso terminal** (objetivo TD sólo `r`), **red objetivo** con Polyak λ = 0,005, **pesos de AWR** sin gradiente y truncados en 100. Los ítems ya mostrados se enmascaran en π y al tomar el máximo de Q.

Las pérdidas: `L_V = E[|τ − 1(u<0)|·u²]` con `u = Q̄(s,a) − V(s)`; `L_Q = MSE(Q(s,a), r + γ·(1−terminal)·V(s'))` con V sin gradiente; `L_π = E[min(exp(β·u), 100)·(−log π(a|s))]`.

**Barrido de τ y β** (γ = 0,9; normalizado en validación, oculto / visible):

| | β = 3 | β = 10 |
|---|---|---|
| **τ = 0,7** | 0,556 / 0,630 | 0,560 / 0,628 |
| **τ = 0,9** | 0,551 / 0,626 | 0,558 / 0,627 |

Las cuatro dan prácticamente lo mismo: el rango completo es 0,009, menos que el IC por usuario. Como el protocolo no las distingue, desempatamos con los pesos de AWR: con τ = 0,7 y β = 10 el peso medio es 10,2 y el **4,6 % queda truncado**; con τ = 0,9 y β = 3 es 0,69 y no se trunca nada. Elegimos **τ = 0,9, β = 3**, aunque reconocemos que la elección es bastante arbitraria.

**γ = 0 contra γ = 0,9** (τ = 0,9, β = 3; oculto / visible):

| | π | máximo de Q |
|---|---|---|
| γ = 0 | 0,553 / 0,634 | 0,573 / 0,641 |
| γ = 0,9 | 0,551 / 0,629 | 0,568 / 0,631 |

γ = 0 da igual o un poco mejor. La diferencia es chica y no la tomamos como evidencia fuerte por sí sola, pero coincide con lo que esperábamos mirando el generador: el rating depende sólo del grupo y del ítem, y no hay cansancio, novedad ni efectos de orden. Mostrar un ítem no cambia el valor de los siguientes, salvo porque lo saca del catálogo. Con γ = 0 el problema queda como un **bandit contextual**, que es bastante parecido a lo que es. Usamos **γ = 0** en los modelos finales.

No usamos las pérdidas para elegir nada: `L_V` de hecho sube durante el entrenamiento, de 0,013 a 0,032, mientras la política mejora, cosa que la guía ya avisa. El peso medio de AWR se estabiliza en 0,70 sin truncamiento.

![Curvas de entrenamiento](outputs/figuras/curvas.png)

---

## 5. Resultados en test

Retorno normalizado, media sobre 3 semillas de entrenamiento, n = 1.600. El IC 95 % por usuario va de 0,004 a 0,009 según la fila, y es 0,005 en los tres modelos.

| Política | Visible | Oculto | Warm-up 5, visible | Warm-up 5, oculto |
|---|---:|---:|---:|---:|
| `random` | −0,001 | −0,001 | 0,003 | 0,003 |
| `popularity` | −0,058 | −0,058 | −0,117 | −0,117 |
| `item_mean` | 0,689 | 0,689 | 0,705 | 0,705 |
| `group_mean` | **0,742** | 0,689 | **0,749** | 0,705 |
| `group_posterior` | **0,742** | **0,707** | **0,749** | **0,729** |
| DT (R̂ = 95) | 0,665 | 0,646 | 0,684 | 0,672 |
| IQL π | 0,708 | 0,669 | 0,715 | 0,680 |
| IQL máx Q | 0,725 | 0,644 | 0,732 | 0,669 |

Dispersión entre semillas de entrenamiento: DT 0,006-0,010; IQL π 0,002-0,006; IQL máx Q 0,001-0,004. Es más chica que las diferencias entre políticas, salvo en el caso de la sección 7.

- **IQL π queda arriba de `item_mean`** con grupo visible, 0,708 contra 0,689. La diferencia, 0,019, supera la dispersión entre semillas (0,003) y el IC por usuario (0,005), así que la tomamos como real, aunque es chica.
- **Ninguno supera a `group_mean` ni a `group_posterior`** (0,742). `group_mean` promedia directamente los ratings por grupo e ítem sobre 1,6 millones de interacciones, mientras que nuestros modelos tienen que llegar a algo parecido por un camino indirecto y con poco entrenamiento. No podemos distinguir cuánto de la diferencia es del método y cuánto del presupuesto.
- **El DT queda abajo de `item_mean`**, que es lo que esperábamos: con registro uniforme, lo que distingue una trayectoria de retorno alto es sobre todo qué ítems cayeron por azar.
- **Warm-up 5 mejora a todas las políticas**, incluso a `item_mean`, que ni mira el historial. Nos hace pensar que no es adaptación, sino que la sesión controlada es más corta y la referencia del oráculo cambia.
- En **hit rate y NDCG@10** el orden es el mismo: `group_posterior` 0,918 / 0,936; IQL máx Q 0,912 / 0,924; DT 0,877 / 0,903.
- **π contra máximo de Q**: el máximo es mejor con grupo visible (0,725 contra 0,708) y peor con grupo oculto (0,644 contra 0,669). Con registro uniforme el soporte es ancho y tomar el máximo casi no castiga; el cold-start es el estado que menos aparece en los episodios, y ahí Q parece extrapolar mal. En la sección 7 el efecto se ve mucho más marcado.

---

## 6. Return conditioning

DT con los logs originales, semilla 0, test, warm-up 0. Variamos el retorno pedido entre p10 y p99 del soporte de train, más dos valores por encima del máximo (97).

| Retorno pedido | 46 | 57 | 65 | 73 | 81 | 89 | 95 | 103 | 110 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Obtenido (visible) | 48,6 | 57,7 | 65,0 | 72,8 | 80,0 | 85,9 | 87,9 | 88,2 | 88,2 |
| Normalizado (visible) | −0,570 | −0,326 | −0,108 | 0,138 | 0,377 | 0,582 | 0,670 | 0,686 | 0,686 |
| Normalizado (oculto) | −0,489 | −0,294 | −0,093 | 0,131 | 0,362 | 0,559 | 0,649 | 0,666 | 0,665 |

![Return conditioning](outputs/figuras/return_conditioning.png)

Se distinguen tres zonas. **Hasta ~73** el obtenido sigue a la diagonal: pedirle un retorno mediocre y conseguirlo es fácil, porque le alcanza con elegir mal a propósito, y que haya un tramo con normalizado negativo nos sirvió como evidencia de que el condicionamiento hace algo. **Entre 81 y 95** se despega y crece cada vez menos: pedir 95 devuelve 87,9, y entendemos que ahí ya está dando lo mejor que sabe. **Arriba de 97**, el máximo de train, la curva es plana: 103 y 110 dan prácticamente lo mismo que 95 (0,686 contra 0,670). El modelo nunca vio esos valores, así que extrapolar no le agrega nada, aunque tampoco lo rompe. El retorno pedido es una condición de entrada y no una garantía.

**Por grupo las curvas son muy distintas** (panel derecho). El grupo 7, que valora bajo (media 2,12), ya está en positivo con el retorno más chico que probamos (0,072 pidiendo 46) y satura temprano en 0,58; los grupos 0 y 4, que valoran alto (3,78 y 4,16), siguen en negativo hasta pedir 81 y 89, y después terminan arriba de todos (0,78 y 0,74). Creemos que es porque el retorno pedido es un número absoluto: 65 es excelente para un usuario del grupo 7 y mediocre para uno del grupo 4. Se nos ocurre que condicionar por un retorno **relativo** al usuario achicaría esa dispersión, pero no llegamos a probarlo.

Visible y oculto dan curvas casi iguales, lo que nos da la impresión de que el DT usa poco el token de grupo y de que la información le llega sobre todo por R̂, que ya funciona como proxy del nivel del usuario.

---

## 7. Calidad de los logs

`protocolo/logs.py` regenera los episodios con un "sistema anterior" que conoce el grupo, muestrea con softmax(media del ítem en el grupo / τ) y explora con probabilidad ε. Chequeamos que el preset `mixto` reproduce la referencia: retorno medio por episodio **74,6**, contra 64,3 de los logs originales. Reentrenamos los dos modelos sin cambiar nada más y reajustamos las líneas base con los mismos logs.

| Política | `random`, visible | `mixto`, visible | `random`, oculto | `mixto`, oculto |
|---|---:|---:|---:|---:|
| `popularity` | −0,058 | **0,688** | −0,058 | **0,688** |
| `item_mean` | 0,689 | 0,672 | 0,689 | 0,672 |
| `group_mean` | 0,742 | 0,741 | 0,689 | 0,672 |
| `group_posterior` | 0,742 | 0,741 | 0,707 | 0,705 |
| Sistema anterior (ε = 0) | — | 0,592 | — | 0,543 |
| DT | 0,665 | **0,728** | 0,646 | 0,667 |
| IQL π | 0,708 | **0,734** | 0,669 | 0,644 |
| IQL máx Q | 0,725 | 0,723 | 0,644 | **0,461** |

(2 semillas de entrenamiento para los modelos con `mixto`.)

- **El DT es el que más gana** (0,665 → 0,728): con `mixto` hay un sistema que decidía qué mostrar, así que buena parte de lo que imita ya es una política razonable.
- **Los dos modelos quedan por encima del sistema que generó sus datos** (0,728 y 0,734 contra 0,592). `mixto` mezcla sesiones de distinta calidad (ε ∈ {0; 0,25; 0,5; 1}) y los ratings son reales: el DT, condicionado a un retorno alto, imita el subconjunto bueno, y IQL refuerza vía la ventaja las acciones mejores que el promedio en cada estado. Los dos separan sesiones buenas de malas, cosa que la política de comportamiento promedio no hace.
- **`popularity` es la que más salta** (−0,058 → 0,688), suponemos que porque hereda lo que sabía el sistema anterior: con logs uniformes la frecuencia es ruido, y con logs sesgados es el ranking del recomendador que estaba en producción. Buen recordatorio de que una línea base no mide sólo el algoritmo, sino también los datos con los que se la ajusta.
- **`item_mean` empeora** (0,689 → 0,672), lo que atribuimos a **sesgo de selección**: cada ítem se mostró sobre todo a los grupos que lo valoran bien, así que su media observada sobreestima lo que valdría para un usuario cualquiera. `group_mean` casi no se mueve con grupo visible (0,742 → 0,741), que es lo esperable si condicionar por grupo corrige ese sesgo.
- **El cold-start es donde los logs sesgados hacen daño.** IQL π baja de 0,669 a 0,644 y **IQL máx Q cae a 0,461, con una dispersión entre semillas de 0,186**: la única celda del trabajo donde reentrenar cambia el resultado de forma grosera, así que la tomamos con pinzas. Una corrida independiente del pipeline en otra máquina (ver `BITACORA.md`) reprodujo el derrumbe y la inestabilidad entre semillas, pero con otra magnitud: 0,565 en vez de 0,461. **El número puntual no es confiable; la dirección sí.** Nuestra lectura es que es el error de extrapolación de la guía: con logs concentrados muchos pares (estado de cold-start, ítem) casi no aparecen, Q los estima mal y el máximo elige justamente los errores optimistas, mientras que π se queda dentro del soporte por construcción. Si es así, sería un argumento a favor de extraer la política con AWR en vez de usar el máximo de Q, algo que con logs uniformes no se notaba.

---

## 8. DT contra IQL

Los dos necesitan cosas distintas de los datos: el DT, que las trayectorias de retorno alto se distingan de las de retorno bajo; IQL, que haya variedad de acciones en estados parecidos. Por eso con logs uniformes a IQL le va mejor (0,708 contra 0,665) y con los logs del sistema anterior el DT es el que más mejora (0,728), quedando a la par (0,734). Cada uno mostró su punto débil: en el DT, que el retorno pedido es absoluto y no se adapta al nivel del usuario; en IQL, que el máximo de Q se rompe en cold-start con logs sesgados. En costo de implementación no hay comparación: una red y un `cross_entropy` contra cuatro redes, tres pérdidas acopladas y tres hiperparámetros.

Lo que nos llevamos es que cuál conviene depende bastante de quién generó los logs, y que en los dos casos las líneas base siguen siendo competitivas: `group_posterior` queda primera o empatada primera en todas las condiciones que medimos, con los dos tipos de logs, y es la única que no se degrada en cold-start con logs sesgados.

---

## 9. Límites y preguntas abiertas

1. **Entrenamiento corto**: 1.400 pasos (≈ 4,9 épocas) por modelo, en CPU, con modelos chicos (DT de 0,30 M parámetros, IQL de 0,79 M). La cross-entropy de validación del DT todavía bajaba cuando cortamos, así que sus resultados son una cota inferior.
2. **2 semillas en lugar de 3** en el experimento de calidad de logs, y **1 semilla de evaluación sin warm-up**, con la verificación de la sección 2 como justificación. Las 3 semillas de entrenamiento sí están en la tabla principal.
3. El **barrido de IQL no cubrió β > 10 ni τ > 0,9**, y no probamos un codificador compartido entre Q, V y π ni el condicionamiento por retorno relativo.
4. Varias explicaciones nuestras —el sesgo de selección en `item_mean`, la extrapolación de Q en cold-start— encajan con los números pero no las testeamos de forma aislada.

Nos quedamos con tres preguntas: ¿cuánto de la distancia con `group_mean` desaparecería entrenando diez veces más?; ¿un retorno pedido relativo al usuario achicaría la dispersión entre grupos, o sólo movería el problema?; ¿la caída de IQL máx Q en cold-start se arregla con más datos de ese estado, o es intrínseca a tomar el máximo?

---

## 10. Reproducción

Los comandos, los tiempos de cómputo y los hiperparámetros completos están en el `README.md`. Cada corrida guarda su `config.json` con los hiperparámetros y la semilla, sus curvas en `curvas.csv` y su checkpoint en `modelo.pt`; las evaluaciones guardan una fila por sesión, así que las tablas y figuras se rearman con `python -m tp_rl.tablas` sin volver a entrenar ni evaluar nada.
