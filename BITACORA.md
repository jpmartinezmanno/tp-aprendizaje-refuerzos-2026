# Bitácora de decisiones y contribuciones

**Grupo 2** — TP único, Aprendizaje por Refuerzos, DiploDatos 2026. Dataset Netflix.

## Integrantes y reparto

| Integrante | Aporte |
|---|---|
| Bobone, Nicolás | Revisión del reporte; verificación de los resultados de IQL recalculándolos desde los CSV de sesiones (π contra máximo de Q por semilla con logs `mixto`, y los pesos de AWR del barrido de τ y β) |
| Martinez, Juan Pablo | Exploración y formulación del MDP, implementación y entrenamiento de DT e IQL, barridos en validación, evaluación en test, experimentos de return conditioning y calidad de los logs, reporte |
| Solis, Joaquín | Corrida completa e independiente del pipeline en otra máquina, en `outputs_corrida/`, sin tocar `outputs/`; verificación del protocolo y de las líneas base |

## Uso de IA

Sí, usamos Claude durante todo el trabajo: para escribir y depurar el código de los dos modelos, para resolver errores cuando algo no andaba y para ordenar la redacción del reporte. El criterio fue el mismo de los TPs anteriores: nada entra al reporte sin que hayamos podido comprobarlo contra algo que no sea el asistente.

Las tres comprobaciones que hicimos antes de confiar en cualquier resultado:

- **Que el protocolo esté bien instalado.** Corrimos `pytest protocolo/tests` (19 tests pasan) y las líneas base, que reproducen la tabla de referencia de `PROTOCOLO.md` (`item_mean` 0,689; `group_mean` 0,742/0,689; `group_posterior` 0,742/0,707; `popularity` −0,058). Si esos números no daban, no tenía sentido mirar los nuestros.
- **Que el DT no tenga fuga de información.** Es el test que pide la guía: cambiamos `a_t`, el R̂ del futuro y los estados del futuro, y verificamos que las logits del paso t no se muevan. Lo dejamos corriendo automáticamente antes y después de cada entrenamiento.
- **Que los logs `mixto` sean los que dice el protocolo.** El retorno medio de un episodio de train da 74,6, igual que la referencia, contra 64,3 de los logs originales.

Lo que más nos costó entender para poder validar lo que estábamos haciendo fue por qué la pérdida del DT bajaba tan poco (0,034 nats sobre 6,623) y el modelo igual servía. Al principio lo tomamos como un error de implementación. Tuvimos que entender que esa pérdida mide qué tan bien el modelo **imita los logs**, no qué tan bien recomienda, y que con una política de registro uniforme el próximo ítem es casi impredecible. Lo que nos terminó de convencer no fue una explicación sino un experimento: con los logs `mixto` la misma arquitectura baja a 6,136, porque ahí sí hay un sistema al que imitar.

También tuvimos que mirar el modelo por dentro para darnos cuenta de que una primera versión estaba mal. La pérdida bajaba igual, así que comparamos las logits del primer paso contra las medias reales por grupo y la correlación daba 0,02: el modelo no estaba aprendiendo nada útil. Ese chequeo es el que figura en la sección 3.3 del reporte.

## Verificación independiente

Joaquín repitió el trabajo completo en otra máquina, sobre un clon del repo, escribiendo en `outputs_corrida/` para no pisar `outputs/`. Siguió la secuencia del README: exploración, 3 semillas de DT e IQL con los logs originales, 2 con los logs `mixto`, validación, test, return conditioning y tablas. Los diez entrenamientos llegaron a 1.400 pasos de una sola vez (`completado: true` en los diez `config.json`), a diferencia de la corrida original, que se hizo en tandas.

**Lo que coincide exactamente:** los 19 tests del protocolo, las líneas base (`item_mean` 0,689; `group_mean` 0,742/0,689; `group_posterior` 0,742/0,707; `popularity` −0,058), la exploración, y los modelos en casi todas las celdas: DT 0,664 contra 0,665 nuestro, IQL π 0,708, máximo de Q 0,726 contra 0,725, y con logs `mixto` 0,727 / 0,732 / 0,722 contra 0,728 / 0,734 / 0,723. La cross-entropy de validación del DT le dio 6,588 contra 6,589.

**Lo que no coincide**, y son las dos celdas menos estables del trabajo:

- **DT con grupo oculto y logs originales**: su corrida da 0,629 (semillas 0,643 / 0,636 / 0,607) contra 0,646 de la nuestra (0,649 / 0,653 / 0,636). La diferencia, 0,017, es del orden de la dispersión entre semillas de su propia corrida (0,019).
- **IQL máximo de Q con grupo oculto y logs `mixto`**: su corrida da 0,565 (semillas 0,596 / 0,534) contra 0,461 de la nuestra (0,593 / 0,330). Las dos corridas muestran el mismo fenómeno —el máximo de Q se derrumba en cold-start con logs sesgados y depende fuertemente de la semilla— pero la magnitud no se reproduce. Es la celda que el reporte ya marca como la única donde reentrenar cambia el resultado de forma grosera; la verificación independiente lo confirma y refuerza que ese número hay que leerlo como dirección y no como valor.

## Decisiones de modelado y por qué

| # | Decisión | Motivo |
|---:|---|---|
| 1 | Dataset Netflix | Es el default del repo y `PROTOCOLO.md` trae tablas de referencia en Netflix, que usamos como control |
| 2 | `s_t` = grupo + rating del paso anterior; `r_t` **no** entra en `s_t` | `r_t` se revela después de mostrar `a_t`; incluirlo sería fuga |
| 3 | Token de R̂ con dos features: `R̂/100` y `R̂/(pasos restantes)/5` | Con R̂ cruda sola, el modelo daba normalizado 0. La segunda feature es el rating medio que falta conseguir, que es lo que ordena los ítems |
| 4 | Enmascarar con −∞ los ítems ya mostrados, al entrenar y al recomendar | Nunca pueden ser el target ni una acción válida |
| 5 | Reemplazar el grupo por "desconocido" en el 30 % de los episodios de train | Si no, el modelo nunca ve ese token y no sabe qué hacer en cold-start |
| 6 | Pesos de la capa de salida compartidos con el embedding de ítems, con inicialización std 0,02 | Con la inicialización por defecto la cross-entropy arrancaba en 17 en vez de log(752) = 6,62 |
| 7 | Tres codificadores separados en IQL (Q, V, π) | No teníamos criterio para decidir qué pérdida debía entrenar un codificador compartido |
| 8 | Recompensa centrada `(rating − 3)/2` | Deja las ventajas en una escala donde β ∈ {3, 10} tiene sentido. Con rating crudo, β = 10 truncaba casi todos los pesos de AWR |
| 9 | γ = 0 en los modelos finales | Elegido en validación. El generador no tiene efectos de orden, así que no hay valor futuro que propagar |
| 10 | τ = 0,9, β = 3 | Las cuatro combinaciones del barrido dan prácticamente lo mismo (rango 0,009); elegimos la única sin truncamiento de pesos |
| 11 | Retorno pedido 95 (logs originales) y 98 (logs `mixto`) | Elegidos en validación. 95 es el valor más alto dentro del soporte de train (máx 97) y más allá la curva ya está plana |
| 12 | 1 semilla de evaluación sin warm-up, 3 con warm-up | Comprobamos que sin warm-up las semillas dan el mismo resultado; ahorra tiempo de cómputo |
| 13 | 1.400 pasos de entrenamiento por modelo | Lo que entraba en el tiempo disponible, corriendo en CPU. Queda declarado como límite en la sección 9 del reporte |
| 14 | 2 semillas en el experimento de calidad de logs | Mismo motivo. Las 3 semillas que pide la consigna están en la tabla principal |

## Qué salió mal en el camino

- **La primera versión del DT daba normalizado 0 en todas las condiciones.** No era un problema de máscaras, porque el test de no fuga pasaba. Era subentrenamiento más una representación pobre de R̂. Lo detectamos mirando la correlación de las logits con las medias por grupo, no la pérdida.
- **La cross-entropy arrancaba en 17 en vez de 6,62**, por la inicialización por defecto combinada con los pesos compartidos entre la salida y el embedding de ítems.
- **Un error en la feature de pasos restantes**: estaba calculada con el largo de la secuencia en vez del horizonte, así que al recomendar daba siempre 1 paso restante. Se arregló usando `self.horizon`.
- **Los entrenamientos se corrieron en tandas** (`--reanudar`), porque la máquina cortaba los procesos largos. Al reanudar, el generador de lotes vuelve a arrancar, así que una corrida partida en dos tandas no da exactamente el mismo modelo que la misma corrida hecha de un tirón. Los modelos evaluados en test son los efectivamente entrenados. Para la figura de curvas de IQL usamos aparte una corrida con la misma configuración hecha de un tirón (`outputs/iql/curvas_diagnostico_random_t0.9_b3_g0.csv`), porque la del modelo final tenía sólo dos puntos.
- **La semilla 2 del DT con logs originales quedó en 1.397 de 1.400 pasos**, porque la corrida se cortó por tiempo justo antes del final. Lo dejamos así: el checkpoint guardado es el de mejor validación y la diferencia son 3 pasos de 1.400. Figura como `completado: false` en su `config.json`.
- **La pérdida `L_V` de IQL sube** durante el entrenamiento, de 0,013 a 0,032. La guía avisa de esto: V incorpora valor y los objetivos de Q cambian con ella. Es la razón por la que todos los hiperparámetros se eligieron con el protocolo y no con las pérdidas.
