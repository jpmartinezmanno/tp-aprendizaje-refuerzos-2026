# Explicación individual

**Autor:** Martinez, Juan Pablo — Grupo 2, TP único, Aprendizaje por Refuerzos, DiploDatos 2026.

La consigna pide centrarse en una decisión de modelado y un resultado de evaluación.

---

## 1. Decisión de modelado: usar γ = 0 en IQL

**¿Qué decidí?**

IQL necesita un factor de descuento γ para el objetivo de diferencias temporales: `Q(s,a) ← r + γ·(1 − terminal)·V(s')`. Probé γ = 0,9 y γ = 0, y me quedé con **γ = 0** para los modelos finales.

**¿Con qué evidencia?**

Entrené las dos variantes con el resto de la configuración fija (τ = 0,9, β = 3, misma semilla, mismos 1.400 pasos) y las comparé con el protocolo sobre usuarios de validación. Retorno normalizado (grupo oculto / grupo visible):

| | política π | máximo de Q |
|---|---|---|
| γ = 0 | 0,553 / 0,634 | 0,573 / 0,641 |
| γ = 0,9 | 0,551 / 0,629 | 0,568 / 0,631 |

γ = 0 queda igual o un poco mejor en las cuatro celdas. Las diferencias son de entre 0,002 y 0,010, o sea del orden del intervalo de confianza por usuario, así que por sí solas no alcanzan para decidir nada. Lo que hacen es confirmar que no se pierde nada al simplificar.

**¿Por qué lo decidí así?**

El argumento que me convenció no está en esa tabla sino en cómo está construido el generador de datos. El rating que un usuario le da a un ítem depende sólo de su grupo y del ítem: no hay cansancio, no hay efecto de novedad, no hay nada que dependa del orden en que se muestran las cosas. Lo verifiqué en la exploración (sección 1.2 del reporte): el rating medio por tramo de posición en la trayectoria es 3,226 / 3,215 / 3,216 / 3,217 / 3,209 para los tramos 0-10, 10-25, 25-50, 50-100 y 100-200. Es plano.

Si mostrar un ítem no cambia el valor de los que vienen después, entonces no hay valor futuro que propagar hacia atrás, que es exactamente lo que hace γ > 0. Con γ = 0, `Q(s,a)` pasa a estimar sólo la recompensa inmediata y el problema queda como un **bandit contextual**: elegir la mejor acción dado el estado, sin mirar el futuro. Me parece que eso es bastante parecido a lo que el problema realmente es.

**¿Qué me queda sin resolver?**

Hay un efecto de orden que sí existe: cada ítem mostrado sale del catálogo disponible. En principio eso podría generar valor futuro, porque gastar temprano el mejor ítem te deja sin él más adelante. Me parece que no importa acá porque el retorno que se evalúa es la suma sin descontar, así que lo que determina el total es *qué* 20 ítems se eligen y no en qué orden. Lo manejo enmascarando los ítems ya mostrados, no con γ.

También reconozco una consecuencia incómoda: con γ = 0 buena parte de la maquinaria de IQL queda sin usar. Desaparece el bootstrapping y `V(s)` pasa a ser simplemente el expectil de `Q(s,·)` sobre las acciones registradas en ese estado. Lo que sigue aportando IQL es la extracción de la política por ventaja, que es lo que evita elegir acciones con Q mal estimada. Sospecho que un bandit contextual con el mismo codificador daría un resultado parecido, pero no llegué a probarlo y no puedo afirmarlo.

---

## 2. Resultado de evaluación: el return conditioning satura en el borde del soporte

**¿Qué medí?**

Al Decision Transformer se le pide un retorno objetivo y genera la sesión condicionado a ese número. Tomé el modelo entrenado con los logs originales (semilla 0) y barrí el retorno pedido sobre los usuarios de test, con warm-up 0 y grupo visible, desde el percentil 10 del soporte de entrenamiento hasta dos valores por encima del máximo observado, que es 97.

| Retorno pedido | 46 | 57 | 65 | 73 | 81 | 89 | 95 | 103 | 110 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Retorno obtenido | 48,6 | 57,7 | 65,0 | 72,8 | 80,0 | 85,9 | 87,9 | 88,2 | 88,2 |
| Normalizado | −0,570 | −0,326 | −0,108 | 0,138 | 0,377 | 0,582 | 0,670 | 0,686 | 0,686 |

![Return conditioning](outputs/figuras/return_conditioning.png)

**¿Qué veo?**

- **Hasta alrededor de 73**, el retorno obtenido sigue a la diagonal: le pido 65 y me da 65,0. Ese tramo incluye valores con normalizado negativo, es decir que el modelo recomienda *peor que el azar* cuando se lo pido. Me parece la mejor evidencia de que el condicionamiento por retorno efectivamente hace algo: si el número que le paso no influyera, la curva sería plana desde el principio.
- **Entre 81 y 95**, el obtenido se despega de la diagonal: pido 95 y obtengo 87,9. Entiendo que ahí el modelo ya está dando lo mejor que sabe, y la brecha es lo que no alcanza a cumplir.
- **Arriba de 97**, la curva es plana. Pedir 103 o 110 da prácticamente lo mismo que pedir 95: 0,686 contra 0,670, una diferencia de 0,016. El modelo nunca vio esos valores durante el entrenamiento, así que extrapolar no le agrega nada. Tampoco lo rompe, que era la otra posibilidad que esperaba.

**¿Qué conclusión saco?**

El retorno pedido es una condición de entrada, no una garantía: el techo de lo que el modelo puede conseguir está fijado por lo que aprendió, y no se mueve pidiéndole más. Por eso en validación elegí R̂ = 95 para la tabla final y no 110. Entre valores indistinguibles preferí el que está dentro del soporte de entrenamiento, que es donde el modelo tiene datos; en validación la diferencia entre 95, 100 y 105 era de milésimas (0,547 / 0,553 / 0,554).

**¿Qué me llamó más la atención?**

Las curvas son muy distintas según el grupo del usuario (panel derecho de la figura). El grupo 7, que valora bajo (media 2,12), ya tiene normalizado positivo con el retorno más chico que probé: 0,072 pidiendo 46, y satura temprano en 0,58. Los grupos 0 y 4, que valoran alto (3,78 y 4,16), se quedan en terreno negativo hasta pedir 81 y 89 respectivamente, y recién después terminan arriba de todos (0,78 y 0,74).

Creo que es porque el retorno pedido es un número absoluto y no está normalizado por usuario: un retorno de 65 es excelente para alguien del grupo 7 y mediocre para alguien del grupo 4. El modelo aprendió esa diferencia —de hecho la usa, porque las curvas por grupo están corridas en el sentido correcto— pero el valor que yo le paso no se adapta. Se me ocurre que condicionar por un retorno **relativo**, por ejemplo la fracción del máximo alcanzable para ese usuario, achicaría esa dispersión. No llegué a probarlo y es lo que más ganas me quedaron de explorar.

**Una limitación de esta medición**

El barrido está hecho con una sola semilla de entrenamiento (la 0) y una sola semilla de evaluación. La dispersión entre semillas del DT en la tabla principal es de 0,006 a 0,010, así que diferencias de ese orden dentro de esta curva —como la que hay entre pedir 95 y pedir 110— no las puedo distinguir del ruido de reentrenamiento. Lo que sí es robusto es la forma general: el tramo negativo, el despegue de la diagonal y la meseta.
