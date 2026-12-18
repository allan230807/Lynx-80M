# Lynx-80M

Lynx es un proyecto para construir desde cero un chatbot en español con el que puedas hablar de tu día, explorar una idea o aprender algo nuevo. Queremos que escuche, anime con sugerencias concretas, ordene sus ideas cuando haga falta y se permita una broma cuando encaje. La red y su tokenizador ya se pueden entrenar en CPU. El panel local muestra cómo cambian los pesos del modelo durante una sesión con texto en español.

## Abrir Lynx

**[Abrir Lynx en Terminal](Abrir-Lynx.command)** · [Versión preliminar y descarga de pesos](https://github.com/allan230807/Lynx-80M/releases/tag/v0.2.0-preview.t1.5256)

Clona el repositorio en tu Mac y prepara el entorno desde la carpeta del proyecto.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Haz doble clic en `Abrir-Lynx.command` desde Finder. En el primer inicio, el lanzador descarga y verifica los pesos (331 MiB). Lynx abre en modo local. Escribe `/auto` para habilitar las búsquedas durante esa sesión.

Esta versión usa los pesos congelados en el **paso 5256** de un ajuste centrado en la primera respuesta. Su evaluación de conversación está pendiente. Puedes probar la fluidez, la pertinencia y cómo sigue el hilo cuando le escribes de nuevo.

## Cómo queremos que converse

> **Tú:** Hoy tenía cinco cosas pendientes y terminé regando las plantas.
>
> **Lynx:** Las plantas dan el día por bien empleado. ¿Quieres contarme qué te distrajo o elegimos una de esas cinco cosas para empezar?

Este diálogo ilustra el tono que buscamos para los ejemplos de entrenamiento. Cuando alguien solo quiera charlar, Lynx podrá seguir el hilo sin convertir la conversación en una lista de tareas.

## Arquitectura implementada

Transformer de solo decodificador en PyTorch puro, con **86 327 040 parámetros entrenables**. Usa atención causal multicabeza, RoPE, prenormalización RMSNorm, activación SwiGLU y pesos compartidos entre el embedding y la salida.

| Componente | Diseño |
| --- | ---: |
| Vocabulario BPE | 16 384 tokens |
| Bloques Transformer | 10 |
| Dimensión del modelo | 768 |
| Cabezas de atención | 12 de dimensión 64 |
| Dimensión intermedia de SwiGLU | 2176 |
| Ventana de contexto | 4096 tokens |

El vocabulario objetivo incluye los tokens especiales dentro de sus 16 384 entradas. En un piloto con conversaciones en español de [OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst1), un BPE de este tamaño necesitó un 8,3 % menos de tokens que uno de 8192 para representar los mismos 4385 mensajes de evaluación. Eso permite aprovechar mejor la ventana de conversación. El BPE entrenado está disponible en `tokenizer/lynx-bpe.json`.

## Entrenar y ver la red en directo

El BPE trabaja sobre bytes. Incluye los controles de inicio, fin de turno, usuario y asistente con IDs 0–3. Para codificar texto libre, carga el JSON con `Tokenizer.from_file`, activa `tok.encode_special_tokens = True` y añade los controles por ID al construir la secuencia.

Para esta primera versión usamos mensajes en español de OpenAssistant, descartando los vacíos y los marcados como eliminados. La separación por árbol de conversación dejó 38 565 mensajes para aprender el vocabulario y 4385 para validación. Cada mensaje se almacena como inicio, rol, contenido y fin de turno. Esta primera sesión entrena la predicción del siguiente token sobre ventanas de mensajes concatenados. [Corpus y licencia Apache 2.0](https://huggingface.co/datasets/OpenAssistant/oasst1).

En una copia nueva, instala las dependencias con Python 3.12 y prepara los archivos de IDs una sola vez. El comando usa el vocabulario publicado y comprueba la huella del archivo original.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
curl -fL 'https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_all.messages.jsonl.gz' -o /tmp/oasst1.jsonl.gz
.venv/bin/python -m tokenizer.prepare /tmp/oasst1.jsonl.gz
```

Con los datos preparados, inicia una sesión de 60 actualizaciones desde pesos aleatorios:

```sh
.venv/bin/python -m train.live --steps 60 --open
```

El panel local muestra 32 cambios de pesos de consulta por bloque, la pérdida, los tokens por segundo y el pico de RAM del proceso. Usa el deslizador para revisar cualquier paso. El piloto utiliza seis hilos, ventanas de 64 tokens, microbatch de ocho y dos acumulaciones. Cada paso predice 1024 tokens. La pérdida de validación se mide en 128 ventanas fijas de 64 tokens de conversaciones reservadas.

Para continuar, pasa el archivo de pesos de la sesión anterior con `--resume ruta/a/weights.pt`. `--steps` cuenta pasos adicionales. Los checkpoints nuevos guardan los momentos de AdamW y el estado del muestreo. Con los pesos del piloto inicial, AdamW empieza con momentos nuevos. El archivo `best.pt` guarda los pesos con menor pérdida de validación medida durante la nueva sesión.

Para una tanda larga en CPU con TensorBoard y pausa exacta en 10 millones de tokens:

```sh
.venv/bin/python -m pip install tensorboard==2.20.0 setuptools==80.9.0
.venv/bin/python -m train.live --until-tokens 10000000 --length 512 --micro-batch 2 --tensorboard --open
```

En otra consola, inicia `.venv/bin/tensorboard --logdir runs --host 127.0.0.1 --port 6006` y abre http://127.0.0.1:6006. El eje de los gráficos cuenta tokens acumulados. La tanda larga guarda el estado cada 100 pasos y acorta el último lote si hace falta para alcanzar el objetivo exacto. Después de revisar el checkpoint de 10 millones, reanuda con `--resume ruta/a/weights.pt --until-tokens 20000000 --length 512 --micro-batch 2 --tensorboard --open`. La pérdida de diálogos mide la probabilidad asignada a respuestas de referencia. Para juzgar la calidad conversacional, prueba también respuestas generadas.

Cada sesión tiene una carpeta propia en `runs/`. Puedes reabrir su `index.html` junto a `state.js`. En el piloto por pasos, cada 25 pasos y al terminar se guarda `weights.pt` con los pesos, el paso y la huella del tokenizador. Para reconstruir el vocabulario desde cero, usa `--fit` en una copia de trabajo que todavía no contenga el JSON ni los archivos de IDs.

## Por dentro de la red

**Sigue una frase por Lynx.** Abre [el explorador interactivo](docs/red-neuronal.html) en tu navegador. En GitHub, descarga el HTML con **Download raw file** y ábrelo. Si ya tienes el repositorio en tu Mac, ejecuta `open docs/red-neuronal.html`. Puedes seleccionar cualquiera de los diez bloques y cambiar la posición que consulta la atención.

También puedes explorar el recorrido aquí mismo. Supongamos que «Mi gato se llama» se divide en cuatro tokens.

<details>
<summary>¿Qué entra en la red?</summary>

Cada ID busca una fila en una tabla de 16 384 × 768. Para una sola frase de cuatro tokens se obtiene un tensor de forma `[1, 4, 768]`. Los bloques actualizan sus valores y conservan sus dimensiones.

</details>

<details>
<summary>Abre un bloque Transformer</summary>

La entrada toma dos caminos. Uno pasa por RMSNorm y por 12 cabezas de atención. El otro llega directamente a una suma residual. Cada cabeza compara consultas y claves de 64 canales, rotadas por RoPE, y mezcla los valores de las posiciones permitidas. Después de sumar, una segunda RMSNorm y la red SwiGLU transforman cada posición. Otra conexión residual suma el resultado a la entrada de esa segunda rama. Los diez bloques tienen pesos propios.

</details>

<details>
<summary>Estoy en «gato». ¿Puedo ver «llama»?</summary>

La fila de «gato» solo permite consultar «Mi» y «gato». La fila de «llama» permite consultar las cuatro posiciones. Puedes cambiar de fila en el explorador para ver la máscara causal.

</details>

<details>
<summary>¿Cómo sale el siguiente token?</summary>

Tras la RMSNorm final se proyecta el vector de la última posición con los pesos del embedding. Se obtienen 16 384 puntuaciones. Durante el entrenamiento se puntúan todas las posiciones y se comparan con los IDs que realmente siguen. Al generar, un decodificador puede elegir una continuación y añadirla al historial.

</details>

### Ejecutar y comprobar en macOS Intel

Desde la raíz del repositorio, con Python 3.12:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m model.check
.venv/bin/python -m model.check --length 4096 --micro-batch 1 --accumulate 2
```

[El módulo PyTorch](model/lynx.py) recibe IDs enteros de forma `[lote, posiciones]`. Para calcular la pérdida, usa `next_token_loss(model(ids[:, :-1]), ids[:, 1:])`. Usa `model(ids, last_only=True)` para proyectar solo la última posición. Al integrarlo en un proceso propio, configura `torch.set_num_threads(6)` al inicio. [La prueba de entrenamiento](model/check.py) ya configura los seis hilos y usa datos sintéticos.

## Desarrollo por etapas

1. **Datos y tokenizador.** El primer corpus y el BPE ya están preparados. Ampliar la cobertura de textos cotidianos y preparar diálogos de varios turnos para el ajuste conversacional.
2. **Modelo y entrenamiento.** El Transformer y su conteo están verificados. En el MacBook Pro Intel, la prueba sintética de 4096 tokens con microbatch 1 y acumulación de 2 midió un pico de 5,180 GB de RAM del proceso en dos pasos de AdamW. Queda por medir el entrenamiento con el cargador de datos real.
3. **Conversación.** Ajustar el modelo con ejemplos de usuario y asistente. Evaluar si recuerda lo dicho en turnos anteriores, responde a la intención del usuario y adapta el tono al tema.
4. **Inferencia local.** El chat de terminal ya muestra el avatar y reutiliza los turnos recientes. Quedan la caché KV y la evaluación de cuantización GGUF en CPU.

El repositorio está organizado en `data/`, `tokenizer/`, `model/`, `train/`, `quantize/` e `inference/`. El equipo objetivo es un MacBook Pro 2018 con Intel Core i7 y 16 GB de RAM. El presupuesto de entrenamiento es de seis hilos y menos de 6 GB de RAM para el proceso.

## Chat y evaluación en Terminal

Para probar un checkpoint desde la raíz del repositorio:

```sh
.venv/bin/python -m inference.try_model runs/<sesion>/weights.pt
```

La interfaz coloca el avatar y la actividad de Lynx arriba, el historial en el centro y la entrada al pie. Usa Re Pág y Av Pág para recorrer la conversación, y las flechas arriba y abajo para recuperar mensajes que escribiste. La generación se muestra a medida que llegan los tokens. Con `--plain` el chat produce un historial lineal.

- `/codigo petición` solicita código a Lynx con un máximo de 128 tokens nuevos. Los bloques Markdown conservan la sangría y el nombre del lenguaje. La calidad depende del checkpoint que abras.
- `/shell` abre la shell local en la misma Terminal. Los comandos los escribes tú en esa sesión. Escribe `exit` para volver a la conversación.
- Escribe `/` para ver el menú de comandos. Usa las flechas para elegir y Tab para completar. `/nuevo` limpia la conversación y `/salir` cierra Lynx.

### Consulta de internet durante el chat

Activa el modo automático con `/auto`. Usa reglas en español para detectar preguntas factuales y señales como «no lo sé» en una respuesta local. Es una primera aproximación a la incertidumbre del modelo. Puedes reabrir el chat y probar estos turnos.

| Escribe | Qué sucede |
| --- | --- |
| ¿Por qué Marte es rojo? | El chat consulta DuckDuckGo Lite y Lynx recibe hasta tres fragmentos con sus títulos. |
| /buscar por qué Marte es rojo | Fuerza la búsqueda aunque la regla automática haya pasado por alto la pregunta. |
| /local | Desactiva las consultas de red durante la sesión. |
| /auto | Reactiva la búsqueda automática. |

Solo se envía al buscador el texto de la pregunta actual. Para preguntas de seguimiento, incluye el nombre del tema que quieres buscar. El recuperador dedica hasta 320 tokens del BPE a las citas y reserva 32 para la respuesta. Las citas se usan en ese turno y la terminal muestra el título y el texto de los fragmentos utilizados. La síntesis del checkpoint es experimental. Si falla la red o el buscador devuelve un bloqueo, el chat muestra el motivo que pudo detectar y permite reintentar. Este flujo se ejecuta durante la inferencia y la evaluación de los checkpoints sigue siendo local.

La suite de demostración [Lynx en español](evals/lynx-es.json) contiene veinte casos de charla, conocimientos, instrucciones y contexto. En los casos de contexto se incluye una respuesta intermedia fija para evaluar la recuperación de un dato con el mismo historial en todos los checkpoints. Para comparar respuestas, ejecuta el mismo protocolo con cada archivo de pesos:

```sh
.venv/bin/python -m inference.evaluate runs/<sesion>/weights.pt evaluacion.json
```

El JSON guarda los criterios, las respuestas, la huella de la suite y la configuración de muestreo. Se marca una prueba como resuelta cuando la respuesta cumple el criterio y se entiende por sí sola.

## Avatar del chat

[![Las diez poses del avatar de Lynx en estilo 8 bits](ui/lynx-chat-variantes.png)](ui/lynx-chat-sprites.png)

El sprite de 13 × 13 píxeles se dibuja con 26 columnas y 13 filas de espacios
coloreados. Las zonas transparentes muestran el fondo del chat.
Ejecuta `python3 -m ui.avatar_8bit` o elige una variante con
`python3 -m ui.avatar_8bit happy`. Los estados disponibles son
`neutral`, `happy`, `ponder`, `alert`, `blink`, `focus`, `idle`, `thinking`,
`searching` y `speaking`.

## Retratos de terminal

El retrato monocromático de Lynx usa caracteres ASCII para dibujar luces y
sombras en 64 columnas y 30 filas. La variante compacta ocupa 48 × 23.

Ejecuta `python3 -m ui.lynx_art --color` desde la raíz del repositorio para
ver la versión ASCII a color. Usa colores de fondo para el volumen y
caracteres pequeños para la textura. Se adapta de 96 × 42 a 52 × 23 caracteres
según el tamaño de la terminal. Ejecuta `python3 -m ui.lynx_art` para
ver la versión monocromática. Usa
`--compact` para el retrato pequeño o `--truecolor` para la variante en color.

## Ajuste conversacional supervisado

Desde la raíz del repositorio se puede iniciar una pasada por los diálogos en español del archivo original de OASST1.

```sh
.venv/bin/python -m train.sft /ruta/oasst.jsonl.gz /ruta/best-validation.pt /ruta/weights-20m.pt
```

El entrenador compara los checkpoints candidatos sobre las mismas 96 respuestas de validación y parte del que asigna mayor probabilidad a sus tokens en conjunto. Cada ejemplo enlaza la respuesta preferida y aprobada con su pregunta mediante `parent_id`. Añade pares de turnos anteriores completos mientras quepan en 512 tokens. La división por árbol reproduce la del preentrenamiento.

El objetivo supervisa los tokens de la última respuesta y su fin de turno. AdamW empieza con momentos nuevos, tasa de aprendizaje de 0,00005 y un lote efectivo de hasta cuatro diálogos. Las curvas de TensorBoard usan pasos de ajuste supervisado en el eje horizontal. La carpeta `runs/sft-*` guarda la configuración, los pesos más recientes y los de menor pérdida de validación, contando también el punto de partida. Al finalizar se ejecutan las veinte preguntas de conversación con el checkpoint seleccionado y se guardan las respuestas en `evaluacion.json`.

Para mezclar instrucciones de Alpaca GPT-4 en español con los diálogos de OpenAssistant, usa `--instructions` con el JSON de FreedomIntelligence (revisión `50dd12dac6de7d9bb763f19848918601e03d65b5`). El entrenador comprueba su huella, descarta preguntas duplicadas y reserva una partición por pregunta. Selecciona los pesos usando la media de las pérdidas de validación de ambos corpus. Se pueden limitar las pasadas con `--passes` y la duración con `--until`, que acepta una fecha y hora ISO con zona horaria. Al alcanzar un límite, termina la actualización en curso, valida los pesos y ejecuta las veinte pruebas del chat con el mejor checkpoint.
