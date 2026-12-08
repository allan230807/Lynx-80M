# Lynx-80M

Lynx es un proyecto para construir desde cero un chatbot en español con el que puedas hablar de tu día, explorar una idea o aprender algo nuevo. Queremos que escuche, anime con sugerencias concretas, ordene sus ideas cuando haga falta y se permita una broma cuando encaje. La red y su tokenizador ya se pueden entrenar en CPU. El panel local muestra cómo cambian los pesos del modelo durante una sesión con texto en español.

## Abrir Lynx

**[Abrir Lynx v0.1 en Terminal](Abrir-Lynx.command)**

En el Mac con Lynx instalado, haz doble clic en `Abrir-Lynx.command` desde Finder para conversar con el modelo de 20 millones de tokens. GitHub muestra el archivo del lanzador. Para ejecutarlo necesitas la copia local del proyecto y la carpeta `Lynx-80M-v0.1` junto a ella.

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

El panel local muestra 32 cambios de pesos de consulta por bloque, la pérdida, los tokens por segundo y el pico de RAM del proceso. Usa el deslizador para revisar cualquier paso. El piloto utiliza seis hilos, ventanas de 64 tokens, microbatch de ocho y dos acumulaciones. Cada paso predice 1024 tokens. La pérdida de validación se mide en ocho ventanas fijas de conversaciones reservadas.

Cada sesión tiene una carpeta propia en `runs/`. Puedes reabrir su `index.html` junto a `state.js`. Cada 25 pasos y al terminar se guarda `weights.pt` con los pesos, el paso y la huella del tokenizador. Para reconstruir el vocabulario desde cero, usa `--fit` en una copia de trabajo que todavía no contenga el JSON ni los archivos de IDs.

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
4. **Inferencia local.** Preparar un chat de terminal con un avatar de lince y caché KV entre turnos, y evaluar la cuantización GGUF en CPU.

El repositorio está organizado en `data/`, `tokenizer/`, `model/`, `train/`, `quantize/` e `inference/`. El equipo objetivo es un MacBook Pro 2018 con Intel Core i7 y 16 GB de RAM. El presupuesto de entrenamiento es de seis hilos y menos de 6 GB de RAM para el proceso.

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
