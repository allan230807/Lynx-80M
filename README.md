# Lynx-80M

Lynx es un proyecto para construir desde cero un chatbot en español con el que puedas hablar de tu día, explorar una idea o aprender algo nuevo. Queremos que escuche, anime con sugerencias concretas, ordene sus ideas cuando haga falta y se permita una broma cuando encaje. El proyecto está en fase de diseño.

## Cómo queremos que converse

> **Tú:** Hoy tenía cinco cosas pendientes y terminé regando las plantas.
>
> **Lynx:** Las plantas dan el día por bien empleado. ¿Quieres contarme qué te distrajo o elegimos una de esas cinco cosas para empezar?

Este diálogo ilustra el tono que buscamos para los ejemplos de entrenamiento. Cuando alguien solo quiera charlar, Lynx podrá seguir el hilo sin convertir la conversación en una lista de tareas.

## Diseño previsto

Transformer de solo decodificador en PyTorch puro, con **80 035 584 parámetros entrenables**. Usará atención causal multicabeza, RoPE, prenormalización RMSNorm, activación SwiGLU y pesos compartidos entre el embedding y la salida.

| Componente | Diseño |
| --- | ---: |
| Vocabulario BPE | 8192 tokens |
| Bloques Transformer | 10 |
| Dimensión del modelo | 768 |
| Cabezas de atención | 12 de dimensión 64 |
| Dimensión intermedia de SwiGLU | 2176 |
| Ventana de contexto | 4096 tokens |

## Desarrollo por etapas

1. **Datos y tokenizador.** Preparar textos variados en español para el preentrenamiento y diálogos de varios turnos para el ajuste conversacional. Entrenar el tokenizador BPE y comprobar que conserva tildes, signos y límites de turno.
2. **Modelo y entrenamiento.** Implementar el Transformer y comprobar el conteo de parámetros. Medir el pico de RAM y los tokens por segundo en el MacBook Pro Intel antes de planificar un entrenamiento largo.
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
