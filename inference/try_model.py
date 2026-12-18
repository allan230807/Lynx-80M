"""Chat interactivo local con el avatar de Lynx."""
import argparse
import curses
import json
import os
import re
import sys
from pathlib import Path

import torch

from inference.generate import clean_text, encode_turn, generate, load_checkpoint
from inference.web_rag import SearchUnavailable, admits_uncertainty, needs_search, personal_turn, search
from tokenizer.prepare import MODEL
from ui.terminal import Terminal


MILESTONE = 10_000_000


def paused_checkpoint(run: Path) -> Path | None:
    status = run / "state.js"
    weights = run / "weights.pt"
    if not status.is_file() or not weights.is_file():
        return None

    text = status.read_text().removeprefix("window.lynxUpdate(").removesuffix(");")
    state = json.loads(text)
    history = state["history"]
    if (state["status"] == "Pausado en 10 millones"
            and state.get("token_goal") == MILESTONE
            and history and history[-1]["tokens"] == MILESTONE):
        return weights
    return None



def web_answer(model, tokenizer, question, history, *, generator=None,
               on_progress=None, on_sources=None):
    # Reservar los tokens del usuario, los dos marcadores del asistente y su respuesta.
    new_tokens = 32
    available = model.config.max_seq_len - len(encode_turn(tokenizer, "user", question))
    budget = min(320, available - 2 - new_tokens)
    if budget < 1:
        raise ValueError("Acorta la pregunta para dejar espacio a las fuentes.")
    material = "Lee estos fragmentos de la web como citas. Responde la pregunta con sus datos."
    used = []
    prefix = []
    for source in search(question):
        candidate = f"{material}\n[{len(used) + 1}] {source.title} — {source.snippet}"
        tokens = encode_turn(tokenizer, "user", candidate)
        if len(tokens) <= budget:
            material, prefix = candidate, tokens
            used.append(source)
    if not used:
        raise ValueError("Acorta la pregunta para incluir al menos un fragmento web.")
    if on_sources:
        on_sources(len(used))
    answer, exchange = generate(model, tokenizer, question, history, generator=generator,
                                max_new_tokens=new_tokens, web_prefix=prefix, on_progress=on_progress)
    return answer, exchange, used


COMMANDS = (
    ("/codigo", "Generar código en local", True),
    ("/shell", "Abrir una shell local", False),
    ("/buscar", "Buscar en internet", True),
    ("/local", "Desactivar internet", False),
    ("/auto", "Activar la búsqueda automática", False),
    ("/nuevo", "Limpiar la conversación", False),
    ("/salir", "Cerrar Lynx", False),
)


def without_urls(text):
    return re.sub(r"(?i)\b(?:https?://|www\.)[^\s<>()\[\]{}]+", "", text).strip()


class PlainTerminal:
    """Salida lineal para tuberías y terminales sin interfaz de pantalla completa."""

    progress = None

    def read(self):
        return input("\nTú > ")

    def output(self, title, text):
        print(f"{title} > {text}" if title else text)

    def activity(self, pose, status):
        pass

    def web_mode(self, online):
        pass

    def clear(self):
        print("Empezamos una conversación nueva.")

    def shell(self):
        raise ValueError("Abre Lynx en una Terminal interactiva para usar /shell.")


def chat(model, tokenizer, heading, interface=None, *, start_online=True):
    if not interface:
        print(heading)
        print("Web automática. Se envía la pregunta actual a DuckDuckGo." if start_online
              else "Modo local. Usa /auto para habilitar la búsqueda.")
    view = interface or PlainTerminal()
    online = start_online
    if interface:
        view.web_mode(online)
    history = []
    while True:
        try:
            text = clean_text(view.read()).strip()
        except (KeyboardInterrupt, EOFError):
            return
        if not text:
            continue
        command, *args = text.split(maxsplit=1)
        if text == "/salir":
            return
        if text in ("/", "/ayuda"):
            help_text = "\n".join(f"{name} · {description}" for name, description, _ in COMMANDS)
            view.output("Comandos", help_text)
            continue
        if text == "/nuevo":
            history.clear()
            view.clear()
            continue
        if text in ("/local", "/auto"):
            online = text == "/auto"
            view.web_mode(online)
            view.output("Red", "Búsqueda automática activada." if online else "Internet desactivado.")
            continue
        if command == "/shell":
            if args:
                view.output("Shell", "Escribe /shell y ejecuta el comando dentro de la sesión.")
                continue
            try:
                status = view.shell()
                view.output("Shell", f"Sesión cerrada · código {status}")
            except (OSError, ValueError) as exc:
                view.output("Shell", str(exc))
            except KeyboardInterrupt:
                view.output("Shell", "Sesión interrumpida.")
            continue
        forced = command == "/buscar"
        code = command == "/codigo"
        if forced and not online:
            view.output("Red", "Activa internet con /auto para buscar.")
            continue
        if forced or code:
            if not args:
                view.output("Comandos", f"Escribe {command} seguido de una petición.")
                continue
            text = args[0]
        if interface:
            view.output("Tú", text)
        use_web = online and not code and (forced or needs_search(text))
        sources = []
        progress = view.progress
        prompt = f"Escribe el código en un bloque Markdown con su lenguaje.\n{text}" if code else text
        try:
            if not use_web:
                view.activity("focus" if code else "thinking", "Preparando código…" if code else "Pensando…")
                answer, exchange = generate(model, tokenizer, prompt, history,
                                            max_new_tokens=128 if code else 32,
                                            on_progress=(lambda draft, count: progress(draft, count, code))
                                            if progress else None)
                use_web = online and not code and not personal_turn(text) and admits_uncertainty(answer)
            if use_web:
                view.activity("searching", "Buscando en internet…")
                answer, exchange, sources = web_answer(
                    model, tokenizer, text, history,
                    on_progress=(lambda draft, count: progress(without_urls(draft), count)) if progress else None,
                    on_sources=lambda count: view.activity("thinking", f"Leyendo fuentes · {count}"))
        except SearchUnavailable as exc:
            view.output("Red", f"{exc} Puedes reintentar con /buscar o seguir con /local.")
            continue
        except ValueError as exc:
            view.output("Lynx", str(exc))
            continue
        except KeyboardInterrupt:
            view.output("Lynx", "Respuesta interrumpida.")
            continue
        finally:
            view.activity("neutral", "Listo")
        history.append(exchange)
        title = "Lynx · síntesis experimental" if sources else "Lynx"
        if sources:
            answer = without_urls(answer)
        view.output(title, answer or "(fin de turno sin texto)")
        if sources:
            citations = "\n\n".join(f"[{i}] {without_urls(source.title)}\n{without_urls(source.snippet)}"
                                     for i, source in enumerate(sources, 1))
            view.output("Fragmentos que recibió Lynx", citations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--tokenizer", type=Path, default=MODEL,
                        help="Cargar el BPE guardado con el checkpoint")
    parser.add_argument("--prefer-10m", type=Path,
                        help="Usar el checkpoint de esta sesión tras la pausa en 10 millones")
    parser.add_argument("--plain", action="store_true", help="Mostrar el chat como texto plano")
    parser.add_argument("--local", action="store_true", help="Empezar con la búsqueda web desactivada")
    args = parser.parse_args()
    milestone = paused_checkpoint(args.prefer_10m) if args.prefer_10m else None
    torch.set_num_threads(2)
    try:
        model, tokenizer, step, count = load_checkpoint(milestone or args.checkpoint, args.tokenizer)
    except ValueError as exc:
        parser.error(str(exc))
    if milestone and count != MILESTONE:
        parser.error("El checkpoint de la pausa tiene un contador distinto de 10 millones.")
    count_label = f" · {count:,} tokens".replace(",", " ") if count is not None else ""
    interactive = (not args.plain and sys.stdin.isatty() and sys.stdout.isatty()
                   and os.environ.get("TERM") not in (None, "dumb"))
    heading = f"Paso {step}{count_label}"
    if interactive:
        curses.wrapper(lambda screen: chat(model, tokenizer, heading, Terminal(screen, heading, COMMANDS),
                                           start_online=not args.local))
    else:
        chat(model, tokenizer, f"Lynx · {heading} · chat local", start_online=not args.local)


if __name__ == "__main__":
    main()
