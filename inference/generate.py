"""Carga de checkpoints y generación causal compartida por el chat y la evaluación."""

from pathlib import Path

import torch
from tokenizers import Tokenizer

from model.lynx import LynxLM
from tokenizer.prepare import MODEL, SPECIAL, digest


def load_checkpoint(path: Path, tokenizer_path: Path = MODEL):
    checkpoint = torch.load(str(path), mmap=True, weights_only=True, map_location="cpu")
    if checkpoint["tokenizer_sha256"] != digest(tokenizer_path):
        raise ValueError("El tokenizador difiere del usado en el entrenamiento.")
    architecture = checkpoint.get("architecture", "lynx")
    if architecture == "span-copy":
        from model.span_copy import LynxSpanCopy
        model = LynxSpanCopy().eval()
    elif architecture == "linked-copy":
        from model.span_copy import LynxLinkedCopy
        model = LynxLinkedCopy().eval()
    elif architecture == "scoped-copy":
        from model.span_copy import LynxScopedCopy
        model = LynxScopedCopy().eval()
    elif architecture == "clause-memory":
        from model.clause_memory import LynxClauseMemory
        model = LynxClauseMemory().eval()
    elif architecture == "lynx":
        model = LynxLM().eval()
    else:
        raise ValueError(f"Arquitectura desconocida: {architecture}")
    model.load_state_dict(checkpoint["model"])
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.encode_special_tokens = True
    return model, tokenizer, checkpoint["step"], checkpoint.get("tokens")


def clean_text(text: str) -> str:
    return "".join(char for char in text if char.isprintable() or char in "\n\t")


def encode_turn(tokenizer, role, text):
    bos, end, user, assistant = (tokenizer.token_to_id(t) for t in SPECIAL)
    marker = {"user": user, "assistant": assistant}[role]
    return [bos, marker, *tokenizer.encode(text).ids, end]


@torch.inference_mode()
def generate(model, tokenizer, text, history=(), *, max_new_tokens=32, generator=None,
             web_prefix=(), on_progress=None):
    """Genera con los turnos recientes. history contiene pares usuario–asistente."""
    bos, end, user, assistant = (tokenizer.token_to_id(t) for t in SPECIAL)
    prompt = encode_turn(tokenizer, "user", text) + [bos, assistant]
    limit = model.config.max_seq_len - max_new_tokens
    if len(prompt) > limit:
        raise ValueError("Acorta el mensaje para dejar espacio a la respuesta.")
    if len(web_prefix) + len(prompt) > limit:
        raise ValueError("El contexto web excede la ventana disponible.")
    recent = []
    remaining = limit - len(prompt) - len(web_prefix)
    for exchange in reversed(history):
        if len(exchange) > remaining:
            break
        recent.append(exchange)
        remaining -= len(exchange)
    # Los fragmentos son temporales. El historial conserva el intercambio original.
    ids = [token for exchange in reversed(recent) for token in exchange]
    ids += list(web_prefix) + prompt

    generated = []
    for _ in range(max_new_tokens):
        logits = model(torch.tensor([ids]), last_only=True)[0, 0]
        logits[[bos, user, assistant]] = -float("inf")
        scores, indices = logits.topk(40)
        selected = torch.multinomial((scores / 0.9).softmax(0), 1, generator=generator).item()
        choice = indices[selected].item()
        if choice == end:
            break
        ids.append(choice)
        generated.append(choice)
        if on_progress:
            draft = clean_text(tokenizer.decode(generated)).rstrip("\ufffd")
            on_progress(draft, len(generated))
    answer = clean_text(tokenizer.decode(generated)).strip()
    exchange = prompt + generated + [end]
    return answer, exchange
