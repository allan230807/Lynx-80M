"""Preguntas fijas para medir cuánto asigna Lynx a continuaciones de referencia."""

import torch

from model.lynx import next_token_loss
from tokenizer.prepare import SPECIAL

EXAMPLES = (
    ("Hola, ¿cómo estás?", "¡Hola! Estoy bien, gracias. ¿Cómo estás tú?"),
    ("¿Cuántos días tiene una semana?", "Una semana tiene siete días."),
    ("Tuve un día difícil.", "Lo siento. ¿Quieres contarme qué pasó?"),
    ("¿Cómo se dice 'gracias' en inglés?", "Se dice ‘thank you’."),
)


def dialogue_batches(tokenizer):
    bos, eot, user, assistant = (tokenizer.token_to_id(t) for t in SPECIAL)
    batches = []
    for question, answer in EXAMPLES:
        prefix = [bos, user, *tokenizer.encode(question).ids, eot, bos, assistant]
        completion = [*tokenizer.encode(answer).ids, eot]
        ids = torch.tensor([prefix + completion], dtype=torch.long)
        targets = ids[:, 1:].clone()
        targets[:, :len(prefix) - 1] = -100
        batches.append((ids[:, :-1], targets))
    return batches
