"""Memoria entrenable de fragmentos previos de los mensajes del usuario."""
import math

import torch
from torch import Tensor, nn

from model.lynx import LynxConfig, LynxLM

PUNCTUATION = frozenset(".!?;:\n")


def boundaries(tokenizer):
    """Construye el vocabulario de cierres de fragmento y de turno."""
    result = torch.zeros(tokenizer.get_vocab_size(), dtype=torch.bool)
    result[tokenizer.token_to_id("<|eot|>")] = True
    for token in range(4, len(result)):
        value = tokenizer.decode([token]).strip(" \t\r")
        if value and all(char in PUNCTUATION for char in value):
            result[token] = True
    return result


class LynxClauseMemory(LynxLM):
    """Lee antecedentes mediante atención causal y mezcla su estado con el decoder."""

    def __init__(self, config: LynxConfig = LynxConfig(), width: int = 128):
        super().__init__(config)
        self.memory_queries = nn.Linear(config.d_model, width, bias=False)
        self.memory_keys = nn.Linear(config.d_model, width, bias=False)
        self.memory_values = nn.Linear(config.d_model, width, bias=False)
        self.memory_output = nn.Linear(width, config.d_model, bias=False)
        self.memory_gate = nn.Linear(config.d_model, 1)
        self.memory_scale = 1 / math.sqrt(width)
        self.register_buffer("memory_boundaries", torch.zeros(config.vocab_size, dtype=torch.bool))
        # Al cargar un Lynx normal, la primera proyección conserva sus logits.
        nn.init.zeros_(self.memory_output.weight)
        nn.init.zeros_(self.memory_gate.weight)
        nn.init.constant_(self.memory_gate.bias, -1.5)

    def sources(self, input_ids: Tensor) -> Tensor:
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        roles = input_ids.eq(2) | input_ids.eq(3)
        markers = torch.where(roles, positions, 0).cummax(1).values
        return input_ids.gather(1, markers).eq(2) & self.memory_boundaries[input_ids]

    def retrieve(self, input_ids: Tensor, *, last_only: bool = False) -> tuple[Tensor, Tensor]:
        hidden = super().features(input_ids)
        queries = hidden[:, -1:] if last_only else hidden
        positions = torch.arange(hidden.shape[1], device=hidden.device)
        query_positions = positions[-1:] if last_only else positions
        causal = positions[None, :] <= query_positions[:, None]
        allowed = self.sources(input_ids)[:, None, :] & causal
        scores = (self.memory_queries(queries) @ self.memory_keys(hidden).transpose(1, 2))
        scores = scores * self.memory_scale
        has_memory = allowed.any(-1, keepdim=True)
        scores = scores.masked_fill(~allowed, -torch.inf)
        scores = torch.where(has_memory, scores, torch.zeros_like(scores))
        probabilities = scores.softmax(-1) * allowed
        context = self.memory_output(probabilities @ self.memory_values(hidden))
        if context.shape != queries.shape:
            raise RuntimeError("La memoria debe conservar las dimensiones de la consulta.")
        return queries + self.memory_gate(queries).sigmoid() * context, probabilities

    def features(self, input_ids: Tensor) -> Tensor:
        hidden, _ = self.retrieve(input_ids)
        return hidden

    def forward(self, input_ids: Tensor, *, last_only: bool = False) -> Tensor:
        hidden, _ = self.retrieve(input_ids, last_only=last_only)
        return self.lm_head(hidden)
