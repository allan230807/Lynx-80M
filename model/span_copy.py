"""Variante experimental. Añade una distribución de copia causal entrenable."""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from model.lynx import LynxConfig, LynxLM


class LynxSpanCopy(LynxLM):
    def __init__(self, config=LynxConfig(), copy_width=128):
        super().__init__(config)
        self.copy_query = nn.Linear(config.d_model, copy_width, bias=False)
        self.copy_key = nn.Linear(config.d_model, copy_width, bias=False)
        self.copy_gate = nn.Linear(config.d_model, 1)
        nn.init.zeros_(self.copy_gate.weight)
        nn.init.constant_(self.copy_gate.bias, -3.5)
        self.copy_scale = 1 / math.sqrt(copy_width)

    def copy_queries(self, values, query_values):
        return self.copy_query(query_values)

    def copy_scores(self, input_ids, values, query_values):
        return (self.copy_queries(values, query_values) @ self.copy_key(values).transpose(1, 2)) * self.copy_scale

    def copy_distribution(self, input_ids: Tensor, values: Tensor, query_values: Tensor):
        """Distribución causal en el texto de origen y su peso en la mezcla."""
        scores = self.copy_scores(input_ids, values, query_values)
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        queries = positions[-query_values.shape[1]:]
        causal = positions[None, :] <= queries[:, None]
        # Siempre queda alguna posición causal. Los tokens de control tienen peso
        # nulo si hay otras posiciones en la ventana.
        content = causal[None] & (input_ids[:, None, :] >= 4)
        available = content.any(-1, keepdim=True)
        source = torch.where(available, content, causal[None])
        attention = scores.masked_fill(~source, -torch.inf).softmax(-1)
        mix = self.copy_gate(query_values).sigmoid() * available
        return attention, mix

    def components(self, input_ids: Tensor, *, last_only: bool=False, return_features: bool=False):
        """Distribuciones de vocabulario y posiciones fuente, ambas causales."""
        values = self.features(input_ids)
        query_values = values[:, -1:] if last_only else values
        attention, mix = self.copy_distribution(input_ids, values, query_values)
        vocab = self.lm_head(query_values).softmax(-1)
        return (vocab, attention, mix, values) if return_features else (vocab, attention, mix)

    def forward(self, input_ids: Tensor, *, last_only: bool=False) -> Tensor:
        vocab, attention, mix = self.components(input_ids, last_only=last_only)
        token_indices = input_ids[:, None, :].expand(-1, vocab.shape[1], -1)
        p_copy = torch.zeros_like(vocab).scatter_add(-1, token_indices, attention)
        return (vocab * (1-mix) + p_copy * mix).clamp_min(1e-30).log()


class LynxLinkedCopy(LynxSpanCopy):
    """Una segunda consulta causal permite relacionar una frase con antecedentes."""

    def __init__(self, config=LynxConfig(), copy_width=128):
        super().__init__(config, copy_width=copy_width)
        self.link_query = nn.Linear(config.d_model,copy_width,bias=False)
        self.link_key = nn.Linear(config.d_model,copy_width,bias=False)
        self.link_strength = nn.Parameter(torch.tensor(0.1))

    def link_scores(self, queries, keys):
        return (self.link_query(queries) @ self.link_key(keys).transpose(-2,-1)) * self.copy_scale

    def copy_queries(self, values, query_values):
        direct=self.copy_query(query_values)
        # Una consulta única corresponde al último token y ve todo el prefijo.
        full=query_values.shape[1]==values.shape[1]
        linked=F.scaled_dot_product_attention(self.link_query(query_values).unsqueeze(1),
             self.link_key(values).unsqueeze(1), self.copy_query(values).unsqueeze(1),
             is_causal=full).squeeze(1)
        return direct+self.link_strength*linked


class LynxScopedCopy(LynxLinkedCopy):
    """Relaciona un fragmento completo del usuario con sus tokens copiables."""

    def __init__(self, config=LynxConfig(), copy_width=128):
        super().__init__(config, copy_width=copy_width)
        self.scope_query = nn.Linear(config.d_model, copy_width, bias=False)
        self.scope_key = nn.Linear(config.d_model, copy_width, bias=False)
        self.scope_strength = nn.Parameter(torch.zeros(()))
        self.register_buffer("scope_boundaries", torch.zeros(config.vocab_size, dtype=torch.bool))

    def scopes(self, input_ids: Tensor) -> tuple[Tensor, Tensor]:
        """Devuelve los cierres y la posición de cierre de cada token de usuario."""
        length = input_ids.shape[1]
        positions = torch.arange(length, device=input_ids.device)
        is_role = input_ids.eq(2) | input_ids.eq(3)
        markers = torch.where(is_role, positions, 0).cummax(1).values
        is_user = input_ids.gather(1, markers).eq(2)
        closing = is_user & self.scope_boundaries[input_ids]
        ends = torch.where(closing, positions, length).flip((1,)).cummin(1).values.flip((1,))
        return closing, torch.where(is_user, ends, length)

    def scope_logits(self, values: Tensor, query_values: Tensor) -> Tensor:
        return (self.scope_query(query_values) @ self.scope_key(values).transpose(1, 2)) * self.copy_scale

    def copy_scores(self, input_ids, values, query_values):
        scores = super().copy_scores(input_ids, values, query_values)
        _, ends = self.scopes(input_ids)
        length = input_ids.shape[1]
        indices = ends[:, None, :].expand_as(scores)
        query_positions = torch.arange(length, device=input_ids.device)[-query_values.shape[1]:]
        # Un fragmento abierto no puede aportar estados de un cierre futuro.
        closed = indices <= query_positions[None, :, None]
        scope = self.scope_logits(values, query_values).gather(2, indices.clamp_max(length - 1))
        if scope.shape != scores.shape:
            raise RuntimeError("Cada posición de copia debe tener un peso de fragmento.")
        return scores + self.scope_strength * scope.masked_fill(~closed, 0)
