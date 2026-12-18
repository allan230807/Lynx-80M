"""Lynx-80M. B = lote, T = posiciones, D = ancho, H = cabezas, K = ancho por cabeza."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class LynxConfig:
    vocab_size: int = 16_384
    n_layers: int = 10
    d_model: int = 768
    n_heads: int = 12
    d_ff: int = 2176
    max_seq_len: int = 4096

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in vars(self).values()):
            raise ValueError("Todas las dimensiones deben ser enteros positivos.")
        if self.d_model % self.n_heads or self.head_dim % 2:
            raise ValueError("El ancho debe dividirse en cabezas de dimensión par para RoPE.")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


class RMSNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        # Una escala por canal. La media del cuadrado se toma solo sobre D.
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-5) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, config: LynxConfig):
        super().__init__()
        dim = config.head_dim
        inv_freq = 10000.0 ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        angles = torch.outer(torch.arange(config.max_seq_len, dtype=torch.float32), inv_freq)
        # Tablas deterministas compartidas por los bloques, reconstruibles al cargar.
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        # [B,H,T,K]. Emparejar el canal i con i+K/2, siempre en el mismo orden.
        cos, sin = self.cos[:x.shape[2]], self.sin[:x.shape[2]]
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class CausalAttention(nn.Module):
    def __init__(self, config: LynxConfig):
        super().__init__()
        self.heads, self.head_dim = config.n_heads, config.head_dim
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.output = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(self, x: Tensor, rope: RotaryEmbedding) -> Tensor:
        batch, length, width = x.shape
        # Una multiplicación calcula Q, K y V; después cada cabeza trabaja con K canales.
        packed = self.qkv(x).reshape(batch, length, 3, self.heads, self.head_dim)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        # is_causal equivale al triángulo inferior y deja elegir el kernel a PyTorch.
        heads = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True)
        return self.output(heads.transpose(1, 2).reshape(batch, length, width))


class SwiGLU(nn.Module):
    def __init__(self, config: LynxConfig):
        super().__init__()
        self.gate = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.up = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down = nn.Linear(config.d_ff, config.d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class TransformerBlock(nn.Module):
    def __init__(self, config: LynxConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model)
        self.attn = CausalAttention(config)
        self.ffn_norm = RMSNorm(config.d_model)
        self.ffn = SwiGLU(config)

    def forward(self, x: Tensor, rope: RotaryEmbedding) -> Tensor:
        h = x + self.attn(self.attn_norm(x), rope)
        return h + self.ffn(self.ffn_norm(h))


class LynxLM(nn.Module):
    def __init__(self, config: LynxConfig = LynxConfig()):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.rope = RotaryEmbedding(config)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers))
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight

        # named_parameters cuenta la matriz compartida una sola vez. Las dos salidas
        # residuales por bloque arrancan con menor escala para controlar la suma.
        for name, weight in self.named_parameters():
            if weight.ndim == 2:
                residual = name.endswith(("attn.output.weight", "ffn.down.weight"))
                std = 0.02 / (2 * config.n_layers) ** 0.5 if residual else 0.02
                nn.init.normal_(weight, std=std)

    def features(self, input_ids: Tensor) -> Tensor:
        """Estados normalizados del Transformer con forma [B,T,D]."""
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids debe ser int64 con forma [lote, posiciones].")
        batch, length = input_ids.shape
        if batch < 1 or not 1 <= length <= self.config.max_seq_len:
            raise ValueError(f"Lote vacío o longitud fuera de 1..{self.config.max_seq_len}.")

        x = self.embedding(input_ids)
        for block in self.blocks:
            x = block(x, self.rope)
        return self.final_norm(x)

    def forward(self, input_ids: Tensor, *, last_only: bool = False) -> Tensor:
        """Devuelve logits [B,T,V] o [B,1,V]."""
        batch, length = input_ids.shape if input_ids.ndim == 2 else (0, 0)
        x = self.features(input_ids)
        if last_only:
            x = x[:, -1:, :]
        logits = self.lm_head(x)
        expected = (batch, 1 if last_only else length, self.config.vocab_size)
        if logits.shape != expected:
            raise RuntimeError(f"Salida {logits.shape}, se esperaba {expected}.")
        return logits


def next_token_loss(logits: Tensor, targets: Tensor) -> Tensor:
    """Media sobre posiciones válidas. El llamante desplaza los objetivos una vez."""
    if logits.ndim != 3 or targets.shape != logits.shape[:2] or targets.dtype != torch.long:
        raise ValueError("Se requieren logits [B,T,V] y objetivos int64 [B,T].")
    if not (targets != -100).any():
        raise ValueError("El lote necesita al menos un objetivo supervisado.")
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                           ignore_index=-100)
