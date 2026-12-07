"""Prueba de entrenamiento en CPU con el modelo completo y datos sintéticos."""

import argparse
import platform
import resource
import sys
import time

import torch

from model.lynx import LynxLM, next_token_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--accumulate", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.length <= 4096 or min(args.micro_batch, args.accumulate) < 1:
        parser.error("Se requiere longitud 1..4096, microbatch y acumulación positivos.")

    torch.set_num_threads(6)
    torch.manual_seed(42)
    model = LynxLM().train()
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert count == 86_327_040 and model.lm_head.weight is model.embedding.weight
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False)
    print(f"{platform.machine()} | torch {torch.__version__} | {torch.get_num_threads()} hilos"
          f" | {count:,} parámetros", flush=True)

    # Dos actualizaciones: la segunda incluye los estados de AdamW ya residentes.
    for step in (1, 2):
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        mean_loss = 0.0
        for _ in range(args.accumulate):
            ids = torch.randint(model.config.vocab_size, (args.micro_batch, args.length + 1))
            # Igual número de objetivos por microbatch: dividir la media es exacto.
            loss = next_token_loss(model(ids[:, :-1]), ids[:, 1:])
            mean_loss += loss.item() / args.accumulate
            (loss / args.accumulate).backward()
            del loss
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        elapsed = time.perf_counter() - start
        tokens = args.length * args.micro_batch * args.accumulate
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        gb = rss * (1 if sys.platform == "darwin" else 1024) / 1e9
        print(f"paso={step} tokens={tokens} pérdida={mean_loss:.4f} norma={norm.item():.4f}"
              f" segundos={elapsed:.2f} tokens/s={tokens/elapsed:.1f} RSS_GB={gb:.3f}", flush=True)


if __name__ == "__main__":
    main()
