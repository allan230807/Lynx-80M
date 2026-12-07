"""Entrenamiento causal piloto en CPU y panel local con mediciones por paso."""
import argparse
import json
import resource
import shutil
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch

from model.lynx import LynxLM, next_token_loss
from tokenizer.prepare import DATA, MODEL, ROOT, digest


def batch(stream, rng, length):
    # Copiar solo ocho ventanas; los dos archivos completos quedan mapeados a disco.
    starts = rng.integers(0, len(stream) - length, size=8)
    windows = np.stack([stream[i:i+length+1] for i in starts])
    ids = torch.from_numpy(windows.astype(np.int64))
    return ids[:, :-1], ids[:, 1:]


def sample_weights(model):
    # Las mismas 32 coordenadas de la proyección Q en cada paso y cada bloque.
    return torch.stack([b.attn.qkv.weight.detach()[0, :32].clone() for b in model.blocks])


def publish(folder, history, status, steps):
    data = {"history": history, "status": status, "goal": steps}
    tmp = folder / "state.tmp"
    tmp.write_text("window.lynxUpdate(" + json.dumps(data, allow_nan=False) + ");")
    tmp.replace(folder / "state.js")


def checkpoint(folder, model, step, signature):
    temp = folder / "weights.tmp"
    torch.save({"model": model.state_dict(), "step": step, "tokenizer_sha256": signature}, temp)
    temp.replace(folder / "weights.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--open", action="store_true", help="Abrir el panel al comenzar")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps debe ser positivo.")
    meta = json.loads((DATA / "manifest.json").read_text())
    signature = digest(MODEL)
    if signature != meta["tokenizer_sha256"]:
        raise ValueError("Estos datos corresponden a otro tokenizador.")
    streams = {s: np.memmap(DATA / (s + ".bin"), mode="r", dtype="<u2") for s in ("train", "valid")}
    for s, stream in streams.items():
        if len(stream) != meta["splits"][s]["tokens"]:
            raise ValueError("Archivo de IDs incompleto: " + s)

    torch.set_num_threads(6)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = LynxLM().train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False)
    length = 64
    validation = batch(streams["valid"], np.random.default_rng(17), length)
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    folder = Path(mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=runs))
    page = folder / "index.html"
    shutil.copyfile(Path(__file__).with_name("monitor.html"), page)
    history = []
    publish(folder, history, "Entrenando", args.steps)
    print(page, flush=True)
    if args.open:
        webbrowser.open(page.as_uri())
    try:
        for step in range(1, args.steps + 1):
            start = time.perf_counter()
            before = sample_weights(model)
            opt.zero_grad(set_to_none=True)
            train_loss = 0.
            for _ in range(2):
                x, y = batch(streams["train"], rng, length)
                loss = next_token_loss(model(x), y)
                train_loss += loss.item() / 2
                (loss / 2).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            elapsed = time.perf_counter() - start
            delta = (sample_weights(model) - before).tolist()
            valid_loss = None
            if step == 1 or step % 5 == 0 or step == args.steps:
                model.eval()
                with torch.inference_mode():
                    vx, vy = validation
                    valid_loss = next_token_loss(model(vx), vy).item()
                model.train()
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            gb = rss * (1 if sys.platform == "darwin" else 1024) / 1e9
            tokens = length * 8 * 2
            history.append(dict(step=step, loss=train_loss, valid=valid_loss, delta=delta,
                                ram=gb, speed=tokens/elapsed, tokens=step*tokens))
            if step % 25 == 0 or step == args.steps:
                checkpoint(folder, model, step, signature)
            publish(folder, history, "Entrenando", args.steps)
        publish(folder, history, "Completado", args.steps)
    except KeyboardInterrupt:
        publish(folder, history, "Interrumpido", args.steps)
    except Exception:
        publish(folder, history, "Error de entrenamiento", args.steps)
        raise


if __name__ == "__main__":
    main()
