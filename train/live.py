"""Entrenamiento causal piloto en CPU y panel local con mediciones por paso."""
import argparse
import math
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


def batch(stream, rng, length, size=8):
    # Copiar solo las ventanas del microbatch; los dos archivos completos quedan mapeados a disco.
    starts = rng.integers(0, len(stream) - length, size=size)
    windows = np.stack([stream[i:i+length+1] for i in starts])
    ids = torch.from_numpy(windows.astype(np.int64))
    return ids[:, :-1], ids[:, 1:]


def sample_weights(model):
    # Las mismas 32 coordenadas de la proyección Q en cada paso y cada bloque.
    return torch.stack([b.attn.qkv.weight.detach()[0, :32].clone() for b in model.blocks])


def publish(folder, history, status, steps, token_goal=None, validation_label=None):
    data = {"history": history, "status": status, "goal": steps,
            "token_goal": token_goal, "validation_label": validation_label}
    tmp = folder / "state.tmp"
    tmp.write_text("window.lynxUpdate(" + json.dumps(data, allow_nan=False) + ");")
    tmp.replace(folder / "state.js")


def checkpoint(folder, model, step, signature, opt, rng, tokens):
    temp = folder / "weights.tmp"
    torch.save({"model": model.state_dict(), "step": step, "tokenizer_sha256": signature,
                "optimizer": opt.state_dict(), "rng": rng.bit_generator.state,
                "tokens": tokens}, temp)
    temp.replace(folder / "weights.pt")


@torch.inference_mode()
def evaluate(model, batches):
    model.eval()
    try:
        return float(np.mean([next_token_loss(model(x), y).item() for x, y in batches]))
    finally:
        model.train()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--open", action="store_true", help="Abrir el panel al comenzar")
    parser.add_argument("--resume", type=Path, help="Continuar desde estos pesos")
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--accumulate", type=int, default=2, help="Microlotes por paso de AdamW")
    parser.add_argument("--lr", type=float, help="Tasa de aprendizaje, incluso al reanudar")
    parser.add_argument("--foreach", action="store_true", help="Agrupar operaciones de AdamW")
    parser.add_argument("--until-tokens", type=int, help="Detenerse en este total acumulado de tokens")
    parser.add_argument("--tensorboard", action="store_true", help="Registrar métricas en TensorBoard")
    args = parser.parse_args()
    if not 1 <= args.length <= 4096 or args.micro_batch < 1:
        parser.error("Se requiere una longitud 1..4096 y un microbatch positivo.")
    if args.steps < 1 or args.accumulate < 1:
        parser.error("--steps y --accumulate deben ser positivos.")
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("--lr debe ser un número positivo y finito.")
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
    first_step, processed = 0, 0
    if args.resume:
        saved = torch.load(args.resume, weights_only=True, map_location="cpu")
        if saved["tokenizer_sha256"] != signature:
            parser.error("El checkpoint corresponde a otro tokenizador.")
        model.load_state_dict(saved["model"])
        first_step = saved["step"]
        # El piloto original procesaba 8 × 64 × 2 objetivos por paso.
        processed = saved.get("tokens", first_step * 1024)
        if "optimizer" in saved:
            opt.load_state_dict(saved["optimizer"])
            rng.bit_generator.state = saved["rng"]
        else:
            rng = np.random.default_rng(42 + first_step)
            print("Pesos recuperados. AdamW empieza con momentos nuevos.", flush=True)
        del saved
    for group in opt.param_groups:
        if args.foreach:
            group["foreach"] = True
        if args.lr is not None:
            group["lr"] = args.lr
    summary_writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        summary_writer = SummaryWriter
    per_position = args.accumulate * args.micro_batch
    per_step = per_position * args.length
    token_goal = args.until_tokens
    if token_goal is None:
        goal = first_step + args.steps
    else:
        remaining = token_goal - processed
        if remaining <= 0 or remaining % per_position:
            parser.error(f"El objetivo debe superar el total guardado por un múltiplo de {per_position}.")
        goal = first_step + math.ceil(remaining / per_step)
    validation_rng = np.random.default_rng(17)
    if token_goal is None:
        validation = [batch(streams["valid"], validation_rng, 64) for _ in range(16)]
        validation_label = "La validación usa las mismas 128 ventanas de 64 tokens."
    else:
        validation = [batch(streams["valid"], validation_rng, 512, size=2) for _ in range(16)]
        validation_label = "La validación usa las mismas 32 ventanas de 512 tokens."
    save_interval = 100 if token_goal is not None else 25
    eval_interval = 100 if token_goal is not None else 10
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    folder = Path(mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=runs))
    page = folder / "index.html"
    shutil.copyfile(Path(__file__).with_name("monitor.html"), page)
    history = []
    writer = summary_writer(log_dir=str(folder / "tensorboard"), flush_secs=15) if summary_writer else None
    publish(folder, history, "Entrenando", goal, token_goal, validation_label)
    print(page, flush=True)
    if args.open:
        webbrowser.open(page.as_uri())
    dialogues = None
    if writer:
        from tokenizers import Tokenizer
        from train.dialogue_eval import dialogue_batches

        tokenizer = Tokenizer.from_file(str(MODEL))
        dialogues = dialogue_batches(tokenizer)
    try:
        if writer:
            writer.add_scalar("Pérdida/validación", evaluate(model, validation), processed)
            writer.add_scalar("Diálogos/pérdida sobre respuestas de referencia",
                              evaluate(model, dialogues), processed)
            writer.flush()
        best = float("inf")
        for step in range(first_step + 1, goal + 1):
            length = args.length if token_goal is None else min(args.length, (token_goal - processed) // per_position)
            tokens = length * per_position
            start = time.perf_counter()
            before = sample_weights(model)
            opt.zero_grad(set_to_none=True)
            train_loss = 0.
            for _ in range(args.accumulate):
                x, y = batch(streams["train"], rng, length, args.micro_batch)
                loss = next_token_loss(model(x), y) / args.accumulate
                train_loss += loss.item()
                loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            elapsed = time.perf_counter() - start
            delta = (sample_weights(model) - before).tolist()
            valid_loss = None
            if step == first_step + 1 or step % eval_interval == 0 or step == goal:
                valid_loss = evaluate(model, validation)
                if valid_loss < best:
                    best = valid_loss
                    temp = folder / "best.tmp"
                    torch.save({"model": model.state_dict(), "step": step, "tokenizer_sha256": signature,
                                "tokens": processed + tokens}, temp)
                    temp.replace(folder / "best.pt")
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            gb = rss * (1 if sys.platform == "darwin" else 1024) / 1e9
            processed += tokens
            if writer:
                writer.add_scalar("Pérdida/entrenamiento", train_loss, processed)
                writer.add_scalar("Rendimiento/tokens por segundo", tokens / elapsed, processed)
                writer.add_scalar("Recursos/pico RAM GB", gb, processed)
                writer.add_scalar("Optimización/norma del gradiente", norm.item(), processed)
                writer.add_scalar("Optimización/tasa de aprendizaje", opt.param_groups[0]["lr"], processed)
                if valid_loss is not None:
                    writer.add_scalar("Pérdida/validación", valid_loss, processed)
                    writer.add_scalar("Diálogos/pérdida sobre respuestas de referencia",
                                      evaluate(model, dialogues), processed)
            row = dict(step=step, loss=train_loss, valid=valid_loss, delta=delta,
                       ram=gb, speed=tokens/elapsed, tokens=processed)
            if step == first_step + 1 or step % save_interval == 0 or step == goal:
                checkpoint(folder, model, step, signature, opt, rng, processed)
                if writer:
                    writer.flush()
            # Conservar los pasos de validación y un resumen de la sesión larga.
            # TensorBoard registra todas las mediciones sin repetir el historial.
            if token_goal is None or valid_loss is not None or step % 25 == 0:
                history.append(row)
                visible = history
            else:
                visible = [*history, row]
            publish(folder, visible, "Entrenando", goal, token_goal, validation_label)
        status = "Pausado en 10 millones" if token_goal == 10_000_000 else "Completado"
        publish(folder, history, status, goal, token_goal, validation_label)
    except KeyboardInterrupt:
        publish(folder, history, "Interrumpido", goal, token_goal, validation_label)
    except Exception:
        publish(folder, history, "Error de entrenamiento", goal, token_goal, validation_label)
        raise
    finally:
        if writer:
            writer.close()


if __name__ == "__main__":
    main()
