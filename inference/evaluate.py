"""Genera respuestas reproducibles para las veinte pruebas reservadas de Lynx."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from inference.generate import encode_turn, generate, load_checkpoint
from tokenizer.prepare import ROOT

SUITE = ROOT / "evals/lynx-es.json"
MAX_NEW_TOKENS = 20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, tokenizer, step, tokens = load_checkpoint(args.checkpoint)
    source = SUITE.read_bytes()
    answers = []
    for case in json.loads(source):
        history = []
        if "context" in case:
            user, assistant = case["context"]
            history.append(encode_turn(tokenizer, "user", user) + encode_turn(tokenizer, "assistant", assistant))
        rng = torch.Generator().manual_seed(7)
        answer, _ = generate(model, tokenizer, case["prompt"], history,
                             max_new_tokens=MAX_NEW_TOKENS, generator=rng)
        answers.append({**case, "answer": answer})
        print(case["id"], repr(answer), flush=True)
    data = {"step": step, "tokens": tokens, "suite_sha256": hashlib.sha256(source).hexdigest(),
            "sampling": {"seed_per_case": 7, "temperature": 0.9, "top_k": 40,
                         "max_new_tokens": MAX_NEW_TOKENS}, "answers": answers}
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
