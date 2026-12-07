"""Entrena o carga el BPE de Lynx y codifica el archivo oficial de OpenAssistant."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from model.lynx import LynxConfig

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "tokenizer/lynx-bpe.json"
DATA = ROOT / "data/encoded"
SPECIAL = ["<|bos|>", "<|eot|>", "<|user|>", "<|assistant|>"]
SOURCE = "2ff4aa8999c911ffec7972ddf70359f220b3da184b731f3649f68b1391e19341"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def messages(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["lang"] == "es" and not row["deleted"] and row["text"].strip():
                tree = row["message_tree_id"].encode()
                split = "valid" if hashlib.sha256(tree).digest()[0] < 26 else "train"
                yield split, row["role"], row["text"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--fit", action="store_true", help="Crear el BPE cuando aún no exista")
    args = parser.parse_args()
    if digest(args.corpus) != SOURCE:
        parser.error("Se requiere 2023-04-12_oasst_all.messages.jsonl.gz original.")
    if DATA.exists() or (args.fit and MODEL.exists()):
        parser.error("El destino ya existe. Usa una copia nueva para regenerar los artefactos.")
    os.environ.setdefault("RAYON_NUM_THREADS", "6")
    size = LynxConfig().vocab_size
    with TemporaryDirectory(dir=ROOT / "data") as temp:
        stage = Path(temp)
        if args.fit:
            tok = Tokenizer(models.BPE())
            tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            tok.decoder = decoders.ByteLevel()
            trainer = trainers.BpeTrainer(vocab_size=size, min_frequency=2,
                special_tokens=SPECIAL, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
            tok.train_from_iterator((s for split, _, s in messages(args.corpus) if split == "train"),
                                    trainer=trainer)
            tok.save(str(stage / "tokenizer.json"))
        else:
            tok = Tokenizer.from_file(str(MODEL))
        if tok.get_vocab_size() != size or [tok.token_to_id(t) for t in SPECIAL] != list(range(4)):
            raise ValueError("Vocabulario incompatible con Lynx.")
        # Los controles se insertan como IDs. Un marcador literal en el texto es contenido.
        tok.encode_special_tokens = True
        stats = {split: {"messages": 0, "tokens": 0} for split in ("train", "valid")}
        encoded = stage / "encoded"
        encoded.mkdir()
        with (encoded / "train.bin").open("wb") as training, (encoded / "valid.bin").open("wb") as validation:
            for split, role, text in messages(args.corpus):
                content = tok.encode(text, add_special_tokens=False).ids
                if any(i < 4 for i in content) or tok.decode(content) != text:
                    raise ValueError("Falló la reversibilidad del texto.")
                ids = [0, {"prompter": 2, "assistant": 3}[role], *content, 1]
                target = training if split == "train" else validation
                target.write(np.asarray(ids, dtype="<u2").tobytes())
                stats[split]["messages"] += 1
                stats[split]["tokens"] += len(ids)
        if args.fit:
            (stage / "tokenizer.json").replace(MODEL)
        summary = {"source_sha256": SOURCE, "tokenizer_sha256": digest(MODEL), "splits": stats}
        (encoded / "manifest.json").write_text(json.dumps(summary, indent=2))
        encoded.rename(DATA)
        print(summary)


if __name__ == "__main__":
    main()
