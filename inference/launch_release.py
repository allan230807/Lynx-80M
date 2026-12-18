"""Abre la instantánea pública de Lynx con otra descarga solo si hace falta."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("release.json")
RELEASES = "https://github.com/allan230807/Lynx-80M/releases/download"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint(manifest):
    tag = manifest["tag"]
    asset = manifest["asset"]
    size = manifest["size_bytes"]
    sha256 = manifest["sha256"]
    if (not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+-preview\.t1\.[0-9]+", tag)
            or asset != "lynx-80m-t1.pt" or type(size) is not int or not 0 < size < 2**30
            or not re.fullmatch(r"[0-9a-f]{64}", sha256)):
        raise ValueError("El manifiesto de la versión no es válido.")
    folder = ROOT / "runs" / "releases" / tag
    weights = folder / asset
    if weights.is_file() and weights.stat().st_size == size and digest(weights) == sha256:
        return weights
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Descargando Lynx {tag} · {size / 2**20:.0f} MiB", flush=True)
    with TemporaryDirectory(prefix="descarga-", dir=folder) as directory:
        partial = Path(directory) / asset
        checked = hashlib.sha256()
        received = 0
        with urlopen(f"{RELEASES}/{tag}/{asset}", timeout=45) as response, partial.open("wb") as stream:
            while data := response.read(1024 * 1024):
                received += len(data)
                if received > size:
                    raise ValueError("La descarga excede el tamaño anunciado.")
                checked.update(data)
                stream.write(data)
        if received != size or checked.hexdigest() != sha256:
            raise ValueError("La descarga no coincide con el tamaño o la huella de la versión.")
        partial.replace(weights)
    return weights


def main():
    try:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        path = checkpoint(manifest)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise SystemExit(f"No pude abrir esta versión de Lynx. {exc}") from exc
    os.chdir(ROOT)
    os.execv(sys.executable, [sys.executable, "-m", "inference.try_model", str(path), "--local"])


if __name__ == "__main__":
    main()
