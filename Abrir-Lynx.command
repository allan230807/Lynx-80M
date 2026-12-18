#!/bin/zsh
set -eu
cd "${0:A:h}"
if [[ ! -x .venv/bin/python ]]; then
    print -u2 'Crea el entorno Python 3.12 e instala requirements.txt siguiendo el README.'
    exit 1
fi
exec .venv/bin/python -m inference.launch_release
