#!/bin/zsh
set -eu
lanzador="${0:A:h}/../Lynx-80M-v0.1/Probar-Lynx-v0.1.command"
if [[ ! -x "$lanzador" ]]; then
    print -u2 'Coloca la carpeta entrenada Lynx-80M-v0.1 junto al repositorio para abrir el chat.'
    exit 1
fi
exec "$lanzador"
