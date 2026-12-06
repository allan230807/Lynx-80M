"""Avatar estático de Lynx para terminales Unicode con color de 24 bits."""

from argparse import ArgumentParser
from pathlib import Path
import shutil
import sys

RESET = "\x1b[0m"


def pixels(width: int) -> list[tuple[int, int, int]]:
    """Carga el mapa RGB PPM, con un píxel por medio carácter."""
    path = Path(__file__).with_name(f"lynx-{width}.ppm")
    header = f"P6\n{width} {width}\n255\n".encode()
    data = path.read_bytes()
    if not data.startswith(header) or len(data) != len(header) + 3 * width**2:
        raise ValueError(f"Mapa RGB inválido: {path.name}")
    rgb = iter(data[len(header):])
    return list(zip(rgb, rgb, rgb, strict=True))


def render(width: int = 48) -> str:
    """Combina los píxeles superior e inferior de cada celda con ▀."""
    if width not in (36, 48):
        raise ValueError("El ancho debe ser 36 o 48 columnas")
    rgb = pixels(width)
    rows = []
    for row in range(0, width, 2):
        line = []
        previous = None
        for col in range(width):
            pair = rgb[row * width + col], rgb[(row + 1) * width + col]
            if pair != previous:
                (r, g, b), (br, bg, bb) = pair
                line.append(f"\x1b[38;2;{r};{g};{b};48;2;{br};{bg};{bb}m")
                previous = pair
            line.append("▀")
        rows.append("".join(line) + RESET)
    return "\n".join(rows)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--compact", action="store_true", help="Usar 36 × 18 celdas.")
    args = parser.parse_args()
    size = shutil.get_terminal_size()
    width = 36 if args.compact or size.columns <= 48 or size.lines <= 24 else 48
    if sys.stdout.isatty() and size.columns < width:
        parser.exit(1, "Amplía la terminal a 36 columnas para ver el avatar.\n")
    print(render(width))


if __name__ == "__main__":
    main()
