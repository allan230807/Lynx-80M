"""Avatar ASCII estático de Lynx para la terminal."""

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


def render_ascii(width: int = 64) -> str:
    """Devuelve el retrato monocromático usando solo caracteres ASCII."""
    if width not in (48, 64):
        raise ValueError("El ancho ASCII debe ser 48 o 64 columnas")
    return Path(__file__).with_name(f"lynx-{width}.txt").read_text(
        encoding="ascii"
    ).rstrip("\n")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--compact", action="store_true", help="Usar el retrato pequeño.")
    parser.add_argument("--truecolor", action="store_true", help="Mostrar la variante Unicode a color.")
    parser.add_argument("--color", action="store_true", help="Mostrar ASCII fino en color.")
    args = parser.parse_args()
    size = shutil.get_terminal_size()
    if args.color:
        for cols, rows in ((96, 42), (72, 32), (52, 23)):
            if (not args.compact or cols <= 72) and cols <= size.columns and rows < size.lines:
                path = Path(__file__).with_name(f"lynx-fino-{cols}.ansi")
                sys.stdout.write(path.read_text(encoding="ascii"))
                return
        parser.exit(1, "Amplía la terminal a 52 columnas y 24 filas para ver el avatar.\n")
    normal, compact = (48, 36) if args.truecolor else (64, 48)
    max_rows = 24 if args.truecolor else 30
    use_compact = args.compact or size.columns <= normal or size.lines <= max_rows + 1
    width = compact if use_compact else normal
    if sys.stdout.isatty() and size.columns < width:
        parser.exit(1, f"Amplía la terminal a {width} columnas para ver el avatar.\n")
    print(render(width) if args.truecolor else render_ascii(width))


if __name__ == "__main__":
    main()
