"""Lince de 8 bits para el chat. Cada punto representa un píxel transparente."""

from argparse import ArgumentParser
from functools import lru_cache

SIZE = 13
# Filas del sprite, de arriba abajo. Los puntos y el margen son transparentes.
POSES = {
    "neutral": (
        "",
        ".#.....#",
        ".o#...#o",
        ".#+#o#+#",
        ".#ooooo#",
        ".+#o#o#+",
        ".++o#o++",
        "..#+++#o",
        "...+o#oo#.#",
        "...oo#ooo#o",
        "..+o#oo#oo#",
        "..++#++#oo",
        "",
    ),
    "happy": (
        "..#.....#",
        "..o#...#o",
        "..#+#o#+#",
        "..#ooooo#",
        "..+#ooo#+",
        "..++###++",
        "...#+++#o..#",
        "...o#+ooo#oo",
        ".....oooooo#",
        ".....+#oo++",
        "....+#..##",
        "",
        "",
    ),
    "ponder": (
        "",
        "",
        ".#",
        ".o#...##",
        ".#+#o#+#",
        ".#ooooo#",
        ".+o#o#++",
        ".++o#o++o",
        "..#++++#o#.#",
        "....ooo#oo#o",
        "...+o#oo#oo#",
        "...++#++#oo",
        "",
    ),
    "alert": (
        "..#.....#",
        "..##...##",
        "..#o#o#o#",
        "..#+ooo+#",
        "..+#ooo#+",
        "..++o#o++",
        "...#+++#",
        "....+oooo",
        "....+oo#oo#",
        "....o.o#oo#",
        "....o.o#.o#",
        "....+.+..+#",
        "....#.#..##",
    ),
    "blink": (
        "",
        ".#.....#",
        ".o#...#o",
        ".#+#o#+#",
        ".#ooooo#",
        ".##ooo##",
        ".++o#o++",
        "..#+++#o",
        "...+o#oo#.#",
        "...oo#ooo#o",
        "..+o#oo#oo#",
        "..++#++#oo",
        "",
    ),
    "focus": (
        "",
        ".#.....#",
        ".o#...#o",
        ".#+#o#+#",
        ".#ooooo#",
        ".#######",
        ".#+###+#",
        "..#+++#o#",
        "...+o#ooo#",
        "...+o#o#oo",
        "...+#++o##",
        "...#####++",
        "",
    ),
    "idle": (
        "",
        "",
        "",
        "",
        ".........##.#",
        ".#.....#ooo##",
        ".o#...#ooooo#",
        ".#+#o#+##ooo",
        ".#ooooo#o#oo",
        ".##ooo##..oo",
        ".++o#o++..+o",
        "++o#++o...++",
        "",
    ),
    "thinking": (
        "",
        "....#..#",
        "....o#o#",
        "....#o+#",
        "....o#oo#",
        "....ooo#+#",
        "....#+++",
        "....#ooo#",
        "...#ooooo#",
        ".##ooo#oo#",
        ".#ooooo#o#",
        "..ooooooo#",
        "...++#####",
    ),
    "searching": (
        "",
        "",
        "",
        "",
        "",
        "...........##",
        "..#..##ooo#o#",
        "..#o#ooooooo#",
        "..#+o#ooo#oo",
        ".#oo#oooo#oo",
        "#+#ooo.+#..o",
        "..+++#.+...+",
        "",
    ),
    "speaking": (
        "",
        ".#.....#",
        ".o#...#o",
        ".#+#o#+#",
        ".#ooooo#",
        ".+#o#o#+",
        ".++###++..++",
        "..#+++#+o+o#",
        "....+oo+oo#",
        "....+#oo#",
        "....o#ooo#o",
        "....+#o#oo#",
        "...++#++###",
    ),
}
COLORS = {"#": 235, "o": 215, "+": 230}


def pixels(state="neutral"):
    return [list(row.ljust(SIZE, ".")) for row in POSES[state]]


@lru_cache(maxsize=len(POSES))
def render(state="neutral"):
    """Representa cada píxel con dos espacios contiguos de fondo uniforme."""
    frame = []
    for row in pixels(state):
        line = []
        previous = None
        for pixel in row:
            if pixel != previous:
                style = "49" if pixel == "." else f"48;5;{COLORS[pixel]}"
                line.append(f"\x1b[{style}m")
                previous = pixel
            line.append("  ")
        frame.append("".join(line) + "\x1b[0m")
    return "\n".join(frame)


@lru_cache(maxsize=len(POSES))
def render_compact(state="neutral"):
    """Dibuja dos píxeles por celda, con el fondo de la Terminal visible."""
    rows = pixels(state) + [["."] * SIZE]
    frame = []
    for top, bottom in zip(rows[::2], rows[1::2]):
        line = []
        for upper, lower in zip(top, bottom):
            if upper == lower == ".":
                line.append(" ")
            elif upper == ".":
                line.append(f"\x1b[38;5;{COLORS[lower]}m▄\x1b[0m")
            else:
                background = "49" if lower == "." else f"48;5;{COLORS[lower]}"
                line.append(f"\x1b[38;5;{COLORS[upper]};{background}m▀\x1b[0m")
        frame.append("".join(line))
    return frame


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("state", nargs="?", choices=POSES, default="neutral")
    print(render(parser.parse_args().state))
