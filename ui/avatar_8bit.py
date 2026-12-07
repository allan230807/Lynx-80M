"""Lince de 8 bits para el chat. Cada punto representa un píxel transparente."""

from argparse import ArgumentParser
from functools import lru_cache

SIZE = 20
BASE = (
    "..#.........#", "..##.......##", "...##.....##", "...#o#####o#",
    "...#+oo#oo+#", "...#oo#o#oo#", "..#oo+ooo+oo#", ".##+o##o##o+##",
    "..#++#ooo#++#", ".#+#++o#o++#+#", "..#+++#+#+++#", "...##+++++##",
    ".....#+++ooo##", ".....#++oooooo#", ".....#++ooo#ooo#..#",
    ".....#oo#ooo#oo#.#o#", ".....#oo#oo#ooo##o#", "....#++o#oo#ooo###",
    "....#++#++#+++o#", "....############",
)
# Cada trazo tiene origen (x, y). Las coordenadas comparten el anclaje de las patas.
STROKES = {
    "neutral": (),
    "happy": ((4, 7, "o#ooo#o"), (4, 8, "#+#o#+#"), (6, 10, "###"), (7, 11, "o")),
    "ponder": ((5, 6, "##"), (5, 7, "+#oo+#"), (5, 8, "++oo++"), (6, 10, "++#"),
               (14, 4, "+"), (16, 2, "++"), (17, 1, "+")),
    "alert": ((4, 7, "+#oo+#"), (4, 8, "++#o++#"), (6, 10, "+#+"),
              (16, 3, "+"), (16, 4, "+"), (16, 6, "+")),
    "blink": ((4, 7, "ooooooo"), (4, 8, "###o###")),
    "focus": ((3, 6, "####o####"), (3, 7, "#+o###o+#"), (3, 8, "####o####")),
    "idle": ((16, 14, "...."), (16, 15, "...."), (16, 16, "#o#."), (16, 17, "o##.")),
    "thinking": ((4, 7, "##ooo#o"), (4, 8, "++ooo++"), (6, 10, "+##"),
                 (14, 4, "+"), (16, 3, "+"), (18, 2, "+")),
    "searching": ((5, 7, "+#oo+#"), (14, 6, "o##o"), (14, 7, "#++#"), (14, 8, "#++#"),
                  (14, 9, "o##o"), (17, 10, "o#"), (18, 11, "o#")),
    "speaking": ((6, 10, "###"), (6, 11, "#+#"), (7, 12, "#")),
}
COLORS = {"#": 235, "o": 215, "+": 230}


def pixels(state="neutral"):
    rows = [list(row.ljust(SIZE, ".")) for row in BASE]
    for x, y, stroke in STROKES[state]:
        rows[y][x:x + len(stroke)] = stroke
    return rows


@lru_cache(maxsize=len(STROKES))
def render(state="neutral"):
    """Dibuja dos píxeles por celda y respeta el fondo actual de la terminal."""
    rows = pixels(state)
    frame = []
    for y in range(0, SIZE, 2):
        line = []
        for top, bottom in zip(rows[y], rows[y + 1]):
            if top == bottom == ".":
                line.append("\x1b[49m ")
            elif bottom == ".":
                line.append(f"\x1b[49;38;5;{COLORS[top]}m▀")
            elif top == ".":
                line.append(f"\x1b[49;38;5;{COLORS[bottom]}m▄")
            else:
                line.append(f"\x1b[38;5;{COLORS[top]};48;5;{COLORS[bottom]}m▀")
        frame.append("".join(line) + "\x1b[0m")
    return "\n".join(frame)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("state", nargs="?", choices=STROKES, default="neutral")
    print(render(parser.parse_args().state))
