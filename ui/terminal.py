"""Interfaz de Terminal para el chat local de Lynx."""

import curses
import os
import subprocess
import textwrap
import unicodedata

from ui.avatar_8bit import COLORS, SIZE, pixels


def cell_width(char):
    if unicodedata.combining(char):
        return 0
    return 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1


def fit(text, limit):
    width = 0
    for i, char in enumerate(text):
        width += cell_width(char)
        if width > limit:
            return text[:i]
    return text


def transcript_lines(title, text, width):
    """Conservar la sangría y distinguir los bloques de código de Markdown."""
    yield title, "title"
    fence = None
    for line in text.expandtabs(4).splitlines():
        stripped = line.lstrip()
        if fence is not None and stripped.startswith(fence) and not stripped[len(fence):].strip():
            fence = None
            continue
        if fence is None and stripped.startswith(("~~~", "```")):
            marker = stripped[0]
            count = len(stripped) - len(stripped.lstrip(marker))
            fence = marker * count
            language = stripped[count:].strip()
            yield "  " + (language or "Código"), "muted"
            continue
        if fence:
            if not line:
                yield "", "code"
            while line:
                part = fit(line, width - 2)
                yield "  " + part, "code"
                line = line[len(part):]
        else:
            for part in textwrap.wrap(line, width=max(1, width // 2 if
                                      any(cell_width(c) == 2 for c in line) else width)) or [""]:
                yield part, "text"
    yield "", "text"


class Terminal:
    def __init__(self, screen, checkpoint, commands):
        self.screen = screen
        self.checkpoint = checkpoint
        self.pose, self.status = "neutral", "Listo"
        self.online = True
        self.messages = []
        self.pending = None
        self.prompts = []
        self.offset = 0
        self.buffer = ""
        self.cursor = 0
        self.commands = commands
        self.selection = 0
        self.pairs = {}
        self.colors = "NO_COLOR" not in os.environ and curses.has_colors()
        if self.colors:
            curses.start_color()
            curses.use_default_colors()
        self.render()

    def attr(self, foreground, background=-1):
        if not self.colors:
            return curses.A_NORMAL
        key = foreground, background
        if key not in self.pairs:
            index = len(self.pairs) + 1
            if index >= curses.COLOR_PAIRS or max(key) >= curses.COLORS:
                return curses.A_NORMAL
            curses.init_pair(index, *key)
            self.pairs[key] = curses.color_pair(index)
        return self.pairs[key]

    def put(self, y, x, text, style=0):
        height, cols = self.screen.getmaxyx()
        if y >= height or x >= cols - 1:
            return
        self.screen.addstr(y, x, fit(text, cols - x - 1), style)

    def avatar_color(self, pixel):
        if self.colors and curses.COLORS >= 256:
            return COLORS.get(pixel, -1)
        return {"#": 0, "o": 3, "+": 7}.get(pixel, -1)

    def avatar(self):
        rows = pixels(self.pose) + [["."] * SIZE]
        for y, (upper, lower) in enumerate(zip(rows[::2], rows[1::2]), start=1):
            for x, (top, bottom) in enumerate(zip(upper, lower), start=2):
                if top != ".":
                    self.put(y, x, "▀", self.attr(self.avatar_color(top), self.avatar_color(bottom)))
                elif bottom != ".":
                    self.put(y, x, "▄", self.attr(self.avatar_color(bottom)))

    def matches(self):
        if self.buffer.startswith("/") and " " not in self.buffer:
            return [command for command in self.commands if command[0].startswith(self.buffer)]
        return []

    def choose(self, matches):
        name, _, has_argument = matches[self.selection]
        self.buffer = name + (" " if has_argument else "")
        self.cursor = len(self.buffer)
        self.selection = 0

    def render(self):
        screen = self.screen
        height, cols = screen.getmaxyx()
        screen.erase()
        if height < 7 or cols < 18:
            self.put(0, 0, "Amplía la ventana.")
            screen.refresh()
            return
        accent = self.attr(6) | curses.A_BOLD
        muted = curses.A_DIM
        full = height >= 16 and cols >= 42
        x = SIZE + 5 if full else 2
        if full:
            self.avatar()
        self.put(1, x, "LYNX", accent)
        self.put(2, x, self.checkpoint, muted)
        self.put(3, x, self.status, curses.A_BOLD)
        if full:
            self.put(5, x, "Web automática" if self.online else "Web desactivada", muted)
        start = 9 if full else 4
        divider = height - 3
        self.put(divider, 1, "─" * (cols - 2), muted)
        width = cols - 4
        styles = {"title": accent, "text": 0, "muted": muted, "code": self.attr(3)}
        lines = []
        for title, message in self.messages:
            lines.extend(transcript_lines(title, message, width))
        if self.pending:
            lines.extend(transcript_lines("Lynx · escribiendo", self.pending, width))
        matches = self.matches()
        menu_height = min(len(matches), max(0, divider - start))
        visible = divider - start - menu_height
        self.offset = min(self.offset, max(0, len(lines) - visible))
        end = len(lines) - self.offset
        for y, (line, kind) in enumerate(lines[max(0, end - visible):end], start=start):
            self.put(y, 2, line, styles[kind])
        if menu_height:
            first = max(0, self.selection - menu_height + 1)
            for i, (name, description, _) in enumerate(matches[first:first + menu_height], start=first):
                style = curses.A_REVERSE if i == self.selection else accent
                y = divider - menu_height + i - first
                self.put(y, 2, f"{name:<9} {description}", style)
        footer = "↑ ↓ elegir    Tab completar" if matches else "Re Pág y Av Pág · historial"
        self.put(height - 1, 2, footer, muted)
        self.put(height - 2, 2, "Tú ›", accent)
        left = 0
        capacity = max(1, cols - 8)
        before = self.buffer[:self.cursor]
        before_width = sum(map(cell_width, before))
        while before_width >= capacity:
            before_width -= cell_width(before[left])
            left += 1
        self.put(height - 2, 7, self.buffer[left:])
        screen.move(height - 2, 7 + before_width)
        screen.refresh()

    def read(self):
        self.buffer, self.cursor = "", 0
        self.selection = 0
        position = len(self.prompts)
        saved = ""
        self.render()
        while True:
            key = self.screen.get_wch()
            matches = self.matches()
            previous = self.buffer
            if key in ("\n", "\r", curses.KEY_ENTER):
                if matches and all(self.buffer != name for name, _, _ in matches):
                    self.choose(matches)
                    self.render()
                    continue
                text = self.buffer
                self.buffer, self.cursor = "", 0
                if text.strip() and (not self.prompts or self.prompts[-1] != text):
                    self.prompts.append(text)
                return text
            if key == "\x04" and not self.buffer:
                raise EOFError
            if key in ("\b", "\x7f", curses.KEY_BACKSPACE) and self.cursor:
                self.buffer = self.buffer[:self.cursor - 1] + self.buffer[self.cursor:]
                self.cursor -= 1
            elif key == curses.KEY_DC:
                self.buffer = self.buffer[:self.cursor] + self.buffer[self.cursor + 1:]
            elif key == curses.KEY_LEFT:
                self.cursor = max(0, self.cursor - 1)
            elif key == curses.KEY_RIGHT:
                self.cursor = min(len(self.buffer), self.cursor + 1)
            elif key in ("\x01", curses.KEY_HOME):
                self.cursor = 0
            elif key in ("\x05", curses.KEY_END):
                self.cursor = len(self.buffer)
            elif key == "\t" and matches:
                self.choose(matches)
            elif key in (curses.KEY_UP, curses.KEY_DOWN) and matches:
                direction = -1 if key == curses.KEY_UP else 1
                self.selection = (self.selection + direction) % len(matches)
            elif key in (curses.KEY_UP, curses.KEY_DOWN) and self.prompts:
                if position == len(self.prompts):
                    saved = self.buffer
                direction = -1 if key == curses.KEY_UP else 1
                position = max(0, min(len(self.prompts), position + direction))
                self.buffer = self.prompts[position] if position < len(self.prompts) else saved
                self.cursor = len(self.buffer)
            elif key in (curses.KEY_PPAGE, curses.KEY_NPAGE):
                direction = 1 if key == curses.KEY_PPAGE else -1
                self.offset = max(0, self.offset + direction * max(1, self.screen.getmaxyx()[0] - 13))
            elif isinstance(key, str) and key.isprintable():
                self.buffer = self.buffer[:self.cursor] + key + self.buffer[self.cursor:]
                self.cursor += 1
            if self.buffer != previous:
                self.selection = 0
            self.render()

    def activity(self, pose, status):
        self.pose, self.status = pose, status
        self.pending = None
        self.render()

    def output(self, title, text):
        self.messages.append((title, text))
        self.offset = 0
        self.render()

    def web_mode(self, online):
        self.online = online
        self.render()

    def clear(self):
        self.messages.clear()
        self.offset = 0
        self.activity("neutral", "Listo")

    def progress(self, text, count, code=False):
        self.pose = "focus" if code else "speaking"
        self.status = f"{'Generando código' if code else 'Escribiendo'} · {count} tokens"
        self.pending = text
        self.render()

    def shell(self):
        shell = os.environ.get("SHELL") or "/bin/zsh"
        self.activity("focus", "Shell activa")
        curses.def_prog_mode()
        curses.endwin()
        try:
            print("\nLynx · shell local activa. Escribe exit para volver al chat.\n", flush=True)
            return subprocess.call([shell, "-i"])
        finally:
            curses.reset_prog_mode()
            self.screen.keypad(True)
            self.screen.clearok(True)
            self.activity("neutral", "Listo")
