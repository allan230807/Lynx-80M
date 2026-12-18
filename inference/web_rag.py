"""Recuperación web ligera para el chat. Solo sale del equipo la consulta del turno."""
import re
import unicodedata
from dataclasses import dataclass
from html.parser import HTMLParser
from http.client import HTTPException
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class Source:
    title: str
    url: str
    snippet: str


class SearchUnavailable(Exception):
    """El buscador no pudo proporcionar evidencia utilizable."""


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFD", text.casefold())
                   if not unicodedata.combining(c)).strip(" ¡!¿?.")


def personal_turn(text):
    question = normalized(text)
    return bool(re.fullmatch(r"(hola[, ]+)?(como (estas|te va|te llamas)|que tal|quien eres)", question)
                or re.search(r"\b(mi nombre|mi color favorito|te (dije|conte)|me (llamo|siento)|"
                             r"que (opinas|piensas|me recomiendas)|puedes ayudarme)\b", question))


def needs_search(text):
    """Las reglas indican necesidad de evidencia, sin estimar confianza neuronal."""
    question = normalized(text)
    if personal_turn(text):
        return False
    if re.search(r"\b(busca en internet|investiga|buscame|que es|quien (es|fue)|"
                 r"como funciona|cuando (fue|es)|que significa|por que|cuanto cuesta|"
                 r"ultima version|noticias|cotizacion|pronostico|clima de hoy|precio actual)\b", question):
        return True
    if re.match(r"^(que|cual|quien|cuanto|cuanta|cuando|donde|explicame|define)\b", question):
        return True
    return "?" in text and not re.search(
        r"\b(puedes|podrias|opinas|crees|recuerdas|ayudas|recomiendas|parece)\b", question)


def admits_uncertainty(answer):
    return bool(re.search(r"\b(no (lo se|estoy segur[oa]|tengo (ese dato|informacion))|"
                          r"desconozco)\b", normalized(answer)))


def visible(text):
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())


def destination(href):
    # Lite usa enlaces directos o un envoltorio /l/?uddg=... del buscador.
    try:
        parts = urlsplit(href)
        if parts.hostname in (None, "duckduckgo.com", "lite.duckduckgo.com") and parts.path == "/l/":
            href = parse_qs(parts.query).get("uddg", [""])[0]
            parts = urlsplit(href)
        if (parts.scheme in ("https", "http") and parts.hostname and not parts.username
                and all(c.isprintable() and not c.isspace() for c in href)):
            return href
    except ValueError:
        pass
    return ""


class LiteResults(HTMLParser):
    """Asocia cada extracto con el enlace que le precede."""
    def __init__(self):
        super().__init__()
        self.sources = []
        self.pending = None
        self.tag = None
        self.parts = []
        self.url = ""

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = (attrs.get("class") or "").split()
        if tag == "a" and "result-link" in classes:
            self.pending = None
            self.url = destination(attrs.get("href") or "")
            self.tag, self.parts = tag, []
        elif tag == "td" and "result-snippet" in classes and self.pending:
            self.tag, self.parts = tag, []

    def handle_data(self, data):
        if self.tag:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if self.tag != tag:
            return
        text = visible("".join(self.parts))
        if tag == "a":
            self.pending = (text[:150], self.url) if text and self.url else None
        elif self.pending:
            title, url = self.pending
            if text and url not in {source.url for source in self.sources}:
                self.sources.append(Source(title, url, text[:400]))
            self.pending = None
        self.tag = None


def search(query):
    if len(query) > 600:
        raise SearchUnavailable("La consulta supera los 600 caracteres. Acórtala o usa /local.")
    params = urlencode({"q": query, "kl": "es-es"})
    request = Request("https://lite.duckduckgo.com/lite/?" + params, headers={
        "User-Agent": "Lynx-80M/0.1 (+https://github.com/allan230807/Lynx-80M)"})
    try:
        with urlopen(request, timeout=6) as response:
            if response.status != 200:
                raise SearchUnavailable("El buscador no está disponible en este momento.")
            html = response.read(512_001)
    except (OSError, HTTPException) as exc:
        raise SearchUnavailable("No pude conectar con el buscador.") from exc
    if len(html) > 512_000:
        raise SearchUnavailable("El buscador devolvió una página demasiado grande.")
    parser = LiteResults()
    parser.feed(html.decode("utf-8", errors="replace"))
    parser.close()
    if not parser.sources:
        raise SearchUnavailable("No encontré fragmentos web utilizables para esa consulta.")
    return parser.sources[:3]
