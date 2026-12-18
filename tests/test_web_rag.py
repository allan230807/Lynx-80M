import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from tokenizers import Tokenizer
from inference import try_model
from inference.web_rag import LiteResults, SearchUnavailable, Source, needs_search
from tokenizer.prepare import MODEL


class RagTests(unittest.TestCase):
    def test_routing(self):
        for question in ("¿Cómo estás?", "¿Qué te dije antes?", "¡Hola!", "¿Qué opinas de mi idea?"):
            self.assertFalse(needs_search(question), question)
        for question in ("¿Por qué Marte es rojo?", "Última versión de Python", "Cuánto cuesta el oro"):
            self.assertTrue(needs_search(question), question)

    def test_result_pairs(self):
        parser = LiteResults()
        parser.feed("""
          <a class="result-link" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org">Marte</a>
          <td class="result-snippet">Óxido de <b>hierro</b>.</td>
          <a class="result-link" href="javascript:bad">Otro</a><td class="result-snippet">X</td>
          <a class="result-link" href="https://example.org">Duplicado</a><td class="result-snippet">Y</td>
        """)
        self.assertEqual(parser.sources, [Source("Marte", "https://example.org", "Óxido de hierro.")])

    def test_web_context(self):
        tok = Tokenizer.from_file(str(MODEL))
        tok.encode_special_tokens = True
        model = SimpleNamespace(config=SimpleNamespace(max_seq_len=128))
        sample = Source("Marte", "https://example.org", "Su superficie contiene hierro.")
        with patch.object(try_model, "search", return_value=[sample]) as lookup, patch.object(
                try_model, "generate", return_value=("Respuesta", [])) as generate:
            _, _, shown = try_model.web_answer(model, tok, "¿Por qué es rojo?", [])
            lookup.assert_called_once_with("¿Por qué es rojo?")
            self.assertEqual(shown, [sample])
            prefix = generate.call_args.kwargs["web_prefix"]
            self.assertIn("contiene hierro", tok.decode(prefix))
            self.assertLess(len(prefix) + 32, 128)

    def test_local_then_uncertainty_then_network_failure(self):
        inputs = ["/local", "/buscar Marte", "¿Qué es Marte?", "/auto",
                  "Háblame de Marte", "/salir"]
        with patch("builtins.input", side_effect=inputs), patch.object(
                try_model, "generate", return_value=("No lo sé", [])) as generate, patch.object(
                try_model, "search", side_effect=SearchUnavailable("Sin conexión")) as lookup:
            tok = Tokenizer.from_file(str(MODEL))
            with redirect_stdout(io.StringIO()) as output:
                try_model.chat(SimpleNamespace(config=SimpleNamespace(max_seq_len=4096)), tok, "", False)
            self.assertEqual(generate.call_count, 2)
            lookup.assert_called_once_with("Háblame de Marte")
            self.assertIn("Sin conexión", output.getvalue())
