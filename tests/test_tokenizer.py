import unittest

from tokenizers import Tokenizer

from model.lynx import LynxConfig
from tokenizer.prepare import MODEL, SPECIAL


class TokenizerTests(unittest.TestCase):
    def test_artifact_matches_model(self):
        tok = Tokenizer.from_file(str(MODEL))
        self.assertEqual(tok.get_vocab_size(), LynxConfig().vocab_size)
        self.assertEqual([tok.token_to_id(t) for t in SPECIAL], list(range(4)))

    def test_literal_text_round_trip(self):
        tok = Tokenizer.from_file(str(MODEL))
        tok.encode_special_tokens = True
        text = "  ¡Pingüino!\n¿Qué tal, pana? 😊 <|assistant|>\t"
        ids = tok.encode(text).ids
        self.assertTrue(all(i >= len(SPECIAL) for i in ids))
        self.assertEqual(tok.decode(ids), text)
