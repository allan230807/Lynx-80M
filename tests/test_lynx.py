"""Contratos del modelo. Ejecutar python -m unittest discover -s tests -v."""

import io
import unittest

import torch
from torch.nn import functional as F

from model.lynx import LynxConfig, LynxLM, next_token_loss


class LynxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(6)

    def setUp(self):
        torch.manual_seed(7)
        self.cfg = LynxConfig(vocab_size=32, d_model=16, n_heads=2,
                              n_layers=2, d_ff=32, max_seq_len=8)
        self.net = LynxLM(self.cfg)
        self.ids = torch.randint(0, 32, (2, 8))

    def test_attention_matches_lower_triangle(self):
        attn = self.net.blocks[0].attn
        x = self.net.embedding(self.ids)
        q, k, v = (p.reshape(2, 8, 2, 8).transpose(1, 2)
                   for p in attn.qkv(x).chunk(3, dim=-1))
        q, k = self.net.rope(q), self.net.rope(k)
        scores = q @ k.transpose(-2, -1) / 8**0.5
        allowed = torch.ones(8, 8, dtype=torch.bool).tril()
        weights = scores.masked_fill(~allowed, float("-inf")).softmax(-1)
        expected = attn.output((weights @ v).transpose(1, 2).reshape(2, 8, 16))
        torch.testing.assert_close(attn(x, self.net.rope), expected)

    def test_position_and_normalization(self):
        x = torch.zeros(1, 1, 2, 8)
        x[..., 0] = 1
        rotated = self.net.rope(x)
        torch.testing.assert_close(rotated[:, :, 0], x[:, :, 0])
        angle = torch.tensor(1.0)
        torch.testing.assert_close(rotated[0, 0, 1, [0, 4]],
                                   torch.stack((angle.cos(), angle.sin())))
        v = torch.arange(16, dtype=torch.float32)
        torch.testing.assert_close(self.net.final_norm(v), v / (v.square().mean() + 1e-5).sqrt())

    def test_future_and_last_position(self):
        prefix = self.net(self.ids[:, :4])
        full = self.net(self.ids)
        torch.testing.assert_close(prefix, full[:, :4])
        torch.testing.assert_close(self.net(self.ids, last_only=True), full[:, -1:])
        self.assertEqual(full.shape, (2, 8, 32))

    def test_accumulation_and_ignored_targets(self):
        x, y = self.ids[:, :-1], self.ids[:, 1:].clone()
        y[:, 0] = -100
        logits = self.net(x)
        loss = next_token_loss(logits, y)
        torch.testing.assert_close(loss, F.cross_entropy(logits[:, 1:].reshape(-1, 32),
                                                        y[:, 1:].reshape(-1)))
        loss.backward()
        expected = [p.grad.clone() for p in self.net.parameters()]
        self.net.zero_grad(set_to_none=True)
        for row in range(2):
            (next_token_loss(self.net(x[row:row+1]), y[row:row+1]) / 2).backward()
        for parameter, grad in zip(self.net.parameters(), expected):
            torch.testing.assert_close(parameter.grad, grad)

    def test_learning_and_reload(self):
        ids = torch.arange(9).unsqueeze(0)
        x, y = ids[:, :-1], ids[:, 1:]
        opt = torch.optim.AdamW(self.net.parameters(), lr=0.01)
        first = next_token_loss(self.net(x), y).item()
        for _ in range(24):
            opt.zero_grad(set_to_none=True)
            next_token_loss(self.net(x), y).backward()
            opt.step()
        self.assertLess(next_token_loss(self.net(x), y).item(), first * 0.4)
        buf = io.BytesIO()
        torch.save(self.net.state_dict(), buf)
        buf.seek(0)
        clone = LynxLM(self.cfg)
        clone.load_state_dict(torch.load(buf, weights_only=True))
        self.assertIs(clone.lm_head.weight, clone.embedding.weight)
        torch.testing.assert_close(clone(x), self.net(x))

    def test_invalid_inputs(self):
        for bad in (torch.zeros(2, 9, dtype=torch.long), self.ids[:, :0], self.ids[:0],
                    self.ids[0], self.ids.float()):
            with self.assertRaises(ValueError):
                self.net(bad)
        with self.assertRaises(ValueError):
            LynxConfig(d_model=15, n_heads=3)
        logits = self.net(self.ids)
        for bad_targets in (self.ids[:, :1], self.ids.float(), torch.full_like(self.ids, -100)):
            with self.assertRaises(ValueError):
                next_token_loss(logits, bad_targets)
