"""Contratos del modelo. Ejecutar python -m unittest discover -s tests -v."""

import io
import unittest

import torch
from torch.nn import functional as F

from model.clause_memory import LynxClauseMemory
from model.lynx import LynxConfig, LynxLM, next_token_loss
from model.span_copy import LynxLinkedCopy, LynxScopedCopy, LynxSpanCopy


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

    def test_clause_memory_reads_only_completed_user_fragments(self):
        model = LynxClauseMemory(self.cfg, width=8).eval()
        model.load_state_dict(self.net.state_dict(), strict=False)
        model.memory_boundaries[1] = True
        input_ids = torch.tensor([[0, 2, 9, 1, 0, 3, 12, 1]])
        with torch.no_grad():
            torch.testing.assert_close(model(input_ids), self.net(input_ids))
            model.memory_output.weight.normal_()
            hidden, attention = model.retrieve(input_ids)
            self.assertTrue(torch.isfinite(hidden).all())
            self.assertEqual(attention[0, :3].count_nonzero(), 0)
            torch.testing.assert_close(attention[0, 3:, 3], torch.ones(5))
            self.assertEqual(attention[0, :, 7].count_nonzero(), 0)
            torch.testing.assert_close(model(input_ids[:, :6]), model(input_ids)[:, :6])
            torch.testing.assert_close(model(input_ids, last_only=True), model(input_ids)[:, -1:])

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

    def test_copy_distribution_is_causal_and_normalized(self):
        for architecture in (LynxSpanCopy,LynxLinkedCopy):
            self.check_copy_distribution(architecture(self.cfg, copy_width=8))

    def test_scoped_copy_cannot_use_an_unclosed_fragment(self):
        linked = LynxLinkedCopy(self.cfg, copy_width=8)
        model = LynxScopedCopy(self.cfg, copy_width=8)
        model.load_state_dict(linked.state_dict(), strict=False)
        ids = torch.tensor([[0, 2, 5, 6, 1, 0, 3, 7]])
        with torch.no_grad():
            model.scope_boundaries[1] = True
            torch.testing.assert_close(model(ids), linked(ids), rtol=0, atol=0)
            model.scope_strength.fill_(1.)
            closes, ends = model.scopes(ids)
            self.assertEqual(closes.nonzero().tolist(), [[0, 4]])
            self.assertEqual(ends[0, 2:4].tolist(), [4, 4])
            self.assertEqual(ends[0, 7], ids.shape[1])
            torch.testing.assert_close(model(ids[:, :4]), model(ids)[:, :4])
            self.assertFalse(torch.allclose(model(ids)[:, -1:], linked(ids)[:, -1:]))
        self.check_copy_distribution(model)

    def check_copy_distribution(self, model):
        ids = torch.tensor([[0, 2, 5, 6, 1, 0, 3, 7]])
        logits = model(ids)
        torch.testing.assert_close(logits.exp().sum(-1), torch.ones(1, 8))
        torch.testing.assert_close(logits[:, :5], model(ids[:, :5]))
        torch.testing.assert_close(logits[:, -1:], model(ids, last_only=True))
        next_token_loss(logits[:, :-1], ids[:, 1:]).backward()
        self.assertTrue(torch.isfinite(model.copy_query.weight.grad).all())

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
