"""Bonus: KV-cache decoding must give exactly the same tokens as full-recompute decoding."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from transformers import DynamicCache

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import (  # noqa: E402
    BaseNTPModel,
    CudaGraphTrunk,
    StandardMTPModel,
    _trunk_step,
    graph_greedy_decode,
    graph_self_speculative_decode,
    greedy_decode,
    kv_greedy_decode,
    kv_self_speculative_decode,
    self_speculative_decode,
)
from tests.test_improved_mtp import K, WEIGHTS, _improved, _tiny_llama  # noqa: E402


class TestKVCache(unittest.TestCase):
    def test_incremental_hidden_states_match_full_recompute(self) -> None:
        """Prefill + token-by-token cached steps give the same trunk states as one full forward,
        including after cropping the cache (the rollback used for rejected drafts)."""
        model = BaseNTPModel("tiny", backbone=_tiny_llama()).eval()
        ids = torch.randint(0, 64, (1, 20))
        with torch.no_grad():
            full = model.trunk_hidden(ids)
            cache = DynamicCache()
            parts = [_trunk_step(model, ids[:, :8], cache)]
            parts.append(_trunk_step(model, ids[:, 8:14], cache))  # multi-token step (verification)
            cache.crop(11)  # reject the last 3 positions
            parts[-1] = parts[-1][:, :3]
            for t in range(11, 20):
                parts.append(_trunk_step(model, ids[:, t : t + 1], cache))
            inc = torch.cat(parts, dim=1)
        self.assertEqual(inc.shape, full.shape)
        torch.testing.assert_close(inc, full, atol=1e-5, rtol=1e-4)

    def test_kv_greedy_equals_greedy(self) -> None:
        model = BaseNTPModel("tiny", backbone=_tiny_llama()).eval()
        for seed in range(3):
            torch.manual_seed(seed)
            prompt = torch.randint(0, 64, (1, 8))
            g, _ = greedy_decode(model, prompt, 24)
            c, _ = kv_greedy_decode(model, prompt, 24)
            self.assertTrue(torch.equal(g, c))

    def test_kv_speculative_equals_greedy_and_uncached_speculative(self) -> None:
        models = [
            StandardMTPModel("tiny", num_heads=K, head_weights=WEIGHTS, backbone=_tiny_llama()),
            _improved(),
            _improved(chain=False),
        ]
        for model in models:
            model.eval()
            for seed in range(3):
                torch.manual_seed(seed)
                prompt = torch.randint(0, 64, (1, 8))
                g, _ = greedy_decode(model, prompt, 20)
                s, sf, acc = self_speculative_decode(model, prompt, 20)
                c, cf, cacc = kv_self_speculative_decode(model, prompt, 20)
                self.assertTrue(torch.equal(g, c), "cached speculative output must equal greedy output")
                self.assertEqual(acc, cacc, "caching must not change which drafts are accepted")
                self.assertEqual(sf, cf)

    def test_kv_speculative_rollback_with_perfect_and_bad_drafter(self) -> None:
        """All-accept and all-reject drafters exercise both ends of the cache crop."""
        model = _improved().eval()
        prompt = torch.randint(0, 64, (1, 8))
        g, _ = greedy_decode(model, prompt, 16)

        model.draft = lambda seq, hidden: greedy_decode(model, seq, K)[0]  # type: ignore[assignment]
        c, _, acc = kv_self_speculative_decode(model, prompt, 16)
        self.assertTrue(torch.equal(g, c))
        self.assertEqual(acc, [K] * 4)

        def bad_draft(seq: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
            first = model.backbone.lm_head(hidden[:, -1]).argmax(-1, keepdim=True)
            wrong = (greedy_decode(model, torch.cat([seq, first], 1), K - 1)[0] + 1) % 64
            return torch.cat([first, wrong], dim=1)

        model.draft = bad_draft  # type: ignore[assignment]
        c, _, acc = kv_self_speculative_decode(model, prompt, 16)
        self.assertTrue(torch.equal(g, c))
        self.assertEqual(acc, [1] * 16)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA graphs need a GPU")
class TestCudaGraphDecoding(unittest.TestCase):
    def test_graph_greedy_equals_greedy_across_prompts(self) -> None:
        """One captured graph is reused for several prompts (cache reset in between)."""
        model = BaseNTPModel("tiny", backbone=_tiny_llama()).cuda().eval()
        runner = CudaGraphTrunk(model, step_len=1, max_len=64)
        for seed in range(3):
            torch.manual_seed(seed)
            prompt = torch.randint(0, 64, (1, 8 + seed), device="cuda")
            g, _ = greedy_decode(model, prompt, 24)
            c, _ = graph_greedy_decode(runner, prompt, 24)
            self.assertTrue(torch.equal(g, c))

    def test_graph_speculative_equals_greedy(self) -> None:
        for model in (StandardMTPModel("tiny", num_heads=K, head_weights=WEIGHTS, backbone=_tiny_llama()),
                      _improved()):
            model = model.cuda().eval()
            runner = CudaGraphTrunk(model, step_len=K, max_len=64)
            for seed in range(3):
                torch.manual_seed(seed)
                prompt = torch.randint(0, 64, (1, 8), device="cuda")
                g, _ = greedy_decode(model, prompt, 20)
                _, _, acc = self_speculative_decode(model, prompt, 20)
                c, _, cacc = graph_self_speculative_decode(runner, prompt, 20)
                self.assertTrue(torch.equal(g, c))
                self.assertEqual(acc, cacc)


if __name__ == "__main__":
    unittest.main()
