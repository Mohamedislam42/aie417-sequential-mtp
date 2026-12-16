"""Phase 2 tests: Improved (sequential causal) MTP, ablation variants, and self-speculative decoding."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import (  # noqa: E402
    BaseNTPModel,
    CausalMTPModel,
    PipelineConfig,
    StandardMTPModel,
    build_model,
    count_params,
    greedy_decode,
    self_speculative_decode,
)

K = 4
WEIGHTS = [1.0, 0.5, 0.25, 0.125]


def _tiny_llama(vocab_size: int = 64, seed: int = 0) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        attn_implementation="eager",
    )
    return LlamaForCausalLM(cfg)


def _improved(chain: bool = True, use_token_emb: bool = True, ckpt: bool = False) -> CausalMTPModel:
    return CausalMTPModel("tiny", num_heads=K, head_weights=WEIGHTS, backbone=_tiny_llama(),
                          chain=chain, use_token_emb=use_token_emb, gradient_checkpointing=ckpt)


class TestImprovedMTP(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1234)

    def test_no_future_leakage_and_token_conditioning(self) -> None:
        """Head i at position t may depend on x_{<= t+i-1} but never on its target x_{t+i} or later.

        Perturbing token p must leave head-i logits unchanged at every t <= p - i, and (because the
        improved model conditions on E(x_{t+i-1})) must change them at t = p - i + 1.
        """
        model = _improved().eval()
        T, p = 16, 10
        ids = torch.randint(0, 64, (1, T))
        ids2 = ids.clone()
        ids2[0, p] = (ids[0, p] + 7) % 64
        with torch.no_grad():
            a = list(model.iter_head_logits(ids))
            b = list(model.iter_head_logits(ids2))
        for i in range(1, K + 1):
            la, lb = a[i - 1][0], b[i - 1][0]
            safe = p - i  # last position whose target is x_p, or earlier
            self.assertTrue(torch.allclose(la[: safe + 1], lb[: safe + 1], atol=1e-6), f"head {i} leaks future token")
            self.assertFalse(torch.allclose(la[safe + 1], lb[safe + 1], atol=1e-6), f"head {i} ignores x_(t+i-1)")

    def test_head1_parity_with_base_ntp(self) -> None:
        """Head 1 of the improved model is exactly the Base NTP head."""
        backbone = _tiny_llama()
        base = BaseNTPModel("tiny", backbone=copy.deepcopy(backbone)).eval()
        imp = CausalMTPModel("tiny", num_heads=K, head_weights=WEIGHTS, backbone=backbone).eval()
        ids = torch.randint(0, 64, (2, 12))
        with torch.no_grad():
            ob = base(ids, torch.ones_like(ids), ids)
            oi = imp(ids, torch.ones_like(ids), ids)
        self.assertTrue(torch.allclose(ob.main_logits, oi.main_logits, atol=1e-5))
        self.assertAlmostEqual(ob.per_head_metrics[1].loss.item(), oi.per_head_metrics[1].loss.item(), places=5)
        self.assertEqual(sorted(oi.per_head_metrics), [1, 2, 3, 4])

    def test_gradient_flow_all_new_components(self) -> None:
        """Gradients reach trunk, embeddings, every projection/norm/block, with and without checkpointing."""
        for ckpt in (False, True):
            model = _improved(ckpt=ckpt).train()
            ids = torch.randint(0, 64, (2, 12))
            out = model(ids, torch.ones_like(ids), ids)
            out.loss.backward()
            self.assertGreater(model.backbone.model.layers[-1].mlp.down_proj.weight.grad.abs().sum().item(), 0)
            for j in range(K - 1):
                for name, p in (("proj", model.fuse_projs[j].weight), ("block", model.aux_blocks[j].mlp.down_proj.weight),
                                ("hnorm", model.hidden_norms[j].weight), ("enorm", model.emb_norms[j].weight),
                                ("out_norm", model.aux_norms[j].weight)):
                    self.assertIsNotNone(p.grad, f"{name}[{j}] has no grad (ckpt={ckpt})")
                    self.assertGreater(p.grad.abs().sum().item(), 0.0, f"{name}[{j}] zero grad (ckpt={ckpt})")

    def test_chain_gradient_reaches_earlier_depth(self) -> None:
        """With chaining, the depth-4 loss alone back-propagates into the depth-2 block."""
        model = _improved().train()
        ids = torch.randint(0, 64, (2, 12))
        logits = list(model.iter_head_logits(ids))
        logits[3].sum().backward()
        self.assertGreater(model.aux_blocks[0].mlp.down_proj.weight.grad.abs().sum().item(), 0.0)

        parallel = _improved(chain=False).train()
        logits = list(parallel.iter_head_logits(ids))
        logits[3].sum().backward()
        self.assertIsNone(parallel.aux_blocks[0].mlp.down_proj.weight.grad)

    def test_ablation_variants_are_parameter_matched(self) -> None:
        """Improved model and both ablations have identical parameter counts; the extra over
        Standard MTP is exactly (k-1) * (2d*d projection + 2 RMSNorms)."""
        cfg = PipelineConfig(num_heads=K, head_weights=WEIGHTS, gradient_checkpointing=False)
        counts = {m: count_params(build_model(cfg, m, backbone=_tiny_llama()))["total_params"]
                  for m in ("standard_mtp", "improved_mtp", "ablation_parallel_emb", "ablation_chain_no_emb", "ablation_parallel_no_emb")}
        self.assertEqual(counts["improved_mtp"], counts["ablation_parallel_emb"])
        self.assertEqual(counts["improved_mtp"], counts["ablation_chain_no_emb"])
        self.assertEqual(counts["improved_mtp"], counts["ablation_parallel_no_emb"])
        d = 32
        self.assertEqual(counts["improved_mtp"] - counts["standard_mtp"], (K - 1) * (2 * d * d + 2 * d))

    def test_no_emb_ablation_ignores_tokens(self) -> None:
        """Ablation B must not depend on x_{t+i-1} through the embedding path."""
        model = _improved(use_token_emb=False).eval()
        T, p = 16, 10
        ids = torch.randint(0, 64, (1, T))
        ids2 = ids.clone()
        ids2[0, p] = (ids[0, p] + 7) % 64
        with torch.no_grad():
            a = list(model.iter_head_logits(ids))[1][0]
            b = list(model.iter_head_logits(ids2))[1][0]
        # head 2 at t = p-1 would see x_p only via the embedding path; trunk sees x_{<=p-1}.
        self.assertTrue(torch.allclose(a[: p], b[: p], atol=1e-6))

    def test_draft_matches_training_forward(self) -> None:
        """Sequential drafting must reproduce the training-time computation when the 'future'
        tokens fed to the heads are the drafts themselves."""
        model = _improved().eval()
        prefix = torch.randint(0, 64, (1, 9))
        with torch.no_grad():
            hidden = model.trunk_hidden(prefix)
            drafts = model.draft(prefix, hidden)
            full = torch.cat([prefix, drafts], dim=1)
            logits = list(model.iter_head_logits(full))
        last = prefix.size(1) - 1
        for i in range(1, K + 1):
            self.assertEqual(int(logits[i - 1][0, last].argmax()), int(drafts[0, i - 1]), f"depth {i} mismatch")


class TestSelfSpeculativeDecoding(unittest.TestCase):
    def _check(self, model: StandardMTPModel) -> None:
        model.eval()
        for seed in range(3):
            torch.manual_seed(seed)
            prompt = torch.randint(0, 64, (1, 8))
            g, gf = greedy_decode(model, prompt, 20)
            s, sf, acc = self_speculative_decode(model, prompt, 20)
            self.assertTrue(torch.equal(g, s), "speculative output must equal greedy output")
            self.assertEqual(gf, 20)
            self.assertEqual(sf, 1 + len(acc))
            self.assertTrue(all(1 <= a <= model.num_heads for a in acc))
            self.assertGreaterEqual(sum(acc), 20)

    def test_standard_mtp_speculative_equals_greedy(self) -> None:
        self._check(StandardMTPModel("tiny", num_heads=K, head_weights=WEIGHTS, backbone=_tiny_llama()))

    def test_improved_mtp_speculative_equals_greedy(self) -> None:
        self._check(_improved())
        self._check(_improved(chain=False))
        self._check(_improved(use_token_emb=False))

    def test_perfect_drafter_accepts_all(self) -> None:
        """If every head copies the main head's greedy chain, every draft must be accepted."""
        model = _improved().eval()

        def oracle_draft(seq: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
            out, _ = greedy_decode(model, seq, K)
            return out

        model.draft = oracle_draft  # type: ignore[assignment]
        prompt = torch.randint(0, 64, (1, 8))
        _, forwards, acc = self_speculative_decode(model, prompt, 16)
        self.assertEqual(acc, [K] * 4)
        self.assertEqual(forwards, 5)


if __name__ == "__main__":
    unittest.main()
