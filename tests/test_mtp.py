"""Unit tests verifying MTP target shifting, masking, gradient flow, and head-1 parity."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import (
    BaseNTPModel,
    StandardMTPModel,
    compute_shifted_head_metrics,
    compute_weighted_mtp_loss,
)


def _make_tiny_llama(vocab_size: int = 64) -> LlamaForCausalLM:
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    return LlamaForCausalLM(cfg)


class TestMTPImplementation(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1234)

    def test_shifted_targets_exact_offsets(self) -> None:
        """Each head i must predict token at offset +i (positions 0..T-1-i -> i..T-1)."""
        B, T, V = 2, 10, 17
        logits_per_head = [torch.randn(B, T, V) for _ in range(4)]
        labels = torch.randint(0, V, (B, T))
        weights = [1.0, 0.5, 0.25, 0.125]

        total_loss, per_head = compute_weighted_mtp_loss(
            logits_per_head, labels=labels, head_weights=weights
        )

        expected_total = 0.0
        for offset, (logits, w) in enumerate(zip(logits_per_head, weights), start=1):
            # Reference computation for offset +i
            ref_logits = logits[:, : T - offset, :].reshape(-1, V)
            ref_labels = labels[:, offset:].reshape(-1)
            ref_loss = F.cross_entropy(ref_logits, ref_labels)

            self.assertEqual(per_head[offset].valid_tokens, B * (T - offset))
            self.assertAlmostEqual(
                float(per_head[offset].loss.item()), float(ref_loss.item()), places=5
            )
            expected_total += w * float(ref_loss.item())

        self.assertAlmostEqual(float(total_loss.item()), expected_total, places=5)

    def test_valid_position_masking_right_and_left_padding(self) -> None:
        """Masked/padded source or target positions must not affect loss or counts."""
        B, T, V = 2, 8, 13
        logits = torch.randn(B, T, V, requires_grad=True)

        # Sample 0: 5 real tokens + 3 right pads; Sample 1: 2 left pads + 6 real tokens
        labels = torch.tensor(
            [
                [1, 2, 3, 4, 5, -100, -100, -100],
                [-100, -100, 6, 7, 8, 9, 10, 11],
            ],
            dtype=torch.long,
        )
        attention_mask = torch.tensor(
            [
                [1, 1, 1, 1, 1, 0, 0, 0],
                [0, 0, 1, 1, 1, 1, 1, 1],
            ],
            dtype=torch.long,
        )

        # For offset +2:
        # Sample 0 valid pairs (t, t+2): (0,2), (1,3), (2,4) -> 3 tokens
        # Sample 1 valid pairs (t, t+2): (2,4), (3,5), (4,6), (5,7) -> 4 tokens
        # Total valid tokens = 7 (note left-pad t=0->2 and t=1->3 are properly excluded!)
        m = compute_shifted_head_metrics(
            logits=logits,
            labels=labels,
            offset=2,
            attention_mask=attention_mask,
        )
        self.assertEqual(m.valid_tokens, 7)

        # Perturbing logits at padded positions must produce identical loss
        perturbed_logits = logits.detach().clone()
        perturbed_logits[0, 5:, :] += 100.0
        perturbed_logits[1, :2, :] -= 100.0
        m_perturbed = compute_shifted_head_metrics(
            logits=perturbed_logits,
            labels=labels,
            offset=2,
            attention_mask=attention_mask,
        )
        self.assertAlmostEqual(float(m.loss.item()), float(m_perturbed.loss.item()), places=6)

    def test_all_masked_batch_produces_zero_loss_no_nan(self) -> None:
        """Fully masked sequences must return 0 valid tokens and finite zero loss."""
        logits = torch.randn(2, 6, 11, requires_grad=True)
        labels = torch.full((2, 6), -100, dtype=torch.long)
        mask = torch.zeros((2, 6), dtype=torch.long)

        m = compute_shifted_head_metrics(logits, labels, offset=2, attention_mask=mask)
        self.assertEqual(m.valid_tokens, 0)
        self.assertEqual(m.correct_tokens, 0)
        self.assertFalse(torch.isnan(m.loss).item())
        self.assertAlmostEqual(float(m.loss.item()), 0.0, places=6)
        m.loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_gradient_flow_backbone_and_all_mtp_heads(self) -> None:
        """Backward pass must deliver non-zero gradients to trunk and every MTP head."""
        backbone = _make_tiny_llama(vocab_size=64)
        mtp = StandardMTPModel(
            model_name="tiny",
            num_heads=4,
            head_weights=[1.0, 0.5, 0.25, 0.125],
            backbone=backbone,
        )
        mtp.train()

        input_ids = torch.randint(0, 64, (2, 12))
        attention_mask = torch.ones_like(input_ids)
        labels = input_ids.clone()

        out = mtp(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        assert out.loss is not None
        out.loss.backward()

        # Backbone embeddings / lm_head & last transformer layer
        self.assertIsNotNone(mtp.backbone.model.embed_tokens.weight.grad)
        self.assertGreater(
            mtp.backbone.model.embed_tokens.weight.grad.abs().sum().item(), 0.0
        )
        last_layer_grad = mtp.backbone.model.layers[-1].mlp.down_proj.weight.grad
        self.assertIsNotNone(last_layer_grad)
        self.assertGreater(last_layer_grad.abs().sum().item(), 0.0)

        # All k-1 auxiliary heads
        self.assertEqual(len(mtp.aux_blocks), 3)
        for idx, (block, norm) in enumerate(zip(mtp.aux_blocks, mtp.aux_norms), start=2):
            block_grad = block.mlp.down_proj.weight.grad
            norm_grad = norm.weight.grad
            self.assertIsNotNone(block_grad, f"Missing grad for aux head +{idx} block")
            self.assertIsNotNone(norm_grad, f"Missing grad for aux head +{idx} norm")
            self.assertGreater(block_grad.abs().sum().item(), 0.0)
            self.assertGreater(norm_grad.abs().sum().item(), 0.0)

    def test_gradient_flow_with_checkpointing_enabled(self) -> None:
        """Gradient checkpointing on trunk and aux heads must preserve full gradient flow."""
        backbone = _make_tiny_llama(vocab_size=64)
        mtp = StandardMTPModel(
            model_name="tiny",
            num_heads=3,
            head_weights=[1.0, 0.5, 0.25],
            backbone=backbone,
            gradient_checkpointing=True,
        )
        mtp.train()
        input_ids = torch.randint(0, 64, (2, 10))
        out = mtp(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), labels=input_ids)
        assert out.loss is not None
        out.loss.backward()
        for block in mtp.aux_blocks:
            self.assertGreater(block.mlp.down_proj.weight.grad.abs().sum().item(), 0.0)

    def test_head1_parity_with_base_ntp(self) -> None:
        """At identical backbone weights, MTP Head 1 must match Base NTP logits and loss."""
        base_backbone = _make_tiny_llama(vocab_size=64)
        mtp_backbone = copy.deepcopy(base_backbone)

        base_model = BaseNTPModel(model_name="tiny", backbone=base_backbone)
        mtp_model = StandardMTPModel(
            model_name="tiny",
            num_heads=3,
            head_weights=[1.0, 0.5, 0.25],
            backbone=mtp_backbone,
        )
        base_model.eval()
        mtp_model.eval()

        input_ids = torch.randint(0, 64, (2, 10))
        attention_mask = torch.ones_like(input_ids)
        labels = input_ids.clone()

        with torch.no_grad():
            base_out = base_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            mtp_out = mtp_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

        self.assertTrue(torch.allclose(base_out.main_logits, mtp_out.main_logits, atol=1e-5))
        self.assertAlmostEqual(
            float(base_out.per_head_metrics[1].loss.item()),
            float(mtp_out.per_head_metrics[1].loss.item()),
            places=5,
        )
        self.assertEqual(
            base_out.per_head_metrics[1].correct_tokens,
            mtp_out.per_head_metrics[1].correct_tokens,
        )

    def test_validation_checks_reject_invalid_mtp_configs(self) -> None:
        """MTP must require k >= 2 heads and matching head_weights."""
        tiny = _make_tiny_llama(vocab_size=64)
        with self.assertRaises(ValueError):
            StandardMTPModel(model_name="tiny", num_heads=1, backbone=tiny)
        with self.assertRaises(ValueError):
            StandardMTPModel(
                model_name="tiny", num_heads=3, head_weights=[1.0, 0.5], backbone=tiny
            )


if __name__ == "__main__":
    unittest.main()
