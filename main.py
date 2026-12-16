"""AIE417 MTP project — single-file pipeline.

Covers both phases of the project:
  * Phase 1: reproducible data pipeline, Base NTP, Standard (parallel-head) MTP, controlled comparison.
  * Phase 2: Improved MTP (sequential causal MTP modules with token-embedding fusion, DeepSeek-V3 style),
    two parameter-matched ablations, multi-seed training, held-out test evaluation, a self-speculative
    decoding benchmark (the improvement's target metric), and aggregation into tables and figures.

Run `python main.py --help` for the CLI.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DynamicCache,
    PreTrainedModel,
    StaticCache,
    PreTrainedTokenizerBase,
    get_cosine_schedule_with_warmup,
)
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRMSNorm


# =============================================================================
# 1. Configuration & Utilities
# =============================================================================


@dataclass
class PipelineConfig:
    """Controlled experimental setup shared by every model and seed."""

    seed: int = 42
    results_dir: str = "results"
    checkpoints_dir: str = "checkpoints"

    # Model
    backbone: str = "HuggingFaceTB/SmolLM2-135M"
    num_heads: int = 4
    head_weights: Optional[List[float]] = None
    gradient_checkpointing: bool = True

    # Data
    dataset_name: str = "Salesforce/wikitext"
    dataset_config: str = "wikitext-2-raw-v1"
    block_size: int = 128
    cache_dir: str = "data_cache"

    # Training budget (identical for all models)
    device: str = "auto"
    precision: str = "float16"
    micro_batch_size: int = 4
    eval_batch_size: int = 8
    grad_accum_steps: int = 8
    max_steps: int = 150
    warmup_steps: int = 15
    eval_every_steps: int = 50
    learning_rate: float = 5.0e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # Decoding benchmark (target metric of the improvement)
    bench_num_prompts: int = 32
    bench_prompt_len: int = 64
    bench_new_tokens: int = 64

    # Checkpointing: only the best checkpoint is written, and only when this is True
    save_checkpoint: bool = True

    def __post_init__(self) -> None:
        if self.head_weights is None:
            self.head_weights = [0.5**i for i in range(self.num_heads)]


# Every model variant evaluated in the project. All share the backbone, tokenizer, data, budget and eval code.
MODEL_TYPES: Dict[str, str] = {
    "base_ntp": "Base NTP: pretrained causal LM fine-tuned with next-token prediction only.",
    "standard_mtp": "Standard MTP: k parallel, independent future-token heads on the shared trunk.",
    "improved_mtp": "Improved MTP: sequential causal MTP modules (chained hidden state + token-embedding fusion).",
    "ablation_parallel_emb": "Ablation A: token-embedding fusion but NO chaining (every depth reads the trunk).",
    "ablation_chain_no_emb": "Ablation B: chaining but NO token embedding (zeros fed in the embedding slot).",
    "ablation_parallel_no_emb": "Ablation C: parameter-matched parallel control (no chaining, no token embedding).",
}
PHASE2_MODELS = ["base_ntp", "standard_mtp", "improved_mtp"]
ABLATION_MODELS = ["ablation_parallel_emb", "ablation_chain_no_emb", "ablation_parallel_no_emb"]
DEFAULT_SEEDS = [42, 123, 2024]


def set_seed(seed: int) -> None:
    """Fix all relevant RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(preferred: str = "auto") -> torch.device:
    """Resolve computation device from configuration string."""
    if preferred == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preferred)


def get_amp_dtype(precision: str, device: torch.device) -> Optional[torch.dtype]:
    """Resolve AMP dtype; returns None for fp32 or CPU."""
    if device.type != "cuda":
        return None
    name = precision.lower()
    if name in ("fp16", "float16"):
        return torch.float16
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if name in ("fp32", "float32", "none"):
        return None
    raise ValueError(f"Unsupported precision: {precision}")


def save_json(data: Any, path: str | Path) -> None:
    """Save data as formatted JSON, creating parent directories if needed."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def get_hardware_info(device: torch.device) -> Dict[str, Any]:
    """Collect hardware metadata for run summaries."""
    import transformers

    info: Dict[str, Any] = {
        "device": str(device),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device.index or 0)
        info.update(
            {
                "gpu_name": props.name,
                "gpu_vram_gb": round(props.total_memory / (1024**3), 3),
                "cuda_version": torch.version.cuda,
            }
        )
    return info


def run_dir(cfg: PipelineConfig, model_type: str) -> Path:
    """Results directory for one (model, seed) run."""
    return Path(cfg.results_dir) / model_type / f"seed_{cfg.seed}"


def checkpoint_path(cfg: PipelineConfig, model_type: str) -> Path:
    """Best-checkpoint path for one (model, seed) run."""
    return Path(cfg.checkpoints_dir) / model_type / f"seed_{cfg.seed}" / "best_model.pt"


# =============================================================================
# 2. Data Preparation & Loading
# =============================================================================


class PackedLMDataset(Dataset):
    """Map-style dataset holding fixed-length causal LM token blocks."""

    def __init__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> None:
        if input_ids.shape != attention_mask.shape:
            raise ValueError("input_ids and attention_mask must have identical shapes")
        self.input_ids = input_ids
        self.attention_mask = attention_mask

    def __len__(self) -> int:
        return self.input_ids.size(0)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ids = self.input_ids[idx]
        mask = self.attention_mask[idx]
        labels = ids.clone()
        labels[mask == 0] = -100
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def _tokenize_and_pack(
    texts: List[str],
    tokenizer: PreTrainedTokenizerBase,
    block_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Tokenize non-empty lines, append EOS, and pack into fixed-length blocks."""
    eos_id = tokenizer.eos_token_id
    all_tokens: List[int] = []
    non_empty = [t.strip() for t in texts if t and t.strip()]

    for start in range(0, len(non_empty), 1000):
        encoded = tokenizer(
            non_empty[start : start + 1000],
            add_special_tokens=False,
            return_attention_mask=False,
        )["input_ids"]
        for ids in encoded:
            all_tokens.extend(ids)
            if eos_id is not None:
                all_tokens.append(eos_id)

    total_tokens = len(all_tokens)
    usable_tokens = (total_tokens // block_size) * block_size
    if usable_tokens == 0:
        raise ValueError(f"Not enough tokens ({total_tokens}) for a block of size {block_size}")

    packed = torch.tensor(all_tokens[:usable_tokens], dtype=torch.long).view(-1, block_size)
    return packed, torch.ones_like(packed, dtype=torch.long), total_tokens


def prepare_data(cfg: PipelineConfig, force: bool = False) -> Dict[str, Any]:
    """Download, tokenize, and cache fixed train/validation/test splits."""
    from datasets import load_dataset

    cache_root = Path(cfg.cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(cfg.results_dir) / "data_manifest.json"
    split_files = {
        split: cache_root / f"{split}_bs{cfg.block_size}.pt" for split in ("train", "validation", "test")
    }

    if not force and all(p.exists() for p in split_files.values()) and manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(cfg.backbone)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    raw_ds = load_dataset(cfg.dataset_name, cfg.dataset_config)

    manifest: Dict[str, Any] = {
        "dataset_name": cfg.dataset_name,
        "dataset_config": cfg.dataset_config,
        "model_name": cfg.backbone,
        "tokenizer_vocab_size": len(tokenizer),
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "block_size": cfg.block_size,
        "splits": {},
    }

    for split, path in split_files.items():
        texts = raw_ds[split]["text"]
        input_ids, attention_mask, total_tokens = _tokenize_and_pack(texts, tokenizer, cfg.block_size)
        torch.save({"input_ids": input_ids, "attention_mask": attention_mask}, path)
        sha256 = hashlib.sha256(input_ids.numpy().tobytes()).hexdigest()[:16]
        manifest["splits"][split] = {
            "raw_rows": len(texts),
            "raw_tokens": total_tokens,
            "num_sequences": int(input_ids.size(0)),
            "packed_tokens": int(input_ids.numel()),
            "cache_file": path.as_posix(),
            "tensor_sha256_prefix": sha256,
        }

    save_json(manifest, manifest_path)
    return manifest


def load_split(cfg: PipelineConfig, split: str) -> PackedLMDataset:
    """Load one cached split."""
    path = Path(cfg.cache_dir) / f"{split}_bs{cfg.block_size}.pt"
    if not path.exists():
        raise FileNotFoundError(f"Cached split not found at {path}. Run 'python main.py prepare' first.")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return PackedLMDataset(payload["input_ids"], payload["attention_mask"])


def build_dataloaders(cfg: PipelineConfig) -> Dict[str, DataLoader]:
    """Create deterministic DataLoaders from cached train/validation/test splits."""
    generator = torch.Generator().manual_seed(cfg.seed)
    pin = torch.cuda.is_available()
    loaders: Dict[str, DataLoader] = {}
    for split in ("train", "validation", "test"):
        ds = load_split(cfg, split)
        is_train = split == "train"
        loaders[split] = DataLoader(
            ds,
            batch_size=cfg.micro_batch_size if is_train else cfg.eval_batch_size,
            shuffle=is_train,
            generator=generator if is_train else None,
            drop_last=is_train,
            pin_memory=pin,
        )
    return loaders


def benchmark_prompts(cfg: PipelineConfig) -> torch.Tensor:
    """Fixed decoding prompts: the first `bench_prompt_len` tokens of evenly spaced test blocks."""
    test_ids = load_split(cfg, "test").input_ids
    idx = torch.linspace(0, test_ids.size(0) - 1, cfg.bench_num_prompts).long()
    return test_ids[idx, : cfg.bench_prompt_len].clone()


# =============================================================================
# 3. MTP Loss
# =============================================================================


@dataclass
class HeadMetrics:
    """Loss and accuracy statistics for a single prediction offset."""

    offset: int
    loss: torch.Tensor
    correct_tokens: int
    valid_tokens: int


@dataclass
class CausalLMOutput:
    """Unified forward output shared across NTP and MTP models."""

    loss: Optional[torch.Tensor]
    main_logits: torch.Tensor
    per_head_metrics: Dict[int, HeadMetrics]


def compute_shifted_head_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    offset: int = 1,
    attention_mask: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
) -> HeadMetrics:
    """Cross-entropy and top-1 accuracy for head predicting offset +i: logits[t] is scored against labels[t+i]."""
    if offset < 1:
        raise ValueError(f"offset must be >= 1, got {offset}")
    if logits.size(1) <= offset:
        raise ValueError(f"Sequence length ({logits.size(1)}) must exceed prediction offset ({offset})")

    shift_logits = logits[:, :-offset, :].contiguous()
    shift_labels = labels[:, offset:].contiguous()

    if attention_mask is not None:
        valid_pair = attention_mask[:, :-offset].bool() & attention_mask[:, offset:].bool()
        shift_labels = shift_labels.masked_fill(~valid_pair, ignore_index)

    valid_mask = shift_labels != ignore_index
    valid_tokens = int(valid_mask.sum().item())

    if valid_tokens == 0:
        # Preserve graph connectivity without NaN when a batch is fully masked.
        return HeadMetrics(offset=offset, loss=shift_logits.sum() * 0.0, correct_tokens=0, valid_tokens=0)

    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=ignore_index,
        reduction="mean",
    )
    with torch.no_grad():
        correct_tokens = int(((shift_logits.argmax(dim=-1) == shift_labels) & valid_mask).sum().item())

    return HeadMetrics(offset=offset, loss=loss, correct_tokens=correct_tokens, valid_tokens=valid_tokens)


def compute_weighted_mtp_loss(
    head_logits: Iterable[torch.Tensor],
    labels: torch.Tensor,
    head_weights: Sequence[float],
    attention_mask: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, Dict[int, HeadMetrics]]:
    """L = sum_i w_i * CE_i over heads i = 1..k, where head i predicts token t+i."""
    if len(head_weights) < 2:
        raise ValueError(f"MTP requires at least k=2 heads, got {len(head_weights)}")

    total_loss: Optional[torch.Tensor] = None
    per_head: Dict[int, HeadMetrics] = {}
    count = 0

    for idx, logits in enumerate(head_logits, start=1):
        if idx > len(head_weights):
            raise ValueError(f"More head logits than head_weights ({len(head_weights)})")
        metrics = compute_shifted_head_metrics(
            logits=logits, labels=labels, offset=idx, attention_mask=attention_mask, ignore_index=ignore_index
        )
        per_head[idx] = metrics
        weighted = float(head_weights[idx - 1]) * metrics.loss
        total_loss = weighted if total_loss is None else total_loss + weighted
        count = idx

    if count != len(head_weights):
        raise ValueError(f"Mismatch between number of heads ({count}) and weights ({len(head_weights)})")

    assert total_loss is not None
    return total_loss, per_head


# =============================================================================
# 4. Models: Base NTP, Standard MTP, Improved (sequential causal) MTP
# =============================================================================


class BaseNTPModel(nn.Module):
    """Standard causal language model trained with next-token prediction (+1)."""

    num_heads = 1

    def __init__(
        self,
        model_name: str = "HuggingFaceTB/SmolLM2-135M",
        backbone: Optional[PreTrainedModel] = None,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.backbone = backbone if backbone is not None else AutoModelForCausalLM.from_pretrained(model_name)
        if gradient_checkpointing:
            self.backbone.gradient_checkpointing_enable()

    def trunk_hidden(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Final (normed) hidden states of the shared Transformer trunk."""
        return self.backbone.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> CausalLMOutput:
        logits = self.backbone.lm_head(self.trunk_hidden(input_ids, attention_mask))
        per_head: Dict[int, HeadMetrics] = {}
        loss: Optional[torch.Tensor] = None
        if labels is not None:
            metrics = compute_shifted_head_metrics(logits=logits, labels=labels, offset=1, attention_mask=attention_mask)
            per_head[1] = metrics
            loss = metrics.loss
        return CausalLMOutput(loss=loss, main_logits=logits, per_head_metrics=per_head)


class StandardMTPModel(BaseNTPModel):
    """Causal LM trunk + k >= 2 parallel future-token heads (Gloeckle et al., 2024).

    Head 1 is the original lm_head on the trunk (exact parity with Base NTP). Head i >= 2 is an
    independent Transformer block + RMSNorm reading the trunk hidden state h_t, followed by the
    shared lm_head; it predicts x_{t+i}.
    """

    def __init__(
        self,
        model_name: str = "HuggingFaceTB/SmolLM2-135M",
        num_heads: int = 4,
        head_weights: Optional[Sequence[float]] = None,
        backbone: Optional[PreTrainedModel] = None,
        gradient_checkpointing: bool = False,
    ) -> None:
        if num_heads < 2:
            raise ValueError(f"MTP models require num_heads >= 2, got {num_heads}")
        if head_weights is None:
            head_weights = [0.5**i for i in range(num_heads)]
        if len(head_weights) != num_heads:
            raise ValueError(f"Expected {num_heads} head_weights, got {len(head_weights)}")
        super().__init__(model_name, backbone, gradient_checkpointing)

        self.num_heads = num_heads
        self.head_weights = [float(w) for w in head_weights]
        self.gradient_checkpointing = gradient_checkpointing

        cfg = self.backbone.config
        self.aux_blocks = nn.ModuleList([LlamaDecoderLayer(cfg, layer_idx=0) for _ in range(num_heads - 1)])
        self.aux_norms = nn.ModuleList(
            [LlamaRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps) for _ in range(num_heads - 1)]
        )

    # ---- shared helpers for auxiliary Transformer blocks -------------------------------------------

    def _aux_context(self, hidden: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> Dict[str, Any]:
        """Causal mask + rotary embeddings for running extra decoder layers over the sequence."""
        seq_len = hidden.size(1)
        cache_pos = torch.arange(seq_len, device=hidden.device)
        pos_ids = cache_pos.unsqueeze(0)
        causal_mask = self.backbone.model._update_causal_mask(attention_mask, hidden, cache_pos, None, False)
        pos_emb = self.backbone.model.rotary_emb(hidden, pos_ids)
        return {
            "attention_mask": causal_mask,
            "position_ids": pos_ids,
            "cache_position": cache_pos,
            "position_embeddings": pos_emb,
        }

    def _run_aux_block(self, block: nn.Module, x: torch.Tensor, ctx: Dict[str, Any]) -> torch.Tensor:
        def _run(h: torch.Tensor) -> torch.Tensor:
            return block(h, use_cache=False, **ctx)[0]

        if self.gradient_checkpointing and self.training:
            return checkpoint(_run, x, use_reentrant=False)
        return _run(x)

    # ---- training / evaluation forward ----------------------------------------------------------------

    def iter_head_logits(
        self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> Iterator[torch.Tensor]:
        """Yield logits for heads 1..k lazily to minimize peak logit VRAM."""
        hidden = self.trunk_hidden(input_ids, attention_mask)
        yield self.backbone.lm_head(hidden)
        ctx = self._aux_context(hidden, attention_mask)
        for block, norm in zip(self.aux_blocks, self.aux_norms):
            yield self.backbone.lm_head(norm(self._run_aux_block(block, hidden, ctx)))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> CausalLMOutput:
        if labels is None:
            hidden = self.trunk_hidden(input_ids, attention_mask)
            return CausalLMOutput(loss=None, main_logits=self.backbone.lm_head(hidden), per_head_metrics={})

        main_logits_ref: Optional[torch.Tensor] = None

        def _stream() -> Iterator[torch.Tensor]:
            nonlocal main_logits_ref
            for idx, logits in enumerate(self.iter_head_logits(input_ids, attention_mask), start=1):
                if idx == 1:
                    main_logits_ref = logits
                yield logits

        total_loss, per_head = compute_weighted_mtp_loss(
            head_logits=_stream(), labels=labels, head_weights=self.head_weights, attention_mask=attention_mask
        )
        assert main_logits_ref is not None
        return CausalLMOutput(loss=total_loss, main_logits=main_logits_ref, per_head_metrics=per_head)

    # ---- inference: draft k tokens from the last position ----------------------------------------------

    @torch.no_grad()
    def draft(self, seq: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """Greedy draft of tokens x_{t+1..t+k} for the last position t. Returns [B, k].

        The parallel heads all read h_t, so their drafts are mutually independent.
        """
        drafts = [self.backbone.lm_head(hidden[:, -1]).argmax(-1)]
        ctx = self._aux_context(hidden, None)
        for block, norm in zip(self.aux_blocks, self.aux_norms):
            h = self._run_aux_block(block, hidden, ctx)
            drafts.append(self.backbone.lm_head(norm(h[:, -1])).argmax(-1))
        return torch.stack(drafts, dim=1)


class CausalMTPModel(StandardMTPModel):
    """Improved MTP: sequential causal MTP modules (DeepSeek-V3 style) on the shared trunk.

    For depth i = 2..k, at position t:
        u^(i)_t = W_i [ RMSNorm(h^(i-1)_t) ; RMSNorm(E(x_{t+i-1})) ]        (2d -> d projection)
        h^(i)   = TransformerBlock_i(u^(i))                                 (causal over positions)
        logits  = lm_head(RMSNorm(h^(i)_t))   -> predicts x_{t+i}
    with h^(1) = trunk hidden state. Head 1 is untouched (identical to Base NTP / Standard MTP).

    Two switches exist only for the ablations (same parameter count in every setting):
        chain=False          -> h^(i-1) is replaced by the trunk state h_t at every depth
        use_token_emb=False  -> the embedding slot receives zeros (no token conditioning)
    """

    def __init__(
        self,
        model_name: str = "HuggingFaceTB/SmolLM2-135M",
        num_heads: int = 4,
        head_weights: Optional[Sequence[float]] = None,
        backbone: Optional[PreTrainedModel] = None,
        gradient_checkpointing: bool = False,
        chain: bool = True,
        use_token_emb: bool = True,
    ) -> None:
        super().__init__(model_name, num_heads, head_weights, backbone, gradient_checkpointing)
        cfg = self.backbone.config
        d, eps = cfg.hidden_size, cfg.rms_norm_eps
        self.chain = chain
        self.use_token_emb = use_token_emb
        self.hidden_norms = nn.ModuleList([LlamaRMSNorm(d, eps=eps) for _ in range(num_heads - 1)])
        self.emb_norms = nn.ModuleList([LlamaRMSNorm(d, eps=eps) for _ in range(num_heads - 1)])
        self.fuse_projs = nn.ModuleList([nn.Linear(2 * d, d, bias=False) for _ in range(num_heads - 1)])

    def _shifted_embeddings(self, token_ids: torch.Tensor, shift: int, length: int) -> torch.Tensor:
        """E(token_ids[:, t + shift]) for t = 0..length-1, zero-padded where t + shift is past the end."""
        emb = self.backbone.model.embed_tokens(token_ids[:, shift : shift + length])
        missing = length - emb.size(1)
        if missing > 0:
            emb = F.pad(emb, (0, 0, 0, missing))
        return emb

    def _fuse(self, j: int, h_prev: torch.Tensor, emb: Optional[torch.Tensor]) -> torch.Tensor:
        h_part = self.hidden_norms[j](h_prev)
        e_part = self.emb_norms[j](emb) if (self.use_token_emb and emb is not None) else torch.zeros_like(h_part)
        return self.fuse_projs[j](torch.cat([h_part, e_part.to(h_part.dtype)], dim=-1))

    def _depth_states(
        self, token_ids: torch.Tensor, hidden: torch.Tensor, attention_mask: Optional[torch.Tensor]
    ) -> Iterator[torch.Tensor]:
        """Yield h^(i) for depth i = 2..k. Requires token_ids to cover positions up to T-1+(k-1)
        for full coverage; positions whose conditioning token is missing get a zero embedding
        (those positions only ever predict targets past the end of the sequence)."""
        T = hidden.size(1)
        ctx = self._aux_context(hidden, attention_mask)
        h_prev = hidden
        for j, block in enumerate(self.aux_blocks):
            emb = self._shifted_embeddings(token_ids, j + 1, T) if self.use_token_emb else None
            h = self._run_aux_block(block, self._fuse(j, h_prev if self.chain else hidden, emb), ctx)
            yield h
            h_prev = h

    def iter_head_logits(
        self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> Iterator[torch.Tensor]:
        hidden = self.trunk_hidden(input_ids, attention_mask)
        yield self.backbone.lm_head(hidden)
        for j, h in enumerate(self._depth_states(input_ids, hidden, attention_mask)):
            yield self.backbone.lm_head(self.aux_norms[j](h))

    @torch.no_grad()
    def draft(self, seq: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """Sequential greedy drafting: depth i is conditioned on the model's own draft of x_{t+i-1}."""
        L = seq.size(1)
        ctx = self._aux_context(hidden, None)
        d1 = self.backbone.lm_head(hidden[:, -1]).argmax(-1)
        drafts = [d1]
        tokens = torch.cat([seq, d1[:, None]], dim=1)
        h_prev = hidden
        for j, block in enumerate(self.aux_blocks):
            emb = self._shifted_embeddings(tokens, j + 1, L) if self.use_token_emb else None
            h = self._run_aux_block(block, self._fuse(j, h_prev if self.chain else hidden, emb), ctx)
            d = self.backbone.lm_head(self.aux_norms[j](h[:, -1])).argmax(-1)
            drafts.append(d)
            tokens = torch.cat([tokens, d[:, None]], dim=1)
            h_prev = h
        return torch.stack(drafts, dim=1)


def build_model(cfg: PipelineConfig, model_type: str, backbone: Optional[PreTrainedModel] = None) -> nn.Module:
    """Instantiate any model variant listed in MODEL_TYPES."""
    kind = model_type.lower()
    common = dict(backbone=backbone, gradient_checkpointing=cfg.gradient_checkpointing)
    if kind == "base_ntp":
        return BaseNTPModel(cfg.backbone, **common)
    mtp = dict(num_heads=cfg.num_heads, head_weights=cfg.head_weights, **common)
    if kind == "standard_mtp":
        return StandardMTPModel(cfg.backbone, **mtp)
    if kind == "improved_mtp":
        return CausalMTPModel(cfg.backbone, chain=True, use_token_emb=True, **mtp)
    if kind == "ablation_parallel_emb":
        return CausalMTPModel(cfg.backbone, chain=False, use_token_emb=True, **mtp)
    if kind == "ablation_chain_no_emb":
        return CausalMTPModel(cfg.backbone, chain=True, use_token_emb=False, **mtp)
    if kind == "ablation_parallel_no_emb":
        return CausalMTPModel(cfg.backbone, chain=False, use_token_emb=False, **mtp)
    raise ValueError(f"Unknown model type: {model_type}. Choose from {list(MODEL_TYPES)}")


# =============================================================================
# 5. Decoding: greedy baseline and self-speculative (draft with MTP heads, verify with head 1)
# =============================================================================


@torch.no_grad()
def greedy_decode(model: BaseNTPModel, prompt: torch.Tensor, max_new_tokens: int) -> Tuple[torch.Tensor, int]:
    """Plain greedy decoding with the main head: one trunk forward per generated token."""
    seq = prompt
    forwards = 0
    for _ in range(max_new_tokens):
        hidden = model.trunk_hidden(seq)
        forwards += 1
        nxt = model.backbone.lm_head(hidden[:, -1]).argmax(-1, keepdim=True)
        seq = torch.cat([seq, nxt], dim=1)
    return seq[:, prompt.size(1) :], forwards


@torch.no_grad()
def self_speculative_decode(
    model: StandardMTPModel, prompt: torch.Tensor, max_new_tokens: int
) -> Tuple[torch.Tensor, int, List[int]]:
    """Greedy self-speculative decoding (Stern et al. 2018; Gloeckle et al. 2024; Cai et al. 2024).

    Each round: the MTP heads draft k tokens from the last position, then ONE trunk forward over
    prefix+drafts verifies them with the main head. The longest prefix of drafts that matches the
    main head's greedy choice is accepted (always >= 1 token, because draft 1 IS the main head's
    greedy token). The output is therefore identical to greedy decoding, up to float round-off.
    Returns (new_tokens, trunk_forwards, accepted_tokens_per_round).
    """
    seq = prompt
    start = prompt.size(1)
    hidden = model.trunk_hidden(seq)
    forwards = 1
    accepted: List[int] = []
    k = model.num_heads
    while seq.size(1) - start < max_new_tokens:
        drafts = model.draft(seq, hidden)  # [1, k]
        L = seq.size(1)
        cand = torch.cat([seq, drafts], dim=1)
        cand_hidden = model.trunk_hidden(cand)
        forwards += 1
        preds = model.backbone.lm_head(cand_hidden[:, L - 1 : L - 1 + k]).argmax(-1)  # main-head greedy at each slot
        n = 1
        while n < k and int(drafts[0, n]) == int(preds[0, n]):
            n += 1
        seq = cand[:, : L + n]
        hidden = cand_hidden[:, : L + n]
        accepted.append(n)
    return seq[:, start : start + max_new_tokens], forwards, accepted


# ---- Bonus: KV-cache inference optimization (independent of MTP) -------------------------------------


def _trunk_step(model: BaseNTPModel, new_ids: torch.Tensor, cache: DynamicCache) -> torch.Tensor:
    """Run the trunk over `new_ids` only, attending to cached keys/values of all earlier positions.
    Positions are taken from the cache length, so RoPE and the causal mask match a full recompute."""
    out = model.backbone.model(input_ids=new_ids, past_key_values=cache, use_cache=True)
    return out.last_hidden_state


@torch.no_grad()
def kv_greedy_decode(model: BaseNTPModel, prompt: torch.Tensor, max_new_tokens: int) -> Tuple[torch.Tensor, int]:
    """Greedy decoding with a key/value cache: the prompt is encoded once (prefill), then each step
    feeds a single token instead of the whole sequence. Same tokens as `greedy_decode`, up to
    float round-off; per-step cost no longer grows with the sequence length."""
    cache = DynamicCache()
    hidden = _trunk_step(model, prompt, cache)
    out: List[torch.Tensor] = []
    nxt = model.backbone.lm_head(hidden[:, -1]).argmax(-1, keepdim=True)
    for i in range(max_new_tokens):
        out.append(nxt)
        if i == max_new_tokens - 1:
            break
        hidden = _trunk_step(model, nxt, cache)
        nxt = model.backbone.lm_head(hidden[:, -1]).argmax(-1, keepdim=True)
    return torch.cat(out, dim=1), max_new_tokens


@torch.no_grad()
def kv_self_speculative_decode(
    model: StandardMTPModel, prompt: torch.Tensor, max_new_tokens: int
) -> Tuple[torch.Tensor, int, List[int]]:
    """Self-speculative decoding with a trunk KV cache (the two optimizations stacked).

    The cache always holds exactly the accepted prefix. Verification feeds only the k drafts; after
    acceptance of n tokens the cache is cropped back to the accepted length, discarding the keys and
    values of rejected drafts. The auxiliary modules (one block each) still run over the full
    hidden-state sequence, which is kept alongside the cache.
    """
    cache = DynamicCache()
    seq = prompt
    start = prompt.size(1)
    hidden = _trunk_step(model, seq, cache)
    forwards = 1
    accepted: List[int] = []
    k = model.num_heads
    while seq.size(1) - start < max_new_tokens:
        drafts = model.draft(seq, hidden)  # [1, k]
        L = seq.size(1)
        new_hidden = _trunk_step(model, drafts, cache)  # positions L .. L+k-1
        forwards += 1
        # main-head greedy prediction for slots L-1 .. L+k-2
        slots = torch.cat([hidden[:, -1:], new_hidden[:, : k - 1]], dim=1)
        preds = model.backbone.lm_head(slots).argmax(-1)
        n = 1
        while n < k and int(drafts[0, n]) == int(preds[0, n]):
            n += 1
        cache.crop(L + n)
        seq = torch.cat([seq, drafts[:, :n]], dim=1)
        hidden = torch.cat([hidden, new_hidden[:, :n]], dim=1)
        accepted.append(n)
    return seq[:, start : start + max_new_tokens], forwards, accepted


class CudaGraphTrunk:
    """Static KV cache + CUDA graph for fixed-size trunk steps (bonus optimization, not MTP-specific).

    At batch size 1 a 135M model is launch-bound: a trunk forward costs about the same for 1 token
    as for 128 tokens, so the time goes to Python dispatch and ~400 kernel launches per step, not
    to arithmetic. We therefore (1) keep keys/values in a fixed-size `StaticCache` so that every
    decode step has identical tensor shapes and addresses, and (2) record one trunk step of
    `step_len` tokens as a CUDA graph once, then replay it with a single launch per step.

    Positions are passed explicitly, and the causal mask built from `cache_position` hides cache
    slots past the current position, so stale entries from rejected speculative drafts are
    ignored and later overwritten (no explicit rollback needed).
    """

    def __init__(self, model: BaseNTPModel, step_len: int, max_len: int = 384) -> None:
        self.model = model
        self.lm = model.backbone.model
        self.head = model.backbone.lm_head
        self.step_len = step_len
        self.max_len = max_len
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        self.cache = StaticCache(config=model.backbone.config, max_batch_size=1, max_cache_len=max_len,
                                 device=device, dtype=dtype)
        self.ids = torch.zeros(1, step_len, dtype=torch.long, device=device)
        self.pos = torch.arange(step_len, device=device)
        stream = torch.cuda.Stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(2):  # warm-up: kernel selection and allocations happen outside the graph
                self._step()
        torch.cuda.current_stream(device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.graph):
            self.hidden_out, self.argmax_out = self._step()
        self.cache.reset()

    def _step(self) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.lm(input_ids=self.ids, past_key_values=self.cache, cache_position=self.pos,
                    position_ids=self.pos[None], use_cache=True).last_hidden_state
        return h, self.head(h).argmax(-1)

    @torch.no_grad()
    def prefill(self, prompt: torch.Tensor) -> torch.Tensor:
        """Reset the cache and encode the prompt eagerly (variable length, run once per prompt)."""
        if prompt.size(1) + 1 > self.max_len:
            raise ValueError("prompt longer than the static cache")
        self.cache.reset()
        pos = torch.arange(prompt.size(1), device=prompt.device)
        return self.lm(input_ids=prompt, past_key_values=self.cache, cache_position=pos,
                       position_ids=pos[None], use_cache=True).last_hidden_state

    @torch.no_grad()
    def step(self, ids: torch.Tensor, start: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Replay the graph for `step_len` tokens at positions start..start+step_len-1.
        Returns views of the static output buffers (clone what must survive the next replay)."""
        if start + self.step_len > self.max_len:
            raise ValueError("sequence exceeds the static cache length")
        self.ids.copy_(ids)
        torch.arange(start, start + self.step_len, out=self.pos)
        self.graph.replay()
        return self.hidden_out, self.argmax_out


@torch.no_grad()
def graph_greedy_decode(runner: CudaGraphTrunk, prompt: torch.Tensor, max_new_tokens: int) -> Tuple[torch.Tensor, int]:
    """Greedy decoding: eager prefill, then one CUDA-graph replay (1 token) per generated token."""
    assert runner.step_len == 1
    hidden = runner.prefill(prompt)
    out = torch.empty(1, max_new_tokens, dtype=torch.long, device=prompt.device)
    out[:, 0] = runner.head(hidden[:, -1]).argmax(-1)
    L = prompt.size(1)
    for i in range(1, max_new_tokens):
        _, nxt = runner.step(out[:, i - 1 : i], L + i - 1)
        out[:, i] = nxt[:, 0]
    return out, max_new_tokens


@torch.no_grad()
def graph_self_speculative_decode(
    runner: CudaGraphTrunk, prompt: torch.Tensor, max_new_tokens: int
) -> Tuple[torch.Tensor, int, List[int]]:
    """Self-speculative decoding whose k-token verification is a CUDA-graph replay on the static cache.
    Drafting (the auxiliary heads) stays eager because its input length grows every round."""
    model = runner.model
    assert isinstance(model, StandardMTPModel) and runner.step_len == model.num_heads
    k = model.num_heads
    seq = prompt
    start = prompt.size(1)
    hidden = runner.prefill(prompt)
    forwards = 1
    accepted: List[int] = []
    while seq.size(1) - start < max_new_tokens:
        drafts = model.draft(seq, hidden)
        L = seq.size(1)
        new_hidden, preds_new = runner.step(drafts, L)
        forwards += 1
        first = runner.head(hidden[:, -1]).argmax(-1, keepdim=True)
        preds = torch.cat([first, preds_new[:, : k - 1]], dim=1)
        matches = (drafts[0, 1:] == preds[0, 1:]).tolist()  # one host sync per round
        n = 1
        while n < k and matches[n - 1]:
            n += 1
        seq = torch.cat([seq, drafts[:, :n]], dim=1)
        hidden = torch.cat([hidden, new_hidden[:, :n].clone()], dim=1)
        accepted.append(n)
    return seq[:, start : start + max_new_tokens], forwards, accepted


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def benchmark_inference_optimizations(
    model: nn.Module, prompts: torch.Tensor, max_new_tokens: int, device: torch.device, reps: int = 3
) -> Dict[str, Any]:
    """Bonus benchmark (fp32, batch size 1, greedy): no-cache decoding (baseline) vs a dynamic KV cache
    vs a static KV cache with CUDA-graph replay, and -- for MTP models -- the same optimizations
    stacked on self-speculative decoding.

    Speedups are relative to the no-cache greedy baseline of the same model; token agreement is
    measured against that baseline. Timing is repeated `reps` times (methods interleaved per prompt)
    and reported as mean and std.
    """
    import gc

    model.eval()
    is_mtp = isinstance(model, StandardMTPModel)
    max_len = prompts.size(1) + max_new_tokens + 8
    use_graph = device.type == "cuda"

    names = ["greedy", "greedy_kv"] + (["greedy_graph"] if use_graph else [])
    if is_mtp:
        names += ["spec", "spec_kv"] + (["spec_graph"] if use_graph else [])

    def make(name: str):
        """Build one decoding method (graph methods allocate their static cache and graph here)."""
        if name == "greedy":
            return lambda p: greedy_decode(model, p, max_new_tokens) + (None,)
        if name == "greedy_kv":
            return lambda p: kv_greedy_decode(model, p, max_new_tokens) + (None,)
        if name == "greedy_graph":
            g1 = CudaGraphTrunk(model, step_len=1, max_len=max_len)
            return lambda p: graph_greedy_decode(g1, p, max_new_tokens) + (None,)
        if name == "spec":
            return lambda p: self_speculative_decode(model, p, max_new_tokens)
        if name == "spec_kv":
            return lambda p: kv_self_speculative_decode(model, p, max_new_tokens)
        gk = CudaGraphTrunk(model, step_len=model.num_heads, max_len=max_len)
        return lambda p: graph_self_speculative_decode(gk, p, max_new_tokens)

    # Memory: each method measured in isolation (its own cache/graph built fresh) on the first prompt.
    memory: Dict[str, Dict[str, float]] = {}
    if device.type == "cuda":
        p0 = prompts[:1].to(device)
        for name in names:
            gc.collect()
            torch.cuda.empty_cache()
            _sync(device)
            start = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            fn = make(name)
            fn(p0)
            _sync(device)
            peak = torch.cuda.max_memory_allocated(device)
            memory[name] = {"peak_mb": round(peak / 2**20, 1), "extra_over_weights_mb": round((peak - start) / 2**20, 1)}
            del fn
        gc.collect()
        torch.cuda.empty_cache()

    methods: Dict[str, Any] = {name: make(name) for name in names}

    warm = prompts[:1].to(device)
    for fn in methods.values():
        fn(warm)

    times = {m: [0.0] * reps for m in methods}
    match = {m: 0 for m in methods}
    accepted = {m: [] for m in methods}
    n_prompts = prompts.size(0)
    for i in range(n_prompts):
        p = prompts[i : i + 1].to(device)
        reference = None
        for r in range(reps):
            for name, fn in methods.items():
                _sync(device)
                t0 = time.perf_counter()
                out, _, acc = fn(p)
                _sync(device)
                times[name][r] += time.perf_counter() - t0
                if r == 0:
                    if name == "greedy":
                        reference = out
                    match[name] += int((out == reference).sum().item())
                    if acc is not None:
                        accepted[name].extend(acc)
    total = n_prompts * max_new_tokens
    base_tps = [total / t for t in times["greedy"]]
    result: Dict[str, Any] = {
        "setting": {"num_prompts": n_prompts, "prompt_len": int(prompts.size(1)), "new_tokens": max_new_tokens,
                    "batch_size": 1, "reps": reps, "decoding": "greedy"},
        "methods": {},
    }
    for name in methods:
        tps = [total / t for t in times[name]]
        speedups = [a / b for a, b in zip(tps, base_tps)]
        row = {
            "tokens_per_sec": _mean_std(tps),
            "ms_per_token": _mean_std([1000 * t / total for t in times[name]]),
            "speedup_vs_baseline": _mean_std(speedups),
            "token_match_vs_baseline": round(match[name] / total, 6),
            "kv_cache": {"greedy": "none", "spec": "none"}.get(name, "static" if name.endswith("graph") else "dynamic"),
            "cuda_graph": name.endswith("graph"),
        }
        if name in memory:
            row.update(memory[name])
        if accepted[name]:
            row["mean_accepted_per_step"] = round(sum(accepted[name]) / len(accepted[name]), 4)
        result["methods"][name] = row
    result["setting"]["model_weights_mb"] = round(sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20, 1)
    del methods
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


BONUS_METHOD_NAMES = {
    "greedy": "Greedy, no cache (baseline)",
    "greedy_kv": "Greedy + KV cache",
    "greedy_graph": "Greedy + static KV cache + CUDA graph",
    "spec": "Self-speculative, no cache",
    "spec_kv": "Self-speculative + KV cache",
    "spec_graph": "Self-speculative + static KV cache + CUDA-graph verifier",
}


def run_bonus_benchmark(cfg: PipelineConfig, models: Sequence[str], seed: int, out_dir: str | Path,
                        settings: Sequence[Tuple[int, int]] = ((32, 64), (8, 256)), reps: int = 3) -> Dict[str, Any]:
    """Run `benchmark_inference_optimizations` for each trained model and write JSON, Markdown and a figure."""
    from matplotlib import pyplot as plt

    device = get_device(cfg.device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_prompts = benchmark_prompts(cfg)
    report: Dict[str, Any] = {"hardware": get_hardware_info(device), "seed": seed, "results": {}}
    for m in models:
        ckpt = checkpoint_path(dataclasses.replace(cfg, seed=seed), m)
        if not ckpt.exists():
            print(f"[skip] no checkpoint for {m} seed {seed}: {ckpt}")
            continue
        model = load_trained_model(cfg, m, ckpt, device)
        report["results"][m] = {}
        for n_prompts, new_tokens in settings:
            idx = torch.linspace(0, all_prompts.size(0) - 1, n_prompts).long()
            print(f"[bonus] {m}: {n_prompts} prompts x {new_tokens} new tokens")
            report["results"][m][f"{n_prompts}x{new_tokens}"] = benchmark_inference_optimizations(
                model, all_prompts[idx], new_tokens, device, reps=reps)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    save_json(report, out / "bonus_inference.json")

    names = {"base_ntp": "Base NTP", "standard_mtp": "Standard MTP", "improved_mtp": "Improved MTP"}
    md = ["# Bonus: static KV cache + CUDA-graph decoding (non-MTP inference optimization)", "",
          f"Seed-{seed} checkpoints, batch size 1, greedy. Mean ± std over {reps} timing repetitions. "
          "Speedup and token agreement are relative to the fp32 no-cache greedy baseline of the same model.", ""]
    for setting in [f"{a}x{b}" for a, b in settings]:
        a, b = setting.split("x")
        md += [f"## {a} prompts × {b} new tokens (64-token prompts)", "",
               "| Model | Method | Tokens/s | ms / token | Speedup | Tokens/step | Peak mem (MB) | Extra over weights (MB) | Same tokens as baseline |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for m, res in report["results"].items():
            for name, row in res[setting]["methods"].items():
                md.append(
                    f"| {names.get(m, m)} | {BONUS_METHOD_NAMES[name]} | {_fmt(*row['tokens_per_sec'], digits=1)} | "
                    f"{_fmt(*row['ms_per_token'], digits=2)} | {_fmt(*row['speedup_vs_baseline'], digits=2)}× | "
                    f"{row.get('mean_accepted_per_step', 1.0):.3f} | {row.get('peak_mb', float('nan')):.0f} | "
                    f"{row.get('extra_over_weights_mb', float('nan')):.0f} | {100 * row['token_match_vs_baseline']:.2f}% |")
        md.append("")
    (out / "bonus_inference.md").write_text("\n".join(md), encoding="utf-8")

    # figure: speedup per method and model, for each setting
    fig, axes = plt.subplots(1, len(settings), figsize=(3.6 * len(settings), 3.2), dpi=200, squeeze=False)
    order = list(BONUS_METHOD_NAMES)
    colors = ["#9e9e9e", "#4c72b0", "#64b5cd", "#dd8452", "#55a868", "#8fd18f"]
    for ax, (a, b) in zip(axes[0], settings):
        setting = f"{a}x{b}"
        ms = list(report["results"])
        width = 0.8 / len(order)
        for j, name in enumerate(order):
            ys = [report["results"][m][setting]["methods"].get(name, {}).get("speedup_vs_baseline", (0.0, 0.0)) for m in ms]
            ax.bar(np.arange(len(ms)) + j * width - 0.4 + width / 2, [y[0] for y in ys], width,
                   yerr=[y[1] for y in ys], capsize=1.5, color=colors[j], label=BONUS_METHOD_NAMES[name])
        ax.set_xticks(range(len(ms)), [names.get(m, m) for m in ms], fontsize=7)
        ax.axhline(1.0, color="k", lw=0.8, ls="--")
        ax.set_title(f"{b} new tokens", fontsize=9)
        ax.set_ylabel("Speedup vs no-cache greedy", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].legend(fontsize=5.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "bonus_speedup.png")
    plt.close(fig)
    return report


@torch.no_grad()
def benchmark_decoding(
    model: nn.Module, prompts: torch.Tensor, max_new_tokens: int, device: torch.device
) -> Dict[str, Any]:
    """Compare greedy vs self-speculative decoding on fixed prompts (batch size 1, fp32, no KV cache in either).

    Reports wall-clock latency, tokens/second, speedup, trunk forwards per generated token,
    mean accepted tokens per verification step, per-depth acceptance, and exact-match vs greedy.
    """
    was_training = model.training
    model.eval()
    is_mtp = isinstance(model, StandardMTPModel)

    # Warm-up (kernel selection / allocator) on the first prompt
    warm = prompts[:1].to(device)
    greedy_decode(model, warm, 8)
    if is_mtp:
        self_speculative_decode(model, warm, 8)

    g_time = s_time = 0.0
    g_forwards = s_forwards = 0
    total_tokens = 0
    matches = 0
    exact_sequences = 0
    accepted_all: List[int] = []
    per_prompt: List[Dict[str, Any]] = []

    for i in range(prompts.size(0)):
        p = prompts[i : i + 1].to(device)
        _sync(device)
        t0 = time.perf_counter()
        g_out, gf = greedy_decode(model, p, max_new_tokens)
        _sync(device)
        gt = time.perf_counter() - t0
        g_time += gt
        g_forwards += gf
        total_tokens += max_new_tokens
        row: Dict[str, Any] = {"prompt_idx": i, "greedy_sec": round(gt, 4)}

        if is_mtp:
            _sync(device)
            t0 = time.perf_counter()
            s_out, sf, acc = self_speculative_decode(model, p, max_new_tokens)
            _sync(device)
            st = time.perf_counter() - t0
            s_time += st
            s_forwards += sf
            accepted_all.extend(acc)
            same = (s_out == g_out).squeeze(0)
            matches += int(same.sum().item())
            exact_sequences += int(bool(same.all()))
            row.update({"spec_sec": round(st, 4), "spec_forwards": sf, "mean_accepted": round(sum(acc) / len(acc), 4)})
        per_prompt.append(row)

    if was_training:
        model.train()

    result: Dict[str, Any] = {
        "setting": {
            "num_prompts": int(prompts.size(0)),
            "prompt_len": int(prompts.size(1)),
            "new_tokens": max_new_tokens,
            "batch_size": 1,
            "dtype": "float32",
            "kv_cache": False,
            "decoding": "greedy",
        },
        "greedy": {
            "total_sec": round(g_time, 4),
            "tokens_per_sec": round(total_tokens / g_time, 3),
            "latency_ms_per_token": round(1000 * g_time / total_tokens, 4),
            "trunk_forwards_per_token": round(g_forwards / total_tokens, 4),
        },
        "per_prompt": per_prompt,
    }
    if is_mtp:
        k = model.num_heads
        rounds = len(accepted_all)
        # depth-d acceptance: P(draft d accepted | drafts 1..d-1 accepted)
        depth_acc = {}
        for d in range(2, k + 1):
            reached = sum(1 for a in accepted_all if a >= d - 1)
            ok = sum(1 for a in accepted_all if a >= d)
            depth_acc[f"depth_{d}"] = round(ok / reached, 4) if reached else 0.0
        result["speculative"] = {
            "total_sec": round(s_time, 4),
            "tokens_per_sec": round(total_tokens / s_time, 3),
            "latency_ms_per_token": round(1000 * s_time / total_tokens, 4),
            "trunk_forwards_per_token": round(s_forwards / total_tokens, 4),
            "mean_accepted_per_step": round(sum(accepted_all) / rounds, 4),
            "acceptance_by_depth": depth_acc,
            "speedup_vs_greedy": round(g_time / s_time, 4),
            "token_match_rate_vs_greedy": round(matches / total_tokens, 6),
            "exact_sequence_match_rate": round(exact_sequences / prompts.size(0), 4),
        }
    return result


# =============================================================================
# 6. Evaluation & Training
# =============================================================================


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
) -> Dict[str, Any]:
    """Token-weighted loss / perplexity / top-1 on the main head (+1), plus a per-head breakdown.

    Auxiliary heads are scored teacher-forced (for the improved model, depth i sees the true x_{t+i-1}).
    """
    was_training = model.training
    model.eval()

    loss_sums: Dict[int, float] = {}
    correct: Dict[int, int] = {}
    valid: Dict[int, int] = {}

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

        for offset, m in outputs.per_head_metrics.items():
            loss_sums[offset] = loss_sums.get(offset, 0.0) + float(m.loss.item()) * m.valid_tokens
            correct[offset] = correct.get(offset, 0) + m.correct_tokens
            valid[offset] = valid.get(offset, 0) + m.valid_tokens

    if was_training:
        model.train()

    if valid.get(1, 0) == 0:
        raise RuntimeError("Evaluation produced 0 valid tokens for main head (+1).")

    main_loss = loss_sums[1] / valid[1]
    per_head = {
        f"head_{offset}": {
            "loss": round(loss_sums[offset] / valid[offset], 6),
            "perplexity": round(math.exp(min(loss_sums[offset] / valid[offset], 20.0)), 4),
            "top1_accuracy": round(correct[offset] / valid[offset], 6),
            "valid_tokens": valid[offset],
        }
        for offset in sorted(valid)
        if valid[offset] > 0
    }
    return {
        "loss": round(main_loss, 6),
        "perplexity": round(math.exp(min(main_loss, 20.0)), 4),
        "top1_accuracy": round(correct[1] / valid[1], 6),
        "valid_tokens": valid[1],
        "per_head": per_head,
    }


def _build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW with weight decay excluded from norms and biases."""
    decay, no_decay, seen = [], [], set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.ndim < 2 or "norm" in name.lower() or "bias" in name.lower():
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )


def count_params(model: nn.Module) -> Dict[str, int]:
    """Total parameters (tied embedding counted once) and parameters added on top of the backbone."""
    total = sum(p.numel() for p in model.parameters())
    backbone = sum(p.numel() for p in model.backbone.parameters())  # type: ignore[attr-defined]
    return {"total_params": int(total), "backbone_params": int(backbone), "extra_params": int(total - backbone)}


def train_model(cfg: PipelineConfig, model_type: str) -> Dict[str, Any]:
    """Train one (model, seed) under the shared budget; save logs, metrics, decoding benchmark, checkpoint."""
    set_seed(cfg.seed)
    run_name = model_type.lower()
    out_dir = run_dir(cfg, run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json({"model_type": run_name, "description": MODEL_TYPES[run_name], **asdict(cfg)}, out_dir / "config.json")

    prepare_data(cfg)
    loaders = build_dataloaders(cfg)
    device = get_device(cfg.device)
    amp_dtype = get_amp_dtype(cfg.precision, device)

    model = build_model(cfg, run_name).to(device)
    params = count_params(model)

    optimizer = _build_optimizer(model, cfg.learning_rate, cfg.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, cfg.warmup_steps, cfg.max_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    initial_val = evaluate_model(model, loaders["validation"], device, amp_dtype)
    eval_history: List[Dict[str, Any]] = [{"step": 0, **initial_val}]
    best_val_loss = initial_val["loss"]
    best_step = 0
    best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}

    log_path = out_dir / "train_log.jsonl"
    if log_path.exists():
        log_path.unlink()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _sync(device)

    model.train()
    train_iter = iter(loaders["train"])
    tokens_processed = 0
    step_times: List[float] = []
    train_sec = 0.0  # optimisation time only (excludes periodic validation)
    progress = tqdm(range(1, cfg.max_steps + 1), desc=f"Train {run_name} s{cfg.seed}")

    for step in progress:
        _sync(device)
        t_step = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        step_total_loss = 0.0
        step_main_loss = 0.0

        for _ in range(cfg.grad_accum_steps):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(loaders["train"])
                batch = next(train_iter)

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            tokens_processed += int((labels != -100).sum().item())

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                assert outputs.loss is not None
                scaled_loss = outputs.loss / cfg.grad_accum_steps

            scaler.scale(scaled_loss).backward()
            step_total_loss += float(outputs.loss.item()) / cfg.grad_accum_steps
            step_main_loss += float(outputs.per_head_metrics[1].loss.item()) / cfg.grad_accum_steps

        scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm).item())
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        _sync(device)
        dt = time.perf_counter() - t_step
        step_times.append(dt)
        train_sec += dt

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "step": step,
                        "train_total_loss": round(step_total_loss, 6),
                        "train_main_loss": round(step_main_loss, 6),
                        "lr": float(scheduler.get_last_lr()[0]),
                        "grad_norm": round(grad_norm, 4),
                        "step_sec": round(dt, 4),
                        "train_elapsed_sec": round(train_sec, 2),
                    }
                )
                + "\n"
            )
        progress.set_postfix(loss=f"{step_main_loss:.3f}", total=f"{step_total_loss:.3f}")

        if step % cfg.eval_every_steps == 0 or step == cfg.max_steps:
            val_metrics = evaluate_model(model, loaders["validation"], device, amp_dtype)
            eval_history.append({"step": step, **val_metrics})
            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                best_step = step
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}

    peak_mem_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
    median_step = statistics.median(step_times)

    model.load_state_dict(best_state)
    best_val = evaluate_model(model, loaders["validation"], device, amp_dtype)
    best_test = evaluate_model(model, loaders["test"], device, amp_dtype)
    save_json({"eval_history": eval_history}, out_dir / "eval_history.json")

    decoding = benchmark_decoding(model, benchmark_prompts(cfg), cfg.bench_new_tokens, device)
    save_json(decoding, out_dir / "decoding_benchmark.json")

    ckpt = None
    if cfg.save_checkpoint:
        ckpt = checkpoint_path(cfg, run_name)
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, ckpt)

    summary: Dict[str, Any] = {
        "run_name": run_name,
        "description": MODEL_TYPES[run_name],
        "seed": cfg.seed,
        "config": asdict(cfg),
        "hardware": get_hardware_info(device),
        "parameters": params,
        "training_budget": {
            "max_steps": cfg.max_steps,
            "micro_batch_size": cfg.micro_batch_size,
            "grad_accum_steps": cfg.grad_accum_steps,
            "effective_batch_sequences": cfg.micro_batch_size * cfg.grad_accum_steps,
            "block_size": cfg.block_size,
            "tokens_processed": tokens_processed,
            "learning_rate": cfg.learning_rate,
        },
        "initial_validation": initial_val,
        "best_step": best_step,
        "best_validation": best_val,
        "test": best_test,
        "final_validation": eval_history[-1],
        "training_time_sec": round(train_sec, 2),
        "median_step_sec": round(median_step, 4),
        # Stall-robust estimate: median step time x number of steps
        "training_time_robust_sec": round(median_step * cfg.max_steps, 2),
        "train_tokens_per_sec": round(tokens_processed / train_sec, 1),
        "peak_gpu_memory_mb": peak_mem_mb,
        "decoding": {k: v for k, v in decoding.items() if k != "per_prompt"},
        "best_checkpoint": ckpt.as_posix() if ckpt else None,
    }
    if isinstance(model, StandardMTPModel):
        summary["mtp"] = {"num_heads": cfg.num_heads, "head_weights": cfg.head_weights}
    save_json(summary, out_dir / "summary.json")

    del model, optimizer, best_state
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def load_trained_model(cfg: PipelineConfig, model_type: str, ckpt: str | Path, device: torch.device) -> nn.Module:
    """Build a model variant and load a saved state_dict."""
    model = build_model(cfg, model_type).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    return model


# =============================================================================
# 7. Aggregation: tables + figures over models and seeds
# =============================================================================


def _mean_std(values: List[float]) -> Tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def _fmt(mean: float, std: float, digits: int = 4, scale: float = 1.0, suffix: str = "") -> str:
    if math.isnan(mean):
        return "—"
    return f"{mean * scale:.{digits}f} ± {std * scale:.{digits}f}{suffix}"


def aggregate_results(results_dir: str | Path = "results") -> Dict[str, Any]:
    """Collect every results/<model>/seed_*/summary.json into mean ± std tables and figures."""
    from matplotlib import pyplot as plt

    out_dir = Path(results_dir)
    runs: Dict[str, List[Dict[str, Any]]] = {}
    histories: Dict[str, List[List[Dict[str, Any]]]] = {}
    for model in MODEL_TYPES:
        for summary_path in sorted((out_dir / model).glob("seed_*/summary.json")):
            runs.setdefault(model, []).append(json.loads(summary_path.read_text(encoding="utf-8")))
            hist = json.loads((summary_path.parent / "eval_history.json").read_text(encoding="utf-8"))
            histories.setdefault(model, []).append(hist["eval_history"])
    if not runs:
        raise FileNotFoundError(f"No run summaries found under {out_dir}/<model>/seed_*/")

    def metric(rs: List[Dict[str, Any]], fn) -> Tuple[float, float]:
        return _mean_std([float(fn(r)) for r in rs])

    table: Dict[str, Any] = {}
    for model, rs in runs.items():
        spec = [r["decoding"].get("speculative") for r in rs]
        row: Dict[str, Any] = {
            "seeds": [r["seed"] for r in rs],
            "total_params": rs[0]["parameters"]["total_params"],
            "extra_params": rs[0]["parameters"]["extra_params"],
            "val_loss": metric(rs, lambda r: r["best_validation"]["loss"]),
            "val_ppl": metric(rs, lambda r: r["best_validation"]["perplexity"]),
            "val_top1": metric(rs, lambda r: r["best_validation"]["top1_accuracy"]),
            "test_loss": metric(rs, lambda r: r["test"]["loss"]),
            "test_ppl": metric(rs, lambda r: r["test"]["perplexity"]),
            "test_top1": metric(rs, lambda r: r["test"]["top1_accuracy"]),
            "train_time_sec": metric(rs, lambda r: r["training_time_sec"]),
            "median_step_sec": metric(rs, lambda r: r["median_step_sec"]),
            "peak_mem_mb": metric(rs, lambda r: r["peak_gpu_memory_mb"]),
            "greedy_tok_s": metric(rs, lambda r: r["decoding"]["greedy"]["tokens_per_sec"]),
        }
        for h in range(2, 1 + max(len(r["best_validation"]["per_head"]) for r in rs)):
            row[f"val_top1_head{h}_teacher_forced"] = metric(rs, lambda r, h=h: r["best_validation"]["per_head"][f"head_{h}"]["top1_accuracy"])
        if all(s is not None for s in spec):
            row["mean_accepted"] = _mean_std([s["mean_accepted_per_step"] for s in spec])
            row["spec_tok_s"] = _mean_std([s["tokens_per_sec"] for s in spec])
            row["speedup"] = _mean_std([s["speedup_vs_greedy"] for s in spec])
            row["forwards_per_token"] = _mean_std([s["trunk_forwards_per_token"] for s in spec])
            row["token_match"] = _mean_std([s["token_match_rate_vs_greedy"] for s in spec])
            for d in spec[0]["acceptance_by_depth"]:
                row[f"accept_{d}"] = _mean_std([s["acceptance_by_depth"][d] for s in spec])
        else:
            row["mean_accepted"] = (1.0, 0.0)
            row["speedup"] = (1.0, 0.0)
            row["forwards_per_token"] = (1.0, 0.0)
        table[model] = row

    save_json({"models": table, "runs": {m: [r["seed"] for r in rs] for m, rs in runs.items()}}, out_dir / "final_comparison.json")

    names = {
        "base_ntp": "Base NTP",
        "standard_mtp": "Standard MTP",
        "improved_mtp": "Improved MTP",
        "ablation_parallel_emb": "Abl. A: emb, no chain",
        "ablation_chain_no_emb": "Abl. B: chain, no emb",
        "ablation_parallel_no_emb": "Abl. C: param-matched parallel",
    }
    for m, rs in runs.items():  # label MTP models with their actual k
        k_run = rs[0].get("mtp", {}).get("num_heads")
        if m in ("standard_mtp", "improved_mtp") and k_run:
            names[m] += f" (k={k_run})"
    depths = sorted({int(key.rsplit("_", 1)[1]) for row in table.values() for key in row if key.startswith("accept_depth_")})

    def line(model: str, cells: List[str]) -> str:
        return f"| {names[model]} | " + " | ".join(cells) + " |"

    md: List[str] = ["# Final Comparison (mean ± std over seeds)", ""]
    seeds_note = ", ".join(f"{names[m]}: {table[m]['seeds']}" for m in table)
    md += [f"Seeds — {seeds_note}", ""]
    md += [
        "## Required comparison (test split, best-val checkpoint)",
        "",
        "| Model | Test Loss | Test PPL | Test Top-1 | Training time (s) | Peak mem (MB) | Accepted tokens / step (target) | Speculative speedup |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in [x for x in PHASE2_MODELS + ABLATION_MODELS if x in table]:
        r = table[m]
        md.append(
            line(
                m,
                [
                    _fmt(*r["test_loss"]),
                    _fmt(*r["test_ppl"], digits=2),
                    _fmt(*r["test_top1"], digits=2, scale=100, suffix="%"),
                    _fmt(*r["train_time_sec"], digits=1),
                    _fmt(*r["peak_mem_mb"], digits=0),
                    _fmt(*r["mean_accepted"], digits=3),
                    _fmt(*r["speedup"], digits=3) + "×",
                ],
            )
        )
    md += [
        "",
        "## Validation metrics and parameters",
        "",
        "| Model | Total params | Extra params | Val Loss | Val PPL | Val Top-1 | Median step (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in [x for x in PHASE2_MODELS + ABLATION_MODELS if x in table]:
        r = table[m]
        md.append(
            line(
                m,
                [
                    f"{r['total_params']:,}",
                    f"{r['extra_params']:,}",
                    _fmt(*r["val_loss"]),
                    _fmt(*r["val_ppl"], digits=2),
                    _fmt(*r["val_top1"], digits=2, scale=100, suffix="%"),
                    _fmt(*r["median_step_sec"], digits=3),
                ],
            )
        )
    mtp_models = [m for m in PHASE2_MODELS + ABLATION_MODELS if m in table and "accept_depth_2" in table[m]]
    if mtp_models:
        md += [
            "",
            "## Self-speculative decoding (greedy, fp32, batch 1, no KV cache)",
            "",
            "| Model | Accept d2 | Accept d3 | Accept d4 | Tokens / step | Trunk fwd / token | Tok/s greedy | Tok/s speculative | Speedup | Match vs greedy |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m in mtp_models:
            r = table[m]
            md.append(
                line(
                    m,
                    [
                        _fmt(*r.get("accept_depth_2", (math.nan, 0)), digits=1, scale=100, suffix="%"),
                        _fmt(*r.get("accept_depth_3", (math.nan, 0)), digits=1, scale=100, suffix="%"),
                        _fmt(*r.get("accept_depth_4", (math.nan, 0)), digits=1, scale=100, suffix="%"),
                        _fmt(*r["mean_accepted"], digits=3),
                        _fmt(*r["forwards_per_token"], digits=3),
                        _fmt(*r["greedy_tok_s"], digits=1),
                        _fmt(*r["spec_tok_s"], digits=1),
                        _fmt(*r["speedup"], digits=3) + "×",
                        _fmt(*r["token_match"], digits=2, scale=100, suffix="%"),
                    ],
                )
            )
        md += [
            "",
            "## Auxiliary heads, teacher-forced validation top-1",
            "",
            "Note: for chained / embedding-conditioned variants depth i sees the true x_{t+i-1}, so these",
            "numbers are an upper bound on drafting quality; the acceptance rates above are the fair comparison.",
            "",
            "| Model | Head +2 | Head +3 | Head +4 |",
            "|---|---:|---:|---:|",
        ]
        for m in mtp_models:
            r = table[m]
            md.append(
                line(m, [_fmt(*r.get(f"val_top1_head{h}_teacher_forced", (math.nan, 0)), digits=2, scale=100, suffix="%")
                         for h in (2, 3, 4)])
            )

    md += ["", "## Per-seed raw results", "", "| Model | Seed | Val Loss | Test Loss | Test Top-1 | Train s | Tokens/step | Speedup |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in [x for x in PHASE2_MODELS + ABLATION_MODELS if x in runs]:
        for r in runs[m]:
            spec = r["decoding"].get("speculative")
            md.append(
                f"| {names[m]} | {r['seed']} | {r['best_validation']['loss']:.4f} | {r['test']['loss']:.4f} | "
                f"{100 * r['test']['top1_accuracy']:.2f}% | {r['training_time_sec']:.1f} | "
                f"{spec['mean_accepted_per_step']:.3f} | {spec['speedup_vs_greedy']:.3f}× |"
                if spec
                else f"| {names[m]} | {r['seed']} | {r['best_validation']['loss']:.4f} | {r['test']['loss']:.4f} | "
                f"{100 * r['test']['top1_accuracy']:.2f}% | {r['training_time_sec']:.1f} | 1.000 | 1.000× |"
            )
    (out_dir / "final_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---- Figures ----
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    order = [m for m in PHASE2_MODELS + ABLATION_MODELS if m in table]
    colors = {"base_ntp": "#4C72B0", "standard_mtp": "#DD8452", "improved_mtp": "#55A868", "ablation_parallel_emb": "#8172B3", "ablation_chain_no_emb": "#937860", "ablation_parallel_no_emb": "#DA8BC3"}

    # (1) validation loss curves, mean ± std band
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=200)
    for m in order:
        steps = [e["step"] for e in histories[m][0]]
        vals = np.array([[e["loss"] for e in h] for h in histories[m]])
        mu, sd = vals.mean(0), vals.std(0)
        ax.plot(steps, mu, marker="o", ms=3, label=names[m], color=colors[m])
        ax.fill_between(steps, mu - sd, mu + sd, alpha=0.15, color=colors[m])
    ax.set(xlabel="Optimizer step", ylabel="Validation loss (head +1)", title="Main-head validation loss")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "val_loss_curves.png")
    plt.close(fig)

    # (2) acceptance by depth for MTP variants
    if mtp_models:
        fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=200)
        width = 0.8 / len(mtp_models)
        for i, m in enumerate(mtp_models):
            ys = [table[m].get(f"accept_depth_{d}", (0.0, 0.0)) for d in depths]
            ax.bar(np.arange(len(depths)) + i * width - 0.4 + width / 2, [100 * y[0] for y in ys], width, yerr=[100 * y[1] for y in ys], capsize=2, label=names[m], color=colors[m])
        ax.set_xticks(range(len(depths)), [f"depth {d}" for d in depths])
        ax.set(ylabel="Conditional acceptance (%)", title="Self-speculative draft acceptance")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(fig_dir / "acceptance_by_depth.png")
        plt.close(fig)

        # (3) tokens per step and wall-clock speedup
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), dpi=200)
        for ax, key, title in ((axes[0], "mean_accepted", "Accepted tokens / verification"), (axes[1], "speedup", "Wall-clock speedup vs greedy")):
            ax.bar([names[m].split(" (k=")[0] for m in mtp_models], [table[m][key][0] for m in mtp_models], yerr=[table[m][key][1] for m in mtp_models], capsize=3, color=[colors[m] for m in mtp_models])
            ax.axhline(1.0, color="k", lw=0.8, ls="--")
            ax.set_title(title, fontsize=9)
            ax.tick_params(axis="x", labelrotation=25, labelsize=7)
            ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "speculative_summary.png")
        plt.close(fig)

    return table


# =============================================================================
# 8. CLI
# =============================================================================


def _expand_models(choice: str) -> List[str]:
    if choice == "phase2":
        return list(PHASE2_MODELS)
    if choice == "ablations":
        return list(ABLATION_MODELS)
    if choice == "all":
        return PHASE2_MODELS + ABLATION_MODELS
    return [choice]


def main() -> None:
    parser = argparse.ArgumentParser(description="AIE417 MTP pipeline: Base NTP, Standard MTP, Improved MTP.")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--block-size", type=int, default=128)
        p.add_argument("--max-steps", type=int, default=150)
        p.add_argument("--lr", type=float, default=5e-5)
        p.add_argument("--num-heads", type=int, default=4)
        p.add_argument("--results-dir", type=str, default="results")
        p.add_argument("--checkpoints-dir", type=str, default="checkpoints")

    model_choices = list(MODEL_TYPES) + ["phase2", "ablations", "all"]

    p_prep = sub.add_parser("prepare", help="Download, tokenize, and cache dataset splits.")
    add_common(p_prep)
    p_prep.add_argument("--force", action="store_true")

    p_train = sub.add_parser("train", help="Train one model group over one or more seeds.")
    add_common(p_train)
    p_train.add_argument("--model", choices=model_choices, default="phase2")
    p_train.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    p_train.add_argument("--save-checkpoint-seeds", type=int, nargs="*", default=[42],
                         help="Seeds whose best checkpoint is written to disk (used by the demo).")
    p_train.add_argument("--skip-existing", action="store_true", help="Skip runs whose summary.json already exists.")

    p_eval = sub.add_parser("evaluate", help="Evaluate a saved checkpoint on validation or test.")
    add_common(p_eval)
    p_eval.add_argument("--model", choices=list(MODEL_TYPES), required=True)
    p_eval.add_argument("--checkpoint", type=str, required=True)
    p_eval.add_argument("--split", choices=["validation", "test"], default="test")
    p_eval.add_argument("--output", type=str, default=None)

    p_bench = sub.add_parser("benchmark", help="Greedy vs self-speculative decoding benchmark for a checkpoint.")
    add_common(p_bench)
    p_bench.add_argument("--model", choices=list(MODEL_TYPES), required=True)
    p_bench.add_argument("--checkpoint", type=str, required=True)
    p_bench.add_argument("--output", type=str, default=None)

    p_bonus = sub.add_parser("bonus", help="Bonus: KV-cache (+fp16) inference benchmark on saved checkpoints.")
    add_common(p_bonus)
    p_bonus.add_argument("--models", nargs="+", default=PHASE2_MODELS, choices=list(MODEL_TYPES))
    p_bonus.add_argument("--seed", type=int, default=42, help="Which saved checkpoint seed to load.")
    p_bonus.add_argument("--reps", type=int, default=3)
    p_bonus.add_argument("--out-dir", type=str, default="results/bonus_inference")

    p_agg = sub.add_parser("aggregate", help="Build final comparison tables and figures from all runs.")
    p_agg.add_argument("--results-dir", type=str, default="results")

    args = parser.parse_args()

    if args.command == "aggregate":
        aggregate_results(args.results_dir)
        print((Path(args.results_dir) / "final_comparison.md").read_text(encoding="utf-8"))
        return

    def make_cfg(seed: int = 42, save_ckpt: bool = True) -> PipelineConfig:
        return PipelineConfig(
            seed=seed,
            block_size=args.block_size,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            num_heads=args.num_heads,
            results_dir=args.results_dir,
            checkpoints_dir=args.checkpoints_dir,
            save_checkpoint=save_ckpt,
        )

    if args.command == "prepare":
        print(json.dumps(prepare_data(make_cfg(), force=args.force), indent=2))
    elif args.command == "bonus":
        run_bonus_benchmark(make_cfg(args.seed), args.models, args.seed, args.out_dir, reps=args.reps)
        print((Path(args.out_dir) / "bonus_inference.md").read_text(encoding="utf-8"))
    elif args.command == "train":
        for seed in args.seeds:
            for m in _expand_models(args.model):
                cfg = make_cfg(seed, seed in args.save_checkpoint_seeds)
                if args.skip_existing and (run_dir(cfg, m) / "summary.json").exists():
                    print(f"[skip] {m} seed {seed}")
                    continue
                s = train_model(cfg, m)
                spec = s["decoding"].get("speculative", {})
                print(json.dumps({"model": m, "seed": seed, "val_loss": s["best_validation"]["loss"],
                                  "test_loss": s["test"]["loss"], "train_sec": s["training_time_sec"],
                                  "accepted_per_step": spec.get("mean_accepted_per_step")}))
    elif args.command in ("evaluate", "benchmark"):
        cfg = make_cfg()
        set_seed(cfg.seed)
        device = get_device(cfg.device)
        model = load_trained_model(cfg, args.model, args.checkpoint, device)
        if args.command == "evaluate":
            loaders = build_dataloaders(cfg)
            metrics = evaluate_model(model, loaders[args.split], device, get_amp_dtype(cfg.precision, device))
            payload = {"model": args.model, "split": args.split, "checkpoint": args.checkpoint, **metrics}
        else:
            payload = {"model": args.model, "checkpoint": args.checkpoint,
                       **benchmark_decoding(model, benchmark_prompts(cfg), cfg.bench_new_tokens, device)}
            payload.pop("per_prompt")
        if args.output:
            save_json(payload, args.output)
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
