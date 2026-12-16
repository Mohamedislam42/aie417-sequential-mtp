# Phase 1 Draft Research Paper — Multi-Token Prediction & Improvement Proposal

**Course:** Selected Topics in AI 1 (`AIE417`)  
**Status:** Phase 1 Technical Checkpoint & Proposal Draft

---

## Abstract

Standard autoregressive causal language models trained with Next-Token Prediction (NTP) receive supervision from only a single future offset per forward pass and decode one token at a time. Multi-Token Prediction (MTP) augments a shared Transformer backbone with $k \ge 2$ future-token heads trained jointly, providing denser supervision and enabling native multi-token drafting. In Phase 1, we build a reproducible tokenization, training, unit-testing, and evaluation pipeline using `HuggingFaceTB/SmolLM2-135M` on `Salesforce/wikitext` (`wikitext-2-raw-v1`) within a 4 GB GPU memory budget. We verify our $k=4$ Standard MTP implementation with 7 automated tests covering shifted targets, right/left valid-position masking, gradient flow, and step-0 parity with Base NTP. Under an identically matched 150-step fine-tuning budget (614,400 tokens), Base NTP achieves `3.0877` validation loss (`21.93` perplexity, `41.80%` top-1 accuracy), while Standard MTP ($k=4$) reaches `3.2118` main-head validation loss (`24.82` perplexity, `40.55%` top-1 accuracy) with auxiliary head accuracies of `11.04%` (+2), `5.96%` (+3), and `4.81%` (+4). Diagnosing this gap reveals two structural limitations of parallel independent MTP: a conditional independence bottleneck across future horizons and cold-start gradient interference during short fine-tuning. For Phase 2, we propose **Sequential Causal MTP Conditioning** (DeepSeek-V3 style) with token-embedding fusion and define a fair multi-seed evaluation and parameter-matched ablation plan.

---

## 1. Introduction

Next-Token Prediction (NTP) trains causal language models to maximize $\sum_t \log P(x_{t+1} \mid x_{\le t})$. While simple, NTP supervises only one offset per token and restricts autoregressive inference to serial token-by-token generation, which is memory-bandwidth bound (Leviathan et al., 2023; Cai et al., 2024). Gloeckle et al. (2024) introduced Multi-Token Prediction (MTP), training a shared Transformer trunk with $k$ parallel output heads to jointly predict $x_{t+1}, \dots, x_{t+k}$.

In Phase 1, we:
1. Build a deterministic data/tokenization pipeline with fixed `train`/`validation`/`test` splits.
2. Fine-tune a Base NTP model and implement a $k=4$ Standard MTP model with weighted cross-entropy, target shifting, and padding masking.
3. Verify correctness via 7 unit tests.
4. Perform a controlled Base NTP vs. Standard MTP comparison on matched budget and evaluation code.
5. Propose one research-informed architectural improvement for Phase 2 backed by peer-reviewed/preprint literature.

---

## 2. Experimental Setup & Reproducible Pipeline

### 2.1 Model & Hardware Justification
- **Backbone:** `HuggingFaceTB/SmolLM2-135M` (134,515,008 parameters; 30 Llama-style layers, `hidden_size=576`, `intermediate_size=1536`, 9 attention heads, 3 KV heads via GQA, `vocab_size=49152`, tied word embeddings).
- **Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB VRAM, CUDA 12.1, FP16 mixed precision + gradient checkpointing). Keeping peak memory under 3.4 GB guarantees feasibility both locally and on free Colab/Kaggle T4 GPUs (16 GB VRAM).

### 2.2 Dataset & Tokenization
- **Dataset:** `Salesforce/wikitext` (`wikitext-2-raw-v1`), preserving canonical `train` (36,718 rows), `validation` (3,760 rows), and `test` (4,358 rows) splits.
- **Packing:** Non-empty lines are tokenized with the SmolLM2 tokenizer, delimited by `<|endoftext|>` (ID `0`), and packed into contiguous blocks of `block_size=128`:
  - `train`: 19,887 sequences (2,545,536 tokens, SHA-256 prefix `ae231c910988cf1d`)
  - `validation`: 2,077 sequences (265,856 tokens, SHA-256 prefix `e6c4258a6e61b944`)
  - `test`: 2,361 sequences (302,208 tokens, SHA-256 prefix `cfc8fe071b90829a`, held out for Phase 2)

---

## 3. Standard MTP Implementation & Verification

### 3.1 Architecture (`main.py` — `StandardMTPModel`)
Following Gloeckle et al. (2024):
- **Shared Trunk & Tied Unembedding:** `backbone.model` produces $h_t$, and `backbone.lm_head` is shared across all $k=4$ heads to avoid duplicating $49{,}152 \times 576$ vocabulary matrices.
- **Head 1 (+1, main head):** `lm_head(h_t)` directly, ensuring exact initialization parity with Base NTP.
- **Auxiliary Heads $i \in \{2,3,4\}$ (+2, +3, +4):** Independent parallel `LlamaDecoderLayer` + `LlamaRMSNorm` operating on $h_t$ before `lm_head`, adding 10,622,016 parameters (+7.9%, total 145,137,024).
- **Memory-Efficient Streaming:** Per-head logits are yielded lazily and immediately reduced to cross-entropy loss so multiple $(B, T, V)$ logit tensors are never simultaneously resident in VRAM.

### 3.2 Shifting, Masking & Weighted Loss (`main.py` — `compute_shifted_head_metrics`, `compute_weighted_mtp_loss`)
For offset $+i$, `logits[:, :-i, :]` predicts `labels[:, i:]`. A pair $(t, t+i)$ contributes to the loss if and only if `labels[:, t+i] != -100` AND (when `attention_mask` is supplied) both source `attention_mask[:, t] == 1` and target `attention_mask[:, t+i] == 1`. Total training loss is:
$$\mathcal{L}_{\text{MTP}} = \sum_{i=1}^{4} w_i \mathcal{L}_i, \qquad w = [1.0,\; 0.5,\; 0.25,\; 0.125].$$
All validation comparisons between Base NTP and Standard MTP evaluate strictly the **main next-token head (+1)** via `evaluate_model`.

### 3.3 Unit Tests (`tests/test_mtp.py`)
Seven automated `unittest` checks pass in 0.27s, verifying:
1. Exact shifted cross-entropy across offsets `+1..+4` and weighted aggregation.
2. Right-padding and left-padding masking invariance.
3. Finite zero loss (`0` valid tokens, no NaNs) on fully masked batches.
4. Non-zero gradient flow into `embed_tokens`, trunk layers, and all auxiliary heads (both with and without gradient checkpointing).
5. Exact logit, loss, and accuracy parity between MTP Head 1 and Base NTP at identical weights.
6. Error handling for invalid configs (`num_heads < 2` or mismatched `head_weights`).

---

## 4. Phase 1 Controlled Comparison Results

Both models were trained from identical pretrained weights with `seed=42`, FP16 AMP, gradient checkpointing, AdamW (`lr=5e-5`, cosine decay, 15 warmup steps), `micro_batch_size=4`, `grad_accum_steps=8` (32 sequences / 4,096 tokens per step), for 150 steps (614,400 tokens).

| Model | Total Params | Val Loss (Best) | Val PPL (Best) | Top-1 Acc (Best) | Training Time (s) | Peak GPU Mem (MB) |
|---|---:|---:|---:|---:|---:|---:|
| Step-0 Init (Both) | — | 3.7179 | 41.18 | 34.85% | — | — |
| **Base NTP** | 134,515,008 | **3.0877** | **21.93** | **41.80%** | 1772.85* | **3007.55** |
| **Standard MTP (k=4)** | 145,137,024 | 3.2118 | 24.82 | 40.55% | 784.25 | 3369.35 |

*\*Note on timing: Base NTP had a median step time of `5.66s` vs `2.91s` for Standard MTP, and its wall-clock total includes an isolated `853.21s` host-level pause on one step on the Windows laptop GPU.*

### Standard MTP Auxiliary Head Progression (Validation)

| Head Offset | Step-0 Loss / Acc | Step-150 Loss / Acc | Step-150 PPL |
|---|---:|---:|---:|
| **+1 (Main)** | 3.7179 / 34.85% | 3.2118 / 40.55% | 24.82 |
| **+2 (Aux)** | 8.0949 / 2.77% | 5.9703 / 11.04% | 391.63 |
| **+3 (Aux)** | 8.5994 / 1.80% | 6.6810 / 5.96% | 797.13 |
| **+4 (Aux)** | 8.8173 / 1.98% | 6.9333 / 4.81% | 1025.86 |

![Phase 1 Comparison](../results/phase1_original/phase1_comparison.png)

---

## 5. Limitations & Phase 2 Improvement Proposal

### 5.1 Observed Limitations
1. **Conditional Independence Bottleneck:** Parallel MTP predicts $x_{t+2}, x_{t+3}, x_{t+4}$ solely from $h_t$ without conditioning on intervening tokens $x_{t+1}, \dots, x_{t+i-1}$. Multi-token uncertainty grows rapidly with horizon, limiting `+2..+4` accuracy (`11.04%` down to `4.81%`).
2. **Cold-Start Gradient Interference:** Randomly initialized auxiliary heads begin at very high loss (`8.09–8.82`) and inject noisy gradients into the trunk over a short 150-step budget, degrading Head `+1` relative to Base NTP (`3.2118` vs. `3.0877`).

### 5.2 Proposed Improvement: Sequential Causal MTP Conditioning
We propose replacing the parallel independent auxiliary heads of Standard MTP with **Sequential Causal MTP Modules** (DeepSeek-AI, 2024). At prediction depth $i \in \{2, \dots, k\}$, module $i$ combines the normalized hidden state from depth $i-1$ with the normalized token embedding $E(x_{t+i-1})$ via a linear projection $W_{\text{proj}}^{(i)} \in \mathbb{R}^{d \times 2d}$ before passing through a lightweight causal `LlamaDecoderLayer` and shared `lm_head`:
$$u^{(i)}_t = W_{\text{proj}}^{(i)}\big[\text{RMSNorm}(h^{(i-1)}_t) \;\|\; \text{RMSNorm}(E(x_{t+i-1}))\big], \qquad h^{(i)}_t = \text{RMSNorm}(\text{Block}_i(u^{(i)}_t)).$$
This restores the exact autoregressive dependency chain across future horizons (analogous to feature/token conditioning in EAGLE and DeepSeek-V3) and directly enables coherent sequential drafting for self-speculative decoding.

### 5.3 Target Metrics & Fair Phase 2 Evaluation Plan
- **Pre-stated Target Metrics:**
  1. Main-head (`+1`) validation/test loss and perplexity, plus auxiliary head (`+2, +3, +4`) accuracy.
  2. Self-speculative decoding mean accepted draft length and generation throughput (tokens/sec).
- **Controlled Comparison & Ablations:** Evaluate Base NTP, Standard MTP, and Sequential Improved MTP under identical backbone initialization, tokenizer, `wikitext-2-raw-v1` splits (including held-out `test`), optimizer steps, and multiple seeds (`42`, `123`). Include two focused ablations:
  1. **Parameter-matched parallel control:** Widen/deepen Standard Parallel MTP heads to match the extra $2d \to d$ projection parameters of Sequential MTP, isolating causal conditioning vs. parameter count.
  2. **Depth & loss-weight sensitivity:** Compare $k \in \{2, 4\}$ and auxiliary loss weighting to measure the trade-off between Head `+1` quality and speculative acceptance rate.

---

## References
1. Gloeckle, F., Idrissi, B. Y., Rozière, B., Lopez-Paz, D., & Synnaeve, G. (2024). *Better & Faster Large Language Models via Multi-token Prediction*. ICML 2024, arXiv:2404.19737.
2. DeepSeek-AI (2024). *DeepSeek-V3 Technical Report*. arXiv:2412.19437.
3. Cai, T., Li, Y., Geng, Z., Peng, H., Lee, J. D., Chen, D., & Dao, T. (2024). *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*. ICML 2024, arXiv:2401.10774.
4. Li, Y., Wei, F., Zhang, C., & Zhang, H. (2024). *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*. ICML 2024, arXiv:2401.15077.
5. Leviathan, Y., Kalman, M., & Matias, Y. (2023). *Fast Inference from Transformers via Speculative Decoding*. ICML 2023, arXiv:2211.17192.
