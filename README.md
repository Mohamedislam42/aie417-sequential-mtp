# AIE417 — Multi-Token Prediction (MTP): Implementation, Improvement & Controlled Comparison

**Course:** Selected Topics in AI 1 (`AIE417`)
**Scope:** Phase 1 (Base NTP + Standard MTP + tests + proposal) **and** Phase 2 (Improved MTP, three-model
comparison, ablations, multi-seed results, live demo, final IEEE paper).

| Model | What it is |
|---|---|
| **Base NTP** | `SmolLM2-135M` fine-tuned with next-token prediction only. |
| **Standard MTP** | Same trunk + `k = 4` heads; head *i* predicts token *t+i*. Heads 2–4 are independent Transformer blocks reading the trunk state *h<sub>t</sub>* (Gloeckle et al., 2024). Weighted CE, *w* = [1, 0.5, 0.25, 0.125]. |
| **Improved MTP** | Heads 2–4 replaced by **sequential causal MTP modules** (DeepSeek-V3 style): depth *i* fuses the previous depth's state *h<sup>(i-1)</sup>* with the embedding of token *x<sub>t+i-1</sub>* through a 2d→d projection before its Transformer block. Head 1, loss, data and budget are unchanged. |

**Target metric (fixed before the Phase 2 runs):** inference efficiency of self-speculative decoding,
measured as *mean accepted tokens per verification step* (hardware-independent), with wall-clock speedup
as a secondary measure, subject to **non-inferior main-head test perplexity**.

---

## Repository structure

```text
aie417-mtp-project/
├── main.py                 # Everything: data, models, loss, training, eval, speculative decoding, aggregation, CLI
├── demo.py                 # Live three-model demo (greedy vs self-speculative generation + results table)
├── requirements.txt
├── tests/
│   ├── test_mtp.py         # Phase 1: shifted targets, masking, grad flow, head-1 parity, config checks (7 tests)
│   └── test_improved_mtp.py# Phase 2: no future leakage, parity, grad flow, parameter matching,
│                           #          draft == training forward, speculative == greedy (10 tests)
├── results/
│   ├── data_manifest.json  # Split sizes + SHA-256 tensor checksums (reproducibility check)
│   ├── <model>/seed_<s>/   # config.json, train_log.jsonl, eval_history.json, summary.json, decoding_benchmark.json
│   ├── final_comparison.md # Mean ± std tables over seeds (+ per-seed raw rows)
│   ├── final_comparison.json
│   ├── figures/            # val_loss_curves.png, acceptance_by_depth.png, speculative_summary.png
│   ├── logs/               # One JSON line per finished run
│   └── phase1_original/    # Original Phase 1 submission results (RTX 3050 laptop), kept for reference
└── paper/
    ├── final_paper.tex     # Phase 2 IEEE two-column paper (source)
    ├── final_paper.pdf     # Compiled paper (see "Building the paper")
    ├── figures/            # Copies of the figures used by the paper
    ├── references.bib
    └── phase1_draft.{tex,md}   # Phase 1 draft paper
```

Model variants (`python main.py train --model <name>`):

| Name | Chaining *h<sup>(i-1)</sup>* | Token embedding *E(x<sub>t+i-1</sub>)* | Role |
|---|:-:|:-:|---|
| `base_ntp` | – | – | Baseline 1 |
| `standard_mtp` | ✗ | ✗ | Baseline 2 (parallel heads) |
| `improved_mtp` | ✓ | ✓ | **Proposed improvement** |
| `ablation_parallel_emb` | ✗ | ✓ | Ablation A — is chaining needed? |
| `ablation_chain_no_emb` | ✓ | ✗ | Ablation B — is token conditioning needed? |
| `ablation_parallel_no_emb` | ✗ | ✗ | Ablation C — parameter-matched parallel control (are gains just extra parameters?) |

All three ablations have **exactly the same parameter count** as the improved model (unit-tested).

---

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # pick the CUDA build for your GPU
pip install -r requirements.txt
```

`transformers` is pinned below 4.52 because the MTP heads reuse `LlamaModel._update_causal_mask`.

```bash
python -m pytest tests -q                      # 17 unit tests (CPU, ~1 min)
python main.py prepare                         # fixed WikiText-2 splits; checksums must match results/data_manifest.json
python main.py train --model phase2 --seeds 42 123 2024      # Base NTP, Standard MTP, Improved MTP
python main.py train --model ablations --seeds 42 123 2024   # Ablations A, B, C
python main.py aggregate                       # -> results/final_comparison.md + results/figures/
python demo.py                                 # live demo (uses seed-42 checkpoints)
```

Other commands:

```bash
python main.py evaluate  --model improved_mtp --checkpoint checkpoints/improved_mtp/seed_42/best_model.pt --split test
python main.py benchmark --model improved_mtp --checkpoint checkpoints/improved_mtp/seed_42/best_model.pt
python demo.py --prompt "The history of the Roman Empire" --new-tokens 64
```

Only the seed-42 checkpoints are written to disk (`--save-checkpoint-seeds`); checkpoints are git-ignored.

---

## Controlled setup (identical for every model and seed)

| Item | Value |
|---|---|
| Backbone / tokenizer | `HuggingFaceTB/SmolLM2-135M` (30 layers, d = 576, V = 49,152, tied embeddings) |
| Starting point | Same pretrained checkpoint for every model; new MTP modules use PyTorch default init |
| Data | `Salesforce/wikitext`, `wikitext-2-raw-v1`; packed blocks of 128 tokens; 19,887 / 2,077 / 2,361 train / val / test sequences |
| Budget | 150 optimizer steps × 32 sequences × 128 tokens = **614,400 training tokens** |
| Optimizer | AdamW (β = 0.9, 0.95; wd 0.01), lr 5e-5, cosine, 15 warm-up steps, grad-clip 1.0 |
| Precision | FP16 autocast + gradient checkpointing (training); FP32 for the decoding benchmark |
| Model selection | Best validation main-head loss among steps {0, 50, 100, 150}; that checkpoint is scored on **test** |
| Seeds | 42, 123, 2024 (seed changes data order and new-module init) |
| Decoding benchmark | 32 fixed test prompts × 64 prompt tokens → 64 new tokens, greedy, batch 1, no KV cache in either method |
| Hardware | NVIDIA GeForce RTX 5060 Ti (8 GB), PyTorch 2.11 + CUDA 12.8, transformers 4.51.3 |

**Metric definitions.** Loss = token-weighted mean cross-entropy of head +1; PPL = exp(loss); top-1 = argmax
accuracy of head +1. Training time = sum of optimizer-step wall-clock (validation excluded); a stall-robust
`median_step_sec × steps` is also stored. Peak memory = `torch.cuda.max_memory_allocated` during training.
**Accepted tokens / step** = tokens produced per trunk verification forward in greedy self-speculative
decoding (1.0 for plain greedy, at most k = 4). **Speedup** = greedy wall time ÷ speculative wall time on the
same prompts and model. Speculative output is checked token-by-token against greedy output.

---

## Results

WikiText-2 **test** split, best-validation checkpoint, mean ± std over seeds 42/123/2024, RTX 5060 Ti.
Full tables (validation, per-seed rows, acceptance by depth): [results/final_comparison.md](results/final_comparison.md).

| Model | Params | Test PPL | Test Top-1 | Train time (s) | Peak mem (MB) | **Tokens / step** (target) | Speedup vs greedy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base NTP | 134.5M | 21.00 ± 0.01 | 42.45% | 197.6 ± 6.6 | 3009 | 1.000 | 1.00× |
| Standard MTP (k=4) | 145.1M | 23.84 ± 0.03 | 41.22% | 223.6 ± 1.6 | 3376 | 1.443 ± 0.014 | 1.22× |
| **Improved MTP (k=4)** | 147.1M | **21.27 ± 0.02** | 42.37% | 227.5 ± 3.3 | 3426 | **1.542 ± 0.026** | **1.26×** |

Speculative output matched plain greedy output on 100% of tokens for every model, seed and prompt.

**Ablations (all 147.1M parameters):**

| Variant | Chain | Token emb. | Test PPL | Tokens / step |
|---|:-:|:-:|---:|---:|
| C: param-matched parallel | ✗ | ✗ | 21.68 ± 0.02 | 1.449 ± 0.027 |
| B: chain only | ✓ | ✗ | 21.51 ± 0.03 | 1.458 ± 0.057 |
| A: embedding only | ✗ | ✓ | 21.43 ± 0.02 | 1.564 ± 0.012 |
| Improved (both) | ✓ | ✓ | 21.27 ± 0.02 | 1.542 ± 0.026 |

What this shows:

- The **acceptance gain comes from the method**, specifically from conditioning each module on the token it follows. The parameter-matched control C drafts no better than Standard MTP.
- Most of the **perplexity gain over Standard MTP comes from the extra input norm and projection**, not from conditioning: control C already recovers 2.16 of the 2.57 points.
- The full chain adds a further small perplexity improvement but no acceptance gain.

**Sensitivity to k** ([results/k2/final_comparison.md](results/k2/final_comparison.md), 3 seeds): with k=2 the improved model still wins: PPL 21.25 vs 22.43, and 1.353 vs 1.306 tokens/step. Standard MTP's perplexity cost grows with k, while the improved model's stays flat.

Reproduce the k=2 runs:

```
python main.py train --model standard_mtp --num-heads 2 --save-checkpoint-seeds --results-dir results/k2 --checkpoints-dir checkpoints/k2
python main.py train --model improved_mtp --num-heads 2 --save-checkpoint-seeds --results-dir results/k2 --checkpoints-dir checkpoints/k2
python main.py aggregate --results-dir results/k2
```

---

## Bonus: inference optimization beyond MTP

```
python main.py bonus          # writes results/bonus_inference/{bonus_inference.json,.md,bonus_speedup.png}
```

- **Diagnosis:** a plain KV cache gives **no speedup** (1.01×). At batch size 1 this 135M model is launch-bound: one trunk forward takes 23 ms for 1 token and 25 ms for 128 tokens.
- **Fix:** a **static KV cache + CUDA graph** (`CudaGraphTrunk` in `main.py`). Each decode step is recorded once and then replayed as a single launch.

32 prompts × 64 new tokens, fp32, batch 1, seed-42 checkpoints ([full table](results/bonus_inference/bonus_inference.md)):

| Method | Base NTP | Standard MTP | Improved MTP |
|---|---:|---:|---:|
| Greedy, no cache | 40.8 tok/s | 40.5 tok/s | 39.7 tok/s |
| + dynamic KV cache | 1.01× | 1.02× | 1.01× |
| **+ static KV cache + CUDA graph** | **6.65×** | **6.66×** | **6.77×** |
| Self-speculative + CUDA-graph verifier | — | 4.38× | 4.10× |

- **Memory:** negligible cost. In a short check on Improved MTP, peak GPU memory was 581 MB without a cache and 600 MB
  with the static cache + graph, against 561 MB of fp32 weights. `python main.py bonus` now reports peak memory per method.
- **Trade-offs:** the maximum sequence length is fixed in advance, there is a one-time capture cost, and shapes must
  be fixed, so the growing-length drafter cannot be captured.
- **Same output:** every method produced exactly the baseline's greedy tokens. Unit tests in `tests/test_kv_cache.py` check this too.
- **Stacking with MTP is slower than graph-greedy alone:** once launch overhead is gone, the eager draft heads become the bottleneck. Capturing the drafter in a graph is the next step (see the paper, Section "Bonus").

---

## Building the paper

`paper/final_paper.tex` uses `IEEEtran` and `references.bib`, and reads figures from `paper/figures/`. Upload the
`paper/` folder to Overleaf (or run `latexmk -pdf final_paper.tex` with a TeX distribution) to build the PDF.

---

## Code provenance & academic disclosure

- **Original project code:** data packing, MTP shifting/masking/weighted loss, `BaseNTPModel`,
  `StandardMTPModel`, `CausalMTPModel` (improved MTP and ablations), self-speculative decoding and benchmark,
  training/evaluation/aggregation (`main.py`), `demo.py`, and all unit tests were written for this project.
- **Adapted ideas:** parallel MTP heads follow Gloeckle et al. (2024); the sequential MTP module follows the
  DeepSeek-V3 technical report (2024); draft-and-verify decoding follows Stern et al. (2018), Leviathan et al. (2023)
  and Medusa (Cai et al., 2024). No code was copied from those projects.
- **Reused libraries:** PyTorch; Hugging Face `transformers` (`LlamaForCausalLM`, `LlamaDecoderLayer`,
  `LlamaRMSNorm`, `AutoTokenizer`, cosine scheduler, `DynamicCache`/`StaticCache` for the bonus) and `datasets`;
  PyTorch `torch.cuda.CUDAGraph` for the bonus; pretrained `HuggingFaceTB/SmolLM2-135M`.
- **Bonus (original code using library primitives):** `kv_greedy_decode`, `kv_self_speculative_decode`,
  `CudaGraphTrunk`, `graph_greedy_decode`, `graph_self_speculative_decode` and their benchmark were written for this
  project. The CUDA-graph decoding pattern (static cache + one captured decode step) is a standard technique used by
  inference frameworks; no external code was copied.
- **AI-assisted development:** AI coding assistants were used to help structure, implement, debug and test the
  code and to draft documentation. All experiments were executed on the hardware listed above and every
  reported number is produced by the scripts in this repository.
