# Discussion 2 — Defense & Study Guide

Every team member is questioned individually ("Individual understanding": 4 marks, plus part of the paper mark).
Each person should be able to explain **every** section below without notes, and open the code at the right place.

---

## 1. The project in 60 seconds

- **Backbone:** SmolLM2-135M (30 Llama layers, hidden size d = 576, vocab 49,152, tied input/output embeddings).
  Small enough for a free T4; trained on WikiText-2 (128-token blocks).
- **Three models, same everything** (data, tokenizer, starting checkpoint, 150 steps × 32 sequences, lr 5e-5,
  3 seeds 42/123/2024, same evaluation code):
  1. **Base NTP:** predicts only the next token.
  2. **Standard MTP (k = 4):** 3 extra heads; head i predicts token t+i from the *same* trunk state h_t (parallel).
  3. **Improved MTP:** the 3 heads become *sequential causal modules*. Each depth also sees the **embedding of the
     token right before its target** and the **previous depth's output** (DeepSeek-V3 style).
- **Target metric (stated before the experiments):** accepted tokens per verification step in self-speculative
  decoding, under the constraint "main-head perplexity not worse than Standard MTP".
- **Result:** 1.542 vs 1.443 tokens/step (+6.9%), PPL 21.27 vs 23.84. The ablations show that the speed gain comes from
  the token embedding, but most of the PPL gain comes from the extra norm + projection, not from the method.
- **Bonus:** a static KV cache + CUDA graph gives 6.7× faster greedy decoding with identical output.

---

## 2. Concepts you must explain

**Next-token prediction (NTP).** Cross-entropy between the logits at position t and the token x_{t+1}.

**Multi-token prediction (MTP).** Head i at position t predicts x_{t+i}. The loss is the weighted sum
L = Σ w_i · L_i with w = [1, 0.5, 0.25, 0.125]. Far-future heads are harder and noisier, so they get smaller weights.

**Shifting and masking** (`compute_shifted_head_metrics`, main.py:345). For head i, the logits are `[:, :-i]` and the
labels are `[:, i:]`. A pair counts only if the label is not -100 and both positions are real tokens in the attention mask.

**Why head 1 is the evaluation head.** All three models have an identical head 1, so loss, PPL and top-1 are directly
comparable. At step 0 every model gives exactly the Base model's predictions (unit-tested).

**Perplexity** = exp(mean cross-entropy). **Top-1** = fraction of positions where argmax = true next token.

**Standard MTP's weakness (conditional independence).** Head 3 must guess x_{t+3} without knowing x_{t+1}, x_{t+2},
so it has to average over every possible intermediate token. Its accuracy is low (head +3: 5.9%, head +4: 4.9%).

**The improvement (equations in paper Sec. III-C):**
```
u_t^(i) = P_i [ RMSNorm(h_t^(i-1)) ; RMSNorm(E(x_{t+i-1})) ]   # concat 2d -> project to d
h^(i)   = DecoderBlock_i(u^(i))                                # causal attention over positions
logits  = W · RMSNorm(h_t^(i))                                 # shared, tied output matrix
```
- `E(x_{t+i-1})`: the embedding of the token **just before** the target. This is the information Standard MTP lacks.
- `h^(i-1)`: the chain; depth i builds on depth i-1.
- **No future leakage:** depth i only ever sees tokens ≤ t+i-1, never its target (unit test perturbs a token and
  checks exactly which logits change).
- **Extra parameters:** 3 × (2d² + 2d) = 1.99M (1.4% of the model).

**Teacher forcing vs inference.** In training, depth i gets the TRUE x_{t+i-1}. At inference it gets its own
draft. That's why teacher-forced accuracy (16%) is much higher than real acceptance: it's an upper bound.

**Self-speculative decoding** (`self_speculative_decode`, main.py:697):
1. Draft k tokens: d1 = the main head's greedy token (always correct), d2..d4 from the extra heads.
2. Run ONE trunk forward over sequence + drafts.
3. Accept d2, d3, ... while they equal what the main head would have chosen. Stop at the first mismatch.

Every accepted token saves one sequential forward pass. The output is **exactly** the greedy output, because the main
head decides everything (verified on 100% of tokens).

**Tokens per step** = average accepted tokens per verification (1 = no gain, k = perfect). It doesn't depend on
hardware, which is why it's the primary metric. Wall-clock speedup is secondary because a shared GPU is noisy.

---

## 3. Code map (main.py)

| What | Where |
|---|---|
| Config (all hyperparameters) | `PipelineConfig`, main.py:51 |
| Data: tokenize, pack into 128-token blocks, checksums | `_tokenize_and_pack` :207, `prepare_data` :237 |
| Shifted targets + masking + per-head metrics | `compute_shifted_head_metrics` :345 |
| Weighted MTP loss | `compute_weighted_mtp_loss` :384 |
| Base NTP model | `BaseNTPModel` :422 |
| Standard MTP (parallel heads) | `StandardMTPModel` :459, its `draft` :557 |
| **Improved MTP** (sequential modules + ablation switches) | `CausalMTPModel` :570, `_fuse` :611, `_depth_states` :616, `draft` :640 |
| Choosing a model variant | `build_model` :658 |
| Greedy / self-speculative decoding | `greedy_decode` :684, `self_speculative_decode` :697 |
| Bonus: KV cache, CUDA graph | `kv_greedy_decode` :741, `CudaGraphTrunk` :794, `graph_greedy_decode` :859 |
| Training loop (AMP, grad checkpointing, best-val checkpoint) | `train_model` :1288 |
| Evaluation | `evaluate_model` :1206 |
| Tables + figures | `aggregate_results` :1476 |
| Tests | `tests/test_mtp.py`, `tests/test_improved_mtp.py`, `tests/test_kv_cache.py` |

Commands: `python main.py train --model all`, `python main.py aggregate`, `python main.py bonus`,
`python demo.py`, `python -m pytest tests -q`.

---

## 4. The numbers to know (test split, mean of 3 seeds)

| | Base | Standard | Improved |
|---|---:|---:|---:|
| Test PPL | 21.00 | 23.84 | 21.27 |
| Top-1 | 42.45% | 41.22% | 42.37% |
| Params | 134.5M | 145.1M | 147.1M |
| Train time | 198 s | 224 s | 228 s |
| Peak memory | 3009 MB | 3376 MB | 3426 MB |
| **Tokens/step** | 1.00 | 1.443 | **1.542** |
| Speedup | 1.00× | 1.22× | 1.26× |

Ablations (all 147.1M parameters): C (no chain, no emb) PPL 21.68 / 1.449 tok/step; B (chain only) 21.51 / 1.458;
A (emb only) 21.43 / **1.564**; Improved (both) **21.27** / 1.542. With k = 2: Improved still wins (1.353 vs 1.306).

---

## 5. Likely questions (practise answering out loud)

1. **Why did you choose this improvement?** Standard MTP's heads can't see the tokens before their target
   (conditional independence), so drafts are inaccurate. DeepSeek-V3, Hydra and EAGLE show that conditioning on the
   previous token fixes this. It directly targets inference efficiency.
2. **Which component did you change exactly?** Only the auxiliary heads: each gets an input projection P_i of size 2d→d,
   two RMSNorms, the previous depth's state and the token embedding. The trunk, head 1, the data and the loss are unchanged.
3. **Is the gain just extra parameters?** No for speed, mostly yes for PPL. Control C has the *same* parameter count and
   reaches only 1.449 tokens/step (= Standard), but its PPL is 21.68. The norm + projection fixes most of Standard's PPL
   damage, while the token embedding gives the speed.
4. **Why is the improvement fair?** Same splits, tokenizer, checkpoint, steps, batch, lr, seeds and evaluation script.
   The ablations are exactly parameter-matched (unit-tested), and test numbers come from the best-validation checkpoint.
5. **Why is Standard MTP worse than Base in PPL?** The 3 extra losses pull the shared trunk towards predicting far
   tokens, and a small model with a short budget pays for that (Gloeckle et al. report the same for small models).
6. **Why is depth-4 acceptance higher for Standard (72.6% vs 52.3%)?** Selection effect: Standard reaches depth 4 in
   only 11% of rounds, presumably in easy contexts. What matters is the overall tokens/step.
7. **Why is teacher-forced accuracy much higher than acceptance?** In training, the module sees the true previous
   token; at inference it sees its own draft, which may be wrong (train/inference mismatch).
8. **Does speculative decoding change the output?** No: the main head verifies every token, so the output equals greedy
   decoding. We checked 100% of tokens on 32 prompts × 3 seeds.
9. **How do you know there's no future leakage?** A unit test changes one input token and checks that head i's logits
   are unchanged before position p-i and do change at p-i+1.
10. **Why does the chain not help acceptance?** With the embedding present, each module already sees the exact
    previous token, and its causal attention covers all earlier positions. The chain mostly adds gradient paths
    (a small PPL gain).
11. **Limitations?** One small model, 150 steps, one dataset, greedy decoding only, a noisy desktop GPU for timing,
    no KV cache in the main benchmark.
12. **Unsuccessful attempts?** We expected conditioning to fix the PPL loss; control C showed the projection does
    most of it. The loss-weight sweep was replaced by the factorial ablation. A plain KV cache and fp16 gave no speedup.
13. **Bonus: why did a KV cache not help, but a CUDA graph did?** At batch size 1 the time goes to launching hundreds
    of small GPU kernels (23 ms for 1 token vs 25 ms for 128 tokens). A CUDA graph replays the whole step as one
    launch → 6.7×. It needs a *static* cache so shapes and memory addresses never change.
14. **Bonus: why is speculative + graph slower than graph greedy?** The drafter still runs eagerly (its input grows
    each round, so it can't be a fixed-shape graph); once the trunk is cheap, the drafter dominates.
15. **Reproducibility?** Fixed seeds, data checksums, configs saved per run (`results/<model>/seed_*/config.json`),
    one command per step; checkpoints are regenerated by training.

---

## 6. Live demo script (about 2 minutes)

```
.\.venv\Scripts\python.exe demo.py
.\.venv\Scripts\python.exe demo.py --prompt "The history of the Roman Empire"
```
Point out: (1) the three continuations; (2) [brackets] = several tokens accepted in one step; (3) "same text: True";
(4) the speed table; (5) the BONUS table (≈6.7× faster, same text); (6) the multi-seed results table at the end.

Before the discussion, run `python -m pytest tests -q` once to show all tests pass.
