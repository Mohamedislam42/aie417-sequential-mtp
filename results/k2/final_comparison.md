# Final Comparison (mean ± std over seeds)

Seeds — Standard MTP (k=2): [123, 2024, 42], Improved MTP (k=2): [123, 2024, 42]

## Required comparison (test split, best-val checkpoint)

| Model | Test Loss | Test PPL | Test Top-1 | Training time (s) | Peak mem (MB) | Accepted tokens / step (target) | Speculative speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard MTP (k=2) | 3.1106 ± 0.0008 | 22.43 ± 0.02 | 41.79 ± 0.01% | 208.3 ± 2.4 | 3170 ± 4 | 1.306 ± 0.015 | 1.205 ± 0.014× |
| Improved MTP (k=2) | 3.0562 ± 0.0015 | 21.25 ± 0.03 | 42.36 ± 0.01% | 205.8 ± 2.8 | 3179 ± 2 | 1.353 ± 0.013 | 1.233 ± 0.006× |

## Validation metrics and parameters

| Model | Total params | Extra params | Val Loss | Val PPL | Val Top-1 | Median step (s) |
|---|---:|---:|---:|---:|---:|---:|
| Standard MTP (k=2) | 138,055,680 | 3,540,672 | 3.1514 ± 0.0007 | 23.37 ± 0.02 | 41.10 ± 0.01% | 1.375 ± 0.009 |
| Improved MTP (k=2) | 138,720,384 | 4,205,376 | 3.0986 ± 0.0010 | 22.17 ± 0.02 | 41.71 ± 0.02% | 1.360 ± 0.017 |

## Self-speculative decoding (greedy, fp32, batch 1, no KV cache)

| Model | Accept d2 | Accept d3 | Accept d4 | Tokens / step | Trunk fwd / token | Tok/s greedy | Tok/s speculative | Speedup | Match vs greedy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard MTP (k=2) | 30.6 ± 1.5% | — | — | 1.306 ± 0.015 | 0.785 ± 0.008 | 35.2 ± 0.4 | 42.4 ± 0.5 | 1.205 ± 0.014× | 100.00 ± 0.00% |
| Improved MTP (k=2) | 35.3 ± 1.3% | — | — | 1.353 ± 0.013 | 0.758 ± 0.007 | 35.7 ± 0.2 | 44.1 ± 0.3 | 1.233 ± 0.006× | 100.00 ± 0.00% |

## Auxiliary heads, teacher-forced validation top-1

Note: for chained / embedding-conditioned variants depth i sees the true x_{t+i-1}, so these
numbers are an upper bound on drafting quality; the acceptance rates above are the fair comparison.

| Model | Head +2 | Head +3 | Head +4 |
|---|---:|---:|---:|
| Standard MTP (k=2) | 11.27 ± 0.07% | — | — |
| Improved MTP (k=2) | 17.31 ± 0.04% | — | — |

## Per-seed raw results

| Model | Seed | Val Loss | Test Loss | Test Top-1 | Train s | Tokens/step | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard MTP (k=2) | 123 | 3.1508 | 3.1100 | 41.79% | 208.3 | 1.293 | 1.192× |
| Standard MTP (k=2) | 2024 | 3.1512 | 3.1115 | 41.79% | 205.9 | 1.303 | 1.220× |
| Standard MTP (k=2) | 42 | 3.1521 | 3.1102 | 41.80% | 210.7 | 1.323 | 1.201× |
| Improved MTP (k=2) | 123 | 3.0974 | 3.0548 | 42.37% | 202.9 | 1.358 | 1.229× |
| Improved MTP (k=2) | 2024 | 3.0992 | 3.0578 | 42.35% | 208.4 | 1.339 | 1.231× |
| Improved MTP (k=2) | 42 | 3.0991 | 3.0560 | 42.37% | 206.1 | 1.363 | 1.240× |
