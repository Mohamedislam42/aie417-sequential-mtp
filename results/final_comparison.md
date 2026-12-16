# Final Comparison (mean ± std over seeds)

Seeds — Base NTP: [123, 2024, 42], Standard MTP (k=4): [123, 2024, 42], Improved MTP (k=4): [123, 2024, 42], Abl. A: emb, no chain: [123, 2024, 42], Abl. B: chain, no emb: [123, 2024, 42], Abl. C: param-matched parallel: [123, 2024, 42]

## Required comparison (test split, best-val checkpoint)

| Model | Test Loss | Test PPL | Test Top-1 | Training time (s) | Peak mem (MB) | Accepted tokens / step (target) | Speculative speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base NTP | 3.0443 ± 0.0003 | 21.00 ± 0.01 | 42.45 ± 0.01% | 197.6 ± 6.6 | 3009 ± 2 | 1.000 ± 0.000 | 1.000 ± 0.000× |
| Standard MTP (k=4) | 3.1716 ± 0.0014 | 23.84 ± 0.03 | 41.22 ± 0.03% | 223.6 ± 1.6 | 3376 ± 2 | 1.443 ± 0.014 | 1.221 ± 0.025× |
| Improved MTP (k=4) | 3.0573 ± 0.0008 | 21.27 ± 0.02 | 42.37 ± 0.01% | 227.5 ± 3.3 | 3426 ± 3 | 1.542 ± 0.026 | 1.257 ± 0.025× |
| Abl. A: emb, no chain | 3.0646 ± 0.0007 | 21.43 ± 0.02 | 42.35 ± 0.02% | 225.3 ± 0.8 | 3426 ± 1 | 1.564 ± 0.012 | 1.267 ± 0.013× |
| Abl. B: chain, no emb | 3.0687 ± 0.0016 | 21.51 ± 0.03 | 42.30 ± 0.06% | 224.6 ± 2.2 | 3424 ± 3 | 1.458 ± 0.057 | 1.210 ± 0.057× |
| Abl. C: param-matched parallel | 3.0763 ± 0.0011 | 21.68 ± 0.02 | 42.28 ± 0.04% | 231.3 ± 6.0 | 3414 ± 2 | 1.449 ± 0.027 | 1.206 ± 0.012× |

## Validation metrics and parameters

| Model | Total params | Extra params | Val Loss | Val PPL | Val Top-1 | Median step (s) |
|---|---:|---:|---:|---:|---:|---:|
| Base NTP | 134,515,008 | 0 | 3.0870 ± 0.0014 | 21.91 ± 0.03 | 41.80 ± 0.02% | 1.306 ± 0.032 |
| Standard MTP (k=4) | 145,137,024 | 10,622,016 | 3.2111 ± 0.0009 | 24.81 ± 0.02 | 40.58 ± 0.02% | 1.476 ± 0.010 |
| Improved MTP (k=4) | 147,131,136 | 12,616,128 | 3.1003 ± 0.0006 | 22.21 ± 0.01 | 41.70 ± 0.05% | 1.505 ± 0.028 |
| Abl. A: emb, no chain | 147,131,136 | 12,616,128 | 3.1074 ± 0.0009 | 22.36 ± 0.02 | 41.67 ± 0.00% | 1.496 ± 0.004 |
| Abl. B: chain, no emb | 147,131,136 | 12,616,128 | 3.1112 ± 0.0005 | 22.45 ± 0.01 | 41.63 ± 0.02% | 1.490 ± 0.018 |
| Abl. C: param-matched parallel | 147,131,136 | 12,616,128 | 3.1187 ± 0.0004 | 22.62 ± 0.01 | 41.59 ± 0.02% | 1.510 ± 0.015 |

## Self-speculative decoding (greedy, fp32, batch 1, no KV cache)

| Model | Accept d2 | Accept d3 | Accept d4 | Tokens / step | Trunk fwd / token | Tok/s greedy | Tok/s speculative | Speedup | Match vs greedy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard MTP (k=4) | 25.3 ± 1.0% | 43.8 ± 2.3% | 72.6 ± 3.7% | 1.443 ± 0.014 | 0.716 ± 0.007 | 37.5 ± 0.7 | 45.8 ± 0.9 | 1.221 ± 0.025× | 100.00 ± 0.00% |
| Improved MTP (k=4) | 31.5 ± 1.5% | 47.2 ± 1.7% | 52.3 ± 6.0% | 1.542 ± 0.026 | 0.673 ± 0.014 | 36.5 ± 0.7 | 45.9 ± 0.3 | 1.257 ± 0.025× | 100.00 ± 0.00% |
| Abl. A: emb, no chain | 32.5 ± 0.4% | 49.5 ± 2.6% | 49.1 ± 4.2% | 1.564 ± 0.012 | 0.662 ± 0.005 | 36.8 ± 0.7 | 46.6 ± 0.4 | 1.267 ± 0.013× | 100.00 ± 0.00% |
| Abl. B: chain, no emb | 28.1 ± 1.7% | 42.5 ± 5.7% | 46.3 ± 4.9% | 1.458 ± 0.057 | 0.709 ± 0.026 | 37.3 ± 0.5 | 45.1 ± 2.2 | 1.210 ± 0.057× | 100.00 ± 0.00% |
| Abl. C: param-matched parallel | 27.4 ± 0.8% | 43.3 ± 4.3% | 46.6 ± 1.7% | 1.449 ± 0.027 | 0.713 ± 0.014 | 37.3 ± 0.6 | 45.1 ± 1.2 | 1.206 ± 0.012× | 100.00 ± 0.00% |

## Auxiliary heads, teacher-forced validation top-1

Note: for chained / embedding-conditioned variants depth i sees the true x_{t+i-1}, so these
numbers are an upper bound on drafting quality; the acceptance rates above are the fair comparison.

| Model | Head +2 | Head +3 | Head +4 |
|---|---:|---:|---:|
| Standard MTP (k=4) | 11.10 ± 0.07% | 5.90 ± 0.13% | 4.87 ± 0.07% |
| Improved MTP (k=4) | 17.16 ± 0.07% | 16.34 ± 0.16% | 16.28 ± 0.09% |
| Abl. A: emb, no chain | 17.30 ± 0.06% | 16.14 ± 0.18% | 15.84 ± 0.04% |
| Abl. B: chain, no emb | 12.77 ± 0.14% | 7.58 ± 0.12% | 6.23 ± 0.05% |
| Abl. C: param-matched parallel | 12.90 ± 0.15% | 7.86 ± 0.14% | 6.47 ± 0.05% |

## Per-seed raw results

| Model | Seed | Val Loss | Test Loss | Test Top-1 | Train s | Tokens/step | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base NTP | 123 | 3.0878 | 3.0446 | 42.44% | 191.3 | 1.000 | 1.000× |
| Base NTP | 2024 | 3.0854 | 3.0440 | 42.47% | 197.0 | 1.000 | 1.000× |
| Base NTP | 42 | 3.0879 | 3.0444 | 42.44% | 204.4 | 1.000 | 1.000× |
| Standard MTP (k=4) | 123 | 3.2101 | 3.1707 | 41.22% | 222.0 | 1.454 | 1.241× |
| Standard MTP (k=4) | 2024 | 3.2116 | 3.1732 | 41.19% | 225.3 | 1.428 | 1.192× |
| Standard MTP (k=4) | 42 | 3.2117 | 3.1708 | 41.25% | 223.5 | 1.448 | 1.229× |
| Improved MTP (k=4) | 123 | 3.0997 | 3.0567 | 42.36% | 227.2 | 1.570 | 1.284× |
| Improved MTP (k=4) | 2024 | 3.1008 | 3.0582 | 42.37% | 230.9 | 1.536 | 1.233× |
| Improved MTP (k=4) | 42 | 3.1005 | 3.0571 | 42.39% | 224.2 | 1.520 | 1.255× |
| Abl. A: emb, no chain | 123 | 3.1064 | 3.0638 | 42.34% | 225.1 | 1.551 | 1.274× |
| Abl. A: emb, no chain | 2024 | 3.1078 | 3.0652 | 42.34% | 224.6 | 1.576 | 1.276× |
| Abl. A: emb, no chain | 42 | 3.1081 | 3.0648 | 42.38% | 226.2 | 1.566 | 1.252× |
| Abl. B: chain, no emb | 123 | 3.1110 | 3.0688 | 42.26% | 227.2 | 1.436 | 1.196× |
| Abl. B: chain, no emb | 2024 | 3.1118 | 3.0702 | 42.26% | 223.1 | 1.415 | 1.162× |
| Abl. B: chain, no emb | 42 | 3.1107 | 3.0671 | 42.36% | 223.7 | 1.523 | 1.273× |
| Abl. C: param-matched parallel | 123 | 3.1183 | 3.0766 | 42.23% | 226.6 | 1.428 | 1.198× |
| Abl. C: param-matched parallel | 2024 | 3.1191 | 3.0771 | 42.30% | 229.4 | 1.440 | 1.202× |
| Abl. C: param-matched parallel | 42 | 3.1187 | 3.0751 | 42.30% | 238.0 | 1.478 | 1.220× |
