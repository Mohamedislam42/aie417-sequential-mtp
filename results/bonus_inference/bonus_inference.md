# Bonus: KV-cache inference optimization

Seed-42 checkpoints, batch size 1, greedy. Mean ± std over 2 timing repetitions. Speedup and token agreement are relative to the fp32 no-cache greedy baseline of the same model.

## 32 prompts × 64 new tokens (64-token prompts)

| Model | Method | Tokens/s | ms / token | Speedup | Tokens/step | Same tokens as baseline |
|---|---|---:|---:|---:|---:|---:|
| Base NTP | Greedy, no cache (baseline) | 40.8 ± 0.1 | 24.52 ± 0.06 | 1.00 ± 0.00× | 1.000 | 100.00% |
| Base NTP | Greedy + KV cache | 41.2 ± 0.2 | 24.24 ± 0.14 | 1.01 ± 0.00× | 1.000 | 100.00% |
| Base NTP | Greedy + static KV cache + CUDA graph | 271.1 ± 0.1 | 3.69 ± 0.00 | 6.65 ± 0.02× | 1.000 | 100.00% |
| Standard MTP | Greedy, no cache (baseline) | 40.5 ± 0.5 | 24.66 ± 0.30 | 1.00 ± 0.00× | 1.000 | 100.00% |
| Standard MTP | Greedy + KV cache | 41.2 ± 0.0 | 24.30 ± 0.00 | 1.02 ± 0.01× | 1.000 | 100.00% |
| Standard MTP | Greedy + static KV cache + CUDA graph | 270.0 ± 0.0 | 3.70 ± 0.00 | 6.66 ± 0.08× | 1.000 | 100.00% |
| Standard MTP | Self-speculative, no cache | 50.2 ± 0.0 | 19.93 ± 0.00 | 1.24 ± 0.02× | 1.448 | 100.00% |
| Standard MTP | Self-speculative + KV cache | 47.2 ± 0.4 | 21.17 ± 0.17 | 1.17 ± 0.01× | 1.448 | 100.00% |
| Standard MTP | Self-speculative + static KV cache + CUDA-graph verifier | 177.8 ± 0.5 | 5.63 ± 0.01 | 4.38 ± 0.04× | 1.448 | 100.00% |
| Improved MTP | Greedy, no cache (baseline) | 39.7 ± 0.4 | 25.18 ± 0.26 | 1.00 ± 0.00× | 1.000 | 100.00% |
| Improved MTP | Greedy + KV cache | 40.0 ± 0.3 | 25.00 ± 0.22 | 1.01 ± 0.02× | 1.000 | 100.00% |
| Improved MTP | Greedy + static KV cache + CUDA graph | 268.7 ± 1.3 | 3.72 ± 0.02 | 6.77 ± 0.10× | 1.000 | 100.00% |
| Improved MTP | Self-speculative, no cache | 49.2 ± 0.3 | 20.32 ± 0.11 | 1.24 ± 0.02× | 1.520 | 100.00% |
| Improved MTP | Self-speculative + KV cache | 46.9 ± 0.0 | 21.34 ± 0.02 | 1.18 ± 0.01× | 1.520 | 100.00% |
| Improved MTP | Self-speculative + static KV cache + CUDA-graph verifier | 162.7 ± 1.5 | 6.15 ± 0.06 | 4.10 ± 0.00× | 1.520 | 100.00% |

## 8 prompts × 256 new tokens (64-token prompts)

| Model | Method | Tokens/s | ms / token | Speedup | Tokens/step | Same tokens as baseline |
|---|---|---:|---:|---:|---:|---:|
| Base NTP | Greedy, no cache (baseline) | 43.4 ± 0.4 | 23.06 ± 0.24 | 1.00 ± 0.00× | 1.000 | 100.00% |
| Base NTP | Greedy + KV cache | 42.8 ± 0.0 | 23.34 ± 0.00 | 0.99 ± 0.01× | 1.000 | 100.00% |
| Base NTP | Greedy + static KV cache + CUDA graph | 246.0 ± 0.8 | 4.07 ± 0.01 | 5.67 ± 0.08× | 1.000 | 100.00% |
| Standard MTP | Greedy, no cache (baseline) | 42.1 ± 0.4 | 23.76 ± 0.21 | 1.00 ± 0.00× | 1.000 | 100.00% |
| Standard MTP | Greedy + KV cache | 40.8 ± 0.7 | 24.52 ± 0.39 | 0.97 ± 0.02× | 1.000 | 100.00% |
| Standard MTP | Greedy + static KV cache + CUDA graph | 246.3 ± 0.3 | 4.06 ± 0.00 | 5.85 ± 0.06× | 1.000 | 100.00% |
| Standard MTP | Self-speculative, no cache | 59.8 ± 0.7 | 16.74 ± 0.20 | 1.42 ± 0.00× | 1.644 | 100.00% |
| Standard MTP | Self-speculative + KV cache | 55.3 ± 0.1 | 18.09 ± 0.03 | 1.31 ± 0.01× | 1.644 | 100.00% |
| Standard MTP | Self-speculative + static KV cache + CUDA-graph verifier | 200.7 ± 0.6 | 4.98 ± 0.01 | 4.77 ± 0.06× | 1.644 | 100.00% |
| Improved MTP | Greedy, no cache (baseline) | 26.6 ± 4.2 | 38.04 ± 6.03 | 1.00 ± 0.00× | 1.000 | 100.00% |
| Improved MTP | Greedy + KV cache | 26.6 ± 5.1 | 38.32 ± 7.36 | 1.00 ± 0.03× | 1.000 | 100.00% |
| Improved MTP | Greedy + static KV cache + CUDA graph | 229.1 ± 1.1 | 4.37 ± 0.02 | 8.72 ± 1.42× | 1.000 | 100.00% |
| Improved MTP | Self-speculative, no cache | 27.9 ± 1.1 | 35.89 ± 1.38 | 1.06 ± 0.21× | 1.400 | 100.00% |
| Improved MTP | Self-speculative + KV cache | 27.7 ± 2.4 | 36.28 ± 3.08 | 1.06 ± 0.26× | 1.400 | 100.00% |
| Improved MTP | Self-speculative + static KV cache + CUDA-graph verifier | 116.1 ± 5.5 | 8.62 ± 0.41 | 4.43 ± 0.91× | 1.400 | 100.00% |
