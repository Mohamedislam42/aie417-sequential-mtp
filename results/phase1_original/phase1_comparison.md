# Phase 1 Controlled Comparison: Base NTP vs Standard MTP

| Model | Total Params | Val Loss (Best) | Val PPL (Best) | Top-1 Acc (Best) | Training Time (s) | Peak GPU Mem (MB) |
|---|---:|---:|---:|---:|---:|---:|
| Base NTP | 134,515,008 | 3.0877 | 21.93 | 41.80% | 1772.85 | 3007.6 |
| Standard MTP (k=4) | 145,137,024 | 3.2118 | 24.82 | 40.55% | 784.25 | 3369.3 |

## Standard MTP Auxiliary Head Breakdown (Best Checkpoint)

| Head Offset | Val Loss | Val PPL | Top-1 Acc |
|---|---:|---:|---:|
| +1 | 3.2118 | 24.82 | 40.55% |
| +2 | 5.9703 | 391.63 | 11.04% |
| +3 | 6.6810 | 797.13 | 5.96% |
| +4 | 6.9333 | 1025.86 | 4.81% |
