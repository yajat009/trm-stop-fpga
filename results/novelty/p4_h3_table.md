| Engine | Time per round | Granularity | On-chip overhead | bare-metal best (B-Lmin 0.232 us + 1 us software) | bare-metal worst (B-Lmax ~8.6 us + 1 us software) | Linux user space, assumed 20 us | Linux user space, assumed 200 us |
|---|---|---|---|---|---|---|---|
| pe32_ns1 | 796.63 ms | round | 0.0001% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.03% / 0.03% |
| pe32_ns1 | 796.63 ms | y update | 0.0002% | 0.00% / 0.00% | 0.00% / 0.00% | 0.01% / 0.01% | 0.08% / 0.08% |
| pe32_ns2 | 798.21 ms | round | 0.0001% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.03% / 0.03% |
| pe32_ns2 | 798.21 ms | y update | 0.0002% | 0.00% / 0.00% | 0.00% / 0.01% | 0.01% / 0.01% | 0.08% / 0.08% |
| pe32_ns4_uram | 986.29 ms | round | 0.0001% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.02% / 0.02% |
| pe32_ns4_uram | 986.29 ms | y update | 0.0002% | 0.00% / 0.00% | 0.00% / 0.01% | 0.01% / 0.01% | 0.06% / 0.07% |
| pe32_ns4_uram_w4 | 1041.90 ms | round | 0.0001% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.02% / 0.02% |
| pe32_ns4_uram_w4 | 1041.90 ms | y update | 0.0002% | 0.00% / 0.00% | 0.00% / 0.01% | 0.01% / 0.01% | 0.06% / 0.06% |
| pe32_ns8_uram_w4 | 1172.85 ms | round | 0.0001% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.02% / 0.02% |
| pe32_ns8_uram_w4 | 1172.85 ms | y update | 0.0002% | 0.00% / 0.01% | 0.00% / 0.01% | 0.01% / 0.01% | 0.05% / 0.06% |
| pe64_ns1 | 457.08 ms | round | 0.0001% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.01% | 0.04% / 0.04% |
| pe64_ns1 | 457.08 ms | y update | 0.0003% | 0.00% / 0.00% | 0.01% / 0.01% | 0.01% / 0.02% | 0.13% / 0.13% |
| pe64_ns2 | 458.66 ms | round | 0.0001% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.01% | 0.04% / 0.05% |
| pe64_ns2 | 458.66 ms | y update | 0.0003% | 0.00% / 0.01% | 0.01% / 0.01% | 0.01% / 0.02% | 0.13% / 0.14% |
| pe64_ns4_uram_w4 | 585.47 ms | round | 0.0001% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.01% | 0.03% / 0.04% |
| pe64_ns4_uram_w4 | 585.47 ms | y update | 0.0003% | 0.00% / 0.01% | 0.01% / 0.01% | 0.01% / 0.02% | 0.10% / 0.11% |
| projected 0.0375 s per 16 rounds (proposal target) | 2.34 ms | round | 0.0192% | 0.08% / 0.21% | 0.44% / 0.56% | 0.88% / 1.01% | 8.56% / 8.69% |
| projected 0.0375 s per 16 rounds (proposal target) | 2.34 ms | y update | 0.0576% | 0.23% / 0.62% | 1.31% / 1.69% | 2.64% / 3.02% | 25.68% / 26.06% |
| projected 10x faster than target | 0.23 ms | round | 0.1920% | 0.78% / 2.06% | 4.35% / 5.63% | 8.79% / 10.07% | 85.59% / 86.87% |
| projected 10x faster than target | 0.23 ms | y update | 0.5760% | 2.34% / 6.18% | 13.06% / 16.90% | 26.37% / 30.21% | 256.77% / 260.61% |
| projected 100x faster than target | 0.02 ms | round | 1.9200% | 7.82% / 20.62% | 43.52% / 56.32% | 87.89% / 100.69% | 855.89% / 868.69% |
| projected 100x faster than target | 0.02 ms | y update | 5.7600% | 23.45% / 61.85% | 130.56% / 168.96% | 263.68% / 302.08% | 2567.68% / 2606.08% |

Decision interval at which host-decided stopping costs 1% / 10% extra time (one slot):
  bare-metal best (B-Lmin 0.232 us + 1 us software): 0.183 ms / 0.018 ms
  bare-metal worst (B-Lmax ~8.6 us + 1 us software): 1.020 ms / 0.102 ms
  Linux user space, assumed 20 us: 2.060 ms / 0.206 ms
  Linux user space, assumed 200 us: 20.060 ms / 2.006 ms
