| Platform / config | Policy | Acc | Correct puzzles/s | Latency p50 (s) | p99 (s) | Energy per correct (J) | Slot use |
|---|---|---|---|---|---|---|---|
| FPGA pe32_ns1 | static k1 | 91.2% | 0.319 | 1.59 | 12.72 | 2.64 | 100% |
| FPGA pe32_ns1 | refill k1 | 91.2% | 0.319 | 1.59 | 12.72 | 2.64 | 100% |
| FPGA pe32_ns1 | race k2 | 95.6% | 0.265 | 1.59 | 25.44 | 3.17 | 100% |
| FPGA pe32_ns1 | race k4 | 97.9% | 0.224 | 1.59 | 50.89 | 3.75 | 100% |
| FPGA pe32_ns1 | single-stream k1 | 91.2% | 0.319 | 1.59 | 12.72 | 2.64 | 100% |
| FPGA pe32_ns2 | static k1 | 91.2% | 0.436 | 1.60 | 12.77 | 2.74 | 68% |
| FPGA pe32_ns2 | refill k1 | 91.2% | 0.636 | 1.60 | 12.77 | 1.88 | 100% |
| FPGA pe32_ns2 | race k2 | 95.6% | 0.441 | 1.60 | 12.77 | 2.71 | 100% |
| FPGA pe32_ns2 | race k4 | 97.9% | 0.386 | 1.60 | 25.54 | 3.10 | 100% |
| FPGA pe32_ns2 | single-stream k1 | 91.2% | 0.318 | 1.60 | 12.77 | 3.75 | 50% |
| FPGA pe32_ns2 | single-stream k2 | 95.6% | 0.441 | 1.60 | 12.77 | 2.71 | 100% |
| FPGA pe32_ns4_uram | static k1 | 91.2% | 0.471 | 4.93 | 15.78 | 2.41 | 46% |
| FPGA pe32_ns4_uram | refill k1 | 91.2% | 1.020 | 1.97 | 15.78 | 1.11 | 99% |
| FPGA pe32_ns4_uram | race k2 | 95.6% | 0.712 | 1.97 | 15.78 | 1.60 | 100% |
| FPGA pe32_ns4_uram | race k4 | 97.9% | 0.466 | 1.97 | 15.78 | 2.44 | 100% |
| FPGA pe32_ns4_uram | race k8 | 98.7% | 0.418 | 1.97 | 31.56 | 2.72 | 100% |
| FPGA pe32_ns4_uram | single-stream k1 | 91.2% | 0.258 | 1.97 | 15.78 | 4.41 | 25% |
| FPGA pe32_ns4_uram | single-stream k4 | 97.9% | 0.466 | 1.97 | 15.78 | 2.44 | 100% |
| FPGA pe64_ns1 | static k1 | 91.2% | 0.558 | 0.91 | 7.29 | 1.91 | 100% |
| FPGA pe64_ns1 | refill k1 | 91.2% | 0.558 | 0.91 | 7.29 | 1.91 | 100% |
| FPGA pe64_ns1 | race k2 | 95.6% | 0.463 | 0.91 | 14.58 | 2.30 | 100% |
| FPGA pe64_ns1 | race k4 | 97.9% | 0.392 | 0.91 | 29.16 | 2.72 | 100% |
| FPGA pe64_ns1 | single-stream k1 | 91.2% | 0.558 | 0.91 | 7.29 | 1.91 | 100% |
| FPGA pe64_ns2 | static k1 | 91.2% | 0.759 | 0.92 | 7.34 | 1.41 | 68% |
| FPGA pe64_ns2 | refill k1 | 91.2% | 1.106 | 0.92 | 7.34 | 0.97 | 100% |
| FPGA pe64_ns2 | race k2 | 95.6% | 0.767 | 0.92 | 7.34 | 1.40 | 100% |
| FPGA pe64_ns2 | race k4 | 97.9% | 0.672 | 0.92 | 14.68 | 1.59 | 100% |
| FPGA pe64_ns2 | single-stream k1 | 91.2% | 0.554 | 0.92 | 7.34 | 1.93 | 50% |
| FPGA pe64_ns2 | single-stream k2 | 95.6% | 0.767 | 0.92 | 7.34 | 1.40 | 100% |
| FPGA pe32_ns4_uram_w4 | static k1 | 86.3% | 0.344 | 10.94 | 16.67 | 3.82 | 46% |
| FPGA pe32_ns4_uram_w4 | refill k1 | 86.3% | 0.741 | 2.08 | 16.67 | 1.77 | 99% |
| FPGA pe32_ns4_uram_w4 | race k2 | 93.3% | 0.561 | 2.08 | 16.67 | 2.34 | 100% |
| FPGA pe32_ns4_uram_w4 | race k4 | 96.6% | 0.374 | 2.08 | 16.67 | 3.51 | 100% |
| FPGA pe32_ns4_uram_w4 | race k8 | 98.6% | 0.335 | 2.08 | 33.34 | 3.91 | 100% |
| FPGA pe32_ns4_uram_w4 | single-stream k1 | 86.3% | 0.186 | 2.08 | 16.67 | 7.04 | 25% |
| FPGA pe32_ns4_uram_w4 | single-stream k4 | 96.6% | 0.374 | 2.08 | 16.67 | 3.51 | 100% |
| FPGA pe32_ns8_uram_w4 | static k1 | 86.3% | 0.442 | 18.77 | 18.77 | 8.18 | 33% |
| FPGA pe32_ns8_uram_w4 | refill k1 | 86.3% | 1.304 | 2.35 | 18.77 | 2.77 | 98% |
| FPGA pe32_ns8_uram_w4 | race k2 | 93.3% | 0.989 | 2.35 | 18.77 | 3.65 | 99% |
| FPGA pe32_ns8_uram_w4 | race k4 | 96.6% | 0.664 | 2.35 | 18.77 | 5.44 | 100% |
| FPGA pe32_ns8_uram_w4 | race k8 | 98.6% | 0.421 | 2.35 | 18.77 | 8.59 | 100% |
| FPGA pe32_ns8_uram_w4 | race k16 | 99.1% | 0.388 | 2.35 | 27.07 | 9.32 | 100% |
| FPGA pe32_ns8_uram_w4 | single-stream k1 | 86.3% | 0.166 | 2.35 | 18.77 | 21.82 | 12% |
| FPGA pe32_ns8_uram_w4 | single-stream k8 | 98.6% | 0.421 | 2.35 | 18.77 | 8.59 | 100% |
| FPGA pe64_ns4_uram_w4 | static k1 | 86.3% | 0.612 | 6.15 | 9.37 | 2.46 | 46% |
| FPGA pe64_ns4_uram_w4 | refill k1 | 86.3% | 1.319 | 1.17 | 9.37 | 1.14 | 99% |
| FPGA pe64_ns4_uram_w4 | race k2 | 93.3% | 0.998 | 1.17 | 9.37 | 1.51 | 100% |
| FPGA pe64_ns4_uram_w4 | race k4 | 96.6% | 0.665 | 1.17 | 9.37 | 2.26 | 100% |
| FPGA pe64_ns4_uram_w4 | race k8 | 98.6% | 0.597 | 1.17 | 18.74 | 2.52 | 100% |
| FPGA pe64_ns4_uram_w4 | single-stream k1 | 86.3% | 0.332 | 1.17 | 9.37 | 4.53 | 25% |
| FPGA pe64_ns4_uram_w4 | single-stream k4 | 96.6% | 0.665 | 1.17 | 9.37 | 2.26 | 100% |
| A100bf16 B1 | static | 91.2% | 26.4 | - | - | 3.636 | - |
| A100bf16 B1 | static_compact | 91.2% | 26.4 | - | - | 3.636 | - |
| A100bf16 B1 | refill | 91.2% | 26.4 | - | - | 3.636 | - |
| A100bf16 B8 | static | 91.2% | 50.4 | - | - | 3.124 | - |
| A100bf16 B8 | static_compact | 91.2% | 61.5 | - | - | 1.887 | - |
| A100bf16 B8 | refill | 91.2% | 156.8 | - | - | 1.003 | - |
| A100bf16 B64 | static | 91.2% | 204.6 | - | - | 1.251 | - |
| A100bf16 B64 | static_compact | 91.2% | 268.0 | - | - | 0.637 | - |
| A100bf16 B64 | refill | 91.2% | 915.4 | - | - | 0.277 | - |
| A100bf16 B512 | static | 91.2% | 269.5 | - | - | 1.108 | - |
| A100bf16 B512 | static_compact | 91.2% | 993.7 | - | - | 0.272 | - |
| A100bf16 B512 | refill | 91.2% | 1055.8 | - | - | 0.248 | - |
| A100bf16 B1000 | static | 91.2% | 274.5 | - | - | 1.090 | - |
| A100bf16 B1000 | static_compact | 91.2% | 1110.5 | - | - | 0.256 | - |
| A100bf16 B1000 | refill | 91.2% | 1098.1 | - | - | 0.245 | - |
