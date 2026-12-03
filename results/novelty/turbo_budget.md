Step 1: routed builds, use of the K26 (estimates)
| Build | s/round | LUT | FF | DSP | BRAM18 | URAM | runs out first |
|---|---|---|---|---|---|---|---|
| pe64_ns1 | 0.457 | 30% | 8% | 15% | 58% | 100% | URAM |
| pe64_ns2 | 0.459 | 45% | 10% | 29% | 96% | 100% | URAM |
| pe64_ns4_uram_w4 | 0.585 | 71% | 21% | 16% | 50% | 81% | URAM |
| pe32_ns8_uram_w4 | 1.173 | 95% | 23% | 29% | 83% | 88% | LUT |
| pe32_ns1_pp8 (as coded) | ~0.111 (csynth) | 185% (csynth) | - | 68% (csynth) | 102% (csynth) | - | LUT: placement failed |

Step 3: raw on-chip memory 3.02 MB (URAM 2.36 + BRAM 0.66); packing efficiency of the D=256 build about 57%, so usable for weights about 1.73 MB (estimate)
| D | int8 weights | int4 weights | state per slot (y, z int16) | int8 fits? | int4 fits? | train cost vs D=256 |
|---|---|---|---|---|---|---|
| 256 | 1.54 MB | 0.77 MB | 99 KB | tight | yes | 1.0x (~20 A100-hours for the extA recipe) |
| 320 | 2.20 MB | 1.10 MB | 124 KB | no | yes | 1.4x (~29 A100-hours for the extA recipe) |
| 384 | 3.02 MB | 1.51 MB | 149 KB | no | tight | 2.0x (~39 A100-hours for the extA recipe) |
| 512 | 5.08 MB | 2.54 MB | 199 KB | no | no | 3.3x (~66 A100-hours for the extA recipe) |
