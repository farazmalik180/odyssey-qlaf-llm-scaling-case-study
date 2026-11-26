# Milestone 1: Triton Tensor Core (PTX/SASS) Lowering, Prefix Scans & 513+ tok/s CUDA Graph Decode

This report documents the compiler lowering verification, numerical parity, 1024-step recurrent drift stability, and serving throughput benchmarks of the **Odyssey Route-B / QLAF Distilled Collapsed Decode Speed Branch** on an **NVIDIA A100-SXM4-80GB GPU**.

---

## 1. Executive Summary & Engineering Highlights

* **Parallel Associative Prefix-Sum Scans**: Replaced sequential token-by-token Python recurrent loops during prefill with parallel associative prefix-sum scans and chunked prefill blocks.
* **3-Stage Tiled Triton MMA Kernels**: Refactored projection, state update, and TSC readout kernels into tiled Tensor Core operations (`BLOCK_H = 128`), reducing shared memory usage from 270 KB (which exceeded the A100 163 KB physical limit) down to **<32 KB** with **zero register spills**.
* **Triton JIT Loop Indexing Resolution**: Eliminated illegal runtime register tensor indexing (`r_of[ri]`) inside compile-time JIT loop scopes by introducing static compile-time modulo arithmetic (`col = S + (sr0 + ri) % R`).
* **Peak Decode Throughput**: At `decode_layer_budget=4` with **CUDA Graph replay** (`QLAF_COLLAPSED_B4_GRAPH`) and dynamic INT8 state quantization support, decode throughput reaches **513.26 tok/s** on A100—outperforming the pure Mamba SSM baseline (**467.19 tok/s**) and standard Transformer Attention (**419.15 tok/s**), a **2.50x speedup** over the base strict configuration.

---

## 2. Numerical Parity & 1024-Step Recurrent Drift Audit

All custom Triton kernels were verified against an exact PyTorch eager CPU/GPU sequential reference oracle across FP32, BF16, and FP16 precisions:

| Precision / Dtype | Target Tolerance | Observed Core Diff | Observed Summary Diff | Verdict |
| :--- | :---: | :---: | :---: | :---: |
| **Float32** | `2e-3` | `0.00119` | `0.00124` | **PASSED** |
| **BFloat16** | `2e-2` | `0.00195` | `0.00781` | **PASSED** |
| **Float16** | `3e-2` | `0.00049` | `0.00098` | **PASSED** |

### Long-Sequence Decode Drift Check (`T = 1024`, BFloat16)
To confirm that recurrent summary states do not accumulate numerical error over extended generation horizons, we measured step-by-step divergence across 1,024 autoregressive decode steps:

* **Step 1**: Core Diff `0.00390` | Summary Diff `0.00097`
* **Step 16**: Core Diff `0.00097` | Summary Diff `0.00781`
* **Step 256**: Core Diff `0.00048` | Summary Diff `0.00195`
* **Step 1024**: Core Diff `0.00097` | Summary Diff `0.00488` (Max observed across 1,024 steps: Core `0.00391`, Summary `0.01074`)
* **Verdict**: Zero divergent drift growth across long generation horizons.

---

## 3. Serving Throughput & CUDA Graph Replay Benchmarks (NVIDIA A100)

Evaluated on the `short_long` generation workload (`Prompt Len = 64`, `Generation Len = 256`, matched ~150M parameter configuration):

| Model Configuration | Decode Layer Budget | Decode Latency (ms) | Serving Throughput (tok/s) | Speedup vs Strict |
| :--- | :---: | :---: | :---: | :---: |
| **QLAF_STRICT** (Base) | 24 | 1238.25 | 206.74 | 1.00x |
| **QLAF_STAGED** | 24 | 3009.90 | 85.05 | 0.41x |
| **QLAF_TOP1** | 24 | 1457.97 | 175.59 | 0.85x |
| **QLAF_TOP1_GRAPH** | 24 | 1280.44 | 199.93 | 0.97x |
| **QLAF_COLLAPSED_B4** | 4 | 609.39 | 420.10 | 2.04x |
| **QLAF_COLLAPSED_B4_GRAPH** | 4 | **498.77** | **513.26** | **2.50x** |
| **QLAF_COLLAPSED_B6** | 6 | 865.49 | 295.79 | 1.44x |
| **QLAF_COLLAPSED_B6_GRAPH** | 6 | 693.16 | 369.32 | 1.80x |
| **QLAF_COLLAPSED_B8_GRAPH** | 8 | 888.71 | 288.06 | 1.40x |
| **QLAF_COLLAPSED_B12_GRAPH** | 12 | 1288.19 | 198.73 | 0.97x |
| **QLAF_COLLAPSED_FULL_GRAPH** | 24 | 2438.53 | 104.98 | 0.51x |
| **TRANSFORMER** (Baseline) | - | 610.77 | 419.15 | 2.04x |
| **FLASH_ATTN** (Baseline) | - | 1063.80 | 240.65 | 1.17x |
| **MAMBA** (SSM Baseline) | - | 547.95 | 467.19 | 2.27x |

* **CUDA Graph Launch Savings**: Capturing the recurrent decode step inside a static CUDA Graph reduces `B4` decode latency from `609.39 ms` to `498.77 ms`, eliminating **110.6 ms** of CPU-to-GPU kernel launch overhead (~0.43 ms saved per generated token).

---

## 4. Disassembled Triton Compiler Audit (PTX & SASS via `nvdisasm`)

Compiled `.ptx` and `.cubin` artifacts from the Triton cache were inspected via [scripts/inspect_triton_assembly.py](../scripts/inspect_triton_assembly.py) and `nvdisasm` to verify hardware Tensor Core instruction lowering on `sm_80` (NVIDIA A100):

| Kernel Name | Target GPU | Registers | Local Mem Spills (PTX/SASS) | PTX Tensor-Core Instructions | SASS Tensor-Core Instructions | Lowering Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `_decode_strict_fused_kernel` | `sm_80` | 211 | **No (0 ld / 0 st)** | `mma.sync (48x)`, `ldmatrix (8x)` | `HMMA (160x)`, `LDSM (36x)` | Tensor Core Confirmed |
| `_decode_project_kernel` | `sm_80` | 40 | **No (0 ld / 0 st)** | `mma.sync (8x)`, `ldmatrix (4x)` | `HMMA (8x)`, `LDSM (4x)` | Tensor Core Confirmed |
| `_decode_readout_tsc_kernel` | `sm_80` | 75 | **No (0 ld / 0 st)** | `mma.sync (24x)`, `ldmatrix (7x)` | `HMMA (144x)`, `LDSM (36x)` | Tensor Core Confirmed |
| `_prefill_project_kernel` | `sm_80` | 35 | **No (0 ld / 0 st)** | `mma.sync (8x)`, `ldmatrix (4x)` | `HMMA (8x)`, `LDSM (4x)` | Tensor Core Confirmed |
| `_prefill_readout_tsc_kernel` | `sm_80` | 71 | **No (0 ld / 0 st)** | `mma.sync (20x)`, `ldmatrix (5x)` | `HMMA (20x)`, `LDSM (5x)` | Tensor Core Confirmed |
| `_factorized_mid_kernel` | `sm_80` | 13 | **No (0 ld / 0 st)** | `mma.sync (4x)` | `HMMA (4x)` | Tensor Core Confirmed |
| `_factorized_out_kernel` | `sm_80` | 18 | **No (0 ld / 0 st)** | `mma.sync (8x)` | `HMMA (8x)` | Tensor Core Confirmed |

Raw telemetry is available in [benchmarks/benchmark_150m_results.json](../benchmarks/benchmark_150m_results.json) and [benchmarks/confirm_decode_mma_output.json](../benchmarks/confirm_decode_mma_output.json).
