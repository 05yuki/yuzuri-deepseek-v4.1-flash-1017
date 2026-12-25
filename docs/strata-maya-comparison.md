# DeepSeek-V4.1-Flash-1214 (1.25 bpw GGUF): Yuzuri vs. Strata and Project Maya

This document compares **Yuzuri** (pure autoregressive top-6 decode, 1,048,576-token context) against **Strata** (`IQ1_S`, default `DSpark-3` / speculative decoding ON) and **Project Maya** (`Maya-XS`, default `DSpark` ON) on identical hardware using the same 7-domain prompt suite (`tools/bench_strata_maya.sh`, 1,024 generated tokens per prompt).

All comparisons leave Strata's and Project Maya's defaults untouched.

## Test Hardware & Checkpoints

- **Host:** 2× AMD EPYC 7452 (64 cores total), 512 GiB DDR4 (251 GiB per NUMA node), 2× NVIDIA RTX 5070 Ti (16 GB VRAM each, PCIe 4.0 x16), PCIe 4.0 NVMe.
- **1-GPU / 1-socket runs:** `numactl -N 0 -m 0` with `CUDA_VISIBLE_DEVICES=0`.
- **128 GiB / 64 GiB RAM runs:** strict `systemd-run --user --scope -p MemoryMax=128G` (or `64G`) cgroup on NUMA node 0 (zero swap).
- **Checkpoints (Hugging Face):**
  - **`IQ1_S` (`Q1_0` + `IQ1_S`, `Engram-IQ4_NL`, 91 GiB experts):** [ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)
  - **`Maya-XS` (`IQ1_S` + `IQ2_XXS`, 102 GiB experts):** Project Maya `Maya-XS` GGUF checkpoint
  - **Reference baselines:** [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MXFP4) and [AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) (`IQ2_XXS`)

---

## 1. `IQ1_S`: Yuzuri vs. Strata (7-Domain Throughput, 1,024 tokens)

### 2 GPUs / 512 GiB RAM

| Domain / Metric | Yuzuri TP2 (AR, top-6, 1M ctx) | Strata 2GPU (`DSpark-3`, top-6) | Delta (Yuzuri vs. Strata) |
|---|---:|---:|---|
| **Japanese prose (median)** | **89.9** (`p1: 90.9 / p3: 92.8`) | **94.8** *(e2e 91.4)* | decode −5.2% (e2e −1.6%) |
| **Chinese prose** | **89.4** | 62.8 *(e2e 61.7)* | **+42.4%** |
| **English prose** | **76.1** | 47.8 *(e2e 47.1)* | **+59.2%** |
| **English technical prose** | **71.1** | 46.4 *(e2e 45.2)* | **+53.2%** |
| **Math** | **75.0** | 65.4 *(e2e 62.9)* | **+14.7%** |
| **JSON** | **74.6** | 74.0 *(e2e 70.4)* | **+0.8%** (e2e **+6.0%**) |
| **Python code** | **69.6** | 60.3 *(e2e 58.3)* | **+15.4%** |
| **35K / 131K prefill** | **3,460 / 3,636 tok/s** | ~1,399 tok/s | **2.5×–2.6×** |
| **131K decode** | **60.4 tok/s** | — | 1M context resident |
| **Exact NLL (24 × 480)** | **1.2536** (ref `1.2544`, `−0.0008`) | 1.2559 (`+0.0015`) | closer to exact BF16 ref |

### 1 GPU / 1 Socket (128 GiB / 256 GiB RAM)

| Domain / Metric | Yuzuri 1GPU/128G (AR, top-6, 1M ctx) | Strata 1GPU/128G (default, auto top-5) | Delta (Yuzuri vs. Strata) |
|---|---:|---:|---|
| **Japanese prose (median)** | 51.1 (`p3: 52.4`) | **70.2** | −27.2% |
| **Chinese prose** | **52.0** | 46.2 | **+12.6%** |
| **English prose** | **39.1** | 37.6 | **+4.0%** |
| **English technical prose** | **35.7** | 33.2 | **+7.5%** |
| **Math** | **39.5** | 39.0 | **+1.3%** |
| **JSON** | 37.6 | **38.8** | −3.1% |
| **Python code** | 35.1 | **35.2** | −0.3% |
| **35K / 131K prefill** | **2,743 / 2,894 tok/s** | ~1,399 tok/s | **2.0×–2.1×** |
| **131K decode** | **39.0 tok/s** | — | 1M context resident |
| **Exact NLL (24 × 480)** | **1.2542** (ref `1.2544`, `−0.0002`) | 1.2298 *(auto top-5)* | exact top-6 match |

### 1 GPU / 1 Socket (64 GiB cgroup)

| Domain / Metric | Yuzuri 1GPU/64G (AR, top-6, 1M ctx) | Strata 1GPU/64G (default, auto top-5) | Delta (Yuzuri vs. Strata) |
|---|---:|---:|---|
| **Japanese prose (median)** | 39.6 (`p2: 43.4 / p3: 39.7`) | **39.8** (`p2: 41.2 / p3: 63.9`) | −0.5% |
| **Chinese prose** | **39.7** | 37.7 | **+5.3%** |
| **English prose** | 26.2 | **28.0** | −6.4% |
| **English technical prose** | **24.7** | 22.0 | **+12.3%** |
| **Math** | 28.8 | **29.0** | −0.7% |
| **JSON** | 26.9 | **28.5** | −5.6% |
| **Python code** | 22.4 | **22.7** | −1.3% |
| **35K / 131K prefill** | **1,968 / 2,248 tok/s** | ~1,399 tok/s | **1.4×–1.6×** |
| **Exact NLL (24 × 480)** | **1.2542** (ref `1.2544`, `−0.0002`) | 1.2298 *(auto top-5)* | exact top-6 match |

---

## 2. `Maya-XS`: Yuzuri vs. Project Maya (7-Domain Throughput, 1,024 tokens)

### 2 GPUs / 512 GiB RAM

| Domain / Metric | Yuzuri TP2 (AR, top-6, 1M ctx) | Project Maya 2GPU (`DSpark` ON) | Delta (Yuzuri vs. Project Maya) |
|---|---:|---:|---|
| **Japanese prose (median)** | **75.7** (`p2: 77.3 / p3: 77.1`) | 75.6 | **+0.1%** |
| **Chinese prose** | **80.3** | 62.6 | **+28.3%** |
| **English prose** | **70.3** | 58.2 | **+20.8%** |
| **English technical prose** | **61.9** | 58.5 | **+5.8%** |
| **Math** | 65.3 | **79.9** | −18.3% |
| **JSON** | 64.8 | **82.5** | −21.5% |
| **Python code** | 61.2 | **75.9** | −19.4% |
| **Exact NLL (24 × 480)** | **0.9860** (ref `0.9874`, `−0.0014`) | 0.9887 (`+0.0013`) | closer to exact BF16 ref |

### 1 GPU / 1 Socket (128 GiB / 256 GiB RAM)

| Domain / Metric | Yuzuri 1GPU/128G (AR, top-6, 1M ctx) | Project Maya 1GPU/128G (`DSpark` ON) | Delta (Yuzuri vs. Project Maya) |
|---|---:|---:|---|
| **Japanese prose (median)** | 41.7 (`p2: 43.1 / p3: 45.0`) | **44.0** | −5.2% (`p3` **+2.3%**) |
| **Chinese prose** | **39.0** | 36.2 | **+7.7%** |
| **English prose** | 30.1 | **34.0** | −11.5% |
| **English technical prose** | 27.5 | **32.9** | −16.4% |
| **Math** | 29.8 | **39.7** | −24.9% |
| **JSON** | 29.7 | **41.2** | −27.9% |
| **Python code** | 27.9 | **38.6** | −27.7% |
| **Exact NLL (24 × 480)** | **0.9860** (ref `0.9874`, `−0.0014`) | 0.9887 (`+0.0013`) | closer to exact BF16 ref |

### 1 GPU / 1 Socket (64 GiB cgroup)

| Domain / Metric | Yuzuri 1GPU/64G (AR, top-6, 1M ctx) | Project Maya 1GPU/64G (`DSpark` ON) | Delta (Yuzuri vs. Project Maya) |
|---|---:|---:|---|
| **Japanese prose (median)** | **29.0** (`p3: 31.5`) | 10.7 | **2.7×** |
| **Chinese prose** | **33.0** | 10.2 | **3.2×** |
| **English prose** | **22.8** | 8.1 | **2.8×** |
| **English technical prose** | **19.2** | 4.7 | **4.1×** |
| **Math** | **22.1** | 7.9 | **2.8×** |
| **JSON** | **21.6** | 7.3 | **3.0×** |
| **Python code** | **18.5** | 5.2 | **3.6×** |
| **Exact NLL (24 × 480)** | **0.9860** (ref `0.9874`, `−0.0014`) | 0.9887 (`+0.0013`) | closer to exact BF16 ref |

---

## 3. Accuracy Verification: Exact BF16-Dequantized Reference NLL

### Short-Context (`24 × 480` tokens)

Reference NLLs are computed by dequantizing every GGUF tensor to exact BF16 in PyTorch (`tools/nll-ref-1214.json`, `tools/nll-ref-1214-iq2_xxs.json`, `tools/nll-ref-1214-maya_xs.json`, `tools/nll-ref-1214-iq1_s.json`):

| Quantization | Exact BF16 Ref NLL (PPL) | Yuzuri TP2 (Δ vs Ref) | Strata / Project Maya (Δ vs Ref) |
|---|---:|---:|---:|
| **MXFP4** | `0.6931` (`2.0000`) | `0.6916` (`−0.0015`) | — |
| **GGUF `IQ2_XXS`** | `0.9297` (`2.5338`) | `0.9311–0.9334` (`+0.0014..+0.0036`) | — |
| **GGUF `Maya-XS`** | `0.9874` (`2.6843`) | **`0.9860`** (`−0.0014`, `z = −0.85`) | Project Maya: `0.9887` (`+0.0013`) |
| **GGUF `IQ1_S`** | `1.2544` (`3.5057`) | **`1.2536`** (`−0.0008`, `z = −0.39`) | Strata 2GPU: `1.2559` (`+0.0015`); Strata 1GPU auto top-5: `1.2298` (`−0.0246`, altered routing) |

### Long-Context (`2 × 4,096` tokens: `0..2048` Dense vs. `2048..4095` DSA Sparse + KV)

Evaluating token-by-token against exact BF16-dequantized references across `4,096`-token Japanese and English passages exposes per-token distribution shifts that short 480-token mean NLL hides:

#### `IQ1_S` (`2 × 4,096`, exact ref mean `1.0809`)

| Engine / Config | Band | Exact Ref | Served NLL | Δ NLL | Per-token `mean \|diff\|` |
|---|---|---:|---:|---:|---:|
| **Yuzuri TP2 (top-6)** | JA `0..4095` | `1.7173` | — | — | **`0.0975`** (tightest) |
| | EN `0..4095` | `0.4446` | — | — | **`0.0554`** (tightest) |
| **Strata 2GPU (top-6)** | JA `0..2048` (dense) | `1.4129` | `1.4069` | `−0.0061` | `0.1083` |
| | JA `2048..4095` (DSA sparse) | `2.0216` | `2.0209` | `−0.0006` | `0.1009` |
| | EN `0..2048` (dense) | `0.4290` | `0.4274` | `−0.0017` | `0.0573` |
| | EN `2048..4095` (DSA sparse) | `0.4602` | `0.4628` | `+0.0026` | `0.0567` |
| **Strata 1GPU (default auto top-5)** | JA `0..2048` (dense) | `1.4129` | `1.3481` | **`−0.0649`** | **`0.2267` (2.3× Yuzuri)** |
| | JA `2048..4095` (DSA sparse) | `2.0216` | `1.9860` | **`−0.0355`** | **`0.2041` (2.1× Yuzuri)** |
| | EN `0..2048` (dense) | `0.4290` | `0.4088` | **`−0.0202`** | **`0.0829` (1.5× Yuzuri)** |
| | EN `2048..4095` (DSA sparse) | `0.4602` | `0.4329` | **`−0.0273`** | **`0.0908` (1.6× Yuzuri)** |

Although Strata 1GPU's default auto top-5 routing lowers aggregate mean NLL slightly, its per-token `mean |diff|` against the exact model distribution increases by **2.1×–2.3×** on Japanese (`0.2041–0.2267` vs. Yuzuri `0.0975`), confirming a substantial distribution shift from dropping the 6th routed expert.

#### `Maya-XS` (`2 × 4,096`, exact ref mean `0.7978`)

In the DSA sparse attention + KV band (`2048..4095`):

| Engine | JA `2048..4095` Δ vs Ref | EN `2048..4095` Δ vs Ref |
|---|---:|---:|
| **Yuzuri TP2** | **`−0.0015`** | **`−0.0169`** |
| **Project Maya native** | `+0.0151` | `−0.0389` |
