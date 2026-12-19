# GGUF packs

`serve.sh` also serves a GGUF pack of the model.
The packs measured here are [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) (IQ2_XXS + Engram IQ4_NL) and [AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) (`IQ2_XXS-Engram-Q3_K`).
The pack is served as it is: nothing is converted or re-quantized.

```
GGUF=<dir with the GGUF shards and the Engram file> ./setup.sh
GGUF=<the same dir> ./serve.sh
```

- `setup.sh` writes `state/gguf-<dir name>/config/`: the base model's `config.json`, tokenizer and chat encoding, with no weights.
  `BASE=<dir>` takes them from a local copy of deepseek-ai/DeepSeek-V4.1-Flash-1017 instead of downloading them.
- `setup.sh` also writes `state/gguf-<dir name>/engram/engram-manifest.json`: where each engram table lies in the Engram GGUF.
- `serve.sh` passes the pack to Yuzuri with `--gguf`; the plan is made from the GGUF headers and the machine.

## What the pack holds

| part | format | size |
|---|---|---|
| routed experts | IQ1_M, IQ2_XXS and IQ2_XS, by layer | 123 GiB |
| shared experts | Q5_K | on the GPUs |
| engram tables | IQ4_NL (1017) or Q3_K (1214), one file | ~86–103 GiB, read from the drive |

## How it is run

- The routed experts run on the CPU in their GGUF blocks, through kt-kernel's LLAMAFILE backend.
- Hot experts and the streamed prefill run on the GPUs in the same GGUF blocks, through llama.cpp's int8 kernels (MMQ).
- On single-GPU launches (`tp=1`), **PCIe Hybrid (`pcie-hybrid`)** is enabled by default via a 16 MiB staging buffer (`patches/kt-pcie-hybrid.patch`), offloading a dynamic subset of CPU-routed experts over PCIe to the GPU in parallel with CPU decode. Set `KT_PCIE_HYBRID=0` or `--without pcie-hybrid` to disable it. See [pcie-hybrid.md](pcie-hybrid.md).
- The context is 1,048,576 tokens on one GPU and on two.
- On two GPUs each shared expert is whole on both ranks.
  Its down projection has 2,304 inputs, and half of that is not a whole number of 256-value GGUF blocks.
- `06-gguf-keeps-quant-config` is the one SGLang patch the pack needs ([patches.md](patches.md)).

### RAM

Yuzuri chooses between two ways of holding the experts, from the RAM the server may use.

| | when | experts in RAM | the prefill reads them from |
|---|---|---|---|
| banks | twice the experts fit | twice: kt-kernel's copy and each rank's pinned bank | the banks |
| expert cache | otherwise | once: kt-kernel's cache | the cache, and the drive for what it does not hold |

- With banks, the server here holds 131 GiB of anonymous memory and 100 GiB of pinned shared memory for 123 GiB of experts.
- The banks and kt-kernel's copy are placed by first touch, so Yuzuri launches a GGUF pack with `SGLANG_NUMA_BIND_V2=0`.
  Under SGLang's hard bind they all land on the first rank's node, and the kernel kills that rank on a 256 GB node.
- The expert cache is the RAM left after the server's own share, and never more than the experts, their decode copies and 4 GiB.
- When the cache holds every expert and a decode copy of each IQ1_M tensor, the copy is kept (`KT_GGUF_CACHE_IQ1M_T=1`).
  The copy takes 76 bytes for a block of 256 values where IQ1_M takes 56, and its GEMM gives the same result bit for bit.
- A cgroup memory limit counts as the machine's RAM.

### The first launch

The first launch with a GGUF pack compiles CUDA kernels during its warmup.

- It took 857 s to come up here; later launches take 166 to 265 s.
- The compiler writes its temporary files to `/tmp`.
  When `/tmp` is a tmpfs, they are in RAM: about 6 GiB while it runs.
- A launch that is stopped during the build leaves those files (`/tmp/tmpxft_*`) behind.

## Results

The machine and software are those of the [README](../README.md#results).
The pack is on the same NVMe drive.
One request at a time, `tools/bench.py`.

| | two GPUs, two sockets | one GPU, one socket (251 GiB) |
|---|---|---|
| experts held as | banks | expert cache, 195 GiB, with the IQ1_M decode copy |
| decode, Japanese prose, median of four prompts | 58.7 tok/s | 34.9 tok/s |
| prefill, 35,000 tokens | 19.9 s (1,760 tok/s) | 28.5 s (1,227 tok/s) |
| prefill, a second 35,000-token prompt | 17.2 s (2,035 tok/s) | 29.0 s (1,206 tok/s) |
| server up after | 265 s | 196 s |
| hot expert slots at the first lend | 886 | 860 |
| NLL, served | 1.0465 | 1.0484 |

- The NLL is over the same 24 public-domain texts as the MXFP4 checkpoint's, whose reference is 0.7185.
  The difference is the pack's quantization.
- The one-socket column is the server under `numactl -N 0 -m 0` with one GPU visible.
- The one-socket decode is the second pass over the four prompts.
  The cache fills from the drive as experts are routed: the first pass after the launch measured 8.3, 18.5, 24.8 and 35.0 tok/s.
- Two of the one-socket 35,000-token prefills took 37.4 s and 45.7 s in the same launch.
- On two GPUs the first of the four decode prompts measured 39.1 tok/s and the other three 58.3 to 62.4.
- A node of 256 GB on this two-socket machine is not a single-socket machine with more RAM: compare only the GPU side.

### DeepSeek-V4.1-Flash-1214 (`IQ2_XXS-Engram-Q3_K`, 1 GPU, 1 socket, 2026-12-17)

Measured on 1× RTX 5070 Ti + 1 EPYC 7452 socket (251 GiB RAM, 30 CPU threads) with `tools/check.py` and `tools/nll.py`:

| Metric | `KT_PCIE_HYBRID=0` | `pcie-hybrid` (default ON) |
|---|---:|---:|
| decode, Japanese prose (median of four prompts) | 45.8 tok/s | **50.2 tok/s (+9.6%)** |
| prefill, 35,000 tokens (#2) | 1,581 tok/s | 1,573 tok/s |
| prefill, 131,072 tokens | 1,839 tok/s | 1,827 tok/s |
| long decode after 131,072 tokens | 33.4 tok/s | 32.9 tok/s |
| NLL, served (24 pieces) | 0.9325 | 0.9325 |
| error lines | 0 | 0 |

### RAM scaling ladder (256 / 128 / 64 GB, 1 GPU, 1 socket, 2026-12-19)

Measured on `DeepSeek-V4.1-Flash-1214` (`IQ2_XXS-Engram-Q3_K`) under `numactl -N 0 -m 0` (1 EPYC 7452 socket, 8-channel DDR4, 1× RTX 5070 Ti, 1M context, fixed `hot=0` default, `pcie-hybrid` ON) with `systemd-run --user --scope -p MemoryMax=...`. Every row below passed answer, parallel tool-call, 35K prefix-cache reuse (34,816 cached), `first-token-check.py` (10/10), and 24-piece NLL with 0 errors:

| RAM budget (1 socket, 8ch) | First-lend hot slots | Decode (before / after) | 35K prefill | 131K prefill | 131K decode | Prefix cache (first -> repeat) | Mean NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512 GB (2 sockets, TP=1) | 976 | 50.6 / 49.0 tok/s | 1,575 tok/s | 1,211 tok/s | 33.1 tok/s | 34.6 s -> 2.8 s | 0.9338 |
| 256 GB (1 socket) | 984 | 49.3 / 49.3 tok/s | 1,573 tok/s | 1,334 tok/s | 32.5 tok/s | 25.4 s -> 2.8 s | 0.9311 |
| 128 GB (`MemoryMax=128G`) | 984 | 39.6 / 32.2 tok/s | 2,234 tok/s | 1,882 tok/s | 24.6 tok/s | 20.5 s -> 5.2 s | 0.9317 |
| 64 GB (`MemoryMax=64G`) | 984 | 27.3 / 27.7 tok/s | 1,479 tok/s | 1,173 tok/s | 16.0 tok/s | 26.7 s -> 7.6 s | 0.9321 |

### 64 GB RAM (`MemoryMax=64G` cgroup, 1 GPU, 1 socket)

Verified under a strict 64 GiB cgroup memory limit (`KT_GGUF_EXPERT_CACHE_GIB` auto-sized to 42 GiB, ~89% RAM cache hit, uncached experts streamed from NVMe, Pass 5–8 steady-state decode):

| Setting (`MemoryMax=64G`, 1 GPU, 1 socket) | Hot slots | Cache hit | Decode mean (median) | vs `KT_PCIE_HYBRID=0` |
|---|---:|---:|---:|---:|
| 30 threads, `KT_PCIE_HYBRID=0` | 950 | 89.4% | 30.97 (31.19) tok/s | baseline |
| 30 threads, `pcie-hybrid` (default ON, staging) | 949 | 88.9% | 30.71 (29.77) tok/s | −0.8% (auto-retreats) |
| 30 threads, `KT_PCIE_CACHE_PIN=1` (Direct DMA) | 939 | 89.0% | 29.98 (29.68) tok/s | −3.2% (auto-retreats) |
| 8 threads, `KT_PCIE_HYBRID=0` | 950 | 89.1% | 17.98 (18.12) tok/s | baseline |
| 8 threads, `pcie-hybrid` (default ON, staging) | 949 | 88.5% | **19.91 (20.05) tok/s** | **+10.7%** |
| 8 threads, `KT_PCIE_CACHE_PIN=1` (Direct DMA) | 939 | 88.8% | **20.26 tok/s** | **+12.7%** |

Opt-in `KT_PCIE_CACHE_PIN=1` was verified over 192 teacher-forced decode steps with zero DMA pin leaks (`pin_out=0`).

## Not covered

- The IQ1_M and IQ2_XS builds of the pack have not been run with this repository.
- An 8 GB or SM75 GPU has not been run with this repository.
