# DeepSeek-V4.1-Flash-1017 and 1214 on one or two 16 GB GPUs

Run [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) or [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) locally with SGLang, KTransformers and Yuzuri.
The server exposes an OpenAI-compatible API and supports a context of 1,048,576 tokens.

[Requirements](#requirements) · [Quick start](#quick-start) · [Documentation](#documents)

## Results

The December 5, 2026 reports cover one request at a time on two EPYC 7452 CPUs, 499 GiB of RAM and one or two RTX 5070 Ti cards (16 GB each, PCIe 4.0 x16).
The checkpoint was on a WD Blue SN5100 2 TB NVMe drive.

**Measured versions:** recipe `092f175`, SGLang `ab8a0456` and Yuzuri `dfeacb8-dirty` (local changes).
The current recipe pins [05yuki/yuzuri](https://github.com/05yuki/yuzuri) at `5981033` by default (override with `YUZURI_REF=main`).
See [software versions](docs/requirements.md#software) and the individual reports below.

| Metric | [2 GPUs, both sockets](reports/2026-12-05-two-gpus.md) | [1 GPU, both sockets](reports/2026-12-05-one-gpu.md) | [1 GPU, one socket](reports/2026-12-05-one-socket.md) |
|---|---:|---:|---:|
| Japanese prose decode (median of four prompts) | 59.0 tok/s | 41.1 tok/s | 24.5 tok/s |
| 35K prefill | 10.7 s (3,272 tok/s) | 23.3 s (1,499 tok/s) | 32.8 s (1,066 tok/s) |
| Prefix cache test, first request | 11.2 s | 23.4 s | 32.5 s |
| Prefix cache test, repeated request | 2.0 s | 2.1 s | 6.0 s |
| Startup after initial compilation | 298 s | 355 s | 1,032 s |
| Hot expert slots at first lend | 906 | 241 | 251 |
| NLL, served | 0.7149 | 0.7206 | 0.7183 |
| NLL, served minus reference | -0.0037 (SE 0.0042) | +0.0021 (SE 0.0038) | -0.0002 (SE 0.0040) |

**DeepSeek-V4.1-Flash-1214 (drop-in, fixed `hot=0` default, 2026-12-19 qualification pass):** `1214` shares byte-identical `config.json`, `inference/model.py`, `inference/kernel.py`, and `tokenizer_config.json` with `1017` and runs unchanged with `MODEL=/path/to/DeepSeek-V4.1-Flash-1214 ./serve.sh` (or `GGUF=... ./serve.sh` for `IQ2_XXS-Engram-Q3_K`). All 6 configurations below ran with 1,048,576-token context, `KT_KV_HOT_LEND=1` (fixed `hot=0`, dynamic hot slots), and 0 server errors:

| Config (`DeepSeek-V4.1-Flash-1214`) | RAM / Topology | Decode | 35K prefill | 131K prefill | 131K decode | Mean NLL | Qualification |
|---|---|---:|---:|---:|---:|---:|---|
| [MXFP4](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) TP=2 | 512 GB, 2 sockets, 2× GPU | 61.9 / 61.9 tok/s | 3,576 tok/s | 3,887 tok/s | 43.1 tok/s | 0.6916 (`-0.0015`) | **all PASS** |
| [MXFP4](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) TP=1 (1-socket) | 256 GB, 1 socket, 1× GPU | 26.1 / 27.5 tok/s | 1,131 tok/s | 1,026 tok/s | 18.5 tok/s | 0.6919 (`-0.0012`) | **all PASS** |
| GGUF IQ2_XXS ([HF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)) TP=2 | 512 GB, 2 sockets, 2× GPU | 76.8 / 75.4 tok/s | 3,488 tok/s | 3,498 tok/s | 51.4 tok/s | 0.9334 (`+0.0036`) | **all PASS** |
| GGUF IQ2_XXS ([HF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)) 1-socket (256 GB) | 256 GB, 1 socket (8ch), 1× GPU | 49.3 / 49.3 tok/s | 1,573 tok/s | 1,334 tok/s | 32.5 tok/s | 0.9311 (`+0.0014`) | **all PASS** |
| GGUF IQ2_XXS ([HF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)) 1-socket (128 GB) | 128 GB cgroup (8ch), 1× GPU | 39.6 / 32.2 tok/s | 2,234 tok/s | 1,882 tok/s | 24.6 tok/s | 0.9317 (`+0.0019`) | **all PASS** |
| GGUF IQ2_XXS ([HF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)) 1-socket (64 GB) | 64 GB cgroup (8ch), 1× GPU | 27.3 / 27.7 tok/s | 1,479 tok/s | 1,173 tok/s | 16.0 tok/s | 0.9321 (`+0.0024`) | **all PASS** |
| GGUF IQ1_S ([HF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF), `Q1_0` + `IQ1_S`, `Engram-IQ4_NL`) TP=2 | 512 GB, 2 sockets, 2× GPU | 90.8 / 93.7 tok/s | 3,460 tok/s | 3,636 tok/s | 60.4 tok/s | 1.2536 (`-0.0008`) | **all PASS** |
| GGUF IQ1_S ([HF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF), `Q1_0` + `IQ1_S`, `Engram-IQ4_NL`) 1-socket (256 GB) | 256 GB, 1 socket (8ch), 1× GPU | 55.1 / 57.7 tok/s | 2,737 tok/s | 2,894 tok/s | 38.6 tok/s | 1.2542 (`-0.0002`) | **all PASS** |
| GGUF IQ1_S ([HF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF), `Q1_0` + `IQ1_S`, `Engram-IQ4_NL`) 1-socket (128 GB) | 128 GB cgroup (8ch), 1× GPU | 56.7 / 57.9 tok/s | 2,743 tok/s | 2,894 tok/s | 39.0 tok/s | — | **PASS (0 errors)** |
| GGUF IQ1_S ([HF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF), `Q1_0` + `IQ1_S`, `Engram-IQ4_NL`) 1-socket (64 GB) | 64 GB cgroup (8ch), 1× GPU | 50.2 / 46.3 tok/s | 1,968 tok/s | 2,248 tok/s | 29.8 tok/s | — | **PASS (0 errors)** |

**Checkpoints (Hugging Face):**
- **DeepSeek-V4.1-Flash-1017 (MXFP4):** [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
- **DeepSeek-V4.1-Flash-1214 (MXFP4):** [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
- **DeepSeek-V4.1-Flash-1214 GGUF `IQ2_XXS` (`Engram-Q3_K`):** [AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)
- **DeepSeek-V4.1-Flash-1214 GGUF `IQ1_S` (`Q1_0` + `IQ1_S`, `Engram-IQ4_NL`):** [ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)

All configurations above passed answer, parallel tool-call, 35K prefix-cache reuse (34,816 cached), `first-token-check.py` (10/10), and 24-piece NLL with 0 errors. The higher NLL on GGUF rows (`0.931–0.933` for `IQ2_XXS`, `1.254` for `IQ1_S` vs `0.692` for MXFP4) is inherent to the 1–2 bit GGUF quantization itself, not serving or kernel error: MXFP4 matches `tools/nll-ref-1214.json` within `±0.0015` nats/token, `IQ2_XXS` matches its exact BF16-dequantized reference (`tools/nll-ref-1214-iq2_xxs.json`, mean `0.9297`) within `+0.0014` to `+0.0036` nats/token (`SE 0.0024–0.0030`, `|z| <= 1.52`), and `IQ1_S` matches its exact BF16-dequantized reference (`tools/nll-ref-1214-iq1_s.json`, mean `1.2544`) within `-0.0008` / `-0.0002` nats/token (`SE 0.0020`, `|z| <= 0.39`). Decode shows `before / after` the 35K/131K prompt sweep. See [docs/gguf.md](docs/gguf.md), [docs/pcie-hybrid.md](docs/pcie-hybrid.md), and [docs/strata-maya-comparison.md](docs/strata-maya-comparison.md) (7-domain throughput and exact BF16-dequantized short/4K NLLs vs. Strata and Project Maya).

**64 GB RAM (`MemoryMax=64G` cgroup, 1 GPU, 1 socket, GGUF `42 GiB` auto-sized expert cache, ~89% RAM cache hit, Pass 5–8 steady-state):** At 30 CPU threads: **30.7 tok/s** mean (median **29.8 tok/s**, `KT_PCIE_HYBRID=1` auto-retreating on fast CPU; **31.0 tok/s** mean / **31.2 tok/s** median with `KT_PCIE_HYBRID=0`). At 8 CPU threads (simulating a consumer 8-core CPU): **19.9 tok/s** (**+10.7%** over 18.0 tok/s with `KT_PCIE_HYBRID=0`), and **20.3 tok/s** (**+12.7%**) with opt-in `KT_PCIE_CACHE_PIN=1` Direct DMA (0 DMA pin leaks across 192 teacher-forced decode steps). See [docs/gguf.md](docs/gguf.md).

- The 35K prefill row uses the second of two distinct random prompts.
- The separate prefix cache test repeats one 35,000-token prompt. Each configuration reused 34,816 tokens.
- The single-socket run used `numactl -N 0 -m 0` on the same dual-socket host (32 cores, 251 GiB).
  Experts that did not fit in RAM were read from the checkpoint on demand.
- [NLL](docs/qualification.md#the-nll) compares 24 texts against the checkpoint's reference implementation (mean 0.7185 nats/token).

### Community-reported results

Measurements submitted by contributors on additional hardware (all running [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) MXFP4 with 1,048,576-token context):

| Contributor / Source | Hardware | Decode | 35K prefill / cache | Hot slots | NLL vs reference | Notes |
|---|---|---:|---|---:|---:|---|
| [@tattocau](https://github.com/tattocau) ([#1](https://github.com/05yuki/yuzuri-deepseek-v4.1-flash-1017/issues/1)) | 1× RTX 4090 (24 GB, SM89) + 2× Xeon Platinum 8555C (104 cores, 751 GiB) | 33.4 cold / **45.9 warm** (`50.5` @ 8K) | 2,081 / 2,144 tok/s (`15.6 s -> 2.3 s`, 34,816 cached) | 633 | `0.7175` (`-0.0010`, SE `0.0029`, `z=-0.35`) | All qualification checks PASS |
| [@howl9003](https://github.com/howl9003) ([docs/sm89.md](docs/sm89.md#validation-of-the-patch)) | 1× RTX 4080 SUPER (32 GB mod, SM89) + 2× EPYC 7543 | **31.0** median | 41.6 s / 29.7 s (~1,178 tok/s) | — | `0.7151` (`+0.0010`, SE `0.0041`) | SM89 patch validation |
| [@sqexpress](https://github.com/sqexpress) ([#8](https://github.com/05yuki/yuzuri-deepseek-v4.1-flash-1017/pull/8)) | 1× RTX PRO 6000 (96 GB, SM120) + 1× Xeon 676X (32 cores, 512 GB) | **75.2** median | 78K/130K prefix cache `4.4 s` | 4,745 | `+0.0009` (MTP3 `+0.0023`) | `feat_rtxpro6000` fork |

### Decode throughput by workload

| text | two GPUs | one GPU, both sockets | one GPU, one socket |
|---|---|---|---|
| Chinese prose | 53.6 tok/s | 36.3 tok/s | 20.1 tok/s |
| English prose | 47.9 tok/s | 35.4 tok/s | 18.5 tok/s |
| English technical prose | 42.2 tok/s | 33.7 tok/s | 16.0 tok/s |
| math | 47.2 tok/s | 35.0 tok/s | 18.2 tok/s |
| JSON | 46.0 tok/s | 34.2 tok/s | 17.6 tok/s |
| Python code | 42.3 tok/s | 32.9 tok/s | 15.5 tok/s |

Throughput includes the time to prefill the short prompt.
Replies were capped at 1,024 tokens. The one-GPU math runs produced 939 tokens with both sockets and 832 with one.
Expert routing varies with the workload, so the share of computation handled by the CPU also varies.

### Long prompts

These separate measurements used random token IDs with no shared prefix between consecutive requests.
Each server processed prompts in increasing order of length.
The December 5 reports do not record these runs or their exact software revisions.

| prompt | two GPUs | one GPU, both sockets | one GPU, one socket |
|---|---|---|---|
| 65,536 tokens | 18.8 s (3,492 tok/s) | 30.6 s (2,142 tok/s) | 69.4 s (945 tok/s) |
| 131,072 tokens | 34.1 s (3,840 tok/s) | 57.3 s (2,287 tok/s) | 137.4 s (954 tok/s) |
| 524,288 tokens | 138.3 s (3,790 tok/s) | 239.3 s (2,191 tok/s) | 515.1 s (1,018 tok/s) |
| 1,000,000 tokens | 292.9 s (3,414 tok/s) | 497.0 s (2,012 tok/s) | 1,022.0 s (978 tok/s) |

## Requirements

| RAM | checkpoint | where to start |
|---|---|---|
| 512 GB | MXFP4 checkpoint (476 GiB) | [Quick start](#quick-start) |
| 256 GB on one socket | MXFP4 checkpoint, with an expert cache | [the 251 GiB test](docs/requirements.md#with-256-gb) |
| 64 to 128 GB (or 256 GB, smaller footprint) | a GGUF pack (e.g. IQ2_XXS) | [GGUF packs](docs/gguf.md) |

- **GPU:** One or two 16 GB+ NVIDIA GPUs. The primary results above use SM120 (RTX 5070 Ti); SM89 (RTX 4090) and 96 GB SM120 (RTX PRO 6000) have been verified by contributors (see [Community-reported results](#community-reported-results) and [docs/sm89.md](docs/sm89.md)).
- **CPU and RAM:** The CPU must support x86-64 and AVX2. We recommend 512 GB of host RAM for the MXFP4 checkpoint; see [the 251 GiB test](docs/requirements.md#with-256-gb) for reading experts from disk, or [docs/gguf.md](docs/gguf.md) for serving a GGUF pack.
- **Storage:** Allow 476 GiB on NVMe for the MXFP4 checkpoint alone. Reserve additional space for dependencies, builds and caches.
- **Software:** Linux, an NVIDIA driver compatible with CUDA 13, Bash 4.4+, Git, gcc/g++ and either `uv` or Python 3.12.
  The default source build also needs the libnuma and hwloc development headers.

See [software requirements](docs/requirements.md#software), [optional host settings](docs/requirements.md#host-settings), and [running in a container](docs/requirements.md#in-a-container) before installation.

## Quick start

Install the Hugging Face CLI (`hf`) and choose a writable checkpoint directory on NVMe.
Run these commands in the same shell.

```bash
git clone https://github.com/05yuki/yuzuri-deepseek-v4.1-flash-1017.git
cd yuzuri-deepseek-v4.1-flash-1017
export MODEL=/models/dsv41-1017
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --local-dir "$MODEL"
./setup.sh
./serve.sh
```

- `setup.sh` reuses completed steps. It selects a compatible CUDA 13 toolkit or downloads NVIDIA's toolkit wheels.
- To skip the kt-kernel build, use a [matching prebuilt archive](docs/setup.md#prebuilt-pieces) with `PREBUILT=/path/to/archive.tar.gz ./setup.sh`.
- `serve.sh` runs in the foreground with one rank per visible GPU by default. Use `CUDA_VISIBLE_DEVICES=0 ./serve.sh` for one card.
- The first launch compiles kernels and calibrates prefill memory use. Wait for the server to finish loading.

### Verify the server

Send a request from another terminal with the default local settings.

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Name three primary colors."}],"max_tokens":64}'
```

Look for the reply in `choices[0].message.content`.
Thinking is off by default. See [serving](docs/serving.md) for thinking, tool calls and authenticated network access.

For a full check, stop the foreground server first.
Run `tools/qualify.sh` in the shell where you exported `MODEL`.
It starts its own server, runs the [qualification checks](docs/qualification.md), writes a report and stops the server.

## How it works

[KTransformers](https://github.com/kvcache-ai/ktransformers) runs routed experts on the CPU in the checkpoint's MXFP4 format.
[SGLang](https://github.com/sgl-project/sglang) runs attention and prefill on the GPUs.
[Yuzuri](https://github.com/05yuki/yuzuri) sizes the launch from the checkpoint and available hardware.
It uses free KV pages to cache frequently selected experts on the GPUs.

### Prefill and the drive

The engram adapter reads rows directly from the checkpoint, avoiding a separate copy of the approximately 200 GB of tables.
It sorts and deduplicates 4 KiB reads and prefetches upcoming rows into a RAM cache (8 GiB by default, or 4 GiB below 320 GiB of usable RAM via `DSV41_CACHE_GIB`).
A row can require a disk read during prefetch and still be a cache hit when the model requests it.

A 35,000-token prompt containing one repeated token took 8.9 s on two GPUs and 17.7 s on one.
Changing the input also changes expert routing, so these times cannot isolate the cost of disk reads.
Only one drive was tested. See [storage observations](docs/requirements.md#disk) for details.

## Components

| piece | where it comes from |
|---|---|
| SGLang | main at `ab8a0456`, with `patches/sglang-v41/` (six patches) |
| kt-kernel | KTransformers `ca198c5`, with `patches/kt-*.patch` |
| Yuzuri | `5981033` of [05yuki/yuzuri](https://github.com/05yuki/yuzuri), fetched automatically by `setup.sh` (`YUZURI_REF=main` to track HEAD) |
| engram row store | `engram-adapter/`, built by `setup.sh` |

The [six SGLang patches](docs/patches.md) cover attention, KV layouts, engram prefetch, FP8 projections and GGUF loading.
Yuzuri loads additional hooks at startup.

## Concurrent requests

The launcher defaults to one active request. To allow up to four, use `SGLANG_MAX_RUNNING_REQUESTS=4 ./serve.sh` with `MODEL` set.
The scheduler prioritizes eligible prefills so that ready requests can decode together.
This favors throughput across requests at the cost of possible pauses in ongoing streams.
See [scheduling and memory use](docs/serving.md#concurrent-requests).

## Limitations

- The [reported results](#results) cover one request at a time on 2 × EPYC 7452 (Zen 2) and RTX 5070 Ti (SM120).
- The one-socket result comes from a dual-socket host with a NUMA restriction.
- Untested with this repository: SM90 / SM100 (H100 / B200), retail 16 GB SM89 cards, and three or more GPUs. AVX-512 CPUs run the AVX2 expert kernels.
- Unsupported: NVIDIA GPUs older than SM89 (RTX 30, A100) and AMD GPUs (`kv-vmm` and `kt-kernel` require CUDA). With `SGLANG_MXFP4_MOE_FP32=0`, the MXFP4 Marlin path also requires SM90 or SM120.
- Tool namespaces have [known limitations](docs/model.md#encoding-encoding).

## Documents

| document | what it covers |
|---|---|
| [docs/requirements.md](docs/requirements.md) | RAM, GPU, disk, software, host settings |
| [docs/setup.md](docs/setup.md) | what `setup.sh` and `serve.sh` do, their variables, the prebuilt archive |
| [docs/serving.md](docs/serving.md) | the API, the prefix cache, tool calls and thinking |
| [docs/patches.md](docs/patches.md) | every patch and its switch |
| [docs/features.md](docs/features.md) | each Yuzuri feature, and the launch without it |
| [docs/gguf.md](docs/gguf.md) | serving a GGUF pack, with its numbers |
| [docs/strata-maya-comparison.md](docs/strata-maya-comparison.md) | 1.25 bpw GGUF (`IQ1_S`, `Maya-XS`) 7-domain throughput and short/4K reference NLL vs. Strata and Project Maya |
| [docs/model.md](docs/model.md) | what 1017 changes against the earlier release, and how it is run here |
| [docs/kv-cache.md](docs/kv-cache.md) | V4.1's KV formats, and the KV pool past the GPU |
| [docs/sm89.md](docs/sm89.md) | the attention fallback for RTX 40 |
| [docs/qualification.md](docs/qualification.md) | `tools/qualify.sh`, the NLL check, the tests |
| [docs/glossary.md](docs/glossary.md) | the words used here |

## License

Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE) for the parts under MIT.
