# DeepSeek-V4.1-Flash-1017 on SGLang + KTransformers + Yuzuri

This fork runs [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) on one machine that meets its requirement: **512 GB of RAM and one NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB)**, with a 32-core Xeon 6.
The upstream recipe also runs on other SM120 cards (RTX 50) from 16 GB to 96 GB; the measurements of two RTX 5070 Ti 16 GB cards are kept below for comparison.

- The 384 routed experts a layer run on the CPU in the checkpoint's MXFP4, through [KTransformers](https://github.com/kvcache-ai/ktransformers)' kt-kernel.
- Attention, the hottest experts and the prefill run on the GPUs, through [SGLang](https://github.com/sgl-project/sglang).
- [Yuzuri](https://github.com/05yuki/yuzuri) plans the launch from the checkpoint and the machine, and lends the free pages of the KV cache to hot experts.
- The engram tables (about 200 GB) are read from the checkpoint on disk, with no extracted copy.
- The context is 1,048,576 tokens.

## What is in here

SGLang is the public commit `a9a27e92` plus eight patches.
Six of them change the model's own files: `deepseek_v4.py`, its attention kernels and its KV pool.
The seventh, `07-tool-name-sanitize`, changes the OpenAI serving adapter.
The eighth, `08-mm-token-scoped-kv-cache`, changes how the scheduler files prompts with images in the prefix cache.
They are the two exceptions to that rule ([docs/patches.md](docs/patches.md)).
Nothing else in SGLang is patched.
Everything else that the launch needs comes from Yuzuri's hooks at startup and one patch of `patches/yuzuri/`.

| piece | where it comes from |
|---|---|
| SGLang | main at `a9a27e92`, with `patches/sglang-v41/` (seven patches) |
| kt-kernel | KTransformers `ca198c5`, with `patches/kt-*.patch` |
| Yuzuri | a pinned commit of [05yuki/yuzuri](https://github.com/05yuki/yuzuri), fetched by `setup.sh` with `patches/yuzuri/` |
| engram row store | `engram-adapter/`, built by `setup.sh` |

[docs/patches.md](docs/patches.md) lists every patch and its switch.

## Quick start

```
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --local-dir /models/dsv41-1017
MODEL=/models/dsv41-1017 ./setup.sh
MODEL=/models/dsv41-1017 ./serve.sh
```

- `setup.sh` builds everything inside this directory.
  Re-running it skips the finished steps.
- `PREBUILT=<archive> ./setup.sh` installs kt-kernel from the archive on the upstream recipe's [release page](https://github.com/05yuki/yuzuri-deepseek-v4.1-flash-1017/releases) (this fork publishes no release of its own) and skips its build.
  Without it, the build needs a system CUDA 13 toolkit.
- `serve.sh` starts one tensor-parallel rank per visible GPU.
  `CUDA_VISIBLE_DEVICES` picks the GPUs.
- `MODEL=<dir> tools/qualify.sh` starts the server, checks it end to end, measures the numbers below, stops it and writes one Markdown report.

The server speaks SGLang's OpenAI-compatible API on `127.0.0.1:8080`.
`SGLANG_HOST=0.0.0.0` serves other machines; set `SGLANG_API_KEY` with it.
Tool calls arrive in `message.tool_calls` and thinking in `reasoning_content`.
Thinking is off unless a request sets `"chat_template_kwargs": {"thinking": true}`.

## Documents

| document | what it covers |
|---|---|
| [docs/requirements.md](docs/requirements.md) | RAM, GPU, disk, software, host settings |
| [docs/setup.md](docs/setup.md) | what `setup.sh` and `serve.sh` do, their variables, the prebuilt archive |
| [docs/serving.md](docs/serving.md) | the API, the prefix cache, tool calls and thinking |
| [docs/patches.md](docs/patches.md) | every patch and its switch |
| [docs/features.md](docs/features.md) | each Yuzuri feature, and the launch without it |
| [docs/gguf.md](docs/gguf.md) | serving a GGUF pack, with its numbers |
| [docs/model.md](docs/model.md) | what 1017 changes against the earlier release, and how it is run here |
| [docs/kv-cache.md](docs/kv-cache.md) | V4.1's KV formats, and the KV pool past the GPU |
| [docs/sm89.md](docs/sm89.md) | the attention fallback for RTX 40 |
| [docs/qualification.md](docs/qualification.md) | `tools/qualify.sh`, the NLL check, the tests |
| [docs/glossary.md](docs/glossary.md) | the words used here |

## Requirements

- **512 GB of RAM and one NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB).**
  This fork is built and measured for that machine; [One card of 96 GB](#one-card-of-96-gb) is its run.
  The server uses 333 GiB at its peak on two GPUs, measured over one run of `tools/qualify.sh`.
  That is with the 1-byte E8M0 scale arenas and the 2/4-bit packed scale DMA.
  The prebuilt archive of tag `2026-11-14-1514`, which has neither, used 385 GiB in the same run.
  One 96 GB card peaks at 354 to 357 GiB of 498 in the fork's own run (364 to 374 GiB in the deployment's).
  With 256 GB the experts that do not fit are read from the drive ([docs/requirements.md](docs/requirements.md#with-256-gb)).
- Other SM120 GPUs (RTX 50), from 16 GB to 96 GB, also run with this repository, including two RTX 5070 Ti 16 GB cards.
  SM89 (RTX 40) is selected by `03-sm89-attention` but has not been run.
- An x86-64 CPU with AVX2.
  A CPU that also has AMX would pick AMX on its own, and the launch then died at the load before
  `patches/kt-kernel-backend-by-launch.patch`; `serve.sh` names `KT_MXFP4_BACKEND=avx2` anyway, since only the
  patched AVX2 kernels carry the streamed prefill.
- The checkpoint (476 GiB) on an NVMe drive.
  Its random read rate limits the prefill; see [Prefill and the drive](#prefill-and-the-drive).
- Python 3.12, and CUDA 13 wheels from `requirements.txt` (torch 2.14.1, FlashInfer 0.7.4).

Four host settings are recommended, set as root.
`tools/host-prep.sh` sets three of them and installs the headers the kt-kernel build needs; it leaves swap alone.

- `echo advise > /sys/kernel/mm/transparent_hugepage/shmem_enabled`
- `vm.min_free_kbytes = 8388608`
- Swap off.
- `options nvidia_uvm uvm_disable_hmm=1`, in `/etc/modprobe.d/yuzuri-dsv41-nohmm.conf`.

[docs/requirements.md](docs/requirements.md) says what each one is for.

## Results

Measured by `tools/qualify.sh` on 2 x EPYC 7452 (2 x 32 cores), 499 GiB of RAM and RTX 5070 Ti 16 GB cards on PCIe 4.0 x16.
The checkpoint is on a WD Blue SN5100 2TB.
The software is Ubuntu 26.04, driver 615.71.09, torch 2.14.1 + cu130, FlashInfer 0.7.4 and CUDA toolkit 13.1.
One request at a time.
What follows is of this machine until a run is labelled otherwise; [One card of 96 GB](#one-card-of-96-gb) is the machine this fork runs on.

On the required machine (512 GB of RAM, one RTX PRO 6000 Blackwell 96 GB), one request at a time, the headline results are:

| | one RTX PRO 6000 (96 GB) |
|---|---|
| decode, Japanese prose, median of four prompts | 75.2 tok/s |
| decode, other texts | 58.7 to 71.4 tok/s |
| prefill, 35,000 tokens, correct path | 2,508 / 2,561 tok/s |
| cold 130,000-token prompt | 39.0 s |
| server up after / stopped after | 166 to 188 s / 17 s |
| peak RAM | 354 to 357 GiB of 498 |

The full table, by kind of text, with and without MTP, is in [One card of 96 GB](#one-card-of-96-gb).

| | two GPUs | one GPU, both sockets | one GPU, one socket |
|---|---|---|---|
| decode, Japanese prose, median of four prompts | 57.5 tok/s | 40.6 tok/s | 23.0 tok/s |
| prefill, 35,000 tokens | 11.4 s (3,069 tok/s) | 18.4 s (1,903 tok/s) | 35.4 s (989 tok/s) |
| the same prompt again, from the prefix cache | 2.0 s | 2.1 s | 6.3 s |
| server up after | 201 s | 210 s | 195 s |
| hot expert slots at the first lend | 893 | 223 | 217 |
| NLL, served | 0.7163 | 0.7192 | 0.7160 |
| NLL, served minus reference | -0.0022 (SE 0.0045) | +0.0006 (SE 0.0045) | -0.0025 (SE 0.0039) |

- The three reports are in [reports/](reports/).
- The server-up times are of launches after the first.
- The first launch of a setup also compiles kernels and measures the prefill plan.
- The prefill prompt is 35,000 token ids drawn at random.
- The prefill row here, and the long-prompt table below, were measured before [the replay fix](#the-replay-bug-of-2026-12-01), on the replay this repository now turns off; the default path costs about 35 percent more.
- Each decode reply is 1,024 tokens.
- The NLL is over 24 public-domain texts, against the scores of the checkpoint's own `inference/model.py` (`tools/ref-nll.py`).
- The reference's mean NLL is 0.7185.
- The second column uses the CPUs of both sockets.
- The third column is the server under `numactl -N 0 -m 0` with one GPU visible: 32 cores and 251 GiB of RAM.
  The experts that do not fit in that RAM are read from the drive.
- A node of this two-socket machine is not a single-socket machine with more RAM.

Decode by kind of text:

| text | two GPUs | one GPU, both sockets | one GPU, one socket |
|---|---|---|---|
| Chinese prose | 52.2 tok/s | 35.2 tok/s | 19.7 tok/s |
| English prose | 47.0 tok/s | 34.8 tok/s | 17.7 tok/s |
| English technical prose | 40.9 tok/s | 33.3 tok/s | 15.9 tok/s |
| math | 47.1 tok/s | 35.2 tok/s | 18.1 tok/s |
| JSON | 44.3 tok/s | 34.0 tok/s | 17.2 tok/s |
| Python code | 41.5 tok/s | 32.8 tok/s | 15.2 tok/s |

- The hot experts on the GPU are swapped for the ones the text being written routes to most.
- Code, JSON, math and English spread their routes over more experts than Japanese prose, so the CPU computes more of them.

### One card of 96 GB

Measured on this fork's own host: 1 x Xeon 6 676X (32 cores / 64 threads, AVX-512 and AMX, one NUMA node), 498 GiB of RAM, one RTX PRO 6000 Blackwell Workstation Edition on PCIe 5.0 x16, and the checkpoint on a Samsung 9100 PRO.
Ubuntu 26.04.1, kernel 7.0.0-44, driver 595.91.07 with the open kernel module and CUDA 13.4 userland.
kt-kernel's AVX2 experts, one request at a time; the MTP column is `DSV41_MTP=3` as shipped, with Yuzuri's `swa-lend` left off beside it, and every other Yuzuri feature on.
The report of the run is [reports/2026-12-01-rtx-pro-6000.md](reports/2026-12-01-rtx-pro-6000.md).

| | one 96 GB card |
|---|---|
| decode, Japanese prose, median of four prompts | 75.2 tok/s plain; 60.4 with MTP (76.2 and 79.6 in the two earlier runs) |
| decode, the other texts | 58.7 to 71.4 tok/s plain; code, math and JSON reach 73 to 89 with MTP |
| decode, at a 100K context, plain / MTP | code 72.5 / 110.1, JSON 72.4 / 93.5, prose 75.7 / 65.0 |
| decode, four requests at a time | 116 to 167 tok/s together, 29 to 42 each (the deployment's run, not re-run here) |
| prefill, 16,000 tokens, this fork's path | about 2,480 tok/s (the deployment's measure) |
| prefill, 35,000 tokens, twice, on the correct path | 2,508 / 2,561 tok/s |
| one 130,000-token prompt, cold, four chunks | 39.0 s |
| server up after | 166 to 188 s warm (6.5 min on the first launch of a setup) |
| server stopped after | 17 s |
| hot expert slots at the first lend | 4,745 |
| NLL, served minus reference | +0.0009 (tolerance 0.01) |
| tool calls | 4 of 4, and 6 of 6 with MTP |
| first token | 10 of 10 pairs in this run (the deployment's sweep: 36 of 36 at 1,000 tokens and longer, 0 of 32 before the fix) |
| peak RAM | 354 to 357 GiB of 498 |

- The 75.2 tok/s and every check are the test-plan run of 2026-12-01 22:10–23:50 on the fork; its checks were run one by one against the server, and `tools/qualify.sh` regenerates the shape as one run.
- The 76.2 tok/s is the run of `tools/qualify.sh` of 2026-11-30; one stream on the 12-01 deployment launch gave the 79.6.
- The concurrency line is `SGLANG_MAX_RUNNING_REQUESTS=4`, measured by hand against that deployment's server.
- The 35,000-token correct-path pair is new data; the deployment's 3,380 / 5,234 were taken before the fix below, on the replay this repository now turns off.
- The KV pool is as long as the context whatever the card, so what a 96 GB card has over that is free pages, and free pages are what hot experts are lent: 4,745 slots against the 893 of two 16 GB cards.
- The card shows full by design, as the two-card runs did, at 0.87 GiB free at one point; the margin below is what keeps a chunk from asking for the rest of it.

### Long prompts

Prompts of random token ids, sent one after another to one server, shortest first.
No prompt shares a prefix with the one before it.

| prompt | two GPUs | one GPU, both sockets | one GPU, one socket |
|---|---|---|---|
| 65,536 tokens | 18.8 s (3,492 tok/s) | 30.6 s (2,142 tok/s) | 69.4 s (945 tok/s) |
| 131,072 tokens | 34.1 s (3,840 tok/s) | 57.3 s (2,287 tok/s) | 137.4 s (954 tok/s) |
| 524,288 tokens | 138.3 s (3,790 tok/s) | 239.3 s (2,191 tok/s) | 515.1 s (1,018 tok/s) |
| 1,000,000 tokens | 292.9 s (3,414 tok/s) | 497.0 s (2,012 tok/s) | 1,022.0 s (978 tok/s) |

### The replay bug of 2026-12-01

On the 96 GB host, every fresh prompt of about 1,000 tokens or more could start its reply mid-word, in another language, or on another topic.
SGLang's decoder SWA bounded replay is on by default for supported configurations; on this stack it left the last token's state wrong, because the late layers run over the tail of a streamed prefill rather than over every row.
SGLang's own help says the replay is not numerically equivalent to full prefill.
Nothing checked it, and the reason is that the KV was right: the NLL request reads prompt logprobs, which makes SGLang run every row, and the other checks use short prompts or read no text at all.
`serve.sh` now passes `--no-enable-decoder-swa-bounded-replay`; `DSV41_BOUNDED_REPLAY=1` brings the replay back.
The path that answers the prompt as sent costs about 35 percent of a long prefill: 16,000 tokens at about 2,480 tok/s against about 3,800 tok/s with the replay, and 35,000 tokens at 2,508 / 2,561 tok/s in the fork's own run.
Decode is unaffected, and a replay that works with this stack would recover the speed.
The check that catches it is now part of `tools/qualify.sh`: `tools/first-token-check.py` asks the same fresh prompt both ways and compares the first tokens, ten pairs to about 35,000 tokens.
The deployment's own sweep of this failure (chat requests that must come back `OK`, nine prompt lengths, four each) scored 0 of 32 at prompts of 1,000 tokens and longer before the fix, and 36 of 36 across all nine after.
What the same host needed beside the replay ships here too: prefill chunks capped at `DSV41_MAX_CHUNK` rows, after one 120,832-row chunk hung the NVIDIA driver; the prefill plan's free-memory margin raised from 128 to 6,144 MiB, after one 78,848-row chunk OOMed the card twice; the UVM HMM switch above; and kt-kernel's AVX2 experts by default.

### Prefill and the drive

The NVMe drive's random read rate limits the prefill.

- The engram rows are read from the checkpoint as 4 KiB random reads with `O_DIRECT`.
- Rows already read stay in an 8 GiB cache in RAM.
- A prompt of random token ids misses that cache on every row.
- One such prompt of 35,000 tokens takes about 1.86 million reads.
- Prefill reads are offset-sorted, deduplicated and issued at high queue depth while the next chunk warms in the background, so subsequent chunks hit the cache at ~98.7%.
- A 35,000-token prompt that needs no reads from the drive (one token repeated) prefills in 8.9 s on two GPUs and 17.7 s on one.
- The drive therefore adds about 2.5 s to the two-GPU prefill above, and 0.7 s on one GPU.
- 8.9 s and 17.7 s are what a faster drive can approach.
- The only other drive measured is the 96 GB host's Samsung 9100 PRO, and it never showed as the limit there: its 35,000-token prompt took 8.8 s, and the same prompt again 1.8 s with 34,816 of its tokens from the cache, both on the replay path above.
- On the correct path the same host prefilled 35,000 tokens in 14.0 s and 13.7 s (2,508 and 2,561 tok/s), the drive still not the limit.

The state of the drive matters as well.

- With this drive 99% full and never trimmed, the rate over the engram shard was 100,000 to 110,000 reads a second.
- The two-GPU prefill of 35,000 tokens was then 22 s.
- Freeing space and running `fstrim` on the mount gave the numbers above.

## Not covered

- Concurrency has been measured on the 96 GB card alone, at four requests at a time ([reports/2026-12-01-rtx-pro-6000.md](reports/2026-12-01-rtx-pro-6000.md)).
  Every other number here is of one request at a time.
- DSpark, V4.1's MTP head, is on by default at block 3 (`DSV41_MTP=3`; `0` turns it off): a step drafts three tokens and verifies them in one pass, so the CPU reads the experts of every drafted token.
  The trade is per kind of text, at temperature 1: code, math and JSON gain about 10 to 33 percent, and code and JSON at a 100K context about 29 to 52 percent; prose loses 10 to 20 percent ([report](reports/2026-12-01-rtx-pro-6000.md)).
  With MTP on, `serve.sh` leaves Yuzuri's `swa-lend` off: both together die on the warmup's second prefill with an illegal memory access.
  The 131K-chunk crash seen on the earlier deployment build stays off the default path through `DSV41_MAX_CHUNK`.
- Nothing was measured on kt-kernel's AMX experts, which cannot run this recipe's streamed prefill.
- An SM89 GPU has not been run with this repository.

## License

Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE) for the parts under MIT.
