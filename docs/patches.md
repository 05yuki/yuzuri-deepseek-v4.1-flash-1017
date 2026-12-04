# Patches

`setup.sh` applies every patch to a pinned public commit and stops when one does not fit.

## SGLang: the eight patches (`patches/sglang-v41/`)

They are applied to SGLang main at `a9a27e92`, in this order.
Six of them change the model's own files: `python/sglang/srt/models/deepseek_v4.py`, its helpers under `models/deepseek_common/`, its attention kernels, its KV pool and its engram layer, and the one environment entry they register.
The seventh and eighth are the exceptions to that rule, the only patches of `patches/sglang-v41/` outside the model's own files.
`07-tool-name-sanitize` changes the OpenAI serving adapter, because a tool name the chat formatter rejects is answered with a 400 before the model is asked anything, and no hook at startup reaches that.
`08-mm-token-scoped-kv-cache` changes how the scheduler files a prompt with images in the prefix cache (`managers/schedule_batch.py`, `mem_cache/common.py`) and registers its switch in `environ.py`.
Nothing else in SGLang is patched; the rest comes from Yuzuri's hooks at startup.

| patch | what it does | switch (`serve.sh` sets it) |
|---|---|---|
| `01-o-fp8-qdq` | Rounds the attention output to FP8 and back before a bf16 `wo_a`, as the checkpoint's `inference/model.py` does. | `SGLANG_DSV4_O_FP8_QDQ_BLOCK`, read from the checkpoint |
| `02-v41-kv-layout` | Stores the KV in V4.1's own layouts on SM120 / SM121: the window KV in FP8 blocks of 32, the compressed KV in FP4 blocks of 16. | `SGLANG_DSV4_KV_LAYOUT=v41` |
| `03-sm89-attention` | Selects portable Triton attention kernels on compute capability 8.9 (RTX 40). | none; chosen by the GPU |
| `04-engram-row-prefetch` | Starts each engram layer's row lookup at the beginning of the forward, on a side stream. | `SGLANG_DSV41_ENGRAM_PREFETCH_ROWS=1` |
| `05-wo-a-fp8` | Keeps `wo_a` in the checkpoint's FP8 (32 x 32 blocks); decode reads it with an FP8 GEMV. | `SGLANG_DSV4_WO_A_FP8_NATIVE=1` |
| `06-gguf-keeps-quant-config` | Lets `wo_a` and the token embedding keep a GGUF pack's quantization config, so their GGUF tensors load. | none; a GGUF pack |
| `07-tool-name-sanitize` | Serves a request whose tool names V4.1's formatter refuses: a name outside `^[a-zA-Z0-9_-]+$`, or a name given twice. Each other character goes to the model as `__`, the first tool of a name wins, and the calls come back under the client's names. | none; always on |
| `08-mm-token-scoped-kv-cache` | Lets a prompt with images read its text from the prefix cache up to the first image that changed. SGLang's own rule files a request's whole prefix under its full list of images, so a conversation that gains an image computes its whole prompt again. With the switch on, each image's pad tokens (four 62-bit values from its 256-bit identity) tell the images apart, and a reused prefix never ends among an image's first four pad tokens. A request whose images cannot show that in their pad tokens keeps SGLang's rule. | `SGLANG_MM_TOKEN_SCOPED_KV_CACHE=1` |

With `05-wo-a-fp8` on, the FP8 path rounds the attention output itself and `01-o-fp8-qdq` covers only the bf16 path (`SGLANG_DSV4_WO_A_FP8_NATIVE=0`).

What each patch answers to in the model is in [model.md](model.md) and [kv-cache.md](kv-cache.md).
`03-sm89-attention` is described in [sm89.md](sm89.md).
This repository has not been run on an SM89 GPU.
`07-tool-name-sanitize` changes no tensor and no kernel.
It ran live on the 96 GB host against a client whose names are both outside that pattern and repeated, and its tool calls came back under the names it sent, streamed and not ([serving.md](serving.md)).
It covers the OpenAI chat path; `/v1/responses` is not.
It ships verbatim as the deployment wrote it, so its added comment begins `# local (2026-12-01):`; the `local` there is this repository's own change to SGLang, kept as a patch.

`08-mm-token-scoped-kv-cache` comes from the 96 GB host on 2026-12-03.
A Claude Code session with screenshots computed its whole prompt again 16 times in 3 hours, 28 s at 110K tokens up to 2 min at 415K, and the other streams paused each time.
SGLang added its rule in sgl-project/sglang#47120 and documents what it costs.
Without the switch the patch changes nothing.
`tools/test_mm_token_scoped_kv.py` checks it on the CPU against SGLang's simulated radix cache, with pages of 1, 16 and 256 tokens.
In those tests the text before a changed image is shared, and a change to a second image keeps the first image's prefix.
The same image again reuses everything, and an image whose first one to three pad tokens collide with another's is never reused.
It has not served a live request yet.

## KTransformers: kt-kernel (`patches/kt-*.patch`)

They are applied to KTransformers `ca198c5` and its llama.cpp submodule.
A prebuilt archive holds the same build ([setup.md](setup.md#prebuilt-pieces)).

| patch | what it does |
|---|---|
| `kt-kernel-tree` | kt-kernel's changes for the CPU experts and the streamed prefill. |
| `kt-kernel-llama-cpp` | The same for kt-kernel's llama.cpp submodule. |
| `kt-kernel-cpu-handoff` | The CPU experts run while the GPU works on the same layer. |
| `kt-kernel-expert-cache` | A cache of the experts in RAM for a NUMA node that cannot hold them all. |
| `kt-kernel-gguf`, `kt-llamafile-iq2xs`, `kt-llamafile-iquants`, `kt-llamafile-iq4lut`, `kt-kernel-gguf-kernel-guard` | kt-kernel's backend for GGUF experts, its x86 kernels and the check at load (used by `GGUF=<dir> ./serve.sh`; see [gguf.md](gguf.md)). |
| `kt-kernel-decode-tasks` | The CPU experts' decode: the end of a gate+up job is handed out in smaller tasks so the threads finish together, a thread keeps its copy of the input row for the call, and the decode loop reads two-bit scale codes where a matrix holds at most four scales. Bit-identical output. |
| `kt-kernel-load-prefetch.py` | Changes the installed kt-kernel: each expert layer is read into the page cache in parallel before it is copied. |

`kt-kernel-tree` in parts:

- **MXFP4 experts on AVX2** (`operators/avx2/mxfp4-moe.hpp`, `moe_base.hpp`): the CPU expert kernels for this model.
  Activations are reordered once per expert to match the weight decode, and the SwiGLU clamp is applied.
- **Scale codes** (`KT_MXFP4_SCALE_CODES`, on): one byte per 32-value scale group instead of an fp32 scale.
  The results are bit-identical.
- **Decode reads** (`KT_MXFP4_DEC_VCONV`, `KT_MXFP4_DEC_PFS=1024`, on): each task converts the activation row to the kernel's order with PSHUFB, and the weights are prefetched 1 KB ahead.
  The results are bit-identical.
- **A few tokens on one expert** (`KT_MXFP4_SMALL_M`, on): with 2 to 8 rows on an expert, each weight group is decoded once for up to four rows instead of once a row.
  Every row's output is byte-identical to computing that row alone.
- **Shared expert memory** (`KT_EXPERT_SHM`, on): the experts live in shared memory on 2 MB pages, which the GPU ranks map to stream from.
- **Placement on the CPU side**: each NUMA part loads the experts the placement assigns to it.
- **Loader** (`python/utils/loader.py`, `kt-kernel-load-prefetch.py`): safetensors experts are read in parallel, a layer ahead, through the page cache.
- **Task queue and worker pool**: the GPU stream hands work to the CPU through stream memory operations (`KT_STREAM_MEMOPS`, on), and waiting threads spin briefly before sleeping.
- **Diagnostics**: `KT_DECODE_PHASES=<calls>` and `KT_TASKQUEUE_TIMING=<syncs>` print where the CPU's time goes.
- Code for other expert formats also comes with the tree (GGUF, EXL3, BF16).
  `serve.sh` here does not use it, but the build needs it.

`kt-kernel-expert-cache` adds `operators/avx2/mxfp4-expert-cache.hpp`: a RAM cache of the routed experts in fixed slots of one memfd, filled from the checkpoint's safetensors files with `O_DIRECT` reads.
Yuzuri turns it on automatically when the experts do not fit in RAM (for example on one socket of 256 GB; see [requirements.md](requirements.md#with-256-gb)).

## llama.cpp MMQ sources (`patches/llama-mmq.patch`)

The streamed prefill multiplies the MXFP4 experts with llama.cpp's MMQ kernels.
With a prebuilt archive the built extension comes from the archive.
Without one, `lib/llama-mmq.sh` fetches 33 files of llama.cpp at `23b0202`, applies `patches/llama-mmq.patch` and checks every file against `patches/llama-mmq.sha256`.

## Yuzuri

`setup.sh` clones [Yuzuri](https://github.com/05yuki/yuzuri) at the commit pinned in `YUZURI_COMMIT` into `third_party/yuzuri` and runs its `setup.sh --package .venv`.
Yuzuri attaches to SGLang at startup through hooks and changes no file of the SGLang tree.
The server log lists each hook as on or off.

## Yuzuri: the fork's patches (`patches/yuzuri/`)

They are applied to the pinned commit, checked against it before they are applied, and a patch that does not fit stops the setup, as the others do.

| patch | what it does | switch (`serve.sh` sets it) |
|---|---|---|
| `01-prefill-plan-margin` | Gives the prefill planner a wider margin and a ceiling: its free-memory margin goes from 128 MiB to 6,144 MiB, and no chunk is planned above `DSV41_MAX_CHUNK` rows. | `DSV41_MAX_CHUNK` (32,768 rows; `0` for no cap) |

The margin is what the plan leaves of the free memory beside a chunk's fitted cost, and Yuzuri hardcodes 128 MiB of it in `tools/serve.py`.
On one card of 96 GB that proved about 4 GiB short of the truth: a prompt of 78,105 tokens came as one chunk of 78,848 rows with nothing else running, and `flash_mla` v41 asked for 4.77 GiB while the card had 2.3 GiB left.
The server died on it twice, the second time while the client was already retrying.
The patch writes 6,144 MiB, and the margin is not read from the environment.

The cap answers the same excess one size up.
A prompt of 119,933 tokens went out as one chunk of 120,832 rows, the GPU faulted for host memory that CUDA had never been told of, and the driver's HMM fault handler oopsed: the card held at 100 percent with its memory taken, one scheduler thread stuck in `munmap`, and only a reboot recovered the machine.
[requirements.md](requirements.md#host-settings) has the host switch that turns such an access into a CUDA error instead.

The cap costs about a fifth of the speed of a long warm prefill: the warmup measured 5,189 tok/s at 32,768 rows against 6,560 at 131,072, both on the replay path.
In use after it, a prompt of about 124K tokens prefilled at about 6,300 tok/s in four chunks of about 30K rows once its first chunk was through, and a prompt of 53K tokens at about 4,800 tok/s, the same replay path.
Both were taken before 16:16 on 2026-12-01, when the replay was still on: on the default path a 16,000-token prompt measures about 2,480 tok/s ([README](../README.md#the-replay-bug-of-2026-12-01)).
The cap also keeps single chunks of a 131K prompt and beyond off every default path, where MTP once crashed.

The LUT prewarm of the same deployment is not carried: Yuzuri took it upstream as `72d3e2f`.
