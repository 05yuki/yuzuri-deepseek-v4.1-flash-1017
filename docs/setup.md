# setup.sh and serve.sh

## What setup.sh does

```
[MODEL=<checkpoint dir>] [GGUF=<GGUF pack dir>] [PREBUILT=<archive or directory>] ./setup.sh
```

1. Clones sgl-project/sglang at `ab8a0456` and applies the six patches of `patches/sglang-v41/`.
2. Clones kvcache-ai/ktransformers at `ca198c5` with its llama.cpp and pybind11 submodules, and applies `patches/kt-*.patch`.
3. Creates `.venv` (Python 3.12) from `requirements.txt` and installs the patched SGLang in place.
4. Selects a compatible CUDA 13 toolkit or assembles one from NVIDIA wheels under `build/`. See [toolkit selection](requirements.md#software).
5. Builds kt-kernel for this CPU and the visible GPUs' compute capability, or installs the wheel of a prebuilt archive.
6. Builds or installs the engram row store, `engram-adapter/librow_store.so`.
7. Fetches [Yuzuri](https://github.com/05yuki/yuzuri) at `YUZURI_REF` (default: `main`) into `third_party/yuzuri` and attaches it to the venv (`setup.sh --package`).
8. With `MODEL` set, writes the engram manifest from the checkpoint's headers (`state/engram-<model>/engram-manifest.json`).
9. With `GGUF` set, writes the pack's config directory and its engram manifest under `state/gguf-<pack>/` ([gguf.md](gguf.md)).
10. Runs the test of the attention-output FP8 kernel on this GPU.

- Each patch is checked against its pinned tree before it is applied.
- A patch that does not fit stops the setup with nothing applied.
- Re-running skips the finished steps.
- A changed patch or a moved pin is checked out, applied and built again.
- Everything it makes stays inside this directory: `third_party/`, `.venv`, `build/`, `state/`, `engram-adapter/librow_store.so`.

### Variables

| variable | meaning |
|---|---|
| `MODEL` | The checkpoint directory. Without it the engram manifest is written by `serve.sh` at the first launch. |
| `GGUF` | A directory with a GGUF pack of the model. |
| `BASE` | With `GGUF`: a directory with the model's `config.json`, tokenizer and `encoding/`. Without `BASE` and `MODEL`, `setup.sh` downloads those files alone. |
| `PREBUILT` | A prebuilt archive or its unpacked directory (below). |
| `CUDA_HOME` | The system toolkit, default `/usr/local/cuda`. |
| `CUDA_WHEELS=0` | Forbids the download of NVIDIA's toolkit wheels. |
| `YUZURI_REF` | Git commit, branch, or tag of Yuzuri to fetch (default `72eb9b8`; set `YUZURI_REF=main` to track HEAD; `YUZURI_COMMIT` is also accepted as an alias). |
| `KT_CUDA_ARCHS` | kt-kernel's GPU archs, default the visible GPUs' compute capability. |
| `CPUINFER_CPU_INSTRUCT` | kt-kernel's CPU target, default `NATIVE` (this machine's ISA). |
| `YUZURI_REPO` | Where Yuzuri is cloned from. |

Headers and libraries outside the system paths go in through `CPLUS_INCLUDE_PATH` and `LIBRARY_PATH`.

### Prebuilt pieces

`PREBUILT=<archive> ./setup.sh` installs the pieces `setup.sh` otherwise compiles.

- The archive is on this repository's [release page](https://github.com/05yuki/yuzuri-deepseek-v4.1-flash-1017/releases), with its SHA-256 beside it (36 MB).
- It holds kt-kernel with six CPU variants (AVX2, AVX-512 base / VNNI / VBMI / BF16, AMX); one is picked at import.
- It holds the streamed prefill's MMQ extension for GPU archs sm89, sm90, sm100 and sm120.
- It holds the engram row store and hwloc.
- It is built from KTransformers `ca198c5` with the patches of this repository, on Ubuntu 24.04, so it runs on glibc 2.39 and later.
- It is for the pinned torch (`requirements.txt`) and Python 3.12.
- `setup.sh` verifies the file hashes listed in `manifest.json`, the torch version, the Python major and minor versions, the KTransformers commit, and the recipe patch hash (`patches_sha256`).
- **Note on `prebuilt-2026-12-01-1456`:** that older archive predates PCIe Hybrid, the Issue #9 leak fix, the Issue #2 idle-power fix, and the row-store warm-thread fix. `setup.sh` now refuses stale prebuilt archives by default; build from source unless you explicitly pass `ALLOW_STALE_PREBUILT=1`.
- The archive skips the kt-kernel build. Setup still selects a toolkit for runtime compilation.

Without an archive, `setup.sh` builds kt-kernel with the selected `CUDA_HOME/bin` first on `PATH`.
The MMQ extension is then built by Yuzuri at the first launch, from 33 files of llama.cpp at `23b0202` that `lib/llama-mmq.sh` fetches, patches and checks byte for byte.

## What serve.sh does

```
MODEL=<checkpoint dir> ./serve.sh [--foreground|--background]
```

Yuzuri reads the checkpoint and the machine and plans the launch (`third_party/yuzuri/tools/serve.py --profile auto`).

- One tensor-parallel rank per visible GPU.
- One CPU expert pool per NUMA node, on every physical core.
- The hot experts, the KV pool and the prefill chunk.
- The prefix cache, with a copy in host memory when usable RAM is at least 320 GiB (GPU-only below 320 GiB so more RAM stays free for the expert cache).
- One active request by default. See [concurrent requests](serving.md#concurrent-requests).
- FlashInfer autotune off, so outputs reproduce across launches.
- Under `numactl -N <node> -m <node>` the plan is for that node alone: its cores, and an expert cache in its free memory for the experts that do not fit.

`serve.sh` adds what belongs to this model.

- The switches of the SGLang patches ([patches.md](patches.md)).
- The engram tables, read from the checkpoint shards on disk (`engram-adapter/`).
- The attention fallback's settings on SM89 ([sm89.md](sm89.md)).

Logs go to `logs/<model>/<timestamp>/`, and `logs/<model>/current` links to the newest launch.
`serve.sh --background` returns once the server process is started; `server.pid` in the log directory holds its pid.

The first launch of a setup compiles SGLang's and FlashInfer's kernels and measures the prefill plan.
Later launches reuse the cache (`.cache/` in the checkout).
The [December 5 two-GPU run](../reports/2026-12-05-two-gpus.md) took 298 s to start after the initial compilation.

### Variables

| variable | default | meaning |
|---|---|---|
| `MODEL` | | The checkpoint directory. |
| `GGUF` | | A GGUF pack directory, served instead of the checkpoint ([gguf.md](gguf.md)). |
| `YUZURI_PROFILE` | `auto` | Yuzuri profile passed to `--profile` (`auto` or a JSON file from `profile-from-launch.py`). |
| `YUZURI_WITHOUT` | | Yuzuri features to leave off, comma separated ([features.md](features.md)). |
| `CUDA_VISIBLE_DEVICES` | all GPUs | The GPUs to use. |
| `SGLANG_TP` | the visible GPUs | Fewer tensor-parallel ranks than visible GPUs. |
| `SGLANG_PORT` | 8080 | The port. |
| `SGLANG_HOST` | 127.0.0.1 | The address to listen on. |
| `SGLANG_API_KEY` | | A key every request must carry. |
| `SGLANG_CONTEXT_LENGTH` | 1,048,576 | A shorter context, and with it a smaller KV pool. |
| `SGLANG_MAX_RUNNING_REQUESTS` | 1 | Maximum active requests. Ready requests can share a decode batch. See [scheduling](serving.md#concurrent-requests). |
| `SGLANG_SERVED_NAME` | | The model name the API reports. |
| `SGLANG_EXTRA_ARGS` | | More arguments for the SGLang server. |
| `DSV41_HICACHE` | `1` (≥ 320 GiB RAM) / `0` (< 320 GiB) | `1` enables the host-memory prefix cache (HiCache); `0` keeps the prefix cache on the GPU only. |
| `DSV41_HICACHE_RATIO` | 2 | The host copy's size, in GPU pools. |
| `DSV41_ENGRAM_DIR` | `state/engram-<model>` | Where the engram manifest is. |
| `DSV41_CACHE_GIB` | `8` (≥ 320 GiB RAM) / `4` (< 320 GiB) | The RAM cache of engram rows. |

The switches of the model patches are in [patches.md](patches.md). For Yuzuri's own runtime environment variables, see [Yuzuri's `docs/env.md`](https://github.com/05yuki/yuzuri/blob/main/docs/env.md).
