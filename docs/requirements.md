# What it needs

RAM and VRAM play different parts.
Host RAM caches routed experts. When the cache cannot hold them all, kt-kernel reads the remaining experts from disk as needed.
VRAM has to hold the dense layers and the part of the KV pool the attention scans in full.
The rest of the GPU memory is working room, and each use of it shrinks when there is less.

## RAM

- We recommend 512 GB of host RAM.
- One two-GPU run of `tools/qualify.sh` peaked at 333 GiB of host RAM.
- That run used the 1-byte E8M0 scale arenas and the 2/4-bit packed scale DMA.
- The prebuilt archive of tag `2026-11-14-1514`, which has neither, peaked at 385 GiB in a separate run.
- Most of it is the MXFP4 CPU experts on 2 MB pages.
- The prefix cache's copy in host memory adds about 5 GiB a GPU.
- Yuzuri makes one expert pool per NUMA node and uses every physical core.
- kt-kernel's MXFP4 kernels need AVX2.

### With 256 GB

- One socket of the test machine (32 cores, 251 GiB) with one GPU runs the model.
- The launch is `numactl -N 0 -m 0 env CUDA_VISIBLE_DEVICES=0 MODEL=<checkpoint dir> ./serve.sh`.
- Yuzuri then keeps as many experts in an expert cache as the node's free memory holds.
- The other experts are read from the checkpoint on the drive when the routing picks them.
- The [one-socket run](../reports/2026-12-05-one-socket.md) reached 24.5 tok/s on Japanese prose and took 32.8 s for 35K prefill.
- With [both sockets and the same GPU count](../reports/2026-12-05-one-gpu.md), decode reached 41.1 tok/s and 35K prefill took 23.3 s.
- A machine with one socket and 256 GB has not been run with this repository.

## GPU

- One or two cards of 16 GB, SM120 (RTX 50).
- `CUDA_VISIBLE_DEVICES` picks the GPUs, and each one is a tensor-parallel rank.
- By default, the KV pool covers the whole 1,048,576-token context.
- On two cards the whole pool is on the GPUs.
- On one card the compressed KV that does not fit (0.70 GiB at 1M tokens) lives in host memory ([kv-cache.md](kv-cache.md#the-kv-pool-past-the-gpu)).
- The prefill chunk is sized to the memory that is left, so a card with less room runs smaller chunks and a slower prefill.
- In decode, extra hot experts go into the KV pool's free pages and the driver's idle memory, as many as fit.
- The cards therefore show nearly full whatever room is left.
- The KV pool is never made smaller to gain speed: the lends take only its free pages.
- If the server runs out of memory at launch, a shorter context (`SGLANG_CONTEXT_LENGTH`) makes the pool smaller.
- SM89 (Ada, RTX 40) is selected by `03-sm89-attention` but has not been run with this repository ([sm89.md](sm89.md)).
- GPUs older than SM89 are refused by `serve.sh` before the model loads.

## Disk

- The checkpoint alone requires 476 GiB (about 511 GB) on NVMe.
- `.venv` is 8.6 GB and the upstream clones about 1 GB.
- Leave extra space for build artifacts, toolkit wheels and runtime caches.
- The engram rows are read from the drive during inference, so random read throughput can affect prefill ([README](../README.md#prefill-and-the-drive)).

On the WD Blue SN5100, one random 35K prompt required about 1.86 million reads.
With the drive 99% full and never trimmed, the engram shard sustained 100,000–110,000 reads/s.
Two-GPU prefill took 22 s in that test.
The faster runs followed both a cleanup and `fstrim`, so the individual effects of those changes are unknown.

## Software

- Linux, bash 4.4 or newer, git, gcc/g++.
- `uv`, or Python 3.12.
- The libnuma and hwloc headers (Debian/Ubuntu: `libnuma-dev libhwloc-dev`) for the kt-kernel build.
- A CUDA 13 toolkit for the kt-kernel build.
- With a prebuilt archive (`PREBUILT=`, [setup.md](setup.md#prebuilt-pieces)) the kt-kernel build is skipped, and gcc/g++, `libnuma1` and `libgomp1` are enough.
- `setup.sh` checks `CUDA_HOME` for CUDA 13 before selecting a source build or prebuilt archive.
- On glibc 2.42 or later, the CUDA headers must also declare `rsqrt` compatibly. See [the compatibility check](../lib/cuda-home.sh).
- Without a usable toolkit, `setup.sh` downloads NVIDIA's toolkit wheels (CUDA 13.2, pinned in `lib/cuda-wheels.txt`, 1.3 GB) into `build/`.
- Set `CUDA_WHEELS=0` to prevent the download. Setup then stops if the system toolkit fails the checks.
- The Python packages are pinned in `requirements.txt`.

The [December 5 reports](../README.md#results) used the following versions.

| piece | version |
|---|---|
| OS | Ubuntu 26.04.1, kernel 7.0.0 |
| NVIDIA driver | 615.71.09 |
| Python | 3.12.14 |
| torch | 2.14.1 + cu130 |
| FlashInfer | 0.7.5.post1 |
| CUDA toolkit | 13.1 |

## Host settings

These optional settings affect the entire host and require root privileges. None of them is required to start the server, and a GGUF pack needs none of them. For the MXFP4 checkpoint, review them against your host's memory configuration before applying them:

- `echo advise > /sys/kernel/mm/transparent_hugepage/shmem_enabled`.
  The expert arenas want 2 MB pages.
  On 4 KB pages, pinning them can take most of an hour at launch.
- `vm.min_free_kbytes = 8388608`.
  Without it, the CUDA JIT can hit a node-local OOM while the experts fill the nodes.
- Swap off.
  With swap on, pressure on one NUMA node can push the server's memory to swap while the other node still has room.

## In a container

Apply any host settings above on the host. When running in Docker with the NVIDIA Container Toolkit (for example on an Ubuntu 24.04 or 26.04 base image):

```bash
docker run --gpus all --network host --shm-size 32g --ulimit memlock=-1 --cap-add SYS_NICE ...
```

- `--cap-add SYS_NICE` is required: Docker's default seccomp profile refuses NUMA memory-policy calls such as `set_mempolicy` without it.
- `--shm-size 32g` and `--ulimit memlock=-1` give the shared-memory expert arenas and pinned host buffers room to map.
- With a [prebuilt archive](setup.md#prebuilt-pieces), the image only needs `git`, `curl`, `ca-certificates`, `gcc`/`g++`, `libnuma1`, `libgomp1`, and `uv` (or Python 3.12).
