# What it needs

RAM and VRAM play different parts.
RAM holds every routed expert, so it has to be large enough.
VRAM has to hold the dense layers and the part of the KV pool the attention scans in full.
The rest of the GPU memory is working room, and each use of it shrinks when there is less.

## RAM

- A 512 GB class machine.
- The server uses 333 GiB at its peak on two GPUs, measured over one run of `tools/qualify.sh`.
- That is with the 1-byte E8M0 scale arenas and the 2/4-bit packed scale DMA.
- The prebuilt archive of tag `2026-11-14-1514`, which has neither, used 385 GiB in the same run.
- One card of 96 GB peaks higher: 354 to 357 GiB of 498 in the fork's own run, 364 to 374 over the deployment's runs ([the 12-01 report](../reports/2026-12-01-rtx-pro-6000.md)), since the experts the card lends are held in RAM as well.
- Most of it is the MXFP4 CPU experts on 2 MB pages.
- The prefix cache's copy in host memory adds about 5 GiB a GPU.
- Yuzuri makes one expert pool per NUMA node and uses every physical core.
- kt-kernel's MXFP4 kernels need AVX2.
- A CPU that has AMX as well would pick AMX on its own, and the launch then died at the load before `patches/kt-kernel-backend-by-launch.patch`, which falls to a class that carries it: only the patched AVX2 kernels carry the `expert_arena_infos()` the streamed prefill maps.
  `serve.sh` names `KT_MXFP4_BACKEND=avx2` anyway, and `=amx` asks for the other class by name, which this stack refuses at the load ([setup.md](setup.md#variables)).

### With 256 GB

- One socket of the test machine (32 cores, 251 GiB) with one GPU runs the model.
- The launch is `numactl -N 0 -m 0 env CUDA_VISIBLE_DEVICES=0 MODEL=<checkpoint dir> ./serve.sh`.
- Yuzuri then keeps as many experts in an expert cache as the node's free memory holds.
- The other experts are read from the checkpoint on the drive when the routing picks them.
- Decode is 23.0 tok/s and a 35,000-token prefill 35.4 s there, against 40.6 tok/s and 18.4 s with both sockets ([README](../README.md#results)).
- A machine with one socket and 256 GB has not been run with this repository.
- The single-socket case does not arise on this fork's own host: 32 cores and 498 GiB in one node hold every expert, so kt-kernel's expert cache never engages there.

## GPU

- One or more SM120 cards (RTX 50), from 16 GB to 96 GB.
  Two RTX 5070 Ti 16 GB cards and one RTX PRO 6000 Blackwell Workstation Edition 96 GB have been run with this repository.
- `CUDA_VISIBLE_DEVICES` picks the GPUs, and each one is a tensor-parallel rank.
- The KV pool always covers the whole 1,048,576-token context, at any card size.
- On one card of 96 GB the whole pool is on the card; on smaller cards, and on the two 16 GB cards of the test machine, the part the GPUs do not hold lives in host memory ([kv-cache.md](kv-cache.md#the-kv-pool-past-the-gpu)), which is why turning `host-kv` off there leaves the pool at 974,848 tokens ([features.md](features.md)).
- On one card of 16 GB that part is 0.70 GiB of compressed KV at 1M tokens.
- The prefill chunk is sized to the memory that is left, so a card with less room runs smaller chunks and a slower prefill.
- In decode, extra hot experts go into the KV pool's free pages and the driver's idle memory, as many as fit.
- The pool is sized by the context and not by the card, so the room a bigger card has over it is pages to lend: the 96 GB run holds 4,745 hot expert slots at the first lend, against 893 on two 16 GB cards.
- A pool that lends that much has to be planned against with more room than Yuzuri leaves by default, and one chunk of everything the planner allowed was a crash too large: `patches/yuzuri/01-prefill-plan-margin.patch` ([patches.md](patches.md)).
- The cards therefore show nearly full whatever room is left.
- The KV pool is never made smaller to gain speed: the lends take only its free pages.
- If the server runs out of memory at launch, a shorter context (`SGLANG_CONTEXT_LENGTH`) makes the pool smaller.
- SM89 (Ada, RTX 40) is selected by `03-sm89-attention` but has not been run with this repository ([sm89.md](sm89.md)).
- GPUs older than SM89 are refused by `serve.sh` before the model loads.

## Disk

- About 500 GB on NVMe.
- The checkpoint is 476 GiB (510 GB).
- `.venv` is 8.6 GB and the upstream clones about 1 GB.
- The load runs at the drive's speed.
- The engram rows are read from the drive during inference, so its random read rate limits the prefill ([README](../README.md#prefill-and-the-drive)).
- Keep free space on the drive and run `fstrim` on its mount.

## Software

- Linux, bash 4.4 or newer, git, gcc/g++.
- `uv`, or Python 3.12.
- The libnuma and hwloc headers and pkg-config (Debian/Ubuntu: `libnuma-dev libhwloc-dev pkgconf`) for the kt-kernel build; `tools/host-prep.sh` installs them with the host settings below.
- A CUDA 13 toolkit for the kt-kernel build.
- With a prebuilt archive (`PREBUILT=`, [setup.md](setup.md#prebuilt-pieces)) the kt-kernel build is skipped, and gcc/g++, `libnuma1` and `libgomp1` are enough.
- The kernels compiled at run time use the system toolkit when it is CUDA 13.x.
- With glibc 2.42 or later that toolkit must be 13.2 or newer: older headers declare `rsqrt` differently from glibc.
- Without a usable toolkit, `setup.sh` downloads NVIDIA's toolkit wheels (CUDA 13.2, pinned in `lib/cuda-wheels.txt`, 1.3 GB) into `build/`.
- Nothing outside the checkout changes, and `CUDA_WHEELS=0` forbids the download.
- The Python packages are pinned in `requirements.txt`.

The versions the results were measured with:

| piece | version |
|---|---|
| OS | Ubuntu 26.04.1, kernel 7.0.0 |
| NVIDIA driver | 615.71.09 |
| Python | 3.12.14 |
| torch | 2.14.1 + cu130 |
| FlashInfer | 0.7.4 |
| CUDA toolkit | 13.1 |

The 96 GB run was on the same OS and torch, with driver 595.91.07, the open kernel module, which Blackwell requires, and CUDA 13.4 userland.

## Host settings

None of the first three is needed to start; the fourth keeps a bad access from taking the machine down.
They are recommended, set as root and persistently.
`tools/host-prep.sh` sets the huge pages, the reserved memory and the UVM one, and installs the headers above; swap it leaves to the host.

- `echo advise > /sys/kernel/mm/transparent_hugepage/shmem_enabled`.
  The expert arenas want 2 MB pages.
  On 4 KB pages, pinning them can take most of an hour at launch.
- `vm.min_free_kbytes = 8388608`.
  Without it, the CUDA JIT can hit a node-local OOM while the experts fill the nodes.
- Swap off.
  With swap on, pressure on one NUMA node can push the server's memory to swap while the other node still has room.
  A host of one NUMA node has no other node to spill to, which is why the fork's own host runs with its 8 GiB of swap on; Yuzuri warns at launch and nothing was measured against `swapoff` there.
- `options nvidia_uvm uvm_disable_hmm=1`, in `/etc/modprobe.d/yuzuri-dsv41-nohmm.conf`, read when `nvidia_uvm` loads next.
  The open kernel module plus a kernel with `CONFIG_HMM_MIRROR` lets the GPU fault its way into host memory that was never registered with CUDA, and the driver's fault handler took the oops: on 2026-12-01 one prefill chunk of 120,832 rows wedged the card at 100 percent with a scheduler thread stuck in `munmap`, and only a reboot recovered.
  With HMM off the same access is a CUDA error, and nothing in this recipe wants HMM.
  `cat /sys/module/nvidia_uvm/parameters/uvm_disable_hmm` reads `Y` once it is set.
  That host ran live after the change, at 58 tok/s on streams of 120K to 133K tokens, with no loss seen in prefill; no `tools/bench.py` A/B was run against it.
