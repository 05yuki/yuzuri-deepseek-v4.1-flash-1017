# PCIe Hybrid CPU+GPU MoE Decode (`KT_PCIE_HYBRID`)

**Why this exists (Bottleneck):** During single-GPU GGUF decode (`IQ2_XXS` / `IQ3_S`), the GPU finishes its hot experts quickly and sits idle waiting on `cuStreamWaitValue32` while the CPU dequantizes and executes the remaining 6–8 routed experts serially. `KT_PCIE_HYBRID` eliminates that idle wait by offloading a dynamic subset (`g`) of CPU-routed experts over PCIe to the GPU in parallel with CPU MoE execution (`patches/kt-pcie-hybrid.patch` on `kt-kernel`, paired with Yuzuri's `kt_gguf_moe_multi.cu` and `kt_gguf_hot.py`).

![PCIe Hybrid CPU+GPU Parallel Decode](media/pcie-hybrid.webp)

## Contracts

### 1. Default ON with Independent Opt-In Pinning

- `KT_PCIE_HYBRID` defaults to **ON** (`os.environ.get("KT_PCIE_HYBRID", "1") != "0"`) for single-GPU GGUF launches (`world == 1`) via the 16 MiB staging path. Setting `KT_PCIE_HYBRID=0` or `--without pcie-hybrid` disables it with zero side effects (no worker thread, no host pinning, no CUDA staging or warmup, no Triton hook).
- `KT_PCIE_PIN=1` (opt-in, default OFF, gated on `KT_PCIE_HYBRID != 0`) pins non-repacked RAM-resident expert arenas once at load time for zero-copy Direct DMA.
- `KT_PCIE_CACHE_PIN=1` (independent opt-in, default OFF, gated on `KT_PCIE_HYBRID != 0`) allocates a contiguous pinned arena for the partial-RAM expert cache (`KT_GGUF_EXPERT_CACHE_GIB`; optional cap via `KT_PCIE_CACHE_PIN_GIB`). Because pinning locks host RAM up front and consumes GPU page-table VRAM (~2 MiB per GiB pinned), it remains strictly opt-in.

### 2. Callback ABI and Return Codes (`rc = 0, -1 .. -6`)

The C++ worker invokes `kt_pcie_hybrid_run(...)` on a single serialized background thread. Passing `n_experts == 0` performs a non-blocking completion poll of any prior in-flight job.

| `rc` | Meaning | Worker / Lease Action |
|---:|---|---|
| `0` | Normal completion (or poll confirmed GPU idle) | Accumulate GPU output; release DMA pin lease immediately. |
| `-1` | Pre-DMA validation failure (buffer not ready / size exceeds cap) | Exact CPU fallback; release current job's unused DMA lease immediately. |
| `-2` | Mid-loop unsupported quant type / dispatch failure | Exact CPU fallback; retain DMA lease in `inflight_lease_` until `done_ev` completes. |
| `-3` | Unspecified CUDA error | Exact CPU fallback; retain DMA lease permanently and transition to `FATAL`. |
| `-4` | Spin timeout waiting for `done_ev` / staging slot | Exact CPU fallback; retain DMA lease in `inflight_lease_` and keep `st.in_flight = true`. |
| `-5` | Prior GPU job still in flight (`cudaErrorNotReady`) | Exact CPU fallback; keep prior `inflight_lease_`, release new job's unused lease immediately (non-fatal). |
| `-6` | Fatal CUDA API error (`cudaEventQuery`, `cudaEventRecord`, `cudaStreamWaitEvent`, `cudaMemcpyAsync`) | Exact CPU fallback; never clear `st.in_flight`, retain DMA lease permanently, and transition to `FATAL`. |

### 3. DMA Reference Ownership and Eviction Safety

- For cache-backed experts (`kt_cache_on_ == true`), `kt_gguf_cache_peek_for_dma()` acquires an independent reference (`Entry::pins++`) separate from the forward's own `acquire()`/`release()` reference.
- Transient entries (allocated when the cache is full and freed unconditionally at forward end) are not in `KtExpertCache::map` and are excluded from DMA.
- `evict_for()` skips any entry with `pins > 0`, so eviction cannot overwrite a slot while DMA is in flight, even if a forward times out (`-4`), falls back to CPU, and calls `release()`.
- Pin acquisition and release totals (`pin_acq`, `pin_rel`, `pin_out`) are exposed via `kt_kernel_ext.pcie_hybrid_stats(drain_first=True)`.

### 4. Lifecycle State Machine (`ACTIVE <-> PAUSED -> FATAL`)

```text
PAUSED <---> ACTIVE
                |
                v
              FATAL  (re-registration permanently forbidden)
```

- `pause_pcie_hybrid()` transitions `ACTIVE -> PAUSED`, clears the active callback pointer, and drains the worker before Triton `cuModuleLoadData()` calls.
- `register_pcie_hybrid()` transitions `PAUSED -> ACTIVE`, but is a no-op returning `false` once `FATAL` is entered. Neither Triton guard cleanup nor subsequent registrations can re-enable Hybrid after a fatal CUDA error.

### 5. Split Selection Modes (`g = 0`, Fixed Split, Dynamic Split)

- `KT_PCIE_FIXED_SPLIT=0`: keeps Hybrid registered (`g = 0`) without offloading any expert.
- `KT_PCIE_FIXED_SPLIT=<k>` (`k >= 1`): forces up to `min(k, n_elig)` experts onto GPU.
- `KT_PCIE_FIXED_SPLIT` unset (default when `KT_PCIE_HYBRID=1`): uses `KtPcieDynBandit`, an online two-level hierarchical join-time minimizer keyed by `(is_pinned, K, N, M, n_pending_miss, n_elig)` (coarse shared sibling prior) and `(gate_type, up_type, down_type)` (fine per-quant correction). It measures `g = 0` first, uses effective mean and variance over all completions (normal + fallback/timeout), prunes higher `g` when `g - 1` is slower than `g = 0`, adopts `g > 0` only when improvement exceeds `1.5 * SE`, and periodically re-evaluates neighbor splits.

### 6. Fallback and Non-Eligible Experts

- Only `top_level && qlen == 1` decode calls enter the Hybrid path.
- Repacked experts (`kt_local_rep_ != 0` or `kt_rep_[eid] != 0`), pending NVMe misses (`kt_left_[eid]->load(acquire) != 0`), and transient cache entries remain on the standard CPU decode path.
- Any non-zero `rc` executes the peeled experts on CPU with identical weights and SwiGLU clamp (`swiglu_limit`), never dropping an expert.
