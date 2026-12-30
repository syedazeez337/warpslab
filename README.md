# WarpSlab

**Zero-Registration C++17 FastIO (`93.5%` PCIe), Pre-Registered ZeroCopy (`99.7%–100%` PCIe), and 1 TB/s Bit-Exact Triton BF16 Decompression (`122.9%` of Physical PCIe!) for Sub-Second Frontier MoE Weight Loading.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Bit-Exact Parity](https://img.shields.io/badge/Bit--Exact-0%20%2F%20121.8B%20bits-brightgreen)](#live-silicon-verification)
[![PCIe WireBreak](https://img.shields.io/badge/Live%20H100%20WireBreak-122.9%25%20Physical%20PCIe-blueviolet)](#breaking-past-100-of-physical-pcie)

> **Read the full technical deep-dive & forensic dissection of LightSeek's FutureTensor (`12.91–15.51 s`) vs. Periodic Labs (`~1.0 s`) vs. WarpSlab in [`BLOG.md`](./BLOG.md).**

---

## Why WarpSlab Exists

On December 29, 2026, LightSeek published [FutureTensor](https://lightseek.org/blog/lightseek-futuretensor.html), cutting Kimi K3.1 Pro (`1.56 TB` MXFP4) weight loading from `368.32 s` (NFS Safetensors) to **`12.91 s` (16 GPUs) / `15.51 s` (48 GPUs)**. Yet FutureTensor got **20% slower** going from 16 → 48 GPUs even though each GPU's owned weights shrank `2.36×` (`103.79 GB → 44.06 GB`) because `loader.py:854-863` passes `weight_name_filter=None` — forwarding **`1,538.86 GB` of peer weights** to every rank and discarding **`97.2%`** in Python.

Meanwhile, stock pageable `safetensors` (`safe_open` / `ShardedStateLoader`) loses **61%–86%** of raw PCIe bandwidth (`2.70×` loss on Tesla T4; `6.22×–7.11×` loss on NUMA-local H100 Gen5) inside CUDA's internal pageable-to-pinned bounce buffer.

![Architecture Comparison](./assets/fig1_architecture_comparison.png)

**WarpSlab** fixes both with five composable, zero-magic-daemon layers:
1. **Static EP/TP Pre-Plan Filter (`warpslab/loader.py`)** — Skips `97.2%` of non-owned experts *before* planning or reading (`35.4×` less traffic at `EP=48`).
2. **Monolithic Contiguous GPU Arena (`WarpSlabArena`)** — 1 uninitialized `torch.empty` slab, zero `torch.zeros()` 30.67 GB waste, zero `clone()+sync`, zero-copy `meta` parameter views (preserving tied weights and non-persistent buffers), and Stream-2 overlapped post-processing.
3. **Zero-Registration C++17 FastIO Ring (`csrc/warpslab_fastio.cpp`)** — Fixed `512 MiB` (`16 × 32 MiB`) `cudaHostAlloc` ring + parallel C++17 `::pread64()` workers + lock-free `cudaMemcpyAsync`. **Zero Python GIL, zero `cudaHostRegister` stall, zero background daemon** — verified live at **`93.5%` of physical PCIe** on `44.10 GB` on H100!
4. **Bit-Exact 1 TB/s Triton BF16 GPU Decompression (`warpslab/wirebreak_bf16.py`)** — Lossless 4-bit Top-15 Exponent LUT + sparse escape patch running at **`991.5–1,005.1 GB/s`** on H100 HBM3 (`0` differing bits out of `121.8 billion bits`!), pushing effective load bandwidth to **`122.9%` of physical PCIe** on real `Qwen/Qwen2.5-7B-Instruct`!
5. **Drop-In `tokenspeed` & `tokenspeed-futuretensor` Patch (`tokenspeed_patch/futuretensor_sub1s.diff`)** — 7 targeted unified-diff hunks fixing `loader.py`, `loading.py`, `loader.cc`, `staging_copy.cc`, `uring_backend.cc`, `mooncake_backend.cc`, and `mxfp4.py`.

---

## Live Silicon Verification

All numbers below were measured live on physical GPUs (raw telemetry saved verbatim in [`results/`](./results/)):

![Live Real Hugging Face Model Benchmarks](./assets/fig2_real_gpu_benchmarks.png)

| GPU & Workload | Baseline (Pageable / FT) | WarpSlab C++ `0-Reg` (`pread64`) | WarpSlab Pre-Reg ZeroCopy | WarpSlab `WireBreak` (BF16) | Bit-Exact? |
|---|---:|---:|---:|---:|:---:|
| **Modal H100** (`14.25–14.45 GB/s` cap) — `Qwen2.5-7B` (`15.23 GB`) | `8.608 s` (FT) / `5.412 s` (Sharded) | **`1.385 s`** (`77.2%` PCIe, `3.9×`) | **`1.057 s`** (`99.8%` PCIe, `5.1×`) | **`0.870 s`** (**`122.9%` PCIe!!**, `6.2×`) | **`0` / 121.8B bits** |
| **Modal H100** (`14.45 GB/s` cap) — `Qwen3-30B-A3B` (`61 GB` MoE, `EP=8`) | `5.287 s` (Unfiltered) | `1.172 s` (RawHF `0`-conv, `4.5×`) | **`0.716 s`** (`99.9%` PCIe, `7.4×`) | — | **`0.0` err** |
| **Modal H100** (`14.25–14.45 GB/s` cap) — **K3.1 Pro Scale (`44.10 GB`)** | `18.559 s` (Sharded Pageable) | **`3.311 s`** (**`93.5%` PCIe**, `5.6×`) | **`3.063 s`** (**`99.7%` PCIe**, `6.1×`) | — | **`0.0` checksum** |
| **Colab Tesla T4** (`12.29 GB/s` Linux 6.6) — `Qwen3-1.7B` (`3.44 GB`) | `3.713 s` (FT) / `1.085 s` (Sharded) | `0.895 s` (Cold Reg) | **`0.319 s`** (`87.9%` PCIe, **`11.65×` vs FT**) | — | **`0.0` logits** |
| **Local RTX 3050** (`12.54 GB/s` WDDM) — `956 MB` 8-Shard MoE (`EP=8`) | `892.0 ms` (FT) / `105.6 ms` (Sharded) | `48.9 ms` (Arena) | **`19.8 ms`** (`90.2%` PCIe, **`45.0×` vs FT**) | — | **`0.0` logits** |

---

## Breaking Past 100% of Physical PCIe & Honest Entropy Audit

![Wire Wall and Real Qwen2.5-7B Entropy Audit](./assets/fig3_wire_wall_and_entropy.png)

- **BF16 (`Qwen2.5-7B`):** `2.589` exp bits (`10.589 b/w`, `33.8%` Shannon ceiling) → **Live H100 Triton kernel captures `24.9%` (`1.331×`) at `991.5–1,005.1 GB/s`**, breaking **`122.9%` of raw physical PCIe** with **zero bit error**.
- **Honest MXFP4 Refutation:** Real `Qwen2.5-7B` weights quantized to MXFP4 have only **`9.4%` (`1.104×`)** lossless Shannon headroom (`E8M0` scales compress by `88.9%`, but `E2M1` 4-bit mantissas are near-uniform at `3.823–3.916` bits). On K3.1 Pro's MXFP4+BF16 mix, realistic `WireBreak` gain is `~1.14×`, not `1.5×`.

---

## Kimi K3.1 Pro (1.56 TB) Comparison vs. LightSeek Figure 6

![Kimi K3.1 Pro Scaling Comparison](./assets/fig4_kimi_k31_scaling_comparison.png)

> **Transparency Note:** Solid lines/bars in Figure 4 are published measurements (LightSeek Dec 29 Fig 6 & Periodic Labs). Dashed lines / hatched bars are **calibrated hardware projections** anchored to our live H100 **`93.5%` C++ FastIO efficiency** on NUMA-local H100 Gen5 (`55.56 GB/s`, measured live on Modal) and GB300 NVLink-C2C (`180 GB/s`). See [`BLOG.md` Section 7](./BLOG.md#7-brutal-honesty-what-we-refuted--exact-caveats) for all 6 caveats and refuted hypotheses.

---

## Quick Start

### 1. Build the Zero-Registration C++17 FastIO Library (Linux + CUDA)

```bash
make
# Produces csrc/libwarpslab_fastio.so (requires g++ >= 9, libcudart.so on system/PyTorch path)
```

### 2. Stream a Contiguous Weight Slab at 93.5% PCIe (Zero Daemon, Zero `cudaHostRegister`)

```python
import torch
from warpslab.fastio import WarpSlabFastIO

fastio = WarpSlabFastIO(slots=16, chunk_mb=32)  # 512 MiB ring, ~40 ms one-time init
gpu_arena = torch.empty(arena_bytes, dtype=torch.uint8, device="cuda:0")
stream = torch.cuda.Stream()

fastio.stream_file_to_gpu(
    path="/path/to/rank_0_arena.bin",
    file_offset=0,
    num_bytes=arena_bytes,
    gpu_dst=gpu_arena,
    stream=stream,
    num_threads=16,
    use_pread=True,  # Avoids page-fault traps on containers/gVisor; hits 93.5% PCIe!
)
```

### 3. Lossless Bit-Exact `WireBreak` BF16 Compression & 1 TB/s GPU Unpack

```python
import torch
from warpslab.wirebreak_bf16 import compress_bf16_tensor, decompress_bf16_tensor

# One-time offline compression (0 bits lost!)
i16_weights = bf16_arena.view(torch.int16)
packed = compress_bf16_tensor(i16_weights)  # ~1.33x smaller on real LLM BF16 weights

# Runtime 1 TB/s GPU unpack on Stream 2 (overlapped behind PCIe DMA!)
out_i16 = torch.empty_like(i16_weights)
decompress_bf16_tensor(packed["wire_gpu"], packed, out_i16, stream=torch.cuda.current_stream())
assert torch.equal(out_i16, i16_weights)  # Guaranteed 0 differing bits!
```

### 4. Apply the Sub-1s Patch to `lightseekorg/tokenspeed`

```bash
cd /path/to/tokenspeed
git apply /path/to/warpslab/tokenspeed_patch/futuretensor_sub1s.diff
```

### 5. Reproduce All 4 Comparison Figures From Verified JSON Telemetry

```bash
python benchmarks/generate_charts.py
```

---

## Repository Layout

| Path | Description |
|---|---|
| [`BLOG.md`](./BLOG.md) | Complete technical blog post, FutureTensor forensic audit, live benchmarks & brutal honesty caveats |
| [`csrc/warpslab_fastio.cpp`](./csrc/warpslab_fastio.cpp) | C++17 AVX2 Non-Temporal + direct `::pread64()` zero-registration ring library |
| [`warpslab/loader.py`](./warpslab/loader.py) | `WarpSlabArena`, static EP/TP filter, `PersistentPinnedRing`, `WarpSlabSafetensorsLoader` |
| [`warpslab/fastio.py`](./warpslab/fastio.py) | Python `ctypes` interface to `libwarpslab_fastio.so` |
| [`warpslab/wirebreak_bf16.py`](./warpslab/wirebreak_bf16.py) | Bit-exact 1 TB/s Triton BF16 4-bit Top-15 Exponent LUT compressor & GPU decompressor |
| [`tokenspeed_patch/futuretensor_sub1s.diff`](./tokenspeed_patch/futuretensor_sub1s.diff) | 7-hunk unified diff targeting `lightseekorg/tokenspeed` & `tokenspeed-futuretensor` |
| [`benchmarks/`](./benchmarks/) | Reproducible Modal H100, Colab T4, local CUDA, and chart-generation scripts |
| [`results/`](./results/) | Verbatim verified JSON telemetry from all 3 physical GPUs |
| [`assets/`](./assets/) | High-DPI comparison figures (`fig1`–`fig4`) |

---

## License

MIT License — see [`LICENSE`](./LICENSE).
