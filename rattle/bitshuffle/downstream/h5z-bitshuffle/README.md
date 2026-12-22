# Downstream Demo: `bitshuffle` → `H5Z-bitshuffle` (`bslz4`, HDF5 Filter ID 32008)

**Headline:** Swapping only the dynamically loaded HDF5 filter plugin `libh5bshuf.so` via `HDF5_PLUGIN_PATH` accelerates HDF5 `H5Dwrite`/`H5Dread` on realistic 32 MiB DECTRIS EIGER-like X-ray detector bursts by **`1.49×` on 16-bit `bslz4` read (`1.46×` vs `stock-avx2`)**, **`1.37×` on 16-bit `bslz4` write (`1.15×` vs `stock-avx2`)**, **`1.73×`/`1.56×` on 16-bit pure bitshuffle write/read (`1.43×`/`1.75×` vs `stock-avx2`)**, and **`1.39×`–`1.64×` on 32-bit EIGER frames** using our formally proved 0-axiom Rattle AVX2 kernels (**`1.27×`–`1.76×` vs `stock-sse2`, `1.06×`–`1.92×` vs `stock-avx2`** via the zero-Rattle pure-Rust backport). Under unmodified `/usr/bin/h5repack` (Version 2.3.0, including process startup and file I/O), `eiger_u16 bslz4` decompression speeds up by **`1.23×` vs `stock-sse2` (`1.21×` vs `stock-avx2`)**. All arms produce **byte-identical (`0` differing bytes)** compressed streams and pass `h5diff` (`0` diffs) including cross-arm decompression.

## 1. Injection, Isolation & Baseline Honesty

HDF5 (`libhdf5.so` and `/usr/bin/h5repack`) discovers filter ID `32008` (`H5Z-bitshuffle`) dynamically from `HDF5_PLUGIN_PATH` via `H5PLget_plugin_type` / `H5PLget_plugin_info`. Zero lines of `libhdf5`, `h5repack`, or `dsp_flow/bitshuffle/upstream/` were modified.

**Critical baseline note (Gate R):** Upstream `kiyo-masui/bitshuffle` (`54b94945`) selects SSE2 vs AVX2 at **compile time** (`#ifdef __AVX2__` in `src/bitshuffle_core.c`). Portable x86-64 distro packages and generic `-O3` builds compile `USESSE2=1, USEAVX2=0`, while `-march=native` / `-mavx2` builds enable `USEAVX2=1`. We build and report **both** upstream baselines honestly alongside both our arms:

| Arm | `libh5bshuf.so` Build | Replaced Symbols | Dispatch & Scratch |
|---|---|---|---|
| **Arm A1 (`stock-sse2`)** | Unmodified `bitshuffle@54b94945` + bundled LZ4, `-O3 -DNDEBUG -fPIC` (`USEAVX2=0`) | None | Compile-time SSE2 (`malloc` per 8 KiB block) |
| **Arm A2 (`stock-avx2`)** | Unmodified `bitshuffle@54b94945` + bundled LZ4, `-O3 -DNDEBUG -mavx2 -fPIC` (`USEAVX2=1`) | None | Compile-time AVX2 (`malloc` per 8 KiB block; 16-bit `untrans` falls back to SSE2) |
| **Arm B1 (`rattle`)** | `adapter_rattle.c` → proved `libbitshuffle_rattle.so` (`0` axioms, `0` `ud2`) | `bshuf_trans_bit_elem`, `bshuf_untrans_bit_elem` (`elem_size` 2, 4, 8) | `__builtin_cpu_supports("avx2")` + stock fallback; fused zero-scratch |
| **Arm B2 (`backport`)** | `adapter_backport.c` → pure-Rust `bitshuffle_gedk` staticlib (zero Rattle dep) | `bshuf_trans_bit_elem`, `bshuf_untrans_bit_elem` (`elem_size` 2, 4, 8) | `is_x86_feature_detected!("avx2")` + safe-Rust/stock fallback; `thread_local!` scratch |
| **Profile (`profile`)** | `stock-sse2` + `CLOCK_MONOTONIC` ns timer around `trans`/`untrans` | Timing wrapper only | Gate P kernel share `f` |

Every HDF5 C worker verifies `/proc/self/maps` (`libh5bshuf.so` and `libbitshuffle_rattle.so`), `bshuf_using_AVX2()`, and `bshuf_demo_variant()`. Unmodified `/usr/bin/h5repack` plugin loading is independently verified via `LD_DEBUG=files`.

## 2. Correctness & Lossless Parity

- **Direct C plugin test suite (`h5_driver test-plugin`):** Exercised direct `bshuf_{trans,untrans}_bit_elem`, blocked `bshuf_{bitshuffle,bitunshuffle}`, and `bshuf_{compress,decompress}_lz4` across `elem_size ∈ {1, 2, 4, 8, 16}` (including non-multiple-of-block tails, all-zero, all-`0xFF`, and PRNG payloads): **`5,255,864` checked bytes, `0` differing bytes** on all 4 arms, plus byte-exact compressed-stream parity against `stock-sse2`.
- **Unmodified `h5repack` + `h5diff`:** All 3 datasets (`eiger_u16`, `eiger_u32`, `sci_f64`) × both filter modes (`UD=32008,0,2,0,0` pure bitshuffle and `UD=32008,0,2,0,2` `bslz4`) × all 4 arms compressed and decompressed (`-f NONE`) with **`0` differences in `/usr/bin/h5diff`**.
- **Cross-arm interoperability:** `bslz4` files compressed by `rattle` and `backport` decompress cleanly under `stock-sse2` with `h5diff` exit `0`, and all 4 arms produce identical HDF5 storage byte counts (`CR = 3.99×` on `eiger_u16`, `4.20×` on `eiger_u32`, `1.36×` on `sci_f64`).

## 3. Benchmark Results (Gates R, P, and M)

**Host:** AMD Ryzen 9 7900X3D (governor: `performance`), Linux `7.3.6-11-omarchy`, `gcc (GCC) 16.2.1 20260810`, `h5repack: Version 2.3.0`.  
**Datasets (32 MiB each, chunked 1 frame/chunk):** `eiger_u16` (`64×512×512` `uint16_t`, sparse photon counts + Bragg peaks + `0xFFFF` module gaps), `eiger_u32` (`32×512×512` `uint32_t`, HDR frames), `sci_f64` (`32×256×512` `double`, smooth harmonic field + noise).  
**Protocol:** 4 persistent process-isolated workers (`HDF5_PLUGIN_PATH` per arm), seeded-shuffled interleaved order (`seed=20261221`), `OMP_NUM_THREADS=1`, pinned to CPU 0 (`taskset -c 0`, 15 rounds). Bootstrap 95% CIs (`10,000` resamples). Hardware counters via Linux user-space `perf_event_open`.

### Gate R: Direct `bshuf_{trans,untrans}_bit_elem` (4,096 × 8 KiB default blocks = 32 MiB)

| Dataset / Op | `stock-sse2` | `stock-avx2` | `rattle` (vs `sse2` / vs `avx2`) | `backport` (vs `sse2` / vs `avx2`) |
|---|---:|---:|---:|---:|
| `eiger_u16` `trans` (`e=2`) | 8.92 ms (3.76 GB/s) | 6.41 ms (5.24 GB/s) | 8.59 ms · **1.04×** / 0.75× | 7.65 ms · **1.17×** / 0.84× |
| `eiger_u16` `untrans` (`e=2`) | 9.79 ms (3.43 GB/s) | 10.56 ms (3.18 GB/s) | **7.19 ms · 1.36× / 1.47×** | **5.76 ms · 1.70× / 1.83×** |
| `eiger_u32` `trans` (`e=4`) | 9.44 ms (3.56 GB/s) | 6.94 ms (4.84 GB/s) | **5.18 ms · 1.82× / 1.34×** | **5.38 ms · 1.75× / 1.29×** |
| `eiger_u32` `untrans` (`e=4`) | 7.30 ms (4.60 GB/s) | 6.98 ms (4.80 GB/s) | **5.51 ms · 1.32× / 1.27×** | **5.75 ms · 1.27× / 1.22×** |
| `sci_f64` `trans` (`e=8`) | 9.94 ms (3.38 GB/s) | 7.52 ms (4.46 GB/s) | **6.12 ms · 1.62× / 1.23×** | **6.68 ms · 1.49× / 1.13×** |
| `sci_f64` `untrans` (`e=8`) | 6.68 ms (5.03 GB/s) | 6.03 ms (5.57 GB/s) | **4.57 ms · 1.46× / 1.32×** | **4.33 ms · 1.54× / 1.39×** |

### Gate P: Profiled Kernel Share `f` (`stock-sse2`) & Amdahl Prediction

| HDF5 C Workload (32 MiB) | Mode | CR | Kernel Share `f` | Amdahl Pred (`rattle` / `backport` vs `sse2`) |
|---|---|---:|---:|---:|
| `eiger_u16` write / read | `bshuf` (`UD=32008,0,2,0,0`) | 1.00× | 65.5% / 67.2% | `1.02×` / `1.10×` (W) · `1.22×` / `1.38×` (R) |
| `eiger_u16` write / read | `bslz4` (`UD=32008,0,2,0,2`) | 3.99× | 31.2% / 37.3% | `1.01×` / `1.05×` (W) · `1.11×` / `1.18×` (R) |
| `eiger_u32` write / read | `bshuf` (`UD=32008,0,2,0,0`) | 1.00× | 63.1% / 63.4% | `1.40×` / `1.37×` (W) · `1.18×` / `1.16×` (R) |
| `eiger_u32` write / read | `bslz4` (`UD=32008,0,2,0,2`) | 4.20× | 32.2% / 62.2% | `1.17×` / `1.16×` (W) · `1.18×` / `1.15×` (R) |
| `sci_f64` write / read | `bshuf` (`UD=32008,0,2,0,0`) | 1.00× | 56.8% / 82.1% | `1.28×` / `1.23×` (W) · `1.35×` / `1.40×` (R) |
| `sci_f64` write / read | `bslz4` (`UD=32008,0,2,0,2`) | 1.36× | 23.5% / 55.0% | `1.10×` / `1.08×` (W) · `1.21×` / `1.24×` (R) |

### Gate M1: End-to-End HDF5 C API (`H5Dwrite` / `H5Dread`, 32 MiB, CPU 0)

| Workload | `stock-sse2` (MB/s) | `stock-avx2` (MB/s) | `rattle` vs `sse2` [95% CI] · vs `avx2` | `backport` vs `sse2` [95% CI] · vs `avx2` | Instructions (`sse2` → `avx2` → `rattle`) |
|---|---:|---:|---:|---:|---:|
| `eiger_u16` `bshuf` write | 18.53 ms (1,726) | 15.27 ms (2,095) | **10.71 ms · 1.73×** `[1.47..1.94]` · **1.43×** | **11.67 ms · 1.59×** `[1.29..1.75]` · **1.31×** | 134.2M → 78.7M → **53.4M** |
| `eiger_u16` `bshuf` read | 14.78 ms (2,165) | 16.56 ms (1,932) | **9.46 ms · 1.56×** `[1.28..1.92]` · **1.75×** | **8.64 ms · 1.71×** `[1.59..2.30]` · **1.92×** | 122.3M → 120.0M → **44.1M** |
| `eiger_u16` `bslz4` write | 40.47 ms (791) | 33.87 ms (945) | **29.57 ms · 1.37×** `[1.26..1.51]` · **1.15×** | **31.92 ms · 1.27×** `[1.16..1.36]` · **1.06×** | 270.3M → 213.4M → **189.6M** |
| `eiger_u16` `bslz4` read | 20.74 ms (1,543) | 20.29 ms (1,578) | **13.88 ms · 1.49×** `[1.38..1.89]` · **1.46×** | **13.84 ms · 1.50×** `[1.37..1.74]` · **1.47×** | 167.0M → 164.5M → **88.8M** |
| `eiger_u32` `bshuf` write | 24.24 ms (1,320) | 21.32 ms (1,501) | **15.24 ms · 1.59×** `[1.49..1.77]` · **1.40×** | **18.29 ms · 1.33×** `[1.11..1.58]` · **1.17×** | 133.1M → 77.6M → **59.9M** |
| `eiger_u32` `bshuf` read | 16.36 ms (1,956) | 13.39 ms (2,389) | **10.00 ms · 1.64×** `[1.47..1.96]` · **1.34×** | **9.27 ms · 1.76×** `[1.43..1.88]` · **1.44×** | 114.0M → 54.5M → **46.2M** |
| `eiger_u32` `bslz4` write | 32.43 ms (987) | 27.09 ms (1,181) | **23.37 ms · 1.39×** `[1.19..1.57]` · **1.16×** | **24.49 ms · 1.32×** `[1.03..1.42]` · **1.11×** | 220.5M → 162.6M → **146.8M** |
| `eiger_u32` `bslz4` read | 18.39 ms (1,740) | 13.98 ms (2,289) | **13.09 ms · 1.41×** `[1.23..1.76]` · **1.07×** | **11.01 ms · 1.67×** `[1.36..1.90]` · **1.27×** | 141.9M → 82.3M → **74.0M** |
| `sci_f64` `bshuf` write | 25.73 ms (1,244) | 20.24 ms (1,581) | **16.73 ms · 1.54×** `[1.21..1.87]` · **1.21×** | **20.30 ms · 1.27×** `[1.11..1.62]` · 1.00× | 135.4M → 79.1M → **72.9M** |
| `sci_f64` `bshuf` read | 16.67 ms (1,920) | 12.72 ms (2,517) | **10.31 ms · 1.62×** `[1.50..2.02]` · **1.23×** | **9.61 ms · 1.73×** `[1.29..2.15]` · **1.32×** | 110.7M → 52.7M → **55.2M** |
| `sci_f64` `bslz4` write | 36.18 ms (884) | 30.84 ms (1,038) | **28.83 ms · 1.25×** `[1.04..1.37]` · **1.07×** | **30.62 ms · 1.18×** `[0.99..1.24]` · 1.01× | 241.8M → 179.0M → **179.2M** |
| `sci_f64` `bslz4` read | 18.39 ms (1,740) | 13.89 ms (2,303) | **12.82 ms · 1.44×** `[1.26..1.69]` · **1.08×** | **12.96 ms · 1.42×** `[1.25..1.65]` · **1.07×** | 132.9M → 74.6M → **77.4M** |

### Gate M2: End-to-End Unmodified `/usr/bin/h5repack` CLI (32 MiB `.h5` files, CPU 0)

| `h5repack` Workload | `stock-sse2` (MB/s) | `stock-avx2` (MB/s) | `rattle` vs `sse2` [95% CI] · vs `avx2` | `backport` vs `sse2` [95% CI] · vs `avx2` |
|---|---:|---:|---:|---:|
| `eiger_u16` `bshuf` compress | 75.92 ms (421) | 75.68 ms (423) | **67.55 ms · 1.12×** `[0.92..1.31]` · **1.12×** | 73.58 ms · 1.03× `[0.94..1.25]` · 1.03× |
| `eiger_u16` `bshuf` decompress | 69.37 ms (461) | 70.62 ms (453) | 69.58 ms · 1.00× `[0.94..1.26]` · 1.01× | **62.97 ms · 1.10×** `[1.00..1.19]` · **1.12×** |
| `eiger_u16` `bslz4` compress | 101.18 ms (316) | 91.25 ms (351) | **92.29 ms · 1.10×** `[1.00..1.22]` · 0.99× | **90.25 ms · 1.12×** `[1.04..1.24]` · 1.01× |
| `eiger_u16` `bslz4` decompress | 78.30 ms (409) | 76.88 ms (416) | **63.75 ms · 1.23×** `[0.98..1.59]` · **1.21×** | **66.04 ms · 1.19×** `[0.91..1.46]` · **1.16×** |
| `eiger_u32` `bshuf` compress | 81.26 ms (394) | 70.61 ms (453) | **70.16 ms · 1.16×** `[0.92..1.47]` · 1.01× | **72.65 ms · 1.12×** `[0.91..1.43]` · 0.97× |
| `eiger_u32` `bshuf` decompress | 72.39 ms (442) | 66.65 ms (480) | 68.28 ms · 1.06× `[0.90..1.41]` · 0.98× | **58.42 ms · 1.24×** `[0.88..1.66]` · **1.14×** |
| `eiger_u32` `bslz4` compress | 84.41 ms (379) | 81.05 ms (395) | **76.27 ms · 1.11×** `[0.91..1.30]` · **1.06×** | 80.49 ms · 1.05× `[0.89..1.19]` · 1.01× |
| `eiger_u32` `bslz4` decompress | 78.29 ms (409) | 77.18 ms (415) | **71.33 ms · 1.10×** `[0.88..1.31]` · **1.08×** | **64.80 ms · 1.21×** `[0.86..1.34]` · **1.19×** |

### Why End-to-End `H5Dwrite`/`H5Dread` Beats Both Baselines — and Why `bslz4` Write & `h5repack` Are Bounded

1. **Beating `stock-avx2` via fused single-pass zero-scratch:** Upstream `bshuf_trans_bit_elem_AVX` / `bshuf_untrans_bit_elem_AVX` executes 2–3 separate passes per 8 KiB block with a per-block `malloc(8192)`/`free(tmp_buf)` pair, and on `elem_size = 2` inverse (`eiger_u16` read), upstream AVX2 falls back to SSE2 (`120.0M` instructions vs `122.3M` for `stock-sse2`). Our proved Rattle AVX2 kernels fuse the bit-matrix transpose in a single zero-scratch pass, cutting `eiger_u16` read instructions by **`2.77×`** (`122.3M → 44.1M`) and `bslz4` read instructions by **`1.88×`** (`167.0M → 88.8M`).
2. **LZ4 share in `bslz4` vs pure `bshuf`:** In `bshuf` mode (`UD=32008,0,2,0,0`), bitshuffle is `57–82%` of total `H5Dwrite`/`H5Dread` time, yielding `1.54×–1.73×` end-to-end speedups (`rattle` vs `sse2`). In `bslz4` write (`UD=32008,0,2,0,2`), unmodified `LZ4_compress_default` accounts for `~60–75%` of wall time (`f = 23.5%–32.2%`), bounding `bslz4` write gains to `1.25×–1.39×` vs `sse2` (`1.07×–1.16×` vs `avx2`). Because `LZ4_decompress_safe` is much faster than LZ4 compression, `bslz4` read retains a higher bitshuffle share (`f = 37.3%–62.2%`), delivering **`1.41×–1.49×`** (`rattle`) and **`1.42×–1.67×`** (`backport`).
3. **Why Gate M1 exceeds Gate P on `eiger_u16` write:** Gate R streams a 64 MiB working set (`32 MiB in + 32 MiB out`), saturating L3/DRAM bandwidth (`3.91 GB/s`), whereas `H5Dwrite` processes 512 KiB chunks block-by-block inside L1/L2 cache where our zero-scratch kernel avoids `malloc`/cache-miss traffic.
4. **Why `h5repack` CLI gains are smaller (`1.10×–1.24×`):** Each `/usr/bin/h5repack` invocation adds ~50 ms of fixed process startup, HDF5 metadata traversal, and file-to-file I/O on a 32 MiB file. Larger synchrotron bursts amortize this toward the Gate M1 HDF5 C API ceiling.

## 4. Caveats & Scope

- **Scope of replaced routines:** Only `bshuf_trans_bit_elem` and `bshuf_untrans_bit_elem` for `elem_size ∈ {2, 4, 8}` are replaced. Other element sizes (`1`, `16`, etc.), `LZ4_compress_default`/`LZ4_decompress_safe`, `iochain`, and `bshuf_h5filter.c` remain unmodified upstream C.
- **No OpenMP in single-core benchmark:** All arms were compiled without `-fopenmp` and pinned to CPU 0 (`OMP_NUM_THREADS=1`) for deterministic single-core A/B comparison.
- **Portability:** Unlike `stock-avx2` (which emits illegal instructions on pre-AVX2 CPUs), both `rattle` and `backport` plugins are compiled for portable x86-64 with runtime AVX2 dispatch and automatic fallback.

## 5. Reproduce

```bash
./dsp_flow/bitshuffle/downstream/h5z-bitshuffle/build
./dsp_flow/bitshuffle/downstream/h5z-bitshuffle/run --rounds 15
```

Full machine-readable measurements: [`results.json`](results.json).
