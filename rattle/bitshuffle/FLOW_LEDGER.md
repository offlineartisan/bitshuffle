# Rattle DSP Flow Ledger — `bitshuffle`

- **Upstream:** `kiyo-masui/bitshuffle` (commit `54b949450d3c8fbac57d7968d4a4c35861cc038a`), MIT
- **Target hardware:** `x86_64-linux`
- **Locked numerical contract:** **Regime A (`0` differing bytes)** for both forward bitshuffle and inverse bitunshuffle across `elem_size = 2, 4, 8`.

## Stage 1 — Oracle Freeze
- **Status:** `done` (delegated to [stage1+2: bitshuffle (Wave 4 #41)](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3A30267748-309f-447a-8def-b5b492c62f14))
- **Build:** `gcc -O2 -fno-fast-math -Iupstream/src -lm` (`sse2` path).
- **Fixtures:** 14 inputs + 28 goldens (`2,240,652` checked bytes across `elem_size = 2, 4, 8`, blocked + direct + tail lengths + IEEE-754 edge values), 44/44 SHA-256 verified.

## Stage 2 — GEDK Pure-Rust Port
- **Status:** `done` (delegated to [stage1+2: bitshuffle (Wave 4 #41)](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3A30267748-309f-447a-8def-b5b492c62f14))
- **Parity:** `5/5` tests passed (`0` warnings, `cargo fmt --check` pass), **`0` differing bytes** across all `14` cases (`2,240,652` bytes).
- **Snapshot:** `gedk_app/orig_snapshot/dsp.rs` (`cmp -s` verified).
- **Pinned baseline (`taskset -c 0`, 15 rounds):** `bitshuffle_e2_65536 = 449.94 us`, `bitunshuffle_e2_65536 = 417.89 us`, `bitshuffle_e4_65536 = 734.78 us`, `bitunshuffle_e4_65536 = 888.97 us`, `bitshuffle_e8_65536 = 1972.63 us`, `bitunshuffle_e8_65536 = 2014.08 us`, `end_to_end = 6893.83 us`.

## Stage 3 — Proved Rattle Baseline
- **Status:** `done` (delegated to [rattle-dsp-flow: bitshuffle (Stages 3-6, Wave 4 #41)](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3Ab1d3e783-ab79-40c8-9137-e89bc7af03ce))
- **Crates (`3` total, `#![total]`, `proved = True`, `0` axioms / `0` unproved):**
  - `//bitshuffle/base:bitshuffle_base`: scalar SWAR 8×8 `trans_bit_8x8_base` + `trans`/`untrans` for `e2`/`e4`/`e8` + mechanized 64-bit bit-level theorems (`BitshuffleTheorems.antt`: `trans8x8_bit`, `trans8x8_involution` (`∀ x < 2^64, trans8x8_u64 (trans8x8_u64 x) ≡ x`), `fused_bitrow_index_eq`, `block_size_conservation`, `blocked_total_bytes`).
  - `//bitshuffle:bitshuffle_bridge` + `libbitshuffle_rattle.so` (`o3 = True, whole_program = True`, `-fuse-ld=bfd`, 12 `extern "C"` exports).
- **Parity:** `5/5` tests (`0` differing bytes across all 14 frozen cases = `2,240,652` bytes) pass across `BITSHUFFLE_RATTLE=rust|base|opt|all`.

## Stage 4 — Proved Rattle Optimization
- **Status:** `done`
- **Crate:** `//bitshuffle/opt:bitshuffle_opt` — proved lane-exact 4-wide `u64x4` SWAR 8×8 transpose `trans_bit_8x8_u64x4`, fused single-pass zero-scratch AVX2 forward `trans_bit_elem_e{2,4,8}_opt` (`u8x32::deinterleave` + `vpmovmskb` + `vpaddb`), and L1-tiled 128-element AVX2 inverse `untrans_bit_elem_e{2,4,8}_opt`.
- **Planted bugs (2/2 rejected & cleanly restored):** `bitshuffle_base::trans_bit_8x8_base` Stage 1 mask `0x00aa...aa -> 0x00aa...ab` (`exit 1`); `bitshuffle_opt::trans_bit_8x8_u64x4` Stage 2 shift `14 -> 15` (`exit 1`).
- **`objdump -d` audit:** `1,409` `%ymm`, `720` `%xmm`, `112` `vpmovmskb`, `0` `ud2` across all 12 kernels.

## Stage 5 — Backport & 3-Way Benchmark
- **Status:** `done`
- **Bucket A backported (`gedk_app/src/dsp.rs`, `orig_snapshot/dsp.rs` untouched):** fused single-pass zero-scratch SWAR 8×8 + runtime-detected `x86_64` AVX2 `deinterleave`/`interleave`/`vpmovmskb`/`u64x4` SWAR with portable safe Rust fallback.
- **Bucket B (Rattle-only gap):** On forward `bitshuffle` (`e2`/`e4`/`e8`) and `end_to_end` (`183.19 us` vs `236.29 us`, `1.29x` faster in Rattle), Rattle's `#![total]` proof discharges all slice bounds checks (`0 ud2` in `store_u32_le`), whereas safe Rust keeps slice bounds checks on `write_plane_32`.
- **Pinned 3-way benchmark (`taskset -c 0`, 15 seeded-shuffled rounds, `bench/{run.json,timings.csv}`):**
  - `bitshuffle_e2_65536`: `122.98 -> 9.56 (13.71 GB/s) -> 15.13 us` (**`12.86x`** Rattle, `8.13x` backport, `95.1%` cap)
  - `bitunshuffle_e2_65536`: `123.57 -> 10.73 -> 8.72 (15.03 GB/s) us` (**`11.52x`** Rattle, **`14.17x`** backport, `101.8%` cap)
  - `bitshuffle_e4_65536`: `252.02 -> 20.36 (12.88 GB/s) -> 31.86 us` (**`12.38x`** Rattle, `7.91x` backport, `95.0%` cap)
  - `bitunshuffle_e4_65536`: `248.06 -> 22.92 -> 18.97 us` (**`10.82x`** Rattle, **`13.08x`** backport, `101.8%` cap)
  - `bitshuffle_e8_65536`: `481.67 -> 58.06 -> 67.44 us` (**`8.30x`** Rattle, `7.14x` backport, `97.8%` cap)
  - `bitunshuffle_e8_65536`: `504.94 -> 63.36 -> 44.91 us` (**`7.97x`** Rattle, **`11.24x`** backport, `104.2%` cap)
  - `end_to_end`: `1736.59 -> 183.19 (10.02 GB/s) -> 236.29 us` (**`9.48x`** Rattle, **`7.35x`** backport, `96.6%` cap)

## Stage 6 — Final Check
- **Status:** `done` — `./dsp_flow/bitshuffle/check` exited `0`, `0` axioms, zero-Rattle default build green, `/home/offlineartisan/.t3/projects/gedk/` untouched.
