//! Pinned zero-hot-allocation baseline throughput benchmark for `bitshuffle_gedk`.
//!
//! Run with: `taskset -c 0 cargo run --offline --release --bin bench_bitshuffle`

use bitshuffle_gedk::dsp::{
    BSHUF_TARGET_BLOCK_SIZE_B, bshuf_bitshuffle_with_scratch, bshuf_bitunshuffle_with_scratch,
};
use std::hint::black_box;
use std::time::Instant;

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn fill_u16_waveform(buf: &mut [u8], elements: usize, seed: u64) {
    let mut rng = seed;
    let pi2 = std::f64::consts::TAU;
    for i in 0..elements {
        let t = i as f64 / elements as f64;
        let r = ((splitmix64_next(&mut rng) >> 11) as f64 / (1u64 << 52) as f64) - 1.0;
        let sig = (32768.0
            + 18000.0 * (pi2 * 7.0 * t).sin()
            + 6500.0 * (pi2 * 31.0 * t + 0.3).cos()
            + 128.0 * r)
            .clamp(0.0, 65535.0);
        let v = (sig + 0.5) as u16;
        buf[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
    }
}

fn fill_f32_waveform(buf: &mut [u8], elements: usize, seed: u64) {
    let mut rng = seed;
    let pi2 = std::f64::consts::TAU;
    for i in 0..elements {
        let t = i as f64 / elements as f64;
        let r = ((splitmix64_next(&mut rng) >> 11) as f64 / (1u64 << 52) as f64) - 1.0;
        let sig = 0.65 * (pi2 * 3.0 * t).sin()
            + 0.25 * (pi2 * 17.0 * t + 0.4).cos()
            + 0.10 * (pi2 * 53.0 * t - 0.9).sin()
            + 0.015 * r;
        buf[4 * i..4 * i + 4].copy_from_slice(&(sig as f32).to_le_bytes());
    }
}

fn fill_f64_waveform(buf: &mut [u8], elements: usize, seed: u64) {
    let mut rng = seed;
    let pi2 = std::f64::consts::TAU;
    for i in 0..elements {
        let t = i as f64 / elements as f64;
        let r = ((splitmix64_next(&mut rng) >> 11) as f64 / (1u64 << 52) as f64) - 1.0;
        let drift = 12.5 * t - 3.25;
        let sig = drift
            + 2.0 * (pi2 * 11.0 * t).sin() * (pi2 * 37.0 * t).cos()
            + 0.35 * (pi2 * 149.0 * t + 1.1).sin()
            + 1e-4 * r;
        buf[8 * i..8 * i + 8].copy_from_slice(&sig.to_le_bytes());
    }
}

fn stats(samples: &mut [f64]) -> (f64, f64) {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    let med = samples[n / 2];
    let p99 = samples[((n * 99) / 100).min(n - 1)];
    (med, p99)
}

fn measure_kernel(
    name: &str,
    bytes: usize,
    rounds: usize,
    iters: usize,
    mut f: impl FnMut() -> usize,
) -> (f64, f64) {
    for _ in 0..iters {
        black_box(f());
    }
    let mut ns = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(f());
        }
        ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);
    }
    let (med_ns, p99_ns) = stats(&mut ns);
    let mbs = (bytes as f64 / 1e6) / (med_ns / 1e9);
    let us = med_ns / 1e3;
    let p99_us = p99_ns / 1e3;
    println!(
        "{name:<26} bytes={bytes:>7} | med={us:>8.2} us ({mbs:>8.2} MB/s) | p99={p99_us:>8.2} us"
    );
    (med_ns, p99_ns)
}

fn main() {
    const ELEMENTS: usize = 65536;
    const ROUNDS: usize = 15;
    const ITERS_E2: usize = 32;
    const ITERS_E4: usize = 16;
    const ITERS_E8: usize = 8;
    const ITERS_E2E: usize = 4;

    println!(
        "bitshuffle_gedk baseline benchmark (pure Rust, release, zero hot alloc, pinned CPU recommended)"
    );
    println!(
        "elements={ELEMENTS}, rounds={ROUNDS}, iters=(e2:{ITERS_E2}, e4:{ITERS_E4}, e8:{ITERS_E8}, e2e:{ITERS_E2E})"
    );

    // Preallocate all buffers once outside every timed loop.
    let mut in_e2 = vec![0u8; ELEMENTS * 2];
    let mut shuf_e2 = vec![0u8; ELEMENTS * 2];
    let mut out_e2 = vec![0u8; ELEMENTS * 2];

    let mut in_e4 = vec![0u8; ELEMENTS * 4];
    let mut shuf_e4 = vec![0u8; ELEMENTS * 4];
    let mut out_e4 = vec![0u8; ELEMENTS * 4];

    let mut in_e8 = vec![0u8; ELEMENTS * 8];
    let mut shuf_e8 = vec![0u8; ELEMENTS * 8];
    let mut out_e8 = vec![0u8; ELEMENTS * 8];

    let mut scratch = vec![0u8; BSHUF_TARGET_BLOCK_SIZE_B];

    fill_u16_waveform(&mut in_e2, ELEMENTS, 0x1004_dead_beef_0001);
    fill_f32_waveform(&mut in_e4, ELEMENTS, 0x2004_9e37_79b9_7f4a);
    fill_f64_waveform(&mut in_e8, ELEMENTS, 0x3003_0123_4567_89ab);

    // Prime shuffled buffers and verify 0-byte roundtrip before benchmarking.
    assert_eq!(
        bshuf_bitshuffle_with_scratch(&in_e2, &mut shuf_e2, &mut scratch, ELEMENTS, 2, 0).unwrap(),
        in_e2.len()
    );
    assert_eq!(
        bshuf_bitunshuffle_with_scratch(&shuf_e2, &mut out_e2, &mut scratch, ELEMENTS, 2, 0)
            .unwrap(),
        in_e2.len()
    );
    assert_eq!(in_e2, out_e2, "elem_size=2 roundtrip mismatch");

    assert_eq!(
        bshuf_bitshuffle_with_scratch(&in_e4, &mut shuf_e4, &mut scratch, ELEMENTS, 4, 0).unwrap(),
        in_e4.len()
    );
    assert_eq!(
        bshuf_bitunshuffle_with_scratch(&shuf_e4, &mut out_e4, &mut scratch, ELEMENTS, 4, 0)
            .unwrap(),
        in_e4.len()
    );
    assert_eq!(in_e4, out_e4, "elem_size=4 roundtrip mismatch");

    assert_eq!(
        bshuf_bitshuffle_with_scratch(&in_e8, &mut shuf_e8, &mut scratch, ELEMENTS, 8, 0).unwrap(),
        in_e8.len()
    );
    assert_eq!(
        bshuf_bitunshuffle_with_scratch(&shuf_e8, &mut out_e8, &mut scratch, ELEMENTS, 8, 0)
            .unwrap(),
        in_e8.len()
    );
    assert_eq!(in_e8, out_e8, "elem_size=8 roundtrip mismatch");

    let shuf_e2_ref = shuf_e2.clone();
    let shuf_e4_ref = shuf_e4.clone();
    let shuf_e8_ref = shuf_e8.clone();

    measure_kernel("bitshuffle_e2_65536", in_e2.len(), ROUNDS, ITERS_E2, || {
        bshuf_bitshuffle_with_scratch(&in_e2, &mut shuf_e2, &mut scratch, ELEMENTS, 2, 0).unwrap()
    });
    measure_kernel(
        "bitunshuffle_e2_65536",
        in_e2.len(),
        ROUNDS,
        ITERS_E2,
        || {
            bshuf_bitunshuffle_with_scratch(&shuf_e2_ref, &mut out_e2, &mut scratch, ELEMENTS, 2, 0)
                .unwrap()
        },
    );

    measure_kernel("bitshuffle_e4_65536", in_e4.len(), ROUNDS, ITERS_E4, || {
        bshuf_bitshuffle_with_scratch(&in_e4, &mut shuf_e4, &mut scratch, ELEMENTS, 4, 0).unwrap()
    });
    measure_kernel(
        "bitunshuffle_e4_65536",
        in_e4.len(),
        ROUNDS,
        ITERS_E4,
        || {
            bshuf_bitunshuffle_with_scratch(&shuf_e4_ref, &mut out_e4, &mut scratch, ELEMENTS, 4, 0)
                .unwrap()
        },
    );

    measure_kernel("bitshuffle_e8_65536", in_e8.len(), ROUNDS, ITERS_E8, || {
        bshuf_bitshuffle_with_scratch(&in_e8, &mut shuf_e8, &mut scratch, ELEMENTS, 8, 0).unwrap()
    });
    measure_kernel(
        "bitunshuffle_e8_65536",
        in_e8.len(),
        ROUNDS,
        ITERS_E8,
        || {
            bshuf_bitunshuffle_with_scratch(&shuf_e8_ref, &mut out_e8, &mut scratch, ELEMENTS, 8, 0)
                .unwrap()
        },
    );

    // End-to-end round-trip across all three element widths (2, 4, 8 bytes * 65536 elems).
    let total_e2e_bytes = (in_e2.len() + in_e4.len() + in_e8.len()) * 2;
    measure_kernel("end_to_end", total_e2e_bytes, ROUNDS, ITERS_E2E, || {
        let mut processed = 0usize;
        processed +=
            bshuf_bitshuffle_with_scratch(&in_e2, &mut shuf_e2, &mut scratch, ELEMENTS, 2, 0)
                .unwrap();
        processed +=
            bshuf_bitunshuffle_with_scratch(&shuf_e2, &mut out_e2, &mut scratch, ELEMENTS, 2, 0)
                .unwrap();
        processed +=
            bshuf_bitshuffle_with_scratch(&in_e4, &mut shuf_e4, &mut scratch, ELEMENTS, 4, 0)
                .unwrap();
        processed +=
            bshuf_bitunshuffle_with_scratch(&shuf_e4, &mut out_e4, &mut scratch, ELEMENTS, 4, 0)
                .unwrap();
        processed +=
            bshuf_bitshuffle_with_scratch(&in_e8, &mut shuf_e8, &mut scratch, ELEMENTS, 8, 0)
                .unwrap();
        processed +=
            bshuf_bitunshuffle_with_scratch(&shuf_e8, &mut out_e8, &mut scratch, ELEMENTS, 8, 0)
                .unwrap();
        processed
    });

    assert_eq!(in_e2, out_e2);
    assert_eq!(in_e4, out_e4);
    assert_eq!(in_e8, out_e8);
    println!("post-benchmark roundtrip verification: 0 differing bytes across all payloads");
}
