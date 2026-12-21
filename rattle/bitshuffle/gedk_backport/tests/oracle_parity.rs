//! Exact Regime A (0 differing bytes) parity tests against all 14 frozen
//! upstream `kiyo-masui/bitshuffle` oracle fixtures, plus unit checks for
//! primitives, error handling, edge cases, and the GEDK UI view.

use bitshuffle_gedk::dsp::{
    BshufError, bshuf_bitshuffle, bshuf_bitunshuffle, bshuf_default_block_size,
    bshuf_shuffle_bit_eightelem, bshuf_trans_bit_byte, bshuf_trans_bit_elem,
    bshuf_trans_bitrow_eight, bshuf_trans_byte_bitrow, bshuf_trans_byte_elem,
    bshuf_untrans_bit_elem, trans_bit_8x8,
};
use bitshuffle_gedk::{BitshuffleView, gedk_app_anchor};
use std::fs;
use std::path::PathBuf;

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("oracle")
}

fn assert_exact_bytes(case: &str, label: &str, got: &[u8], expected: &[u8]) {
    assert_eq!(
        got.len(),
        expected.len(),
        "{case} ({label}): length mismatch (got {}, expected {})",
        got.len(),
        expected.len()
    );
    let diffs = got
        .iter()
        .zip(expected.iter())
        .filter(|(a, b)| a != b)
        .count();
    if diffs != 0 {
        let first = got
            .iter()
            .zip(expected.iter())
            .position(|(a, b)| a != b)
            .unwrap();
        panic!(
            "{case} ({label}): {diffs} differing bytes; first at offset {first} (got 0x{:02x}, expected 0x{:02x})",
            got[first], expected[first]
        );
    }
}

struct OracleCase {
    name: &'static str,
    is_blocked: bool,
    elem_size: usize,
    elements: usize,
    block_size: usize,
}

const FROZEN_CASES: &[OracleCase] = &[
    OracleCase {
        name: "u16_zeros_4096",
        is_blocked: true,
        elem_size: 2,
        elements: 4096,
        block_size: 0,
    },
    OracleCase {
        name: "u16_ramp_4096",
        is_blocked: true,
        elem_size: 2,
        elements: 4096,
        block_size: 0,
    },
    OracleCase {
        name: "u16_prng_4101_tail",
        is_blocked: true,
        elem_size: 2,
        elements: 4101,
        block_size: 0,
    },
    OracleCase {
        name: "u16_sensor_65536",
        is_blocked: true,
        elem_size: 2,
        elements: 65536,
        block_size: 0,
    },
    OracleCase {
        name: "f32_sensor_4096",
        is_blocked: true,
        elem_size: 4,
        elements: 4096,
        block_size: 0,
    },
    OracleCase {
        name: "f32_edge_4101_tail",
        is_blocked: true,
        elem_size: 4,
        elements: 4101,
        block_size: 0,
    },
    OracleCase {
        name: "u32_prng_16384_blk512",
        is_blocked: true,
        elem_size: 4,
        elements: 16384,
        block_size: 512,
    },
    OracleCase {
        name: "f32_telemetry_65536",
        is_blocked: true,
        elem_size: 4,
        elements: 65536,
        block_size: 0,
    },
    OracleCase {
        name: "f64_sensor_4096",
        is_blocked: true,
        elem_size: 8,
        elements: 4096,
        block_size: 0,
    },
    OracleCase {
        name: "f64_prng_4101_tail",
        is_blocked: true,
        elem_size: 8,
        elements: 4101,
        block_size: 0,
    },
    OracleCase {
        name: "f64_telemetry_65536",
        is_blocked: true,
        elem_size: 8,
        elements: 65536,
        block_size: 0,
    },
    OracleCase {
        name: "raw_elem2_1024",
        is_blocked: false,
        elem_size: 2,
        elements: 1024,
        block_size: 1024,
    },
    OracleCase {
        name: "raw_elem4_1024",
        is_blocked: false,
        elem_size: 4,
        elements: 1024,
        block_size: 1024,
    },
    OracleCase {
        name: "raw_elem8_1024",
        is_blocked: false,
        elem_size: 8,
        elements: 1024,
        block_size: 1024,
    },
];

#[test]
fn parity_all_14_frozen_oracle_cases() {
    let dir = oracle_dir();
    let mut total_bytes_checked = 0usize;

    for c in FROZEN_CASES {
        let input = fs::read(dir.join(format!("inputs/{}.bin", c.name))).expect("read input");
        let exp_shuf =
            fs::read(dir.join(format!("golden/{}.shuf.bin", c.name))).expect("read golden shuf");
        let exp_unshuf = fs::read(dir.join(format!("golden/{}.unshuf.bin", c.name)))
            .expect("read golden unshuf");

        let expected_len = c.elements * c.elem_size;
        assert_eq!(input.len(), expected_len, "{}: input length", c.name);
        assert_eq!(exp_shuf.len(), expected_len, "{}: shuf length", c.name);
        assert_eq!(exp_unshuf.len(), expected_len, "{}: unshuf length", c.name);

        let mut got_shuf = vec![0u8; expected_len];
        let mut got_unshuf = vec![0u8; expected_len];

        let (fwd_n, inv_n) = if c.is_blocked {
            let f = bshuf_bitshuffle(&input, &mut got_shuf, c.elements, c.elem_size, c.block_size)
                .expect("bshuf_bitshuffle");
            let i = bshuf_bitunshuffle(
                &exp_shuf,
                &mut got_unshuf,
                c.elements,
                c.elem_size,
                c.block_size,
            )
            .expect("bshuf_bitunshuffle");
            (f, i)
        } else {
            let f = bshuf_trans_bit_elem(&input, &mut got_shuf, c.elements, c.elem_size)
                .expect("bshuf_trans_bit_elem");
            let i = bshuf_untrans_bit_elem(&exp_shuf, &mut got_unshuf, c.elements, c.elem_size)
                .expect("bshuf_untrans_bit_elem");
            (f, i)
        };

        assert_eq!(fwd_n, expected_len, "{}: forward return count", c.name);
        assert_eq!(inv_n, expected_len, "{}: inverse return count", c.name);

        assert_exact_bytes(c.name, "forward_vs_oracle", &got_shuf, &exp_shuf);
        assert_exact_bytes(c.name, "inverse_vs_oracle", &got_unshuf, &exp_unshuf);
        assert_exact_bytes(c.name, "roundtrip_vs_input", &got_unshuf, &input);

        total_bytes_checked += expected_len * 2;
    }

    assert_eq!(total_bytes_checked, 2_240_652);
}

#[test]
fn trans_bit_8x8_involution_and_basis() {
    let probes = [
        0u64,
        u64::MAX,
        0x0102_0408_1020_4080,
        0x8040_2010_0804_0201,
        0x0123_4567_89ab_cdef,
        0xdead_beef_cafe_babe,
        0x5555_aaaa_3333_cccc,
    ];
    for &x in &probes {
        assert_eq!(trans_bit_8x8(trans_bit_8x8(x)), x);
    }
    // Single bit at (row=r, col=c) maps to (row=c, col=r).
    for r in 0..8u32 {
        for c in 0..8u32 {
            let src = 1u64 << (8 * r + c);
            let dst = 1u64 << (8 * c + r);
            assert_eq!(trans_bit_8x8(src), dst);
        }
    }
}

#[test]
fn decomposed_stages_match_single_block_and_invert() {
    for &elem_size in &[1usize, 2, 3, 4, 8, 12, 16] {
        let size = 40usize;
        let nbytes = size * elem_size;
        let input: Vec<u8> = (0..nbytes)
            .map(|i| ((i.wrapping_mul(131).wrapping_add(17)) & 0xff) as u8)
            .collect();

        let mut step1 = vec![0u8; nbytes];
        let mut step2 = vec![0u8; nbytes];
        let mut step3 = vec![0u8; nbytes];
        let mut direct_fwd = vec![0u8; nbytes];

        bshuf_trans_byte_elem(&input, &mut step1, size, elem_size).unwrap();
        bshuf_trans_bit_byte(&step1, &mut step2, size, elem_size).unwrap();
        bshuf_trans_bitrow_eight(&step2, &mut step3, size, elem_size).unwrap();
        bshuf_trans_bit_elem(&input, &mut direct_fwd, size, elem_size).unwrap();
        assert_eq!(step3, direct_fwd);

        let mut inv1 = vec![0u8; nbytes];
        let mut inv2 = vec![0u8; nbytes];
        let mut direct_inv = vec![0u8; nbytes];

        bshuf_trans_byte_bitrow(&step3, &mut inv1, size, elem_size).unwrap();
        bshuf_shuffle_bit_eightelem(&inv1, &mut inv2, size, elem_size).unwrap();
        bshuf_untrans_bit_elem(&direct_fwd, &mut direct_inv, size, elem_size).unwrap();
        assert_eq!(inv2, input);
        assert_eq!(direct_inv, input);
    }
}

#[test]
fn default_block_size_and_error_handling() {
    assert_eq!(bshuf_default_block_size(1), 8192);
    assert_eq!(bshuf_default_block_size(2), 4096);
    assert_eq!(bshuf_default_block_size(4), 2048);
    assert_eq!(bshuf_default_block_size(8), 1024);
    assert_eq!(bshuf_default_block_size(128), 128);

    let mut out = [0u8; 64];
    assert_eq!(
        bshuf_trans_bit_elem(&[0u8; 28], &mut out, 7, 4),
        Err(BshufError::SizeNotMult8)
    );
    assert_eq!(BshufError::SizeNotMult8.as_c_code(), -80);

    assert_eq!(
        bshuf_bitshuffle(&[0u8; 32], &mut out, 8, 4, 10),
        Err(BshufError::BlockSizeNotMult8)
    );
    assert_eq!(BshufError::BlockSizeNotMult8.as_c_code(), -81);

    assert_eq!(
        bshuf_bitshuffle(&[0u8; 32], &mut out, 8, 0, 0),
        Err(BshufError::InvalidElemSize)
    );

    // Sub-8-element inputs copy verbatim under blocked bitshuffle.
    let tiny = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let mut tiny_out = [0u8; 12];
    assert_eq!(bshuf_bitshuffle(&tiny, &mut tiny_out, 3, 4, 0), Ok(12));
    assert_eq!(tiny_out, tiny);

    // Empty input succeeds with 0 bytes processed.
    assert_eq!(bshuf_bitshuffle(&[], &mut [], 0, 4, 0), Ok(0));
    assert_eq!(bshuf_bitunshuffle(&[], &mut [], 0, 4, 0), Ok(0));
}

#[test]
fn gedk_ui_view_and_linkage() {
    let sz = gedk_app_anchor();
    assert_eq!(sz.width.0, 0.0);
    assert_eq!(sz.height.0, 0.0);

    let mut view = BitshuffleView::default();
    assert_eq!(view.elem_size, 4);
    assert_eq!(view.elements, 65536);
    assert_eq!(view.block_size, 2048);
    assert_eq!(view.diff_bytes, 0);

    view.shuffle_mbs = 1234.5;
    view.unshuffle_mbs = 1456.7;
    let summary = view.summary_line();
    assert!(summary.contains("bitshuffle [rust]"));
    assert!(summary.contains("elem=4B"));
    assert!(summary.contains("block=2048"));
    assert!(summary.contains("diff=0B"));

    let custom = BitshuffleView::new(8, 4101, 512);
    assert_eq!(custom.block_size, 512);
    assert_eq!(custom.elements % 8, 5);
}
