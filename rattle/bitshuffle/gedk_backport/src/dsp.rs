//! Pure-Rust port of `kiyo-masui/bitshuffle` (`bitshuffle_core.c`).
//!
//! All routines operate on little-endian byte slices and match upstream
//! `bitshuffle` under Regime A (0 differing bytes for both forward
//! bitshuffle and inverse bitunshuffle).

/// Minimum recommended elements per block (matches `BSHUF_MIN_RECOMMEND_BLOCK`).
pub const BSHUF_MIN_RECOMMEND_BLOCK: usize = 128;

/// Required block-size granularity in elements (matches `BSHUF_BLOCKED_MULT`).
pub const BSHUF_BLOCKED_MULT: usize = 8;

/// Target block size in bytes (matches `BSHUF_TARGET_BLOCK_SIZE_B`).
pub const BSHUF_TARGET_BLOCK_SIZE_B: usize = 8192;

/// Error codes returned by bitshuffle core routines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BshufError {
    /// Element size was zero.
    InvalidElemSize,
    /// Element count (or byte count) was not a multiple of 8 (`-80`).
    SizeNotMult8,
    /// Block size was not a multiple of 8 (`-81`).
    BlockSizeNotMult8,
    /// Input, output, or scratch slice was smaller than required.
    BufferTooSmall,
    /// Arithmetic overflow computing `size * elem_size`.
    Overflow,
}

impl BshufError {
    /// Map to the upstream C `bitshuffle` negative error code when applicable.
    pub const fn as_c_code(self) -> i64 {
        match self {
            Self::InvalidElemSize => -2,
            Self::SizeNotMult8 => -80,
            Self::BlockSizeNotMult8 => -81,
            Self::BufferTooSmall => -3,
            Self::Overflow => -4,
        }
    }
}

/// Stable default block size as a function of element size in bytes.
///
/// Mirrors `bshuf_default_block_size` in `bitshuffle_core.c`:
/// `max(((8192 / elem_size) / 8) * 8, 128)`.
#[inline]
pub fn bshuf_default_block_size(elem_size: usize) -> usize {
    if elem_size == 0 {
        return BSHUF_MIN_RECOMMEND_BLOCK;
    }
    let raw = BSHUF_TARGET_BLOCK_SIZE_B / elem_size;
    let aligned = (raw / BSHUF_BLOCKED_MULT) * BSHUF_BLOCKED_MULT;
    aligned.max(BSHUF_MIN_RECOMMEND_BLOCK)
}

/// Transpose an 8x8 bit matrix packed into a little-endian `u64`.
///
/// Exact algebraic involution: `trans_bit_8x8(trans_bit_8x8(x)) == x`.
/// Bit `(row, col)` at `8 * row + col` moves to `8 * col + row`.
#[inline]
pub fn trans_bit_8x8(mut x: u64) -> u64 {
    let mut t = (x ^ (x >> 7)) & 0x00aa_00aa_00aa_00aa;
    x = x ^ t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000_cccc_0000_cccc;
    x = x ^ t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x0000_0000_f0f0_f0f0;
    x ^ t ^ (t << 28)
}

/// Transpose 4 independent 8x8 bit matrices in parallel (ILP / auto-vectorizable SWAR).
#[inline(always)]
fn trans_bit_8x8_x4(mut x: [u64; 4]) -> [u64; 4] {
    for w in &mut x {
        let mut v = *w;
        let mut t = (v ^ (v >> 7)) & 0x00aa_00aa_00aa_00aa;
        v = v ^ t ^ (t << 7);
        t = (v ^ (v >> 14)) & 0x0000_cccc_0000_cccc;
        v = v ^ t ^ (t << 14);
        t = (v ^ (v >> 28)) & 0x0000_0000_f0f0_f0f0;
        *w = v ^ t ^ (t << 28);
    }
    x
}

/// Write 4 consecutive bit-transposed groups (32 elements) for one byte-plane directly
/// into `plane_out[0..8 * row_bytes]` (fused Pass 2 + Pass 3).
#[inline(always)]
fn write_plane_x4(words: [u64; 4], plane_out: &mut [u8], row_bytes: usize, q: usize) {
    let t = trans_bit_8x8_x4(words);
    let mut b0 = t[0];
    let mut b1 = t[1];
    let mut b2 = t[2];
    let mut b3 = t[3];
    for bit in 0..8 {
        let dst = bit * row_bytes + q;
        let bytes = [b0 as u8, b1 as u8, b2 as u8, b3 as u8];
        plane_out[dst..dst + 4].copy_from_slice(&bytes);
        b0 >>= 8;
        b1 >>= 8;
        b2 >>= 8;
        b3 >>= 8;
    }
}

/// Read 4 bytes from each of 8 bit-rows of one byte-plane, transpose 8x4 -> 4x8 bytes,
/// and apply 4-wide SWAR 8x8 bit-transpose to recover 32 contiguous plane bytes.
#[inline(always)]
fn read_plane_x4(plane_in: &[u8], row_bytes: usize, q: usize) -> [u8; 32] {
    let mut r = [[0u8; 4]; 8];
    for bit in 0..8 {
        let src = bit * row_bytes + q;
        r[bit].copy_from_slice(&plane_in[src..src + 4]);
    }
    let words = [
        u64::from_le_bytes([
            r[0][0], r[1][0], r[2][0], r[3][0], r[4][0], r[5][0], r[6][0], r[7][0],
        ]),
        u64::from_le_bytes([
            r[0][1], r[1][1], r[2][1], r[3][1], r[4][1], r[5][1], r[6][1], r[7][1],
        ]),
        u64::from_le_bytes([
            r[0][2], r[1][2], r[2][2], r[3][2], r[4][2], r[5][2], r[6][2], r[7][2],
        ]),
        u64::from_le_bytes([
            r[0][3], r[1][3], r[2][3], r[3][3], r[4][3], r[5][3], r[6][3], r[7][3],
        ]),
    ];
    let t = trans_bit_8x8_x4(words);
    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&t[0].to_le_bytes());
    out[8..16].copy_from_slice(&t[1].to_le_bytes());
    out[16..24].copy_from_slice(&t[2].to_le_bytes());
    out[24..32].copy_from_slice(&t[3].to_le_bytes());
    out
}

/// Fused single-pass zero-scratch forward bitshuffle specialized for `E in {2, 4, 8}`.
fn trans_bit_elem_fused<const E: usize>(input: &[u8], output: &mut [u8], size: usize) {
    let nbytes = size * E;
    let row_bytes = size / 8;
    let plane_stride = 8 * row_bytes;
    let input = &input[..nbytes];
    let output = &mut output[..nbytes];

    let full_groups = row_bytes / 4;
    let mut q = 0usize;
    for chunk in input[..full_groups * 32 * E].chunks_exact(32 * E) {
        let mut planes_words = [[0u64; 4]; E];
        for g in 0..4 {
            let base = g * 8 * E;
            for j in 0..E {
                planes_words[j][g] = u64::from_le_bytes([
                    chunk[base + j],
                    chunk[base + E + j],
                    chunk[base + 2 * E + j],
                    chunk[base + 3 * E + j],
                    chunk[base + 4 * E + j],
                    chunk[base + 5 * E + j],
                    chunk[base + 6 * E + j],
                    chunk[base + 7 * E + j],
                ]);
            }
        }
        for j in 0..E {
            let p_off = j * plane_stride;
            write_plane_x4(
                planes_words[j],
                &mut output[p_off..p_off + plane_stride],
                row_bytes,
                q,
            );
        }
        q += 4;
    }

    for qt in q..row_bytes {
        let base = qt * 8 * E;
        for j in 0..E {
            let w = u64::from_le_bytes([
                input[base + j],
                input[base + E + j],
                input[base + 2 * E + j],
                input[base + 3 * E + j],
                input[base + 4 * E + j],
                input[base + 5 * E + j],
                input[base + 6 * E + j],
                input[base + 7 * E + j],
            ]);
            let mut x = trans_bit_8x8(w);
            let p_off = j * plane_stride;
            for bit in 0..8 {
                output[p_off + bit * row_bytes + qt] = x as u8;
                x >>= 8;
            }
        }
    }
}

/// Fused single-pass zero-scratch inverse bitunshuffle specialized for `E in {2, 4, 8}`.
fn untrans_bit_elem_fused<const E: usize>(input: &[u8], output: &mut [u8], size: usize) {
    let nbytes = size * E;
    let row_bytes = size / 8;
    let plane_stride = 8 * row_bytes;
    let input = &input[..nbytes];
    let output = &mut output[..nbytes];

    let full_groups = row_bytes / 4;
    let mut q = 0usize;
    for out_chunk in output[..full_groups * 32 * E].chunks_exact_mut(32 * E) {
        let mut planes = [[0u8; 32]; E];
        for j in 0..E {
            let p_off = j * plane_stride;
            planes[j] = read_plane_x4(&input[p_off..p_off + plane_stride], row_bytes, q);
        }
        for elem in 0..32 {
            let dst = elem * E;
            for j in 0..E {
                out_chunk[dst + j] = planes[j][elem];
            }
        }
        q += 4;
    }

    for qt in q..row_bytes {
        let base = qt * 8 * E;
        for j in 0..E {
            let p_off = j * plane_stride;
            let w = u64::from_le_bytes([
                input[p_off + qt],
                input[p_off + row_bytes + qt],
                input[p_off + 2 * row_bytes + qt],
                input[p_off + 3 * row_bytes + qt],
                input[p_off + 4 * row_bytes + qt],
                input[p_off + 5 * row_bytes + qt],
                input[p_off + 6 * row_bytes + qt],
                input[p_off + 7 * row_bytes + qt],
            ]);
            let mut x = trans_bit_8x8(w);
            for elem in 0..8 {
                output[base + elem * E + j] = x as u8;
                x >>= 8;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn deinterleave_u8x32(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
        let shuf = _mm256_setr_epi8(
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1, 3,
            5, 7, 9, 11, 13, 15,
        );
        let sa = _mm256_shuffle_epi8(a, shuf);
        let sb = _mm256_shuffle_epi8(b, shuf);
        let lo = _mm256_unpacklo_epi64(sa, sb);
        let hi = _mm256_unpackhi_epi64(sa, sb);
        (
            _mm256_permute4x64_epi64(lo, 0xD8),
            _mm256_permute4x64_epi64(hi, 0xD8),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn interleave_u8x32(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
        let ap = _mm256_permute4x64_epi64(a, 0xD8);
        let bp = _mm256_permute4x64_epi64(b, 0xD8);
        (_mm256_unpacklo_epi8(ap, bp), _mm256_unpackhi_epi8(ap, bp))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn trans_bit_8x8_u64x4(mut x: __m256i) -> __m256i {
        let m1 = _mm256_set1_epi64x(0x00aa_00aa_00aa_00aa_u64 as i64);
        let m2 = _mm256_set1_epi64x(0x0000_cccc_0000_cccc_u64 as i64);
        let m3 = _mm256_set1_epi64x(0x0000_0000_f0f0_f0f0_u64 as i64);

        let t1 = _mm256_and_si256(_mm256_xor_si256(x, _mm256_srli_epi64(x, 7)), m1);
        x = _mm256_xor_si256(_mm256_xor_si256(x, t1), _mm256_slli_epi64(t1, 7));

        let t2 = _mm256_and_si256(_mm256_xor_si256(x, _mm256_srli_epi64(x, 14)), m2);
        x = _mm256_xor_si256(_mm256_xor_si256(x, t2), _mm256_slli_epi64(t2, 14));

        let t3 = _mm256_and_si256(_mm256_xor_si256(x, _mm256_srli_epi64(x, 28)), m3);
        _mm256_xor_si256(_mm256_xor_si256(x, t3), _mm256_slli_epi64(t3, 28))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn write_plane_32(
        mut v: __m256i,
        output: &mut [u8],
        base_row_off: usize,
        row_bytes: usize,
        q: usize,
    ) {
        let mut off = base_row_off + 7 * row_bytes + q;
        for step in 0..8 {
            let m = _mm256_movemask_epi8(v) as u32;
            output[off..off + 4].copy_from_slice(&m.to_le_bytes());
            if step < 7 {
                v = _mm256_add_epi8(v, v);
                off -= row_bytes;
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn read_plane_128_into(
        input: &[u8],
        base_row_off: usize,
        row_bytes: usize,
        q: usize,
        dst: &mut [u8; 128],
    ) {
        assert!(base_row_off + 7 * row_bytes + q + 16 <= input.len());
        let base = unsafe { input.as_ptr().add(base_row_off + q) };
        let r0 = unsafe { _mm_loadu_si128(base as *const __m128i) };
        let r1 = unsafe { _mm_loadu_si128(base.add(row_bytes) as *const __m128i) };
        let r2 = unsafe { _mm_loadu_si128(base.add(2 * row_bytes) as *const __m128i) };
        let r3 = unsafe { _mm_loadu_si128(base.add(3 * row_bytes) as *const __m128i) };
        let r4 = unsafe { _mm_loadu_si128(base.add(4 * row_bytes) as *const __m128i) };
        let r5 = unsafe { _mm_loadu_si128(base.add(5 * row_bytes) as *const __m128i) };
        let r6 = unsafe { _mm_loadu_si128(base.add(6 * row_bytes) as *const __m128i) };
        let r7 = unsafe { _mm_loadu_si128(base.add(7 * row_bytes) as *const __m128i) };

        let a0 = _mm_unpacklo_epi8(r0, r1);
        let a1 = _mm_unpackhi_epi8(r0, r1);
        let b0 = _mm_unpacklo_epi8(r2, r3);
        let b1 = _mm_unpackhi_epi8(r2, r3);
        let c0 = _mm_unpacklo_epi8(r4, r5);
        let c1 = _mm_unpackhi_epi8(r4, r5);
        let d0 = _mm_unpacklo_epi8(r6, r7);
        let d1 = _mm_unpackhi_epi8(r6, r7);

        let e0 = _mm_unpacklo_epi16(a0, b0);
        let e1 = _mm_unpackhi_epi16(a0, b0);
        let f0 = _mm_unpacklo_epi16(c0, d0);
        let f1 = _mm_unpackhi_epi16(c0, d0);
        let g0 = _mm_unpacklo_epi16(a1, b1);
        let g1 = _mm_unpackhi_epi16(a1, b1);
        let h0 = _mm_unpacklo_epi16(c1, d1);
        let h1 = _mm_unpackhi_epi16(c1, d1);

        let w0 = _mm_unpacklo_epi32(e0, f0);
        let w1 = _mm_unpackhi_epi32(e0, f0);
        let w2 = _mm_unpacklo_epi32(e1, f1);
        let w3 = _mm_unpackhi_epi32(e1, f1);
        let w4 = _mm_unpacklo_epi32(g0, h0);
        let w5 = _mm_unpackhi_epi32(g0, h0);
        let w6 = _mm_unpacklo_epi32(g1, h1);
        let w7 = _mm_unpackhi_epi32(g1, h1);

        let p0 = trans_bit_8x8_u64x4(_mm256_set_m128i(w1, w0));
        let p1 = trans_bit_8x8_u64x4(_mm256_set_m128i(w3, w2));
        let p2 = trans_bit_8x8_u64x4(_mm256_set_m128i(w5, w4));
        let p3 = trans_bit_8x8_u64x4(_mm256_set_m128i(w7, w6));

        let dp = dst.as_mut_ptr();
        unsafe {
            _mm256_storeu_si256(dp as *mut __m256i, p0);
            _mm256_storeu_si256(dp.add(32) as *mut __m256i, p1);
            _mm256_storeu_si256(dp.add(64) as *mut __m256i, p2);
            _mm256_storeu_si256(dp.add(96) as *mut __m256i, p3);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn trans_bit_elem_e2(input: &[u8], output: &mut [u8], size: usize) {
        let row_bytes = size / 8;
        let plane_stride = 8 * row_bytes;
        let mut q = 0usize;
        while q + 4 <= row_bytes {
            let ip = unsafe { input.as_ptr().add(q * 16) };
            let v0 = unsafe { _mm256_loadu_si256(ip as *const __m256i) };
            let v1 = unsafe { _mm256_loadu_si256(ip.add(32) as *const __m256i) };
            let (p0, p1) = deinterleave_u8x32(v0, v1);
            write_plane_32(p0, output, 0, row_bytes, q);
            write_plane_32(p1, output, plane_stride, row_bytes, q);
            q += 4;
        }
        super::trans_tail::<2>(input, output, row_bytes, q);
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn trans_bit_elem_e4(input: &[u8], output: &mut [u8], size: usize) {
        let row_bytes = size / 8;
        let plane_stride = 8 * row_bytes;
        let mut q = 0usize;
        while q + 4 <= row_bytes {
            let ip = unsafe { input.as_ptr().add(q * 32) };
            let v0 = unsafe { _mm256_loadu_si256(ip as *const __m256i) };
            let v1 = unsafe { _mm256_loadu_si256(ip.add(32) as *const __m256i) };
            let v2 = unsafe { _mm256_loadu_si256(ip.add(64) as *const __m256i) };
            let v3 = unsafe { _mm256_loadu_si256(ip.add(96) as *const __m256i) };
            let (e0, o0) = deinterleave_u8x32(v0, v1);
            let (e1, o1) = deinterleave_u8x32(v2, v3);
            let (p0, p2) = deinterleave_u8x32(e0, e1);
            let (p1, p3) = deinterleave_u8x32(o0, o1);
            write_plane_32(p0, output, 0, row_bytes, q);
            write_plane_32(p1, output, plane_stride, row_bytes, q);
            write_plane_32(p2, output, 2 * plane_stride, row_bytes, q);
            write_plane_32(p3, output, 3 * plane_stride, row_bytes, q);
            q += 4;
        }
        super::trans_tail::<4>(input, output, row_bytes, q);
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn trans_bit_elem_e8(input: &[u8], output: &mut [u8], size: usize) {
        let row_bytes = size / 8;
        let plane_stride = 8 * row_bytes;
        let mut q = 0usize;
        while q + 4 <= row_bytes {
            let ip = unsafe { input.as_ptr().add(q * 64) };
            let v0 = unsafe { _mm256_loadu_si256(ip as *const __m256i) };
            let v1 = unsafe { _mm256_loadu_si256(ip.add(32) as *const __m256i) };
            let v2 = unsafe { _mm256_loadu_si256(ip.add(64) as *const __m256i) };
            let v3 = unsafe { _mm256_loadu_si256(ip.add(96) as *const __m256i) };
            let v4 = unsafe { _mm256_loadu_si256(ip.add(128) as *const __m256i) };
            let v5 = unsafe { _mm256_loadu_si256(ip.add(160) as *const __m256i) };
            let v6 = unsafe { _mm256_loadu_si256(ip.add(192) as *const __m256i) };
            let v7 = unsafe { _mm256_loadu_si256(ip.add(224) as *const __m256i) };

            let (e0, o0) = deinterleave_u8x32(v0, v1);
            let (e1, o1) = deinterleave_u8x32(v2, v3);
            let (e2, o2) = deinterleave_u8x32(v4, v5);
            let (e3, o3) = deinterleave_u8x32(v6, v7);

            let (a0, a2) = deinterleave_u8x32(e0, e1);
            let (a1, a3) = deinterleave_u8x32(e2, e3);
            let (b0, b2) = deinterleave_u8x32(o0, o1);
            let (b1, b3) = deinterleave_u8x32(o2, o3);

            let (p0, p4) = deinterleave_u8x32(a0, a1);
            let (p2, p6) = deinterleave_u8x32(a2, a3);
            let (p1, p5) = deinterleave_u8x32(b0, b1);
            let (p3, p7) = deinterleave_u8x32(b2, b3);

            write_plane_32(p0, output, 0, row_bytes, q);
            write_plane_32(p1, output, plane_stride, row_bytes, q);
            write_plane_32(p2, output, 2 * plane_stride, row_bytes, q);
            write_plane_32(p3, output, 3 * plane_stride, row_bytes, q);
            write_plane_32(p4, output, 4 * plane_stride, row_bytes, q);
            write_plane_32(p5, output, 5 * plane_stride, row_bytes, q);
            write_plane_32(p6, output, 6 * plane_stride, row_bytes, q);
            write_plane_32(p7, output, 7 * plane_stride, row_bytes, q);
            q += 4;
        }
        super::trans_tail::<8>(input, output, row_bytes, q);
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn untrans_bit_elem_e2(input: &[u8], output: &mut [u8], size: usize) {
        let row_bytes = size / 8;
        let plane_stride = 8 * row_bytes;
        let mut tile = [[0u8; 128]; 2];
        let mut q = 0usize;
        while q + 16 <= row_bytes {
            read_plane_128_into(input, 0, row_bytes, q, &mut tile[0]);
            read_plane_128_into(input, plane_stride, row_bytes, q, &mut tile[1]);
            for t in 0..4 {
                let toff = t * 32;
                let p0 =
                    unsafe { _mm256_loadu_si256(tile[0].as_ptr().add(toff) as *const __m256i) };
                let p1 =
                    unsafe { _mm256_loadu_si256(tile[1].as_ptr().add(toff) as *const __m256i) };
                let (out0, out1) = interleave_u8x32(p0, p1);
                let op = unsafe { output.as_mut_ptr().add(q * 16 + t * 64) };
                unsafe {
                    _mm256_storeu_si256(op as *mut __m256i, out0);
                    _mm256_storeu_si256(op.add(32) as *mut __m256i, out1);
                }
            }
            q += 16;
        }
        super::untrans_tail::<2>(input, output, row_bytes, q);
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn untrans_bit_elem_e4(input: &[u8], output: &mut [u8], size: usize) {
        let row_bytes = size / 8;
        let plane_stride = 8 * row_bytes;
        let mut tile = [[0u8; 128]; 4];
        let mut q = 0usize;
        while q + 16 <= row_bytes {
            for j in 0..4 {
                read_plane_128_into(input, j * plane_stride, row_bytes, q, &mut tile[j]);
            }
            for t in 0..4 {
                let toff = t * 32;
                let p0 =
                    unsafe { _mm256_loadu_si256(tile[0].as_ptr().add(toff) as *const __m256i) };
                let p1 =
                    unsafe { _mm256_loadu_si256(tile[1].as_ptr().add(toff) as *const __m256i) };
                let p2 =
                    unsafe { _mm256_loadu_si256(tile[2].as_ptr().add(toff) as *const __m256i) };
                let p3 =
                    unsafe { _mm256_loadu_si256(tile[3].as_ptr().add(toff) as *const __m256i) };
                let (l0, h0) = interleave_u8x32(p0, p2);
                let (l1, h1) = interleave_u8x32(p1, p3);
                let (out0, out1) = interleave_u8x32(l0, l1);
                let (out2, out3) = interleave_u8x32(h0, h1);
                let op = unsafe { output.as_mut_ptr().add(q * 32 + t * 128) };
                unsafe {
                    _mm256_storeu_si256(op as *mut __m256i, out0);
                    _mm256_storeu_si256(op.add(32) as *mut __m256i, out1);
                    _mm256_storeu_si256(op.add(64) as *mut __m256i, out2);
                    _mm256_storeu_si256(op.add(96) as *mut __m256i, out3);
                }
            }
            q += 16;
        }
        super::untrans_tail::<4>(input, output, row_bytes, q);
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn untrans_bit_elem_e8(input: &[u8], output: &mut [u8], size: usize) {
        let row_bytes = size / 8;
        let plane_stride = 8 * row_bytes;
        let mut tile = [[0u8; 128]; 8];
        let mut q = 0usize;
        while q + 16 <= row_bytes {
            for j in 0..8 {
                read_plane_128_into(input, j * plane_stride, row_bytes, q, &mut tile[j]);
            }
            for t in 0..4 {
                let toff = t * 32;
                let p0 =
                    unsafe { _mm256_loadu_si256(tile[0].as_ptr().add(toff) as *const __m256i) };
                let p1 =
                    unsafe { _mm256_loadu_si256(tile[1].as_ptr().add(toff) as *const __m256i) };
                let p2 =
                    unsafe { _mm256_loadu_si256(tile[2].as_ptr().add(toff) as *const __m256i) };
                let p3 =
                    unsafe { _mm256_loadu_si256(tile[3].as_ptr().add(toff) as *const __m256i) };
                let p4 =
                    unsafe { _mm256_loadu_si256(tile[4].as_ptr().add(toff) as *const __m256i) };
                let p5 =
                    unsafe { _mm256_loadu_si256(tile[5].as_ptr().add(toff) as *const __m256i) };
                let p6 =
                    unsafe { _mm256_loadu_si256(tile[6].as_ptr().add(toff) as *const __m256i) };
                let p7 =
                    unsafe { _mm256_loadu_si256(tile[7].as_ptr().add(toff) as *const __m256i) };

                let (a0, a1) = interleave_u8x32(p0, p4);
                let (a2, a3) = interleave_u8x32(p2, p6);
                let (b0, b1) = interleave_u8x32(p1, p5);
                let (b2, b3) = interleave_u8x32(p3, p7);

                let (c0, c1) = interleave_u8x32(a0, a2);
                let (c2, c3) = interleave_u8x32(a1, a3);
                let (d0, d1) = interleave_u8x32(b0, b2);
                let (d2, d3) = interleave_u8x32(b1, b3);

                let (out0, out1) = interleave_u8x32(c0, d0);
                let (out2, out3) = interleave_u8x32(c1, d1);
                let (out4, out5) = interleave_u8x32(c2, d2);
                let (out6, out7) = interleave_u8x32(c3, d3);

                let op = unsafe { output.as_mut_ptr().add(q * 64 + t * 256) };
                unsafe {
                    _mm256_storeu_si256(op as *mut __m256i, out0);
                    _mm256_storeu_si256(op.add(32) as *mut __m256i, out1);
                    _mm256_storeu_si256(op.add(64) as *mut __m256i, out2);
                    _mm256_storeu_si256(op.add(96) as *mut __m256i, out3);
                    _mm256_storeu_si256(op.add(128) as *mut __m256i, out4);
                    _mm256_storeu_si256(op.add(160) as *mut __m256i, out5);
                    _mm256_storeu_si256(op.add(192) as *mut __m256i, out6);
                    _mm256_storeu_si256(op.add(224) as *mut __m256i, out7);
                }
            }
            q += 16;
        }
        super::untrans_tail::<8>(input, output, row_bytes, q);
    }
}

#[inline]
fn trans_tail<const E: usize>(input: &[u8], output: &mut [u8], row_bytes: usize, q_start: usize) {
    let plane_stride = 8 * row_bytes;
    for qt in q_start..row_bytes {
        let base = qt * 8 * E;
        for j in 0..E {
            let w = u64::from_le_bytes([
                input[base + j],
                input[base + E + j],
                input[base + 2 * E + j],
                input[base + 3 * E + j],
                input[base + 4 * E + j],
                input[base + 5 * E + j],
                input[base + 6 * E + j],
                input[base + 7 * E + j],
            ]);
            let mut x = trans_bit_8x8(w);
            let p_off = j * plane_stride;
            for bit in 0..8 {
                output[p_off + bit * row_bytes + qt] = x as u8;
                x >>= 8;
            }
        }
    }
}

#[inline]
fn untrans_tail<const E: usize>(input: &[u8], output: &mut [u8], row_bytes: usize, q_start: usize) {
    let plane_stride = 8 * row_bytes;
    for qt in q_start..row_bytes {
        let base = qt * 8 * E;
        for j in 0..E {
            let p_off = j * plane_stride;
            let w = u64::from_le_bytes([
                input[p_off + qt],
                input[p_off + row_bytes + qt],
                input[p_off + 2 * row_bytes + qt],
                input[p_off + 3 * row_bytes + qt],
                input[p_off + 4 * row_bytes + qt],
                input[p_off + 5 * row_bytes + qt],
                input[p_off + 6 * row_bytes + qt],
                input[p_off + 7 * row_bytes + qt],
            ]);
            let mut x = trans_bit_8x8(w);
            for elem in 0..8 {
                output[base + elem * E + j] = x as u8;
                x >>= 8;
            }
        }
    }
}

#[inline]
fn checked_nbytes(size: usize, elem_size: usize) -> Result<usize, BshufError> {
    if elem_size == 0 {
        return Err(BshufError::InvalidElemSize);
    }
    size.checked_mul(elem_size).ok_or(BshufError::Overflow)
}

/// Transpose bytes within elements (`size` elements of `elem_size` bytes).
///
/// Maps `input[i * elem_size + j]` to `output[j * size + i]` for
/// `i in 0..size`, `j in 0..elem_size`.
pub fn bshuf_trans_byte_elem(
    input: &[u8],
    output: &mut [u8],
    size: usize,
    elem_size: usize,
) -> Result<usize, BshufError> {
    let nbytes = checked_nbytes(size, elem_size)?;
    if input.len() < nbytes || output.len() < nbytes {
        return Err(BshufError::BufferTooSmall);
    }
    if nbytes == 0 {
        return Ok(0);
    }

    let size_mult8 = size - (size % 8);
    let mut ii = 0usize;
    while ii < size_mult8 {
        for jj in 0..elem_size {
            let out_base = jj * size + ii;
            let in_base = ii * elem_size + jj;
            for kk in 0..8 {
                output[out_base + kk] = input[in_base + kk * elem_size];
            }
        }
        ii += 8;
    }

    for i_rem in size_mult8..size {
        for jj in 0..elem_size {
            output[jj * size + i_rem] = input[i_rem * elem_size + jj];
        }
    }

    Ok(nbytes)
}

/// Transpose bits within groups of 8 bytes across the full `size * elem_size` buffer.
///
/// Requires `(size * elem_size) % 8 == 0`.
pub fn bshuf_trans_bit_byte(
    input: &[u8],
    output: &mut [u8],
    size: usize,
    elem_size: usize,
) -> Result<usize, BshufError> {
    let nbytes = checked_nbytes(size, elem_size)?;
    if nbytes % 8 != 0 {
        return Err(BshufError::SizeNotMult8);
    }
    if input.len() < nbytes || output.len() < nbytes {
        return Err(BshufError::BufferTooSmall);
    }
    if nbytes == 0 {
        return Ok(0);
    }

    let nbyte_bitrow = nbytes / 8;
    for ii in 0..nbyte_bitrow {
        let base = ii * 8;
        let word = u64::from_le_bytes([
            input[base],
            input[base + 1],
            input[base + 2],
            input[base + 3],
            input[base + 4],
            input[base + 5],
            input[base + 6],
            input[base + 7],
        ]);
        let mut x = trans_bit_8x8(word);
        for kk in 0..8 {
            output[kk * nbyte_bitrow + ii] = x as u8;
            x >>= 8;
        }
    }

    Ok(nbytes)
}

/// Transpose rows of shuffled bits (`size / 8` bytes each) from `(8, elem_size)`
/// into `(elem_size, 8)`.
///
/// Requires `size % 8 == 0`.
pub fn bshuf_trans_bitrow_eight(
    input: &[u8],
    output: &mut [u8],
    size: usize,
    elem_size: usize,
) -> Result<usize, BshufError> {
    let nbytes = checked_nbytes(size, elem_size)?;
    if size % 8 != 0 {
        return Err(BshufError::SizeNotMult8);
    }
    if input.len() < nbytes || output.len() < nbytes {
        return Err(BshufError::BufferTooSmall);
    }
    if nbytes == 0 {
        return Ok(0);
    }

    let nbyte_bitrow = size / 8;
    for ii in 0..8 {
        for jj in 0..elem_size {
            let src_off = (ii * elem_size + jj) * nbyte_bitrow;
            let dst_off = (jj * 8 + ii) * nbyte_bitrow;
            output[dst_off..dst_off + nbyte_bitrow]
                .copy_from_slice(&input[src_off..src_off + nbyte_bitrow]);
        }
    }

    Ok(nbytes)
}

/// Transpose bytes of bit-row-organized data (`8 * elem_size` rows of `size / 8` bytes)
/// into contiguous 8-element blocks.
///
/// Requires `size % 8 == 0`.
pub fn bshuf_trans_byte_bitrow(
    input: &[u8],
    output: &mut [u8],
    size: usize,
    elem_size: usize,
) -> Result<usize, BshufError> {
    let nbytes = checked_nbytes(size, elem_size)?;
    if size % 8 != 0 {
        return Err(BshufError::SizeNotMult8);
    }
    if input.len() < nbytes || output.len() < nbytes {
        return Err(BshufError::BufferTooSmall);
    }
    if nbytes == 0 {
        return Ok(0);
    }

    let nbyte_row = size / 8;
    let elem_stride = 8 * elem_size;
    for jj in 0..elem_size {
        for ii in 0..nbyte_row {
            let out_base = ii * elem_stride + jj * 8;
            for kk in 0..8 {
                output[out_base + kk] = input[(jj * 8 + kk) * nbyte_row + ii];
            }
        }
    }

    Ok(nbytes)
}

/// Unshuffle bits within bytes of 8-element blocks back to original element order.
///
/// Requires `size % 8 == 0`.
pub fn bshuf_shuffle_bit_eightelem(
    input: &[u8],
    output: &mut [u8],
    size: usize,
    elem_size: usize,
) -> Result<usize, BshufError> {
    let nbytes = checked_nbytes(size, elem_size)?;
    if size % 8 != 0 {
        return Err(BshufError::SizeNotMult8);
    }
    if input.len() < nbytes || output.len() < nbytes {
        return Err(BshufError::BufferTooSmall);
    }
    if nbytes == 0 {
        return Ok(0);
    }

    let stride = 8 * elem_size;
    let mut jj = 0usize;
    while jj < stride {
        let byte_idx = jj / 8;
        let mut ii = 0usize;
        while ii < nbytes {
            let base = ii + jj;
            let word = u64::from_le_bytes([
                input[base],
                input[base + 1],
                input[base + 2],
                input[base + 3],
                input[base + 4],
                input[base + 5],
                input[base + 6],
                input[base + 7],
            ]);
            let mut x = trans_bit_8x8(word);
            for kk in 0..8 {
                output[ii + byte_idx + kk * elem_size] = x as u8;
                x >>= 8;
            }
            ii += stride;
        }
        jj += 8;
    }

    Ok(nbytes)
}

/// Single-block forward bit-element transpose using a caller-supplied scratch buffer.
///
/// Requires `size % 8 == 0` and `scratch.len() >= size * elem_size`.
pub fn bshuf_trans_bit_elem_with_scratch(
    input: &[u8],
    output: &mut [u8],
    scratch: &mut [u8],
    size: usize,
    elem_size: usize,
) -> Result<usize, BshufError> {
    let nbytes = checked_nbytes(size, elem_size)?;
    if size % 8 != 0 {
        return Err(BshufError::SizeNotMult8);
    }
    if input.len() < nbytes || output.len() < nbytes || scratch.len() < nbytes {
        return Err(BshufError::BufferTooSmall);
    }
    if nbytes == 0 {
        return Ok(0);
    }

    #[cfg(feature = "rattle")]
    if let Some(done) = crate::rattle_bridge::try_trans_bit_elem(
        &input[..nbytes],
        &mut output[..nbytes],
        &mut scratch[..nbytes],
        size,
        elem_size,
    ) {
        return Ok(done);
    }

    match elem_size {
        2 => {
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                unsafe { avx2::trans_bit_elem_e2(&input[..nbytes], &mut output[..nbytes], size) };
                return Ok(nbytes);
            }
            trans_bit_elem_fused::<2>(input, output, size);
            return Ok(nbytes);
        }
        4 => {
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                unsafe { avx2::trans_bit_elem_e4(&input[..nbytes], &mut output[..nbytes], size) };
                return Ok(nbytes);
            }
            trans_bit_elem_fused::<4>(input, output, size);
            return Ok(nbytes);
        }
        8 => {
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                unsafe { avx2::trans_bit_elem_e8(&input[..nbytes], &mut output[..nbytes], size) };
                return Ok(nbytes);
            }
            trans_bit_elem_fused::<8>(input, output, size);
            return Ok(nbytes);
        }
        _ => {}
    }

    bshuf_trans_byte_elem(&input[..nbytes], &mut output[..nbytes], size, elem_size)?;
    bshuf_trans_bit_byte(&output[..nbytes], &mut scratch[..nbytes], size, elem_size)?;
    bshuf_trans_bitrow_eight(&scratch[..nbytes], &mut output[..nbytes], size, elem_size)?;
    Ok(nbytes)
}

/// Single-block forward bit-element transpose (`size % 8 == 0`).
///
/// Uses an 8 KiB stack scratch buffer whenever `size * elem_size <= 8192`
/// (which covers every default block size), avoiding heap allocation on the hot path.
pub fn bshuf_trans_bit_elem(
    input: &[u8],
    output: &mut [u8],
    size: usize,
    elem_size: usize,
) -> Result<usize, BshufError> {
    let nbytes = checked_nbytes(size, elem_size)?;
    if size % 8 != 0 {
        return Err(BshufError::SizeNotMult8);
    }
    if input.len() < nbytes || output.len() < nbytes {
        return Err(BshufError::BufferTooSmall);
    }
    if nbytes == 0 {
        return Ok(0);
    }

    if nbytes <= BSHUF_TARGET_BLOCK_SIZE_B {
        let mut stack_buf = [0u8; BSHUF_TARGET_BLOCK_SIZE_B];
        bshuf_trans_bit_elem_with_scratch(input, output, &mut stack_buf[..nbytes], size, elem_size)
    } else {
        let mut heap_buf = vec![0u8; nbytes];
        bshuf_trans_bit_elem_with_scratch(input, output, &mut heap_buf, size, elem_size)
    }
}

/// Single-block inverse bit-element transpose using a caller-supplied scratch buffer.
///
/// Requires `size % 8 == 0` and `scratch.len() >= size * elem_size`.
pub fn bshuf_untrans_bit_elem_with_scratch(
    input: &[u8],
    output: &mut [u8],
    scratch: &mut [u8],
    size: usize,
    elem_size: usize,
) -> Result<usize, BshufError> {
    let nbytes = checked_nbytes(size, elem_size)?;
    if size % 8 != 0 {
        return Err(BshufError::SizeNotMult8);
    }
    if input.len() < nbytes || output.len() < nbytes || scratch.len() < nbytes {
        return Err(BshufError::BufferTooSmall);
    }
    if nbytes == 0 {
        return Ok(0);
    }

    #[cfg(feature = "rattle")]
    if let Some(done) = crate::rattle_bridge::try_untrans_bit_elem(
        &input[..nbytes],
        &mut output[..nbytes],
        &mut scratch[..nbytes],
        size,
        elem_size,
    ) {
        return Ok(done);
    }

    match elem_size {
        2 => {
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                unsafe { avx2::untrans_bit_elem_e2(&input[..nbytes], &mut output[..nbytes], size) };
                return Ok(nbytes);
            }
            untrans_bit_elem_fused::<2>(input, output, size);
            return Ok(nbytes);
        }
        4 => {
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                unsafe { avx2::untrans_bit_elem_e4(&input[..nbytes], &mut output[..nbytes], size) };
                return Ok(nbytes);
            }
            untrans_bit_elem_fused::<4>(input, output, size);
            return Ok(nbytes);
        }
        8 => {
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                unsafe { avx2::untrans_bit_elem_e8(&input[..nbytes], &mut output[..nbytes], size) };
                return Ok(nbytes);
            }
            untrans_bit_elem_fused::<8>(input, output, size);
            return Ok(nbytes);
        }
        _ => {}
    }

    bshuf_trans_byte_bitrow(&input[..nbytes], &mut scratch[..nbytes], size, elem_size)?;
    bshuf_shuffle_bit_eightelem(&scratch[..nbytes], &mut output[..nbytes], size, elem_size)?;
    Ok(nbytes)
}

/// Single-block inverse bit-element transpose (`size % 8 == 0`).
///
/// Uses an 8 KiB stack scratch buffer whenever `size * elem_size <= 8192`.
pub fn bshuf_untrans_bit_elem(
    input: &[u8],
    output: &mut [u8],
    size: usize,
    elem_size: usize,
) -> Result<usize, BshufError> {
    let nbytes = checked_nbytes(size, elem_size)?;
    if size % 8 != 0 {
        return Err(BshufError::SizeNotMult8);
    }
    if input.len() < nbytes || output.len() < nbytes {
        return Err(BshufError::BufferTooSmall);
    }
    if nbytes == 0 {
        return Ok(0);
    }

    if nbytes <= BSHUF_TARGET_BLOCK_SIZE_B {
        let mut stack_buf = [0u8; BSHUF_TARGET_BLOCK_SIZE_B];
        bshuf_untrans_bit_elem_with_scratch(
            input,
            output,
            &mut stack_buf[..nbytes],
            size,
            elem_size,
        )
    } else {
        let mut heap_buf = vec![0u8; nbytes];
        bshuf_untrans_bit_elem_with_scratch(input, output, &mut heap_buf, size, elem_size)
    }
}

/// Blocked forward bitshuffle using a caller-supplied scratch buffer.
///
/// Pass `block_size == 0` to select [`bshuf_default_block_size`].
/// Any trailing `size % 8` elements are copied verbatim, matching upstream `bshuf_bitshuffle`.
pub fn bshuf_bitshuffle_with_scratch(
    input: &[u8],
    output: &mut [u8],
    scratch: &mut [u8],
    size: usize,
    elem_size: usize,
    block_size: usize,
) -> Result<usize, BshufError> {
    let nbytes = checked_nbytes(size, elem_size)?;
    let eff_block = if block_size == 0 {
        bshuf_default_block_size(elem_size)
    } else {
        block_size
    };
    if eff_block % BSHUF_BLOCKED_MULT != 0 {
        return Err(BshufError::BlockSizeNotMult8);
    }
    if input.len() < nbytes || output.len() < nbytes {
        return Err(BshufError::BufferTooSmall);
    }
    if nbytes == 0 {
        return Ok(0);
    }

    let n_full = size / eff_block;
    let rem = size % eff_block;
    let last_block = rem - (rem % BSHUF_BLOCKED_MULT);
    let max_block_elems = if n_full > 0 { eff_block } else { last_block };
    let needed_scratch = max_block_elems
        .checked_mul(elem_size)
        .ok_or(BshufError::Overflow)?;
    if scratch.len() < needed_scratch {
        return Err(BshufError::BufferTooSmall);
    }

    let block_bytes = eff_block
        .checked_mul(elem_size)
        .ok_or(BshufError::Overflow)?;
    let mut off = 0usize;
    for _ in 0..n_full {
        bshuf_trans_bit_elem_with_scratch(
            &input[off..off + block_bytes],
            &mut output[off..off + block_bytes],
            &mut scratch[..block_bytes],
            eff_block,
            elem_size,
        )?;
        off += block_bytes;
    }

    if last_block > 0 {
        let last_bytes = last_block * elem_size;
        bshuf_trans_bit_elem_with_scratch(
            &input[off..off + last_bytes],
            &mut output[off..off + last_bytes],
            &mut scratch[..last_bytes],
            last_block,
            elem_size,
        )?;
        off += last_bytes;
    }

    let leftover_bytes = (size % BSHUF_BLOCKED_MULT) * elem_size;
    if leftover_bytes > 0 {
        output[off..off + leftover_bytes].copy_from_slice(&input[off..off + leftover_bytes]);
    }

    Ok(nbytes)
}

/// Blocked forward bitshuffle (`block_size == 0` selects [`bshuf_default_block_size`]).
pub fn bshuf_bitshuffle(
    input: &[u8],
    output: &mut [u8],
    size: usize,
    elem_size: usize,
    block_size: usize,
) -> Result<usize, BshufError> {
    let nbytes = checked_nbytes(size, elem_size)?;
    let eff_block = if block_size == 0 {
        bshuf_default_block_size(elem_size)
    } else {
        block_size
    };
    if eff_block % BSHUF_BLOCKED_MULT != 0 {
        return Err(BshufError::BlockSizeNotMult8);
    }
    if input.len() < nbytes || output.len() < nbytes {
        return Err(BshufError::BufferTooSmall);
    }
    if nbytes == 0 {
        return Ok(0);
    }

    let n_full = size / eff_block;
    let rem = size % eff_block;
    let last_block = rem - (rem % BSHUF_BLOCKED_MULT);
    let max_block_elems = if n_full > 0 { eff_block } else { last_block };
    let needed_scratch = max_block_elems
        .checked_mul(elem_size)
        .ok_or(BshufError::Overflow)?;

    if needed_scratch <= BSHUF_TARGET_BLOCK_SIZE_B {
        let mut stack_buf = [0u8; BSHUF_TARGET_BLOCK_SIZE_B];
        bshuf_bitshuffle_with_scratch(
            input,
            output,
            &mut stack_buf[..needed_scratch],
            size,
            elem_size,
            eff_block,
        )
    } else {
        let mut heap_buf = vec![0u8; needed_scratch];
        bshuf_bitshuffle_with_scratch(input, output, &mut heap_buf, size, elem_size, eff_block)
    }
}

/// Blocked inverse bitunshuffle using a caller-supplied scratch buffer.
///
/// Pass `block_size == 0` to select [`bshuf_default_block_size`].
pub fn bshuf_bitunshuffle_with_scratch(
    input: &[u8],
    output: &mut [u8],
    scratch: &mut [u8],
    size: usize,
    elem_size: usize,
    block_size: usize,
) -> Result<usize, BshufError> {
    let nbytes = checked_nbytes(size, elem_size)?;
    let eff_block = if block_size == 0 {
        bshuf_default_block_size(elem_size)
    } else {
        block_size
    };
    if eff_block % BSHUF_BLOCKED_MULT != 0 {
        return Err(BshufError::BlockSizeNotMult8);
    }
    if input.len() < nbytes || output.len() < nbytes {
        return Err(BshufError::BufferTooSmall);
    }
    if nbytes == 0 {
        return Ok(0);
    }

    let n_full = size / eff_block;
    let rem = size % eff_block;
    let last_block = rem - (rem % BSHUF_BLOCKED_MULT);
    let max_block_elems = if n_full > 0 { eff_block } else { last_block };
    let needed_scratch = max_block_elems
        .checked_mul(elem_size)
        .ok_or(BshufError::Overflow)?;
    if scratch.len() < needed_scratch {
        return Err(BshufError::BufferTooSmall);
    }

    let block_bytes = eff_block
        .checked_mul(elem_size)
        .ok_or(BshufError::Overflow)?;
    let mut off = 0usize;
    for _ in 0..n_full {
        bshuf_untrans_bit_elem_with_scratch(
            &input[off..off + block_bytes],
            &mut output[off..off + block_bytes],
            &mut scratch[..block_bytes],
            eff_block,
            elem_size,
        )?;
        off += block_bytes;
    }

    if last_block > 0 {
        let last_bytes = last_block * elem_size;
        bshuf_untrans_bit_elem_with_scratch(
            &input[off..off + last_bytes],
            &mut output[off..off + last_bytes],
            &mut scratch[..last_bytes],
            last_block,
            elem_size,
        )?;
        off += last_bytes;
    }

    let leftover_bytes = (size % BSHUF_BLOCKED_MULT) * elem_size;
    if leftover_bytes > 0 {
        output[off..off + leftover_bytes].copy_from_slice(&input[off..off + leftover_bytes]);
    }

    Ok(nbytes)
}

/// Blocked inverse bitunshuffle (`block_size == 0` selects [`bshuf_default_block_size`]).
pub fn bshuf_bitunshuffle(
    input: &[u8],
    output: &mut [u8],
    size: usize,
    elem_size: usize,
    block_size: usize,
) -> Result<usize, BshufError> {
    let nbytes = checked_nbytes(size, elem_size)?;
    let eff_block = if block_size == 0 {
        bshuf_default_block_size(elem_size)
    } else {
        block_size
    };
    if eff_block % BSHUF_BLOCKED_MULT != 0 {
        return Err(BshufError::BlockSizeNotMult8);
    }
    if input.len() < nbytes || output.len() < nbytes {
        return Err(BshufError::BufferTooSmall);
    }
    if nbytes == 0 {
        return Ok(0);
    }

    let n_full = size / eff_block;
    let rem = size % eff_block;
    let last_block = rem - (rem % BSHUF_BLOCKED_MULT);
    let max_block_elems = if n_full > 0 { eff_block } else { last_block };
    let needed_scratch = max_block_elems
        .checked_mul(elem_size)
        .ok_or(BshufError::Overflow)?;

    if needed_scratch <= BSHUF_TARGET_BLOCK_SIZE_B {
        let mut stack_buf = [0u8; BSHUF_TARGET_BLOCK_SIZE_B];
        bshuf_bitunshuffle_with_scratch(
            input,
            output,
            &mut stack_buf[..needed_scratch],
            size,
            elem_size,
            eff_block,
        )
    } else {
        let mut heap_buf = vec![0u8; needed_scratch];
        bshuf_bitunshuffle_with_scratch(input, output, &mut heap_buf, size, elem_size, eff_block)
    }
}
