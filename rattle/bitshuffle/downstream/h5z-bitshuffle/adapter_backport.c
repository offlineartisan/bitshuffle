/*
 * Arm B2 (Pure-Rust Backport, zero Rattle dep) adapter for H5Z-bitshuffle.
 *
 * Forwards bshuf_trans_bit_elem and bshuf_untrans_bit_elem (elem_size 2, 4, 8)
 * to libbitshuffle_backport_ffi.a (which performs runtime AVX2 detection with
 * a portable safe-Rust fallback). Unsupported element sizes fall back to the
 * unmodified upstream stock implementation.
 */

#include <stdint.h>
#include <stdlib.h>
#include "bitshuffle_internals.h"

extern int64_t stock_bshuf_trans_bit_elem(
    const void *in, void *out, const size_t size, const size_t elem_size);
extern int64_t stock_bshuf_untrans_bit_elem(
    const void *in, void *out, const size_t size, const size_t elem_size);

extern int64_t bitshuffle_backport_trans_bit_elem(
    const uint8_t *in_ptr, uint8_t *out_ptr, size_t size, size_t elem_size);
extern int64_t bitshuffle_backport_untrans_bit_elem(
    const uint8_t *in_ptr, uint8_t *out_ptr, size_t size, size_t elem_size);

const char *bshuf_demo_variant(void) {
    return "rust-backport";
}

int64_t bshuf_trans_bit_elem(
    const void *in, void *out, const size_t size, const size_t elem_size) {
    if ((size % 8) != 0) {
        return -80;
    }
    if (size == 0) {
        return 0;
    }
    if (elem_size == 2 || elem_size == 4 || elem_size == 8) {
        return bitshuffle_backport_trans_bit_elem(
            (const uint8_t *)in, (uint8_t *)out, size, elem_size);
    }
    return stock_bshuf_trans_bit_elem(in, out, size, elem_size);
}

int64_t bshuf_untrans_bit_elem(
    const void *in, void *out, const size_t size, const size_t elem_size) {
    if ((size % 8) != 0) {
        return -80;
    }
    if (size == 0) {
        return 0;
    }
    if (elem_size == 2 || elem_size == 4 || elem_size == 8) {
        return bitshuffle_backport_untrans_bit_elem(
            (const uint8_t *)in, (uint8_t *)out, size, elem_size);
    }
    return stock_bshuf_untrans_bit_elem(in, out, size, elem_size);
}
