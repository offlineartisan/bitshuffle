/*
 * Arm B1 (Proved Rattle Opt) adapter for H5Z-bitshuffle (libh5bshuf.so).
 *
 * Replaces ONLY bshuf_trans_bit_elem and bshuf_untrans_bit_elem for
 * elem_size in {2, 4, 8} when runtime CPU detection confirms AVX2 support.
 * All other element sizes, non-AVX2 hosts, and error paths fall back to
 * the unmodified upstream stock_bshuf_{trans,untrans}_bit_elem.
 */

#include <stdint.h>
#include <stdlib.h>
#include "bitshuffle_internals.h"

extern int64_t stock_bshuf_trans_bit_elem(
    const void *in, void *out, const size_t size, const size_t elem_size);
extern int64_t stock_bshuf_untrans_bit_elem(
    const void *in, void *out, const size_t size, const size_t elem_size);

extern size_t bitshuffle_rattle_trans_e2_opt(
    const uint8_t *in_ptr, size_t in_len, uint8_t *out_ptr, size_t out_len, size_t size);
extern size_t bitshuffle_rattle_trans_e4_opt(
    const uint8_t *in_ptr, size_t in_len, uint8_t *out_ptr, size_t out_len, size_t size);
extern size_t bitshuffle_rattle_trans_e8_opt(
    const uint8_t *in_ptr, size_t in_len, uint8_t *out_ptr, size_t out_len, size_t size);

extern size_t bitshuffle_rattle_untrans_e2_opt(
    const uint8_t *in_ptr, size_t in_len, uint8_t *out_ptr, size_t out_len, size_t size);
extern size_t bitshuffle_rattle_untrans_e4_opt(
    const uint8_t *in_ptr, size_t in_len, uint8_t *out_ptr, size_t out_len, size_t size);
extern size_t bitshuffle_rattle_untrans_e8_opt(
    const uint8_t *in_ptr, size_t in_len, uint8_t *out_ptr, size_t out_len, size_t size);

static int g_has_avx2 = -1;

static inline int has_avx2(void) {
    if (__builtin_expect(g_has_avx2 < 0, 0)) {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_cpu_init();
        g_has_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
#else
        g_has_avx2 = 0;
#endif
    }
    return g_has_avx2;
}

const char *bshuf_demo_variant(void) {
    return "rattle-opt";
}

int64_t bshuf_trans_bit_elem(
    const void *in, void *out, const size_t size, const size_t elem_size) {
    if ((size % 8) != 0) {
        return -80;
    }
    if (size == 0) {
        return 0;
    }
    if (has_avx2()) {
        const size_t nbytes = size * elem_size;
        switch (elem_size) {
            case 2:
                return (int64_t)bitshuffle_rattle_trans_e2_opt(
                    (const uint8_t *)in, nbytes, (uint8_t *)out, nbytes, size);
            case 4:
                return (int64_t)bitshuffle_rattle_trans_e4_opt(
                    (const uint8_t *)in, nbytes, (uint8_t *)out, nbytes, size);
            case 8:
                return (int64_t)bitshuffle_rattle_trans_e8_opt(
                    (const uint8_t *)in, nbytes, (uint8_t *)out, nbytes, size);
            default:
                break;
        }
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
    if (has_avx2()) {
        const size_t nbytes = size * elem_size;
        switch (elem_size) {
            case 2:
                return (int64_t)bitshuffle_rattle_untrans_e2_opt(
                    (const uint8_t *)in, nbytes, (uint8_t *)out, nbytes, size);
            case 4:
                return (int64_t)bitshuffle_rattle_untrans_e4_opt(
                    (const uint8_t *)in, nbytes, (uint8_t *)out, nbytes, size);
            case 8:
                return (int64_t)bitshuffle_rattle_untrans_e8_opt(
                    (const uint8_t *)in, nbytes, (uint8_t *)out, nbytes, size);
            default:
                break;
        }
    }
    return stock_bshuf_untrans_bit_elem(in, out, size, elem_size);
}
