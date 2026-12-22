/*
 * Gate-P profiling shim for H5Z-bitshuffle (stock-sse2 + nanosecond timing).
 *
 * Wraps stock_bshuf_trans_bit_elem and stock_bshuf_untrans_bit_elem with
 * CLOCK_MONOTONIC accumulation to measure the exact share f of end-to-end
 * HDF5 filter time spent inside the replaced bitshuffle kernels.
 */

#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#include "bitshuffle_internals.h"

extern int64_t stock_bshuf_trans_bit_elem(
    const void *in, void *out, const size_t size, const size_t elem_size);
extern int64_t stock_bshuf_untrans_bit_elem(
    const void *in, void *out, const size_t size, const size_t elem_size);

static uint64_t g_trans_ns = 0;
static uint64_t g_untrans_ns = 0;
static uint64_t g_trans_calls = 0;
static uint64_t g_untrans_calls = 0;

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

const char *bshuf_demo_variant(void) {
    return "stock-profile";
}

void bshuf_prof_reset(void) {
    g_trans_ns = 0;
    g_untrans_ns = 0;
    g_trans_calls = 0;
    g_untrans_calls = 0;
}

uint64_t bshuf_prof_trans_ns(void) { return g_trans_ns; }
uint64_t bshuf_prof_untrans_ns(void) { return g_untrans_ns; }
uint64_t bshuf_prof_trans_calls(void) { return g_trans_calls; }
uint64_t bshuf_prof_untrans_calls(void) { return g_untrans_calls; }

int64_t bshuf_trans_bit_elem(
    const void *in, void *out, const size_t size, const size_t elem_size) {
    uint64_t t0 = now_ns();
    int64_t r = stock_bshuf_trans_bit_elem(in, out, size, elem_size);
    g_trans_ns += now_ns() - t0;
    g_trans_calls += 1;
    return r;
}

int64_t bshuf_untrans_bit_elem(
    const void *in, void *out, const size_t size, const size_t elem_size) {
    uint64_t t0 = now_ns();
    int64_t r = stock_bshuf_untrans_bit_elem(in, out, size, elem_size);
    g_untrans_ns += now_ns() - t0;
    g_untrans_calls += 1;
    return r;
}
