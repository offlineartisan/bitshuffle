/*
 * H5Z-bitshuffle Downstream Test & Benchmark Driver (Gates R, P, M).
 *
 * Links unmodified system libhdf5.so and dynamically loads libh5bshuf.so
 * (filter ID 32008) strictly via HDF5_PLUGIN_PATH.
 *
 * Subcommands:
 *   generate <data_dir>
 *       Creates deterministic EIGER-like u16/u32 detector frames and f64
 *       scientific field (.h5 uncompressed chunked + .bin raw reference).
 *
 *   test-plugin <plugin_so> [ref_so]
 *       Verifies H5PL filter ID 32008, exact 0-diff-byte lossless round-trip
 *       across elem_size in {1, 2, 4, 8, 16} (direct, blocked, bslz4, edge
 *       patterns), and exact byte-for-byte parity against ref_so if given.
 *
 *   worker <data_dir>
 *       Persistent stdin/stdout JSON-line worker for interleaved Gate R,
 *       Gate P, and Gate M (HDF5 C API H5Dwrite / H5Dread) measurements
 *       with Linux user-space perf_event_open hardware PMU counters.
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <hdf5.h>
#include <linux/perf_event.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define BSHUF_H5FILTER 32008
#define BSHUF_H5_COMPRESS_LZ4 2

typedef int64_t (*fn_trans_t)(const void *, void *, size_t, size_t);
typedef int64_t (*fn_blocked_t)(const void *, void *, size_t, size_t, size_t);
typedef size_t (*fn_bound_t)(size_t, size_t, size_t);
typedef int (*fn_int_void_t)(void);
typedef const char *(*fn_str_void_t)(void);
typedef void (*fn_void_void_t)(void);
typedef uint64_t (*fn_u64_void_t)(void);

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* ---------------- Deterministic PRNG (xorshift64*) ---------------- */
static inline uint64_t xs64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

/* ---------------- Hardware PMU counters (perf_event_open) ---------------- */
typedef struct {
    int fd_cycles;
    int fd_instr;
} pmu_t;

static int open_pmu_counter(uint64_t config) {
    struct perf_event_attr pe;
    memset(&pe, 0, sizeof(pe));
    pe.type = PERF_TYPE_HARDWARE;
    pe.size = sizeof(pe);
    pe.config = config;
    pe.disabled = 1;
    pe.exclude_kernel = 1;
    pe.exclude_hv = 1;
    return (int)syscall(__NR_perf_event_open, &pe, 0, -1, -1, 0);
}

static void pmu_init(pmu_t *p) {
    p->fd_cycles = open_pmu_counter(PERF_COUNT_HW_CPU_CYCLES);
    p->fd_instr = open_pmu_counter(PERF_COUNT_HW_INSTRUCTIONS);
}

static void pmu_start(pmu_t *p) {
    if (p->fd_cycles >= 0) {
        ioctl(p->fd_cycles, PERF_EVENT_IOC_RESET, 0);
        ioctl(p->fd_cycles, PERF_EVENT_IOC_ENABLE, 0);
    }
    if (p->fd_instr >= 0) {
        ioctl(p->fd_instr, PERF_EVENT_IOC_RESET, 0);
        ioctl(p->fd_instr, PERF_EVENT_IOC_ENABLE, 0);
    }
}

static void pmu_stop(pmu_t *p, uint64_t *cycles, uint64_t *instr) {
    *cycles = 0;
    *instr = 0;
    if (p->fd_cycles >= 0) {
        ioctl(p->fd_cycles, PERF_EVENT_IOC_DISABLE, 0);
        if (read(p->fd_cycles, cycles, sizeof(*cycles)) != sizeof(*cycles)) *cycles = 0;
    }
    if (p->fd_instr >= 0) {
        ioctl(p->fd_instr, PERF_EVENT_IOC_DISABLE, 0);
        if (read(p->fd_instr, instr, sizeof(*instr)) != sizeof(*instr)) *instr = 0;
    }
}

static void pmu_close(pmu_t *p) {
    if (p->fd_cycles >= 0) close(p->fd_cycles);
    if (p->fd_instr >= 0) close(p->fd_instr);
    p->fd_cycles = -1;
    p->fd_instr = -1;
}

/* ---------------- Dataset specs (all 16 MiB) ---------------- */
typedef struct {
    const char *name;
    size_t nframes;
    size_t ny;
    size_t nx;
    size_t elem_size;
    int is_float;
} ds_spec_t;

static const ds_spec_t DATASETS[] = {
    {"eiger_u16", 64, 512, 512, 2, 0},
    {"eiger_u32", 32, 512, 512, 4, 0},
    {"sci_f64",   32, 256, 512, 8, 1},
};
static const size_t N_DATASETS = sizeof(DATASETS) / sizeof(DATASETS[0]);

static hid_t spec_h5_type(const ds_spec_t *s) {
    if (s->is_float && s->elem_size == 8) return H5T_NATIVE_DOUBLE;
    if (s->elem_size == 2) return H5T_NATIVE_UINT16;
    if (s->elem_size == 4) return H5T_NATIVE_UINT32;
    return H5T_NATIVE_UINT64;
}

static void fill_eiger_u16(uint16_t *buf, size_t nf, size_t ny, size_t nx) {
    uint64_t rng = 0x20261221E16E0016ULL;
    for (size_t f = 0; f < nf; f++) {
        uint16_t *frame = buf + f * ny * nx;
        /* Sparse low-count Poisson-like background + radial gradient */
        for (size_t y = 0; y < ny; y++) {
            for (size_t x = 0; x < nx; x++) {
                uint64_t r = xs64(&rng);
                uint32_t bg = (r & 0x7) == 0 ? (uint32_t)((r >> 8) & 0xF) : (uint32_t)((r >> 16) & 0x3);
                frame[y * nx + x] = (uint16_t)bg;
            }
        }
        /* Synthetic Bragg diffraction peaks */
        for (int p = 0; p < 24; p++) {
            int cy = (int)(xs64(&rng) % (ny - 16)) + 8;
            int cx = (int)(xs64(&rng) % (nx - 16)) + 8;
            uint32_t amp = 2000 + (uint32_t)(xs64(&rng) % 28000);
            for (int dy = -6; dy <= 6; dy++) {
                for (int dx = -6; dx <= 6; dx++) {
                    int d2 = dy * dy + dx * dx;
                    if (d2 <= 36) {
                        uint32_t add = amp / (uint32_t)(1 + d2 * 2);
                        uint32_t v = frame[(cy + dy) * nx + (cx + dx)] + add;
                        frame[(cy + dy) * nx + (cx + dx)] = (uint16_t)(v > 65000 ? 65000 : v);
                    }
                }
            }
        }
        /* EIGER inter-module dead-pixel gap bands (0xFFFF) */
        for (size_t x = 0; x < nx; x++) {
            for (size_t dy = 0; dy < 4; dy++) {
                frame[(254 + dy) * nx + x] = 0xFFFF;
            }
        }
    }
}

static void fill_eiger_u32(uint32_t *buf, size_t nf, size_t ny, size_t nx) {
    uint64_t rng = 0x20261221E16E0032ULL;
    for (size_t f = 0; f < nf; f++) {
        uint32_t *frame = buf + f * ny * nx;
        for (size_t y = 0; y < ny; y++) {
            for (size_t x = 0; x < nx; x++) {
                uint64_t r = xs64(&rng);
                uint32_t bg = (r & 0x3) == 0 ? (uint32_t)((r >> 8) & 0x7F) : (uint32_t)((r >> 16) & 0x1F);
                frame[y * nx + x] = bg;
            }
        }
        for (int p = 0; p < 24; p++) {
            int cy = (int)(xs64(&rng) % (ny - 16)) + 8;
            int cx = (int)(xs64(&rng) % (nx - 16)) + 8;
            uint32_t amp = 50000 + (uint32_t)(xs64(&rng) % 1500000);
            for (int dy = -6; dy <= 6; dy++) {
                for (int dx = -6; dx <= 6; dx++) {
                    int d2 = dy * dy + dx * dx;
                    if (d2 <= 36) {
                        frame[(cy + dy) * nx + (cx + dx)] += amp / (uint32_t)(1 + d2 * 2);
                    }
                }
            }
        }
        for (size_t x = 0; x < nx; x++) {
            for (size_t dy = 0; dy < 4; dy++) {
                frame[(254 + dy) * nx + x] = 0xFFFFFFFFU;
            }
        }
    }
}

static void fill_sci_f64(double *buf, size_t nf, size_t ny, size_t nx) {
    uint64_t rng = 0x20261221F6400064ULL;
    for (size_t f = 0; f < nf; f++) {
        double *frame = buf + f * ny * nx;
        double phase = 0.25 * (double)f;
        for (size_t y = 0; y < ny; y++) {
            double fy = ((double)y - 0.5 * (double)ny) / (double)ny;
            for (size_t x = 0; x < nx; x++) {
                double fx = ((double)x - 0.5 * (double)nx) / (double)nx;
                double r2 = fx * fx + fy * fy;
                double val = 280.0 + 15.0 * exp(-4.0 * r2) * cos(6.0 * fx + phase);
                double jitter = ((double)(int64_t)(xs64(&rng) & 0xFF) - 128.0) * 1e-4;
                frame[y * nx + x] = val + jitter;
            }
        }
    }
}

static int cmd_generate(const char *data_dir) {
    for (size_t i = 0; i < N_DATASETS; i++) {
        const ds_spec_t *s = &DATASETS[i];
        size_t nelems = s->nframes * s->ny * s->nx;
        size_t nbytes = nelems * s->elem_size;
        void *buf = malloc(nbytes);
        if (!buf) {
            fprintf(stderr, "OOM allocating %zu bytes\n", nbytes);
            return 1;
        }
        if (strcmp(s->name, "eiger_u16") == 0) {
            fill_eiger_u16((uint16_t *)buf, s->nframes, s->ny, s->nx);
        } else if (strcmp(s->name, "eiger_u32") == 0) {
            fill_eiger_u32((uint32_t *)buf, s->nframes, s->ny, s->nx);
        } else {
            fill_sci_f64((double *)buf, s->nframes, s->ny, s->nx);
        }

        char bin_path[1024], h5_path[1024];
        snprintf(bin_path, sizeof(bin_path), "%s/%s.bin", data_dir, s->name);
        snprintf(h5_path, sizeof(h5_path), "%s/%s.h5", data_dir, s->name);

        FILE *fp = fopen(bin_path, "wb");
        if (!fp || fwrite(buf, 1, nbytes, fp) != nbytes) {
            fprintf(stderr, "Failed writing %s\n", bin_path);
            free(buf);
            return 1;
        }
        fclose(fp);

        hid_t fid = H5Fcreate(h5_path, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
        hsize_t dims[3] = {s->nframes, s->ny, s->nx};
        hsize_t cdims[3] = {1, s->ny, s->nx};
        hid_t sid = H5Screate_simple(3, dims, NULL);
        hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
        H5Pset_chunk(dcpl, 3, cdims);
        hid_t dtype = spec_h5_type(s);
        hid_t did = H5Dcreate2(fid, "/data", dtype, sid, H5P_DEFAULT, dcpl, H5P_DEFAULT);
        if (H5Dwrite(did, dtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf) < 0) {
            fprintf(stderr, "H5Dwrite failed for %s\n", h5_path);
            return 1;
        }
        H5Dclose(did);
        H5Pclose(dcpl);
        H5Sclose(sid);
        H5Fclose(fid);
        free(buf);
        printf("Generated %s (%zu bytes)\n", h5_path, nbytes);
    }
    return 0;
}

/* ---------------- Direct C plugin verification ---------------- */
static int cmd_test_plugin(const char *plugin_so, const char *ref_so) {
    void *h = dlopen(plugin_so, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", plugin_so, dlerror());
        return 1;
    }
    fn_trans_t trans = (fn_trans_t)dlsym(h, "bshuf_trans_bit_elem");
    fn_trans_t untrans = (fn_trans_t)dlsym(h, "bshuf_untrans_bit_elem");
    fn_blocked_t bshuf = (fn_blocked_t)dlsym(h, "bshuf_bitshuffle");
    fn_blocked_t bunshuf = (fn_blocked_t)dlsym(h, "bshuf_bitunshuffle");
    fn_blocked_t clz4 = (fn_blocked_t)dlsym(h, "bshuf_compress_lz4");
    fn_blocked_t dlz4 = (fn_blocked_t)dlsym(h, "bshuf_decompress_lz4");
    fn_bound_t clz4_bound = (fn_bound_t)dlsym(h, "bshuf_compress_lz4_bound");
    void *h5_info_fn = dlsym(h, "H5PLget_plugin_info");
    if (!trans || !untrans || !bshuf || !bunshuf || !clz4 || !dlz4 || !clz4_bound || !h5_info_fn) {
        fprintf(stderr, "Missing required symbols in %s\n", plugin_so);
        return 1;
    }

    void *href = NULL;
    fn_trans_t ref_trans = NULL;
    fn_blocked_t ref_clz4 = NULL;
    if (ref_so) {
        href = dlopen(ref_so, RTLD_NOW | RTLD_LOCAL);
        if (!href) {
            fprintf(stderr, "dlopen(%s) failed: %s\n", ref_so, dlerror());
            return 1;
        }
        ref_trans = (fn_trans_t)dlsym(href, "bshuf_trans_bit_elem");
        ref_clz4 = (fn_blocked_t)dlsym(href, "bshuf_compress_lz4");
    }

    const size_t elem_sizes[] = {1, 2, 4, 8, 16};
    const size_t block_counts[] = {8, 16, 24, 64, 128, 1024, 2048, 4096, 4104};
    const size_t full_counts[] = {7, 8, 13, 128, 1029, 4096, 8199, 65536};
    uint64_t rng = 0xCAFEBABE12345678ULL;
    size_t total_checked_bytes = 0;

    for (size_t ei = 0; ei < sizeof(elem_sizes) / sizeof(elem_sizes[0]); ei++) {
        size_t es = elem_sizes[ei];
        for (size_t si = 0; si < sizeof(block_counts) / sizeof(block_counts[0]); si++) {
            size_t n = block_counts[si];
            size_t nb = n * es;
            uint8_t *in = malloc(nb);
            uint8_t *shuf = malloc(nb);
            uint8_t *out = malloc(nb);
            uint8_t *ref = malloc(nb);
            for (size_t k = 0; k < nb; k++) in[k] = (uint8_t)(xs64(&rng) & 0xFF);
            if (si == 0) memset(in, 0x00, nb);
            if (si == 1) memset(in, 0xFF, nb);

            int64_t r1 = trans(in, shuf, n, es);
            int64_t r2 = untrans(shuf, out, n, es);
            if (r1 != (int64_t)nb || r2 != (int64_t)nb || memcmp(in, out, nb) != 0) {
                fprintf(stderr, "FAIL trans/untrans round-trip es=%zu n=%zu\n", es, n);
                return 1;
            }
            if (ref_trans) {
                int64_t rr = ref_trans(in, ref, n, es);
                if (rr != (int64_t)nb || memcmp(shuf, ref, nb) != 0) {
                    fprintf(stderr, "FAIL trans parity vs ref es=%zu n=%zu\n", es, n);
                    return 1;
                }
            }
            total_checked_bytes += nb;
            free(in); free(shuf); free(out); free(ref);
        }

        for (size_t si = 0; si < sizeof(full_counts) / sizeof(full_counts[0]); si++) {
            size_t n = full_counts[si];
            size_t nb = n * es;
            size_t cbound = clz4_bound(n, es, 0);
            uint8_t *in = malloc(nb);
            uint8_t *shuf = malloc(nb);
            uint8_t *out = malloc(nb);
            uint8_t *comp = malloc(cbound);
            uint8_t *comp_ref = malloc(cbound);
            for (size_t k = 0; k < nb; k++) in[k] = (uint8_t)(xs64(&rng) & 0xFF);

            int64_t r1 = bshuf(in, shuf, n, es, 0);
            int64_t r2 = bunshuf(shuf, out, n, es, 0);
            if (r1 != (int64_t)nb || r2 != (int64_t)nb || memcmp(in, out, nb) != 0) {
                fprintf(stderr, "FAIL blocked bshuf round-trip es=%zu n=%zu\n", es, n);
                return 1;
            }
            memset(out, 0xAA, nb);
            int64_t c1 = clz4(in, comp, n, es, 0);
            if (c1 < 0) {
                fprintf(stderr, "FAIL compress_lz4 es=%zu n=%zu err=%lld\n", es, n, (long long)c1);
                return 1;
            }
            int64_t d1 = dlz4(comp, out, n, es, 0);
            if (d1 != c1 || memcmp(in, out, nb) != 0) {
                fprintf(stderr, "FAIL decompress_lz4 round-trip es=%zu n=%zu\n", es, n);
                return 1;
            }
            if (ref_clz4) {
                int64_t cr = ref_clz4(in, comp_ref, n, es, 0);
                if (cr != c1 || memcmp(comp, comp_ref, (size_t)c1) != 0) {
                    fprintf(stderr, "FAIL compress_lz4 parity vs ref es=%zu n=%zu\n", es, n);
                    return 1;
                }
            }
            total_checked_bytes += nb * 2;
            free(in); free(shuf); free(out); free(comp); free(comp_ref);
        }
    }

    printf("PASS test-plugin %s (checked_bytes=%zu, diff_bytes=0)\n", plugin_so, total_checked_bytes);
    if (href) dlclose(href);
    dlclose(h);
    return 0;
}

/* ---------------- Persistent worker (Gates R, P, M) ---------------- */
static int find_mapped_path(const char *needle, char *out, size_t out_sz) {
    FILE *fp = fopen("/proc/self/maps", "r");
    if (!fp) return 0;
    char line[2048];
    int found = 0;
    while (fgets(line, sizeof(line), fp)) {
        if (strstr(line, needle)) {
            char *p = strchr(line, '/');
            if (p) {
                size_t len = strlen(p);
                while (len > 0 && (p[len - 1] == '\n' || p[len - 1] == '\r')) p[--len] = '\0';
                snprintf(out, out_sz, "%s", p);
                found = 1;
                break;
            }
        }
    }
    fclose(fp);
    return found;
}

static int trigger_hdf5_plugin_load(void) {
    uint16_t src[128], dst[128];
    for (int i = 0; i < 128; i++) src[i] = (uint16_t)(i * 17);
    hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
    H5Pset_fapl_core(fapl, 65536, 0);
    hid_t fid = H5Fcreate("probe.h5", H5F_ACC_TRUNC, H5P_DEFAULT, fapl);
    hsize_t dims[1] = {128};
    hid_t sid = H5Screate_simple(1, dims, NULL);
    hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
    H5Pset_chunk(dcpl, 1, dims);
    unsigned int cd[2] = {0, BSHUF_H5_COMPRESS_LZ4};
    if (H5Pset_filter(dcpl, BSHUF_H5FILTER, H5Z_FLAG_MANDATORY, 2, cd) < 0) return -1;
    hid_t did = H5Dcreate2(fid, "/probe", H5T_NATIVE_UINT16, sid, H5P_DEFAULT, dcpl, H5P_DEFAULT);
    if (did < 0) return -1;
    if (H5Dwrite(did, H5T_NATIVE_UINT16, H5S_ALL, H5S_ALL, H5P_DEFAULT, src) < 0) return -1;
    if (H5Dread(did, H5T_NATIVE_UINT16, H5S_ALL, H5S_ALL, H5P_DEFAULT, dst) < 0) return -1;
    H5Dclose(did);
    H5Pclose(dcpl);
    H5Sclose(sid);
    H5Fclose(fid);
    H5Pclose(fapl);
    return memcmp(src, dst, sizeof(src)) == 0 ? 0 : -1;
}

static const ds_spec_t *find_dataset(const char *name, size_t *idx_out) {
    for (size_t i = 0; i < N_DATASETS; i++) {
        if (strcmp(DATASETS[i].name, name) == 0) {
            if (idx_out) *idx_out = i;
            return &DATASETS[i];
        }
    }
    return NULL;
}

static int cmd_worker(const char *data_dir) {
    if (trigger_hdf5_plugin_load() != 0) {
        fprintf(stderr, "Failed to load H5Z-bitshuffle plugin (32008) via HDF5_PLUGIN_PATH\n");
        return 1;
    }

    char plugin_path[1024] = "";
    char rattle_path[1024] = "";
    if (!find_mapped_path("libh5bshuf.so", plugin_path, sizeof(plugin_path))) {
        fprintf(stderr, "libh5bshuf.so not found in /proc/self/maps after H5Dwrite\n");
        return 1;
    }
    find_mapped_path("libbitshuffle_rattle.so", rattle_path, sizeof(rattle_path));

    void *h = dlopen(plugin_path, RTLD_NOLOAD | RTLD_LAZY);
    if (!h) {
        fprintf(stderr, "dlopen(RTLD_NOLOAD, %s) failed: %s\n", plugin_path, dlerror());
        return 1;
    }

    fn_trans_t fn_trans = (fn_trans_t)dlsym(h, "bshuf_trans_bit_elem");
    fn_trans_t fn_untrans = (fn_trans_t)dlsym(h, "bshuf_untrans_bit_elem");
    fn_int_void_t fn_sse2 = (fn_int_void_t)dlsym(h, "bshuf_using_SSE2");
    fn_int_void_t fn_avx2 = (fn_int_void_t)dlsym(h, "bshuf_using_AVX2");
    fn_str_void_t fn_variant = (fn_str_void_t)dlsym(h, "bshuf_demo_variant");

    fn_void_void_t prof_reset = (fn_void_void_t)dlsym(h, "bshuf_prof_reset");
    fn_u64_void_t prof_trans_ns = (fn_u64_void_t)dlsym(h, "bshuf_prof_trans_ns");
    fn_u64_void_t prof_untrans_ns = (fn_u64_void_t)dlsym(h, "bshuf_prof_untrans_ns");
    fn_u64_void_t prof_trans_calls = (fn_u64_void_t)dlsym(h, "bshuf_prof_trans_calls");
    fn_u64_void_t prof_untrans_calls = (fn_u64_void_t)dlsym(h, "bshuf_prof_untrans_calls");

    int using_sse2 = fn_sse2 ? fn_sse2() : -1;
    int using_avx2 = fn_avx2 ? fn_avx2() : -1;
    const char *variant = fn_variant ? fn_variant() : (using_avx2 ? "stock-avx2" : "stock-sse2");

    /* Preload datasets */
    uint8_t *ds_bufs[3] = {NULL, NULL, NULL};
    size_t ds_bytes[3] = {0, 0, 0};
    for (size_t i = 0; i < N_DATASETS; i++) {
        const ds_spec_t *s = &DATASETS[i];
        ds_bytes[i] = s->nframes * s->ny * s->nx * s->elem_size;
        ds_bufs[i] = malloc(ds_bytes[i]);
        char p[1024];
        snprintf(p, sizeof(p), "%s/%s.bin", data_dir, s->name);
        FILE *fp = fopen(p, "rb");
        if (!fp || fread(ds_bufs[i], 1, ds_bytes[i], fp) != ds_bytes[i]) {
            fprintf(stderr, "Failed reading %s\n", p);
            return 1;
        }
        fclose(fp);
    }

    uint8_t *scratch_a = malloc(32 * 1024 * 1024);
    uint8_t *scratch_b = malloc(32 * 1024 * 1024);
    pmu_t pmu;
    pmu_init(&pmu);

    printf("{\"ready\":true,\"plugin_path\":\"%s\",\"rattle_path\":\"%s\",\"variant\":\"%s\",\"using_sse2\":%d,\"using_avx2\":%d}\n",
           plugin_path, rattle_path, variant, using_sse2, using_avx2);
    fflush(stdout);

    char line[512];
    while (fgets(line, sizeof(line), stdin)) {
        char cmd[64] = "";
        if (sscanf(line, "%63s", cmd) != 1) continue;
        if (strcmp(cmd, "quit") == 0) break;

        if (strcmp(cmd, "gate_r") == 0) {
            char ds_name[64];
            int reps = 1;
            if (sscanf(line, "%*s %63s %d", ds_name, &reps) < 1) continue;
            size_t idx = 0;
            const ds_spec_t *s = find_dataset(ds_name, &idx);
            if (!s) {
                printf("{\"error\":\"unknown dataset\"}\n");
                fflush(stdout);
                continue;
            }
            const size_t es = s->elem_size;
            const size_t nbytes = ds_bytes[idx];
            const size_t blk_bytes = 8192;
            const size_t blk_elems = blk_bytes / es;
            const size_t nblocks = nbytes / blk_bytes;
            const uint8_t *src = ds_bufs[idx];

            /* Forward trans_bit_elem over 16 MiB in 8 KiB default blocks */
            uint64_t cyc_t = 0, ins_t = 0;
            pmu_start(&pmu);
            uint64_t t0 = now_ns();
            for (int r = 0; r < reps; r++) {
                for (size_t b = 0; b < nblocks; b++) {
                    fn_trans(src + b * blk_bytes, scratch_a + b * blk_bytes, blk_elems, es);
                }
            }
            uint64_t trans_ns = now_ns() - t0;
            pmu_stop(&pmu, &cyc_t, &ins_t);

            /* Inverse untrans_bit_elem over 16 MiB in 8 KiB default blocks */
            uint64_t cyc_u = 0, ins_u = 0;
            pmu_start(&pmu);
            uint64_t u0 = now_ns();
            for (int r = 0; r < reps; r++) {
                for (size_t b = 0; b < nblocks; b++) {
                    fn_untrans(scratch_a + b * blk_bytes, scratch_b + b * blk_bytes, blk_elems, es);
                }
            }
            uint64_t untrans_ns = now_ns() - u0;
            pmu_stop(&pmu, &cyc_u, &ins_u);

            int ok = (memcmp(src, scratch_b, nbytes) == 0) ? 1 : 0;
            printf("{\"ok\":%d,\"dataset\":\"%s\",\"elem_size\":%zu,\"bytes\":%zu,\"reps\":%d,"
                   "\"trans_ns\":%llu,\"trans_cycles\":%llu,\"trans_instructions\":%llu,"
                   "\"untrans_ns\":%llu,\"untrans_cycles\":%llu,\"untrans_instructions\":%llu}\n",
                   ok, s->name, es, nbytes * (size_t)reps, reps,
                   (unsigned long long)trans_ns, (unsigned long long)cyc_t, (unsigned long long)ins_t,
                   (unsigned long long)untrans_ns, (unsigned long long)cyc_u, (unsigned long long)ins_u);
            fflush(stdout);
        } else if (strcmp(cmd, "h5_rw") == 0) {
            char ds_name[64], mode[32];
            if (sscanf(line, "%*s %63s %31s", ds_name, mode) != 2) continue;
            size_t idx = 0;
            const ds_spec_t *s = find_dataset(ds_name, &idx);
            if (!s) {
                printf("{\"error\":\"unknown dataset\"}\n");
                fflush(stdout);
                continue;
            }
            unsigned int cd[2] = {0, (strcmp(mode, "bslz4") == 0) ? BSHUF_H5_COMPRESS_LZ4 : 0};
            hsize_t dims[3] = {s->nframes, s->ny, s->nx};
            hsize_t cdims[3] = {1, s->ny, s->nx};
            hid_t dtype = spec_h5_type(s);

            hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
            H5Pset_fapl_core(fapl, 40 * 1024 * 1024, 0);
            hid_t fid = H5Fcreate("bench_mem.h5", H5F_ACC_TRUNC, H5P_DEFAULT, fapl);
            hid_t sid = H5Screate_simple(3, dims, NULL);
            hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
            H5Pset_chunk(dcpl, 3, cdims);
            H5Pset_filter(dcpl, BSHUF_H5FILTER, H5Z_FLAG_MANDATORY, 2, cd);
            hid_t did = H5Dcreate2(fid, "/data", dtype, sid, H5P_DEFAULT, dcpl, H5P_DEFAULT);

            /* Disable chunk cache so H5Dread always decompresses every chunk */
            hid_t dapl = H5Pcreate(H5P_DATASET_ACCESS);
            H5Pset_chunk_cache(dapl, 0, 0, 0.0);

            if (prof_reset) prof_reset();
            uint64_t w_cyc = 0, w_ins = 0;
            pmu_start(&pmu);
            uint64_t wt0 = now_ns();
            herr_t werr = H5Dwrite(did, dtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, ds_bufs[idx]);
            H5Fflush(fid, H5F_SCOPE_LOCAL);
            uint64_t write_ns = now_ns() - wt0;
            pmu_stop(&pmu, &w_cyc, &w_ins);
            uint64_t prof_w_ns = prof_trans_ns ? prof_trans_ns() : 0;
            uint64_t prof_w_calls = prof_trans_calls ? prof_trans_calls() : 0;
            hsize_t storage_bytes = H5Dget_storage_size(did);

            /* Close & reopen dataset with zero chunk cache to force full H5Z reverse pipeline */
            H5Dclose(did);
            did = H5Dopen2(fid, "/data", dapl);

            if (prof_reset) prof_reset();
            uint64_t r_cyc = 0, r_ins = 0;
            pmu_start(&pmu);
            uint64_t rt0 = now_ns();
            herr_t rerr = H5Dread(did, dtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, scratch_b);
            uint64_t read_ns = now_ns() - rt0;
            pmu_stop(&pmu, &r_cyc, &r_ins);
            uint64_t prof_r_ns = prof_untrans_ns ? prof_untrans_ns() : 0;
            uint64_t prof_r_calls = prof_untrans_calls ? prof_untrans_calls() : 0;

            int ok = (werr >= 0 && rerr >= 0 && memcmp(ds_bufs[idx], scratch_b, ds_bytes[idx]) == 0) ? 1 : 0;

            H5Dclose(did);
            H5Pclose(dapl);
            H5Pclose(dcpl);
            H5Sclose(sid);
            H5Fclose(fid);
            H5Pclose(fapl);

            printf("{\"ok\":%d,\"dataset\":\"%s\",\"mode\":\"%s\",\"bytes\":%zu,\"storage_bytes\":%llu,"
                   "\"write_ns\":%llu,\"write_cycles\":%llu,\"write_instructions\":%llu,"
                   "\"read_ns\":%llu,\"read_cycles\":%llu,\"read_instructions\":%llu,"
                   "\"prof_trans_ns\":%llu,\"prof_trans_calls\":%llu,"
                   "\"prof_untrans_ns\":%llu,\"prof_untrans_calls\":%llu}\n",
                   ok, s->name, mode, ds_bytes[idx], (unsigned long long)storage_bytes,
                   (unsigned long long)write_ns, (unsigned long long)w_cyc, (unsigned long long)w_ins,
                   (unsigned long long)read_ns, (unsigned long long)r_cyc, (unsigned long long)r_ins,
                   (unsigned long long)prof_w_ns, (unsigned long long)prof_w_calls,
                   (unsigned long long)prof_r_ns, (unsigned long long)prof_r_calls);
            fflush(stdout);
        }
    }

    pmu_close(&pmu);
    free(scratch_a);
    free(scratch_b);
    for (size_t i = 0; i < N_DATASETS; i++) free(ds_bufs[i]);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <generate|test-plugin|worker> ...\n", argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "generate") == 0 && argc >= 3) {
        return cmd_generate(argv[2]);
    }
    if (strcmp(argv[1], "test-plugin") == 0 && argc >= 3) {
        return cmd_test_plugin(argv[2], argc >= 4 ? argv[3] : NULL);
    }
    if (strcmp(argv[1], "worker") == 0 && argc >= 3) {
        return cmd_worker(argv[2]);
    }
    fprintf(stderr, "Invalid arguments\n");
    return 2;
}
