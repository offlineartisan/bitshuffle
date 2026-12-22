#!/usr/bin/env python3
"""
H5Z-bitshuffle Downstream Benchmark Harness (Gates R, P, and M).

Exercises the unmodified HDF5 dynamic filter plugin (filter ID 32008,
libh5bshuf.so) via HDF5_PLUGIN_PATH under both:
  1. Unmodified system /usr/bin/h5repack (compress & decompress)
  2. Unmodified system libhdf5.so C API (H5Dwrite / H5Dread)

Compares 4 arms honestly (including BOTH compile-time upstream baselines):
  - stock-sse2 : upstream bitshuffle compiled with portable x86_64 -O3 -DNDEBUG (SSE2)
  - stock-avx2 : upstream bitshuffle compiled with -O3 -DNDEBUG -mavx2 (AVX2)
  - rattle     : proved 0-axiom Rattle AVX2 kernels + runtime AVX2 dispatch/fallback
  - backport   : pure-Rust bitshuffle_gedk staticlib (zero Rattle dep) + fallback
Plus a 5th 'profile' arm (stock-sse2 + CLOCK_MONOTONIC kernel timer) for Gate P.
"""

import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

ARMS = ["stock-sse2", "stock-avx2", "rattle", "backport"]
DATASETS = ["eiger_u16", "eiger_u32", "sci_f64"]
MODES = ["bshuf", "bslz4"]
REPACK_DATASETS = ["eiger_u16", "eiger_u32"]


def bootstrap_ratio_ci(base_vals, arm_vals, n_boot=10000, seed=20261221):
    """Bootstrap 95% CI for median(base) / median(arm)."""
    rng = random.Random(seed)
    nb, na = len(base_vals), len(arm_vals)
    ratios = []
    for _ in range(n_boot):
        sb = [base_vals[rng.randrange(nb)] for _ in range(nb)]
        sa = [arm_vals[rng.randrange(na)] for _ in range(na)]
        ratios.append(statistics.median(sb) / statistics.median(sa))
    ratios.sort()
    med = statistics.median(base_vals) / statistics.median(arm_vals)
    return {
        "ratio": round(med, 4),
        "ci95": [round(ratios[int(0.025 * n_boot)], 4), round(ratios[int(0.975 * n_boot)], 4)],
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Worker:
    def __init__(self, driver: Path, data_dir: Path, plugin_dir: Path, arm: str, cpu: int = 0):
        self.arm = arm
        env = os.environ.copy()
        env["HDF5_PLUGIN_PATH"] = str(plugin_dir)
        env["OMP_NUM_THREADS"] = "1"
        cmd = ["taskset", "-c", str(cpu), str(driver), "worker", str(data_dir)]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read()
            raise RuntimeError(f"Worker {arm} exited prematurely: {err}")
        self.info = json.loads(line)
        if not self.info.get("ready"):
            raise RuntimeError(f"Worker {arm} not ready: {self.info}")
        expected_sub = f"plugins/{arm}/libh5bshuf.so"
        if expected_sub not in self.info["plugin_path"]:
            raise RuntimeError(f"Worker {arm} loaded wrong plugin: {self.info}")
        if arm == "rattle" and "libbitshuffle_rattle.so" not in self.info.get("rattle_path", ""):
            raise RuntimeError(f"Worker rattle missing libbitshuffle_rattle.so: {self.info}")
        if arm == "stock-sse2" and self.info["using_avx2"] != 0:
            raise RuntimeError(f"stock-sse2 unexpectedly has USEAVX2=1: {self.info}")
        if arm == "stock-avx2" and self.info["using_avx2"] != 1:
            raise RuntimeError(f"stock-avx2 unexpectedly has USEAVX2=0: {self.info}")

    def send(self, cmd: str) -> dict:
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read()
            raise RuntimeError(f"Worker {self.arm} died on '{cmd}': {err}")
        res = json.loads(line)
        if not res.get("ok", 1):
            raise RuntimeError(f"Worker {self.arm} failed check on '{cmd}': {res}")
        return res

    def close(self):
        try:
            self.proc.stdin.write("quit\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def verify_h5repack_and_parity(work: Path):
    """Verify plugin loading via LD_DEBUG=files + h5repack + h5diff across all 4 arms."""
    data_dir = work / "data"
    ver_dir = work / "verify_repack"
    ver_dir.mkdir(parents=True, exist_ok=True)

    ld_debug_verified = {}
    compressed_files = {}

    for arm in ARMS:
        plugin_dir = work / "plugins" / arm
        env = os.environ.copy()
        env["HDF5_PLUGIN_PATH"] = str(plugin_dir)
        env["OMP_NUM_THREADS"] = "1"

        # Verify LD_DEBUG=files proves unmodified /usr/bin/h5repack loads this exact plugin
        env_dbg = env.copy()
        env_dbg["LD_DEBUG"] = "files"
        src_h5 = data_dir / "eiger_u16.h5"
        comp_h5 = ver_dir / f"eiger_u16_bslz4_{arm}.h5"
        if comp_h5.exists():
            comp_h5.unlink()
        p = subprocess.run(
            ["/usr/bin/h5repack", "-f", "UD=32008,0,2,0,2", str(src_h5), str(comp_h5)],
            env=env_dbg,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        expected_marker = f"plugins/{arm}/libh5bshuf.so"
        if expected_marker not in p.stderr:
            raise RuntimeError(f"h5repack LD_DEBUG did not show {expected_marker} for {arm}")
        rattle_loaded = "libbitshuffle_rattle.so" in p.stderr
        if arm == "rattle" and not rattle_loaded:
            raise RuntimeError("h5repack LD_DEBUG did not show libbitshuffle_rattle.so for rattle")
        ld_debug_verified[arm] = {
            "plugin_loaded": True,
            "rattle_so_loaded": rattle_loaded,
        }

        # Verify all 3 datasets x both modes round-trip with h5diff == 0
        for ds in DATASETS:
            for mode, farg in [("bshuf", "UD=32008,0,2,0,0"), ("bslz4", "UD=32008,0,2,0,2")]:
                orig = data_dir / f"{ds}.h5"
                cpath = ver_dir / f"{ds}_{mode}_{arm}.h5"
                dpath = ver_dir / f"{ds}_{mode}_{arm}_dec.h5"
                for fp in (cpath, dpath):
                    if fp.exists():
                        fp.unlink()
                subprocess.run(
                    ["/usr/bin/h5repack", "-f", farg, str(orig), str(cpath)],
                    env=env,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                subprocess.run(
                    ["/usr/bin/h5repack", "-f", "NONE", str(cpath), str(dpath)],
                    env=env,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                subprocess.run(
                    ["/usr/bin/h5diff", str(orig), str(dpath)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                compressed_files[(ds, mode, arm)] = cpath

    # Cross-arm interoperability: decompress rattle & backport bslz4 files using stock-sse2
    env_sse2 = os.environ.copy()
    env_sse2["HDF5_PLUGIN_PATH"] = str(work / "plugins" / "stock-sse2")
    for arm in ("rattle", "backport"):
        for ds in DATASETS:
            cpath = compressed_files[(ds, "bslz4", arm)]
            dpath = ver_dir / f"{ds}_bslz4_{arm}_dec_by_sse2.h5"
            if dpath.exists():
                dpath.unlink()
            subprocess.run(
                ["/usr/bin/h5repack", "-f", "NONE", str(cpath), str(dpath)],
                env=env_sse2,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            subprocess.run(
                ["/usr/bin/h5diff", str(data_dir / f"{ds}.h5"), str(dpath)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

    return {
        "ld_debug_verified": ld_debug_verified,
        "h5diff_all_arms_all_modes_passed": True,
        "cross_arm_interop_passed": True,
    }


def run_gate_r(workers: dict, rounds: int, seed: int):
    rng = random.Random(seed)
    raw = {ds: {op: {a: [] for a in ARMS} for op in ("trans", "untrans")} for ds in DATASETS}
    pmu = {ds: {op: {a: {"cycles": [], "instructions": []} for a in ARMS} for op in ("trans", "untrans")} for ds in DATASETS}
    nbytes_map = {}

    # Warmup
    for ds in DATASETS:
        for a in ARMS:
            workers[a].send(f"gate_r {ds} 1")

    for _ in range(rounds):
        for ds in DATASETS:
            order = list(ARMS)
            rng.shuffle(order)
            for a in order:
                res = workers[a].send(f"gate_r {ds} 1")
                nbytes_map[ds] = res["bytes"]
                for op in ("trans", "untrans"):
                    raw[ds][op][a].append(res[f"{op}_ns"] / 1e6)  # ms
                    pmu[ds][op][a]["cycles"].append(res[f"{op}_cycles"])
                    pmu[ds][op][a]["instructions"].append(res[f"{op}_instructions"])

    summary = {}
    for ds in DATASETS:
        summary[ds] = {}
        nb = nbytes_map[ds]
        for op in ("trans", "untrans"):
            entry = {"bytes": nb, "arms": {}}
            for a in ARMS:
                med_ms = statistics.median(raw[ds][op][a])
                cyc = statistics.median(pmu[ds][op][a]["cycles"])
                ins = statistics.median(pmu[ds][op][a]["instructions"])
                entry["arms"][a] = {
                    "median_ms": round(med_ms, 4),
                    "gb_s": round((nb / 1e9) / (med_ms / 1e3), 3),
                    "median_cycles": int(cyc),
                    "median_instructions": int(ins),
                    "ipc": round(ins / cyc, 3) if cyc > 0 else None,
                    "vs_stock_sse2": bootstrap_ratio_ci(raw[ds][op]["stock-sse2"], raw[ds][op][a], seed=seed),
                    "vs_stock_avx2": bootstrap_ratio_ci(raw[ds][op]["stock-avx2"], raw[ds][op][a], seed=seed),
                }
            summary[ds][op] = entry
    return summary


def run_gate_p(driver: Path, data_dir: Path, work: Path, gate_r: dict):
    w = Worker(driver, data_dir, work / "plugins" / "profile", "profile", cpu=0)
    try:
        out = {}
        for ds in DATASETS:
            out[ds] = {}
            for mode in MODES:
                # Warmup
                w.send(f"h5_rw {ds} {mode}")
                w_tot, w_kern, r_tot, r_kern = [], [], [], []
                w_calls, r_calls = 0, 0
                for _ in range(5):
                    res = w.send(f"h5_rw {ds} {mode}")
                    w_tot.append(res["write_ns"])
                    w_kern.append(res["prof_trans_ns"])
                    r_tot.append(res["read_ns"])
                    r_kern.append(res["prof_untrans_ns"])
                    w_calls = res["prof_trans_calls"]
                    r_calls = res["prof_untrans_calls"]

                fw = statistics.median(w_kern) / statistics.median(w_tot)
                fr = statistics.median(r_kern) / statistics.median(r_tot)

                def amdahl(f, s):
                    return round(1.0 / ((1.0 - f) + f / s), 4)

                s_w_rat = gate_r[ds]["trans"]["arms"]["rattle"]["vs_stock_sse2"]["ratio"]
                s_w_bp = gate_r[ds]["trans"]["arms"]["backport"]["vs_stock_sse2"]["ratio"]
                s_r_rat = gate_r[ds]["untrans"]["arms"]["rattle"]["vs_stock_sse2"]["ratio"]
                s_r_bp = gate_r[ds]["untrans"]["arms"]["backport"]["vs_stock_sse2"]["ratio"]

                out[ds][mode] = {
                    "write": {
                        "total_ms": round(statistics.median(w_tot) / 1e6, 4),
                        "kernel_ms": round(statistics.median(w_kern) / 1e6, 4),
                        "kernel_calls": w_calls,
                        "share_f": round(fw, 4),
                        "amdahl_pred_rattle_vs_sse2": amdahl(fw, s_w_rat),
                        "amdahl_pred_backport_vs_sse2": amdahl(fw, s_w_bp),
                    },
                    "read": {
                        "total_ms": round(statistics.median(r_tot) / 1e6, 4),
                        "kernel_ms": round(statistics.median(r_kern) / 1e6, 4),
                        "kernel_calls": r_calls,
                        "share_f": round(fr, 4),
                        "amdahl_pred_rattle_vs_sse2": amdahl(fr, s_r_rat),
                        "amdahl_pred_backport_vs_sse2": amdahl(fr, s_r_bp),
                    },
                }
        return out
    finally:
        w.close()


def run_gate_m_hdf5_c(workers: dict, rounds: int, seed: int):
    rng = random.Random(seed + 1)
    raw = {ds: {m: {op: {a: [] for a in ARMS} for op in ("write", "read")} for m in MODES} for ds in DATASETS}
    pmu = {ds: {m: {op: {a: {"cycles": [], "instructions": []} for a in ARMS} for op in ("write", "read")} for m in MODES} for ds in DATASETS}
    storage = {}
    nbytes_map = {}

    # Warmup
    for ds in DATASETS:
        for m in MODES:
            for a in ARMS:
                workers[a].send(f"h5_rw {ds} {m}")

    for _ in range(rounds):
        for ds in DATASETS:
            for m in MODES:
                order = list(ARMS)
                rng.shuffle(order)
                for a in order:
                    res = workers[a].send(f"h5_rw {ds} {m}")
                    nbytes_map[ds] = res["bytes"]
                    storage[(ds, m, a)] = res["storage_bytes"]
                    for op in ("write", "read"):
                        raw[ds][m][op][a].append(res[f"{op}_ns"] / 1e6)
                        pmu[ds][m][op][a]["cycles"].append(res[f"{op}_cycles"])
                        pmu[ds][m][op][a]["instructions"].append(res[f"{op}_instructions"])

    # Verify all arms produced identical compressed storage sizes
    for ds in DATASETS:
        for m in MODES:
            sizes = {storage[(ds, m, a)] for a in ARMS}
            if len(sizes) != 1:
                raise RuntimeError(f"Compressed size mismatch for {ds}/{m}: {sizes}")

    summary = {}
    for ds in DATASETS:
        summary[ds] = {}
        nb = nbytes_map[ds]
        for m in MODES:
            st = storage[(ds, m, "stock-sse2")]
            summary[ds][m] = {
                "uncompressed_bytes": nb,
                "storage_bytes": st,
                "compression_ratio": round(nb / st, 3),
            }
            for op in ("write", "read"):
                entry = {"arms": {}}
                for a in ARMS:
                    med_ms = statistics.median(raw[ds][m][op][a])
                    cyc = statistics.median(pmu[ds][m][op][a]["cycles"])
                    ins = statistics.median(pmu[ds][m][op][a]["instructions"])
                    entry["arms"][a] = {
                        "median_ms": round(med_ms, 4),
                        "mb_s": round((nb / (1024 * 1024)) / (med_ms / 1e3), 2),
                        "median_cycles": int(cyc),
                        "median_instructions": int(ins),
                        "ipc": round(ins / cyc, 3) if cyc > 0 else None,
                        "vs_stock_sse2": bootstrap_ratio_ci(raw[ds][m][op]["stock-sse2"], raw[ds][m][op][a], seed=seed),
                        "vs_stock_avx2": bootstrap_ratio_ci(raw[ds][m][op]["stock-avx2"], raw[ds][m][op][a], seed=seed),
                    }
                summary[ds][m][op] = entry
    return summary


def run_gate_m_h5repack(work: Path, rounds: int, seed: int):
    rng = random.Random(seed + 2)
    data_dir = work / "data"
    tmp_dir = work / "repack_bench"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Prepare compressed inputs for decompress benchmark (compressed once with stock-sse2)
    comp_inputs = {}
    env_prep = os.environ.copy()
    env_prep["HDF5_PLUGIN_PATH"] = str(work / "plugins" / "stock-sse2")
    env_prep["OMP_NUM_THREADS"] = "1"
    for ds in REPACK_DATASETS:
        for mode, farg in [("bshuf", "UD=32008,0,2,0,0"), ("bslz4", "UD=32008,0,2,0,2")]:
            cp = tmp_dir / f"in_{ds}_{mode}.h5"
            if cp.exists():
                cp.unlink()
            subprocess.run(
                ["/usr/bin/h5repack", "-f", farg, str(data_dir / f"{ds}.h5"), str(cp)],
                env=env_prep,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            comp_inputs[(ds, mode)] = cp

    def time_repack(arm: str, farg: str, src: Path, dst: Path) -> float:
        if dst.exists():
            dst.unlink()
        env = os.environ.copy()
        env["HDF5_PLUGIN_PATH"] = str(work / "plugins" / arm)
        env["OMP_NUM_THREADS"] = "1"
        t0 = time.perf_counter_ns()
        subprocess.run(
            ["taskset", "-c", "0", "/usr/bin/h5repack", "-f", farg, str(src), str(dst)],
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        return (time.perf_counter_ns() - t0) / 1e6

    raw = {
        ds: {m: {op: {a: [] for a in ARMS} for op in ("compress", "decompress")} for m in MODES}
        for ds in REPACK_DATASETS
    }
    out_tmp = tmp_dir / "out.h5"

    # Warmup
    for ds in REPACK_DATASETS:
        for mode, farg in [("bshuf", "UD=32008,0,2,0,0"), ("bslz4", "UD=32008,0,2,0,2")]:
            time_repack("stock-sse2", farg, data_dir / f"{ds}.h5", out_tmp)
            time_repack("stock-sse2", "NONE", comp_inputs[(ds, mode)], out_tmp)

    for _ in range(rounds):
        for ds in REPACK_DATASETS:
            for mode, farg in [("bshuf", "UD=32008,0,2,0,0"), ("bslz4", "UD=32008,0,2,0,2")]:
                order = list(ARMS)
                rng.shuffle(order)
                for a in order:
                    raw[ds][mode]["compress"][a].append(
                        time_repack(a, farg, data_dir / f"{ds}.h5", out_tmp)
                    )
                rng.shuffle(order)
                for a in order:
                    raw[ds][mode]["decompress"][a].append(
                        time_repack(a, "NONE", comp_inputs[(ds, mode)], out_tmp)
                    )

    if out_tmp.exists():
        out_tmp.unlink()

    summary = {}
    for ds in REPACK_DATASETS:
        nb = (data_dir / f"{ds}.bin").stat().st_size
        summary[ds] = {}
        for mode in MODES:
            summary[ds][mode] = {}
            for op in ("compress", "decompress"):
                entry = {"arms": {}}
                for a in ARMS:
                    med_ms = statistics.median(raw[ds][mode][op][a])
                    entry["arms"][a] = {
                        "median_ms": round(med_ms, 4),
                        "mb_s": round((nb / (1024 * 1024)) / (med_ms / 1e3), 2),
                        "vs_stock_sse2": bootstrap_ratio_ci(raw[ds][mode][op]["stock-sse2"], raw[ds][mode][op][a], seed=seed),
                        "vs_stock_avx2": bootstrap_ratio_ci(raw[ds][mode][op]["stock-avx2"], raw[ds][mode][op][a], seed=seed),
                    }
                summary[ds][mode][op] = entry
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--seed", type=int, default=20261221)
    args = ap.parse_args()

    demo_dir = Path(__file__).resolve().parent
    work = demo_dir / "work"
    driver = work / "h5_driver"
    data_dir = work / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    print("=== [1/5] Generating deterministic EIGER-like u16/u32 & f64 datasets ===")
    subprocess.run([str(driver), "generate", str(data_dir)], check=True)

    print("=== [2/5] Running C plugin round-trip & cross-arm parity tests ===")
    sse2_so = work / "plugins" / "stock-sse2" / "libh5bshuf.so"
    for arm in ARMS:
        so = work / "plugins" / arm / "libh5bshuf.so"
        cmd = [str(driver), "test-plugin", str(so)]
        if arm != "stock-sse2":
            cmd.append(str(sse2_so))
        subprocess.run(cmd, check=True)

    print("=== [3/5] Verifying unmodified /usr/bin/h5repack plugin load (LD_DEBUG=files) & h5diff parity ===")
    repack_verify = verify_h5repack_and_parity(work)
    print("PASS: h5repack LD_DEBUG=files + h5diff (0 diffs across all arms, datasets, modes, and cross-arm interop)")

    print(f"=== [4/5] Running Gates R, P, and M1 (HDF5 C API) — {args.rounds} interleaved rounds on CPU 0 ===")
    workers = {
        a: Worker(driver, data_dir, work / "plugins" / a, a, cpu=0)
        for a in ARMS
    }
    try:
        worker_info = {a: workers[a].info for a in ARMS}
        gate_r = run_gate_r(workers, args.rounds, args.seed)
        gate_p = run_gate_p(driver, data_dir, work, gate_r)
        gate_m_c = run_gate_m_hdf5_c(workers, args.rounds, args.seed)
    finally:
        for w in workers.values():
            w.close()

    print(f"=== [5/5] Running Gate M2 (unmodified /usr/bin/h5repack CLI) — {args.rounds} interleaved rounds on CPU 0 ===")
    gate_m_repack = run_gate_m_h5repack(work, args.rounds, args.seed)

    # Host metadata
    cpu_model = "unknown"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    gov = "unknown"
    try:
        gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except OSError:
        pass
    h5repack_ver = subprocess.check_output(["/usr/bin/h5repack", "--version"], text=True).strip()
    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0].strip()

    results = {
        "host": {
            "cpu_model": cpu_model,
            "governor": gov,
            "kernel": platform.release(),
            "gcc": gcc_ver,
            "h5repack": h5repack_ver,
        },
        "protocol": {
            "rounds": args.rounds,
            "seed": args.seed,
            "pinned_cpu": 0,
            "omp_num_threads": 1,
            "bootstrap_resamples": 10000,
        },
        "plugins": {
            a: {
                "sha256": sha256_file(work / "plugins" / a / "libh5bshuf.so"),
                "worker_verified": worker_info[a],
            }
            for a in ARMS
        },
        "verification": repack_verify,
        "gate_r": gate_r,
        "gate_p": gate_p,
        "gate_m_hdf5_c": gate_m_c,
        "gate_m_h5repack": gate_m_repack,
    }

    out_path = demo_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nWrote {out_path}")

    # Compact console summary
    print("\n--- Gate R (Direct 8 KiB-block kernel over 32 MiB) ---")
    for ds in DATASETS:
        for op in ("trans", "untrans"):
            a = gate_r[ds][op]["arms"]
            print(
                f"  {ds:9s} {op:7s}: "
                f"sse2={a['stock-sse2']['median_ms']:6.2f}ms ({a['stock-sse2']['gb_s']:5.2f} GB/s) | "
                f"avx2={a['stock-avx2']['median_ms']:5.2f}ms ({a['stock-avx2']['gb_s']:5.2f} GB/s) | "
                f"rattle={a['rattle']['median_ms']:5.2f}ms ({a['rattle']['vs_stock_sse2']['ratio']:.2f}x sse2, {a['rattle']['vs_stock_avx2']['ratio']:.2f}x avx2) | "
                f"bp={a['backport']['median_ms']:5.2f}ms ({a['backport']['vs_stock_sse2']['ratio']:.2f}x sse2, {a['backport']['vs_stock_avx2']['ratio']:.2f}x avx2)"
            )

    print("\n--- Gate M1 (HDF5 C H5Dwrite / H5Dread, 32 MiB) ---")
    for ds in DATASETS:
        for m in MODES:
            cr = gate_m_c[ds][m]["compression_ratio"]
            for op in ("write", "read"):
                a = gate_m_c[ds][m][op]["arms"]
                f_share = gate_p[ds][m][op]["share_f"]
                print(
                    f"  {ds:9s} {m:5s} {op:5s} (CR={cr:4.2f}x, f={f_share*100:4.1f}%): "
                    f"sse2={a['stock-sse2']['median_ms']:6.2f}ms | "
                    f"avx2={a['stock-avx2']['median_ms']:6.2f}ms | "
                    f"rattle={a['rattle']['median_ms']:6.2f}ms ({a['rattle']['vs_stock_sse2']['ratio']:.2f}x sse2, {a['rattle']['vs_stock_avx2']['ratio']:.2f}x avx2) | "
                    f"bp={a['backport']['median_ms']:6.2f}ms ({a['backport']['vs_stock_sse2']['ratio']:.2f}x sse2, {a['backport']['vs_stock_avx2']['ratio']:.2f}x avx2)"
                )

    print("\n--- Gate M2 (Unmodified /usr/bin/h5repack CLI, 32 MiB) ---")
    for ds in REPACK_DATASETS:
        for m in MODES:
            for op in ("compress", "decompress"):
                a = gate_m_repack[ds][m][op]["arms"]
                print(
                    f"  {ds:9s} {m:5s} {op:10s}: "
                    f"sse2={a['stock-sse2']['median_ms']:6.2f}ms | "
                    f"avx2={a['stock-avx2']['median_ms']:6.2f}ms | "
                    f"rattle={a['rattle']['median_ms']:6.2f}ms ({a['rattle']['vs_stock_sse2']['ratio']:.2f}x sse2, {a['rattle']['vs_stock_avx2']['ratio']:.2f}x avx2) | "
                    f"bp={a['backport']['median_ms']:6.2f}ms ({a['backport']['vs_stock_sse2']['ratio']:.2f}x sse2, {a['backport']['vs_stock_avx2']['ratio']:.2f}x avx2)"
                )


if __name__ == "__main__":
    main()
