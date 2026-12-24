#!/usr/bin/env python3
"""Interleaved multi-rep benchmark & dynamic FP64 parity audit for meritorder-silicon.

Compares four matched engines on two real 2025 US power-grid counterfactual workloads
(PJM Interconnection and ERCOT Texas Grid; 8,760h x 217 scenarios = 1.90M market-hours each):
  1. dist/meritorder_arm64   (raw ARM64+NEON Mach-O, zero libc/libm, 64B cache-line UnitRec)
  2. build/meritorder_c_simd (matched <arm_neon.h> C, -O3 -mcpu=native, same 64B UnitRec + 4-way bsearch)
  3. build/meritorder_c      (matched scalar C, -O3 -fno-tree-vectorize -fno-slp-vectorize, same 64B UnitRec + 4-way bsearch)
  4. Python NumPy Oracle     (independent vectorized NumPy mergesort + searchsorted)

Records live CNTFRQ_EL0 per native binary, binary SHA-256 receipts, wall-clock
cross-checks, dynamic FP64 parity classes, and complete economic counterfactual tables
into `data/benchmark_results.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from baselines.python.oracle_meritorder import (  # noqa: E402
    SCENARIO_METRIC_NAMES,
    load_input_bin,
    parse_output_bin,
    run_oracle,
)


def classify_parity(err: float) -> str:
    if not np.isfinite(err):
        return "FAIL"
    if err < 1e-12:
        return "A"
    if err < 1e-9:
        return "B"
    if err < 1e-6:
        return "C"
    return "FAIL"


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def detect_cpu_brand() -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if out:
            return out
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def detect_clang_version() -> str:
    try:
        return subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def inspect_binary(exe: pathlib.Path) -> dict[str, Any]:
    disasm = subprocess.check_output(["otool", "-tvj", str(exe)], text=True)
    instr_lines = [ln for ln in disasm.splitlines() if ln.startswith("0000")]
    neon_2d = sum(1 for ln in instr_lines if ".2d" in ln)
    neon_16b = sum(1 for ln in instr_lines if ".16b" in ln)

    l_out = subprocess.check_output(["otool", "-l", str(exe)], text=True).splitlines()
    code_bytes = 0
    rodata_bytes = 0
    for idx, ln in enumerate(l_out):
        s = ln.strip()
        if s == "sectname __text":
            for nxt in l_out[idx : idx + 6]:
                if nxt.strip().startswith("size "):
                    code_bytes = int(nxt.strip().split()[1], 16)
                    break
        elif s == "sectname __const":
            for nxt in l_out[idx : idx + 6]:
                if nxt.strip().startswith("size "):
                    rodata_bytes = int(nxt.strip().split()[1], 16)
                    break

    return {
        "path": exe.relative_to(REPO_ROOT).as_posix(),
        "total_bytes": exe.stat().st_size,
        "code_bytes": code_bytes,
        "rodata_bytes": rodata_bytes,
        "instruction_count": len(instr_lines),
        "neon_2d_opcode_count": neon_2d,
        "neon_16b_opcode_count": neon_16b,
        "sha256": sha256_file(exe),
    }


def run_native_once(exe: pathlib.Path, in_bin: pathlib.Path, out_bin: pathlib.Path) -> dict[str, Any]:
    w0 = time.perf_counter()
    proc = subprocess.run(
        [str(exe), str(in_bin), str(out_bin)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    wall_ms = (time.perf_counter() - w0) * 1000.0
    res = parse_output_bin(out_bin)
    res["wall_ms"] = wall_ms
    res["stdout"] = proc.stdout.strip()
    return res


def summarize_samples(samples_ms: list[float], cleared_mh: int, wall_ms: list[float] | None = None, cntfrq: int | None = None) -> dict[str, Any]:
    med = statistics.median(samples_ms)
    mean = statistics.mean(samples_ms)
    sd = statistics.stdev(samples_ms) if len(samples_ms) > 1 else 0.0
    out: dict[str, Any] = {
        "reps": len(samples_ms),
        "samples_ms": [round(x, 6) for x in samples_ms],
        "median_ms": round(med, 6),
        "mean_ms": round(mean, 6),
        "min_ms": round(min(samples_ms), 6),
        "max_ms": round(max(samples_ms), 6),
        "stdev_ms": round(sd, 6),
        "million_market_hours_per_sec": round((cleared_mh / 1e6) / (med / 1000.0), 3),
    }
    if wall_ms is not None:
        out["median_wall_ms"] = round(statistics.median(wall_ms), 6)
    if cntfrq is not None:
        out["cntfrq_hz"] = cntfrq
    return out


def _downsample_stack(cum_mw: np.ndarray, mc: np.ndarray, fid: np.ndarray, max_mc: float = 250.0) -> dict[str, list[float]]:
    """Keep full step-curve fidelity up to max_mc (or tail) for clean plotting."""
    # Subsample at ~300 evenly spaced capacity points + key step jumps to keep JSON compact (< 40 KB)
    n = len(cum_mw)
    step = max(1, n // 300)
    idxs = sorted(set(list(range(0, n, step)) + [0, n - 1]))
    # Include points where mc crosses $15, $25, $35, $50, $80, $120, $200
    for thresh in (15.0, 25.0, 35.0, 50.0, 80.0, 120.0, 200.0):
        pos = int(np.searchsorted(mc, thresh))
        if 0 < pos < n:
            idxs.extend([pos - 1, pos])
    idxs = sorted(set(idxs))
    return {
        "cum_gw": [round(float(cum_mw[i]) / 1000.0, 4) for i in idxs],
        "mc_usd_mwh": [round(float(min(mc[i], max_mc)), 4) for i in idxs],
        "fuel_id": [int(fid[i]) for i in idxs],
    }


def benchmark_grid(
    grid_key: str,
    in_bin: pathlib.Path,
    arm_bin: pathlib.Path,
    simd_bin: pathlib.Path,
    scalar_bin: pathlib.Path,
    warmup: int,
    native_reps: int,
    python_reps: int,
) -> dict[str, Any]:
    inp = load_input_bin(in_bin)
    g_cnt = inp["G"]
    h_cnt = inp["H"]
    n_tau = inp["n_tau"]
    n_shock = inp["n_shock"]
    n_scen = n_tau * n_shock
    cleared_mh = n_scen * h_cnt

    engines = [
        ("arm64_neon", arm_bin),
        ("c_neon", simd_bin),
        ("c_scalar", scalar_bin),
    ]

    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        out_paths = {k: td_p / f"{grid_key}_{k}.out" for k, _ in engines}

        # Warmup all 3 native binaries
        for _ in range(warmup):
            for k, exe in engines:
                run_native_once(exe, in_bin, out_paths[k])

        # Interleaved timed repetitions (rotate start order each rep to eliminate drift bias)
        comp_ms: dict[str, list[float]] = {k: [] for k, _ in engines}
        wall_ms: dict[str, list[float]] = {k: [] for k, _ in engines}
        freqs: dict[str, int] = {}
        last_res: dict[str, dict[str, Any]] = {}

        for rep in range(native_reps):
            rot = rep % len(engines)
            order = engines[rot:] + engines[:rot]
            for k, exe in order:
                r = run_native_once(exe, in_bin, out_paths[k])
                comp_ms[k].append(r["compute_ms"])
                wall_ms[k].append(r["wall_ms"])
                freqs[k] = r["cntfrq"]
                last_res[k] = r

    # Python NumPy Oracle timing (1 warmup + python_reps)
    ora = run_oracle(inp)
    py_ms: list[float] = []
    for _ in range(python_reps):
        ora = run_oracle(inp)
        py_ms.append(ora["compute_ms"])

    # Compute exact FP64 parity metrics dynamically
    arm_r = last_res["arm64_neon"]
    simd_r = last_res["c_neon"]
    scal_r = last_res["c_scalar"]

    def parity_block(res: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
        rel_scen = float(
            np.max(np.abs(res["scenarios"] - ref["scenarios"]) / np.maximum(1.0, np.abs(ref["scenarios"])))
        )
        abs_hp = float(np.max(np.abs(res["base_hourly_price"] - ref["base_hourly_price"])))
        abs_hl = float(np.max(np.abs(res["base_hourly_lerner"] - ref["base_hourly_lerner"])))
        abs_sc = float(np.max(np.abs(res["base_stack_cum_mw"] - ref["base_stack_cum_mw"])))
        abs_sm = float(np.max(np.abs(res["base_stack_mc"] - ref["base_stack_mc"])))
        worst = max(rel_scen, abs_hp, abs_hl, abs_sc, abs_sm)
        return {
            "scenarios_max_rel_err": rel_scen,
            "base_hourly_price_max_abs_err": abs_hp,
            "base_hourly_lerner_max_abs_err": abs_hl,
            "base_stack_cum_mw_max_abs_err": abs_sc,
            "base_stack_mc_max_abs_err": abs_sm,
            "parity_class": classify_parity(worst),
        }

    timings = {
        "arm64_neon": summarize_samples(comp_ms["arm64_neon"], cleared_mh, wall_ms["arm64_neon"], freqs["arm64_neon"]),
        "c_neon": summarize_samples(comp_ms["c_neon"], cleared_mh, wall_ms["c_neon"], freqs["c_neon"]),
        "c_scalar": summarize_samples(comp_ms["c_scalar"], cleared_mh, wall_ms["c_scalar"], freqs["c_scalar"]),
        "python_numpy": summarize_samples(py_ms, cleared_mh),
    }

    arm_med = timings["arm64_neon"]["median_ms"]
    speedups = {
        "arm64_vs_c_neon": round(timings["c_neon"]["median_ms"] / arm_med, 3),
        "arm64_vs_c_scalar": round(timings["c_scalar"]["median_ms"] / arm_med, 3),
        "arm64_vs_python_numpy": round(timings["python_numpy"]["median_ms"] / arm_med, 3),
        "c_neon_vs_c_scalar": round(timings["c_scalar"]["median_ms"] / timings["c_neon"]["median_ms"], 3),
    }

    # Extract structured economic counterfactual tables from verified ARM64 output
    sc = arm_r["scenarios"].reshape(n_tau, n_shock, len(SCENARIO_METRIC_NAMES))
    tau_list = [float(x) for x in inp["tau_grid"]]

    # Also compute tau=$50/tCO2 sorted supply stack via oracle for Panel A crossover plot
    fp_base = inp["base_fuel_prices"]
    mc_tau50 = inp["hr_mmbtu"] * fp_base[inp["fuel_id"]] + inp["vom_usd"] + 50.0 * inp["co2_rate"]
    ord50 = np.argsort(mc_tau50, kind="mergesort")
    cum50 = np.cumsum(inp["cap_mw"][ord50])
    mc50_sorted = mc_tau50[ord50]
    fid50_sorted = inp["fuel_id"][ord50]

    # Abatement curves across all 31 carbon prices for all 7 shocks
    curves_by_shock: dict[str, dict[str, list[float]]] = {}
    for b in range(n_shock):
        curves_by_shock[str(b)] = {
            "mean_price_usd_mwh": [round(float(sc[a, b, 0]), 4) for a in range(n_tau)],
            "load_wtd_price_usd_mwh": [round(float(sc[a, b, 1]), 4) for a in range(n_tau)],
            "total_system_cost_musd": [round(float(sc[a, b, 3]), 2) for a in range(n_tau)],
            "total_co2_mt": [round(float(sc[a, b, 4]), 4) for a in range(n_tau)],
            "total_ps_musd": [round(float(sc[a, b, 5]), 2) for a in range(n_tau)],
            "total_consumer_pay_musd": [round(float(sc[a, b, 6]), 2) for a in range(n_tau)],
            "total_vre_rev_musd": [round(float(sc[a, b, 7]), 2) for a in range(n_tau)],
            "mean_slope_usd_per_gw": [round(float(sc[a, b, 10]), 4) for a in range(n_tau)],
            "mean_lerner_index": [round(float(sc[a, b, 11]), 5) for a in range(n_tau)],
            "peak_lerner_index": [round(float(sc[a, b, 12]), 5) for a in range(n_tau)],
            "coal_gen_twh": [round(float(sc[a, b, 13]), 4) for a in range(n_tau)],
            "gas_gen_twh": [round(float(sc[a, b, 14]), 4) for a in range(n_tau)],
            "net_load_twh": [round(float(sc[a, b, 15]), 4) for a in range(n_tau)],
            "total_unserved_loss_musd": [round(float(sc[a, b, 16]), 2) for a in range(n_tau)],
        }

    # Headline summary points (tau = 0, 25, 50, 100, 150) & shock comparison at tau = 0
    tau0_shocks = {}
    for b in range(n_shock):
        row = sc[0, b]
        tau0_shocks[str(b)] = {name: round(float(row[k]), 5) for k, name in enumerate(SCENARIO_METRIC_NAMES)}

    hp = arm_r["base_hourly_price"]
    hl = arm_r["base_hourly_lerner"]
    net_base = np.maximum(0.0, inp["demand_mw"] - inp["vre_mw"])

    return {
        "workload": {
            "G_generators": g_cnt,
            "H_hours": h_cnt,
            "n_tau": n_tau,
            "n_shock": n_shock,
            "n_scenarios": n_scen,
            "cleared_market_hours": cleared_mh,
            "total_dispatchable_gw": round(float(np.sum(inp["cap_mw"])) / 1000.0, 3),
            "peak_net_load_gw": round(float(np.max(net_base)) / 1000.0, 3),
            "mean_net_load_gw": round(float(np.mean(net_base)) / 1000.0, 3),
            "voll_usd_mwh": float(inp["voll"]),
            "withhold_mw": float(inp["withhold_mw"]),
            "firm_share": float(inp["firm_share"]),
        },
        "timings": timings,
        "speedups": speedups,
        "parity": {
            "arm64_vs_oracle": parity_block(arm_r, ora),
            "c_neon_vs_oracle": parity_block(simd_r, ora),
            "c_scalar_vs_oracle": parity_block(scal_r, ora),
            "arm64_vs_c_neon": parity_block(arm_r, simd_r),
        },
        "economics": {
            "tau_grid": tau_list,
            "curves_by_shock": curves_by_shock,
            "tau0_by_shock": tau0_shocks,
            "base_hourly_summary": {
                "price_p10": round(float(np.percentile(hp, 10)), 3),
                "price_p50": round(float(np.percentile(hp, 50)), 3),
                "price_p90": round(float(np.percentile(hp, 90)), 3),
                "price_p99": round(float(np.percentile(hp, 99)), 3),
                "price_max": round(float(np.max(hp)), 3),
                "lerner_mean": round(float(np.mean(hl)), 5),
                "lerner_p95": round(float(np.percentile(hl, 95)), 5),
                "lerner_p99": round(float(np.percentile(hl, 99)), 5),
                "lerner_max": round(float(np.max(hl)), 5),
                "hours_lerner_gt_010": int(np.sum(hl > 0.10)),
            },
            "supply_stack_tau0": _downsample_stack(
                arm_r["base_stack_cum_mw"], arm_r["base_stack_mc"], arm_r["base_stack_fid"]
            ),
            "supply_stack_tau50": _downsample_stack(cum50, mc50_sorted, fid50_sorted),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run meritorder-silicon interleaved benchmarks and parity audit.")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--native-reps", type=int, default=15)
    parser.add_argument("--python-reps", type=int, default=5)
    args = parser.parse_args()

    arm_bin = REPO_ROOT / "dist" / "meritorder_arm64"
    simd_bin = REPO_ROOT / "build" / "meritorder_c_simd"
    scalar_bin = REPO_ROOT / "build" / "meritorder_c"

    print("Running interleaved benchmarks on PJM and ERCOT (8,760h x 217 scenarios = 1.90M market-hours each)...")
    pjm = benchmark_grid(
        "pjm", REPO_ROOT / "data" / "pjm_2025.bin", arm_bin, simd_bin, scalar_bin,
        args.warmup, args.native_reps, args.python_reps,
    )
    ercot = benchmark_grid(
        "ercot", REPO_ROOT / "data" / "ercot_2025.bin", arm_bin, simd_bin, scalar_bin,
        args.warmup, args.native_reps, args.python_reps,
    )

    binary_info = inspect_binary(arm_bin)
    payload = {
        "hardware": {
            "cpu": detect_cpu_brand(),
            "arch": platform.machine(),
            "os": f"macOS {platform.mac_ver()[0]}",
            "clang": detect_clang_version(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "binary": binary_info,
        "grids": {
            "pjm": pjm,
            "ercot": ercot,
        },
    }

    out_json = REPO_ROOT / "data" / "benchmark_results.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    for gk, gd in (("PJM", pjm), ("ERCOT", ercot)):
        t = gd["timings"]
        sp = gd["speedups"]
        pa = gd["parity"]["arm64_vs_oracle"]
        print(
            f"  [{gk:5s}] ARM64={t['arm64_neon']['median_ms']:6.2f} ms ({t['arm64_neon']['million_market_hours_per_sec']:.1f}M hr/s, "
            f"CNTFRQ={t['arm64_neon']['cntfrq_hz']//1_000_000}MHz) | "
            f"NEON-C={t['c_neon']['median_ms']:6.2f} ms ({sp['arm64_vs_c_neon']:.2f}x) | "
            f"Scalar-C={t['c_scalar']['median_ms']:6.2f} ms ({sp['arm64_vs_c_scalar']:.2f}x) | "
            f"NumPy={t['python_numpy']['median_ms']:6.2f} ms ({sp['arm64_vs_python_numpy']:.2f}x) | "
            f"Parity={pa['parity_class']} (rel={pa['scenarios_max_rel_err']:.2e})"
        )
    print(f"Wrote {out_json.relative_to(REPO_ROOT)} ({out_json.stat().st_size:,} B).")


if __name__ == "__main__":
    main()
