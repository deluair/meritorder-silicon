"""Strict FP64 parity, tie-breaking, scarcity accounting, and adversarial exit-code tests."""

from __future__ import annotations

import hashlib
import math
import os
import pathlib
import resource
import signal
import struct
import subprocess

import numpy as np
import pytest

from baselines.python.oracle_meritorder import (
    MORD_MAGIC,
    MORD_VERSION,
    load_input_bin,
    parse_output_bin,
    run_oracle,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM_BIN = REPO_ROOT / "dist" / "meritorder_arm64"
C_SIMD_BIN = REPO_ROOT / "build" / "meritorder_c_simd"
C_SCALAR_BIN = REPO_ROOT / "build" / "meritorder_c"
NATIVE_BINS = [ARM_BIN, C_SIMD_BIN, C_SCALAR_BIN]


def _pack_synthetic(
    path: pathlib.Path,
    cap: list[float],
    hr: list[float],
    vom: list[float],
    co2: list[float],
    fid: list[int],
    dem: list[float],
    vre: list[float],
    tau_grid: list[float],
    gas_mult: list[float],
    vre_mult: list[float],
    base_fp: list[float] | None = None,
    voll: float = 2000.0,
    withhold_mw: float = 50.0,
    firm_share: float = 0.2,
    magic: int = MORD_MAGIC,
    version: int = MORD_VERSION,
    n_fuels: int = 6,
) -> None:
    if base_fp is None:
        base_fp = [0.0, 0.0, 2.5, 4.0, 14.0, 3.0]
    g_cnt = len(cap)
    h_cnt = len(dem)
    n_tau = len(tau_grid)
    n_shock = len(gas_mult)
    hdr = struct.pack(
        "<QIIIIIIdddQ6d2Q",
        magic,
        version,
        g_cnt,
        h_cnt,
        n_tau,
        n_shock,
        n_fuels,
        voll,
        withhold_mw,
        firm_share,
        0,
        *base_fp,
        0,
        0,
    )
    parts = [
        hdr,
        struct.pack(f"<{g_cnt}d", *cap),
        struct.pack(f"<{g_cnt}d", *hr),
        struct.pack(f"<{g_cnt}d", *vom),
        struct.pack(f"<{g_cnt}d", *co2),
        struct.pack(f"<{g_cnt}I", *fid),
    ]
    if g_cnt % 2 == 1:
        parts.append(struct.pack("<I", 0))
    parts.extend(
        [
            struct.pack(f"<{h_cnt}d", *dem),
            struct.pack(f"<{h_cnt}d", *vre),
            struct.pack(f"<{n_tau}d", *tau_grid),
            struct.pack(f"<{n_shock}d", *gas_mult),
            struct.pack(f"<{n_shock}d", *vre_mult),
        ]
    )
    path.write_bytes(b"".join(parts))


@pytest.mark.parametrize("grid_file", ["pjm_2025.bin", "ercot_2025.bin"])
def test_real_grid_parity_and_economic_invariants(tmp_path: pathlib.Path, grid_file: str) -> None:
    in_path = REPO_ROOT / "data" / grid_file
    inp = load_input_bin(in_path)
    ora = run_oracle(inp)

    for exe in NATIVE_BINS:
        out_path = tmp_path / f"{exe.name}_{grid_file}.out"
        proc = subprocess.run([str(exe), str(in_path), str(out_path)], capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, f"{exe.name} failed on {grid_file}: rc={proc.returncode} {proc.stderr}"
        res = parse_output_bin(out_path)

        # Exact Apple Silicon hardware timer frequency & positive compute duration
        assert res["cntfrq"] in (24_000_000, 1_000_000_000), f"Unexpected CNTFRQ_EL0: {res['cntfrq']}"
        assert res["compute_ns"] > 0

        # Class A (< 1e-12 relative) across all 217 x 17 = 3,689 scenario metrics
        rel_scen = np.max(
            np.abs(res["scenarios"] - ora["scenarios"]) / np.maximum(1.0, np.abs(ora["scenarios"]))
        )
        assert rel_scen < 1e-12, f"{exe.name} on {grid_file}: rel_scen={rel_scen:.3e}"

        # Class A (< 1e-12 abs) across all 8,760 hourly prices & Lerner indices
        hp_err = np.max(np.abs(res["base_hourly_price"] - ora["base_hourly_price"]))
        hl_err = np.max(np.abs(res["base_hourly_lerner"] - ora["base_hourly_lerner"]))
        sc_err = np.max(np.abs(res["base_stack_cum_mw"] - ora["base_stack_cum_mw"]))
        sm_err = np.max(np.abs(res["base_stack_mc"] - ora["base_stack_mc"]))
        sf_err = np.max(np.abs(res["base_stack_fid"] - ora["base_stack_fid"]))
        assert hp_err < 1e-12, f"{exe.name}: hp_err={hp_err:.3e}"
        assert hl_err < 1e-12, f"{exe.name}: hl_err={hl_err:.3e}"
        assert sc_err < 1e-12, f"{exe.name}: sc_err={sc_err:.3e}"
        assert sm_err < 1e-12, f"{exe.name}: sm_err={sm_err:.3e}"
        assert sf_err == 0.0, f"{exe.name}: sf_err={sf_err:.3e}"

        # Economic invariants on baseline shock (b=0) across carbon price grid
        sc = res["scenarios"].reshape(inp["n_tau"], inp["n_shock"], -1)
        prices = sc[:, 0, 0]
        co2 = sc[:, 0, 4]
        ps = sc[:, 0, 5]
        pay = sc[:, 0, 6]
        cost = sc[:, 0, 3]
        vre_rev = sc[:, 0, 7]
        lerner_mean = sc[:, 0, 11]
        lerner_peak = sc[:, 0, 12]
        assert np.all(np.diff(prices) >= -1e-9), "Clearing price must be non-decreasing in carbon tax"
        assert np.all(np.diff(co2) <= 1e-9), "CO2 emissions must be non-increasing in carbon tax"
        assert np.all(ps >= -1e-9), "Inframarginal producer surplus must be non-negative"
        assert np.all(np.abs(pay - (cost + ps + vre_rev)) < 1e-6), "Served expenditure must equal cost + PS + VRE rev"
        assert np.all((lerner_mean >= 0.0) & (lerner_mean <= lerner_peak + 1e-12) & (lerner_peak <= 1.0 + 1e-12))

        # Wind/Solar entry monotonicity at tau=$0: shock 0 (1.0x) -> 3 (1.25x) -> 4 (1.5x) -> 5 (2.0x)
        vre_shocks = [0, 3, 4, 5]
        vre_prices = [sc[0, s, 0] for s in vre_shocks]
        vre_co2 = [sc[0, s, 4] for s in vre_shocks]
        assert all(vre_prices[k] >= vre_prices[k + 1] - 1e-9 for k in range(len(vre_prices) - 1))
        assert all(vre_co2[k] >= vre_co2[k + 1] - 1e-9 for k in range(len(vre_co2) - 1))


def test_deterministic_tie_breaking_and_odd_dimensions_and_scarcity(tmp_path: pathlib.Path) -> None:
    """Test equal-MC tie-breaking, G=1/5/17/33, H=1/3/7/19, zero net-load, and VOLL scarcity reconciliation."""
    # Case 1: Equal marginal costs at tau=0 (all MC == $30.0) with distinct CO2 & fuel IDs + VOLL scarcity
    # Stable sort MUST preserve original index order [0, 1, 2, 3, 4]
    in1 = tmp_path / "ties_odd.bin"
    voll1 = 3500.0
    _pack_synthetic(
        in1,
        cap=[100.0, 100.0, 100.0, 100.0, 100.0],
        hr=[0.0, 0.0, 0.0, 0.0, 0.0],
        vom=[30.0, 30.0, 30.0, 30.0, 30.0],
        co2=[0.90, 0.40, 0.10, 0.80, 0.35],
        fid=[2, 3, 0, 2, 3],
        dem=[0.0, 50.0, 150.0, 250.0, 480.0, 520.0, 600.0],  # odd H=7: zero, partial, near-cap, scarcity!
        vre=[20.0, 60.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # h=0,1 have Q_net == 0!
        tau_grid=[0.0, 20.0, 100.0],
        gas_mult=[1.0, 1.5],
        vre_mult=[1.0, 2.0],
        voll=voll1,
        withhold_mw=40.0,  # at h=4 (Q=480), Q+40=520 > S_max=500 -> triggers VOLL withholding jump!
        firm_share=0.25,
    )
    inp1 = load_input_bin(in1)
    ora1 = run_oracle(inp1)

    for exe in NATIVE_BINS:
        out1 = tmp_path / f"{exe.name}_ties.out"
        rc = subprocess.run([str(exe), str(in1), str(out1)], capture_output=True, timeout=10).returncode
        assert rc == 0, f"{exe.name} failed on ties_odd: rc={rc}"
        res = parse_output_bin(out1)
        rel1 = np.max(np.abs(res["scenarios"] - ora1["scenarios"]) / np.maximum(1.0, np.abs(ora1["scenarios"])))
        assert rel1 < 1e-13, f"{exe.name} ties_odd rel={rel1:.3e}"
        assert np.max(np.abs(res["base_hourly_price"] - ora1["base_hourly_price"])) < 1e-12
        assert np.max(np.abs(res["base_hourly_lerner"] - ora1["base_hourly_lerner"])) < 1e-12
        assert np.array_equal(res["base_stack_fid"], ora1["base_stack_fid"])

        # Strict scarcity accounting reconciliation:
        # 1. Consumer expenditure on served energy == system cost + producer surplus + VRE revenue (zero gap!)
        # 2. Unserved energy welfare loss == VOLL * unmet_gwh * 1e-3 (reported separately: 120 MWh * $3500 = $0.42M!)
        sc1 = res["scenarios"]
        for row in sc1:
            cost_m, ps_m, pay_m, vre_m, unmet_gwh, unserved_loss_m = row[3], row[5], row[6], row[7], row[8], row[16]
            assert abs(pay_m - (cost_m + ps_m + vre_m)) < 1e-12, (
                f"{exe.name} scarcity expenditure mismatch: pay={pay_m} vs sum={cost_m + ps_m + vre_m}"
            )
            assert abs(unserved_loss_m - (voll1 * unmet_gwh * 1e-3)) < 1e-12
        assert abs(sc1[0, 8] - 0.12) < 1e-12  # 20 + 100 = 120 MWh = 0.12 GWh unserved
        assert abs(sc1[0, 16] - 0.42) < 1e-12  # 120 MWh * $3,500/MWh = $0.42M unserved welfare loss

    # Case 2: Minimal G=1, H=1 edge case (bsearch_steps == 0)
    in2 = tmp_path / "g1_h1.bin"
    _pack_synthetic(
        in2,
        cap=[250.0],
        hr=[7.5],
        vom=[3.0],
        co2=[0.42],
        fid=[3],
        dem=[180.0],
        vre=[30.0],
        tau_grid=[0.0, 50.0],
        gas_mult=[1.0],
        vre_mult=[1.0],
    )
    inp2 = load_input_bin(in2)
    ora2 = run_oracle(inp2)
    for exe in NATIVE_BINS:
        out2 = tmp_path / f"{exe.name}_g1.out"
        rc = subprocess.run([str(exe), str(in2), str(out2)], capture_output=True, timeout=10).returncode
        assert rc == 0
        res = parse_output_bin(out2)
        assert np.max(np.abs(res["scenarios"] - ora2["scenarios"])) < 1e-12

    # Case 3: G=17, H=3 (odd merge boundary just above 16-element insertion run + odd H=3 tail)
    rng17 = np.random.default_rng(17)
    in17 = tmp_path / "g17_h3.bin"
    _pack_synthetic(
        in17,
        cap=rng17.uniform(50.0, 300.0, 17).tolist(),
        hr=rng17.uniform(6.5, 12.0, 17).tolist(),
        vom=rng17.uniform(1.5, 8.0, 17).tolist(),
        co2=rng17.uniform(0.0, 1.0, 17).tolist(),
        fid=rng17.integers(0, 6, 17).tolist(),
        dem=[500.0, 2200.0, 9000.0],  # includes scarcity hour at h=2
        vre=[100.0, 200.0, 50.0],
        tau_grid=[0.0, 40.0],
        gas_mult=[1.0, 1.6],
        vre_mult=[1.0, 1.5],
    )
    inp17 = load_input_bin(in17)
    ora17 = run_oracle(inp17)
    for exe in NATIVE_BINS:
        out17 = tmp_path / f"{exe.name}_g17.out"
        rc = subprocess.run([str(exe), str(in17), str(out17)], capture_output=True, timeout=10).returncode
        assert rc == 0
        res = parse_output_bin(out17)
        rel17 = np.max(np.abs(res["scenarios"] - ora17["scenarios"]) / np.maximum(1.0, np.abs(ora17["scenarios"])))
        assert rel17 < 1e-13, f"{exe.name} g17_h3 parity failed: {rel17:.3e}"

    # Case 4: G=33, H=19 (> 16 insertion run, multiple bottom-up merge passes + final copy-back)
    rng = np.random.default_rng(42)
    g33 = 33
    h19 = 19
    in3 = tmp_path / "g33_h19.bin"
    _pack_synthetic(
        in3,
        cap=rng.uniform(20.0, 500.0, g33).tolist(),
        hr=rng.uniform(6.0, 13.0, g33).tolist(),
        vom=rng.uniform(1.0, 10.0, g33).tolist(),
        co2=rng.uniform(0.0, 1.1, g33).tolist(),
        fid=rng.integers(0, 6, g33).tolist(),
        dem=rng.uniform(100.0, 9000.0, h19).tolist(),
        vre=rng.uniform(0.0, 1500.0, h19).tolist(),
        tau_grid=[0.0, 35.0, 120.0],
        gas_mult=[0.7, 1.4],
        vre_mult=[1.0, 1.8],
    )
    inp3 = load_input_bin(in3)
    ora3 = run_oracle(inp3)
    for exe in NATIVE_BINS:
        out3 = tmp_path / f"{exe.name}_g33.out"
        rc = subprocess.run([str(exe), str(in3), str(out3)], capture_output=True, timeout=10).returncode
        assert rc == 0
        res = parse_output_bin(out3)
        rel = np.max(np.abs(res["scenarios"] - ora3["scenarios"]) / np.maximum(1.0, np.abs(ora3["scenarios"])))
        assert rel < 1e-13, f"{exe.name} g33 parity failed: {rel:.3e}"


@pytest.mark.parametrize("exe", NATIVE_BINS, ids=lambda p: p.name)
def test_adversarial_exact_exit_codes(tmp_path: pathlib.Path, exe: pathlib.Path) -> None:
    """Verify exact deterministic exit codes (1, 2, 3, 4, 5, 7) including hardlink aliasing & overflow."""
    out_ok = tmp_path / "out.bin"

    # Exit 1: wrong argc
    assert subprocess.run([str(exe)], capture_output=True, timeout=10).returncode == 1
    assert subprocess.run([str(exe), "only_one"], capture_output=True, timeout=10).returncode == 1
    assert subprocess.run([str(exe), "a", "b", "c"], capture_output=True, timeout=10).returncode == 1

    # Exit 2: nonexistent input or file shorter than 128 B
    assert subprocess.run([str(exe), str(tmp_path / "nope.bin"), str(out_ok)], capture_output=True).returncode == 2
    tiny = tmp_path / "tiny.bin"
    tiny.write_bytes(b"short")
    assert subprocess.run([str(exe), str(tiny), str(out_ok)], capture_output=True).returncode == 2

    # Build one valid reference file
    valid = tmp_path / "valid.bin"
    _pack_synthetic(
        valid,
        cap=[100.0, 200.0],
        hr=[7.0, 10.0],
        vom=[3.0, 4.5],
        co2=[0.4, 0.95],
        fid=[3, 2],
        dem=[120.0, 250.0],
        vre=[10.0, 20.0],
        tau_grid=[0.0, 50.0],
        gas_mult=[1.0],
        vre_mult=[1.0],
    )
    valid_sha = hashlib.sha256(valid.read_bytes()).hexdigest()

    # Exit 4: exact path, symlink, AND hardlink (st_dev, st_ino) aliasing without truncating input!
    assert subprocess.run([str(exe), str(valid), str(valid)], capture_output=True).returncode == 4
    assert hashlib.sha256(valid.read_bytes()).hexdigest() == valid_sha, "Input mutated on same-path aliasing!"

    sym = tmp_path / f"sym_{exe.name}.bin"
    sym.symlink_to(valid)
    assert subprocess.run([str(exe), str(valid), str(sym)], capture_output=True).returncode == 4
    assert hashlib.sha256(valid.read_bytes()).hexdigest() == valid_sha, "Input mutated on symlink aliasing!"

    hlink = tmp_path / f"hard_{exe.name}.bin"
    os.link(valid, hlink)
    assert subprocess.run([str(exe), str(valid), str(hlink)], capture_output=True).returncode == 4
    assert hashlib.sha256(valid.read_bytes()).hexdigest() == valid_sha, "Input mutated on hardlink aliasing!"

    # Exit 4: output directory nonexistent
    assert subprocess.run([str(exe), str(valid), str(tmp_path / "no_dir" / "out.bin")], capture_output=True).returncode == 4

    # Exit 5: output write error (RLIMIT_FSIZE=0 with SIGXFSZ ignored -> write returns EFBIG)
    def _zero_fsize() -> None:
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))

    out_e5 = tmp_path / f"out_e5_{exe.name}.bin"
    assert (
        subprocess.run([str(exe), str(valid), str(out_e5)], preexec_fn=_zero_fsize, capture_output=True).returncode
        == 5
    )

    # Exit 3: bad magic, bad version, truncated payload, NaN/Inf header, out-of-range header bounds
    bad_magic = tmp_path / "bad_magic.bin"
    _pack_synthetic(bad_magic, [100.0], [7.0], [3.0], [0.4], [3], [50.0], [0.0], [0.0], [1.0], [1.0], magic=0xDEAD)
    assert subprocess.run([str(exe), str(bad_magic), str(out_ok)], capture_output=True).returncode == 3

    bad_ver = tmp_path / "bad_ver.bin"
    _pack_synthetic(bad_ver, [100.0], [7.0], [3.0], [0.4], [3], [50.0], [0.0], [0.0], [1.0], [1.0], version=9)
    assert subprocess.run([str(exe), str(bad_ver), str(out_ok)], capture_output=True).returncode == 3

    trunc = tmp_path / "trunc.bin"
    trunc.write_bytes(valid.read_bytes()[:-8])
    assert subprocess.run([str(exe), str(trunc), str(out_ok)], capture_output=True).returncode == 3

    for bad_voll in (math.nan, math.inf, -math.inf, 0.0, -10.0):
        f = tmp_path / "bad_voll.bin"
        _pack_synthetic(f, [100.0], [7.0], [3.0], [0.4], [3], [50.0], [0.0], [0.0], [1.0], [1.0], voll=bad_voll)
        assert subprocess.run([str(exe), str(f), str(out_ok)], capture_output=True).returncode == 3

    bad_fs = tmp_path / "bad_fs.bin"
    _pack_synthetic(bad_fs, [100.0], [7.0], [3.0], [0.4], [3], [50.0], [0.0], [0.0], [1.0], [1.0], firm_share=1.5)
    assert subprocess.run([str(exe), str(bad_fs), str(out_ok)], capture_output=True).returncode == 3

    bad_bfp = tmp_path / "bad_bfp.bin"
    _pack_synthetic(
        bad_bfp, [100.0], [7.0], [3.0], [0.4], [3], [50.0], [0.0], [0.0], [1.0], [1.0],
        base_fp=[0.0, 0.0, 2.5, math.nan, 14.0, 3.0],
    )
    assert subprocess.run([str(exe), str(bad_bfp), str(out_ok)], capture_output=True).returncode == 3

    # Exit 7: NaN, +Inf, -Inf, negative across EVERY payload array (cap, hr, vom, co2, dem, vre, tau, gas_mult, vre_mult)
    for bad_val in (math.nan, math.inf, -math.inf, -1.0):
        cases = [
            ("cap", {"cap": [bad_val, 100.0]}),
            ("hr", {"hr": [7.0, bad_val]}),
            ("vom", {"vom": [bad_val, 3.0]}),
            ("co2", {"co2": [0.4, bad_val]}),
            ("dem", {"dem": [50.0, bad_val]}),
            ("vre", {"vre": [bad_val, 0.0]}),
            ("tau", {"tau_grid": [bad_val]}),
            ("gas_mult", {"gas_mult": [bad_val]}),
            ("vre_mult", {"vre_mult": [bad_val]}),
        ]
        for cname, ov in cases:
            kw = {
                "cap": [100.0, 100.0],
                "hr": [7.0, 7.0],
                "vom": [3.0, 3.0],
                "co2": [0.4, 0.4],
                "fid": [3, 3],
                "dem": [50.0, 50.0],
                "vre": [0.0, 0.0],
                "tau_grid": [0.0],
                "gas_mult": [1.0],
                "vre_mult": [1.0],
            }
            kw.update(ov)
            fp = tmp_path / f"bad_{cname}.bin"
            _pack_synthetic(fp, **kw)
            rc = subprocess.run([str(exe), str(fp), str(out_ok)], capture_output=True).returncode
            assert rc == 7, f"{exe.name} field={cname} val={bad_val} expected exit 7, got {rc}"

    # Zero capacity must exit 7
    f_cap0 = tmp_path / "cap0.bin"
    _pack_synthetic(f_cap0, [0.0, 100.0], [7.0, 7.0], [3.0, 3.0], [0.4, 0.4], [3, 3], [50.0, 50.0], [0.0, 0.0], [0.0], [1.0], [1.0])
    assert subprocess.run([str(exe), str(f_cap0), str(out_ok)], capture_output=True).returncode == 7

    # Invalid fuel_id >= n_fuels must exit 7
    f_fid = tmp_path / "bad_fid.bin"
    _pack_synthetic(f_fid, [100.0, 100.0], [7.0, 7.0], [3.0, 3.0], [0.4, 0.4], [3, 6], [50.0, 50.0], [0.0, 0.0], [0.0], [1.0], [1.0])
    assert subprocess.run([str(exe), str(f_fid), str(out_ok)], capture_output=True).returncode == 7

    # Exit 7: Finite operands that overflow to +Inf/NaN during marginal-cost, product, or slope arithmetic
    f_ovf_mc = tmp_path / "ovf_mc.bin"
    _pack_synthetic(f_ovf_mc, [100.0, 100.0], [1e308, 7.0], [3.0, 3.0], [0.4, 0.4], [3, 3], [50.0, 50.0], [0.0, 0.0], [0.0], [1.0], [1.0])
    assert subprocess.run([str(exe), str(f_ovf_mc), str(out_ok)], capture_output=True).returncode == 7

    f_ovf_prod = tmp_path / "ovf_prod.bin"
    _pack_synthetic(f_ovf_prod, [1e200, 100.0], [0.0, 0.0], [1e200, 3.0], [0.0, 0.0], [3, 3], [50.0, 50.0], [0.0, 0.0], [0.0], [1.0], [1.0])
    assert subprocess.run([str(exe), str(f_ovf_prod), str(out_ok)], capture_output=True).returncode == 7

    f_ovf_slope = tmp_path / "ovf_slope.bin"
    _pack_synthetic(
        f_ovf_slope, [1e-10], [0.0], [1.0], [0.0], [3], [1e-10], [0.0], [0.0], [1.0], [1.0],
        voll=1e300, withhold_mw=1e-12, firm_share=0.15,
    )
    assert subprocess.run([str(exe), str(f_ovf_slope), str(out_ok)], capture_output=True).returncode == 7
