"""Strict FP64 parity, tie-breaking, economic invariant, and adversarial exit-code tests."""

from __future__ import annotations

import hashlib
import math
import pathlib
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

        # Live hardware frequency & positive timing check
        assert res["cntfrq"] in (24_000_000, 1_000_000_000) or res["cntfrq"] >= 1_000_000
        assert res["compute_ns"] > 0

        # Class A (< 1e-12 relative) across all 217 x 16 = 3,472 scenario metrics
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
        lerner_mean = sc[:, 0, 11]
        lerner_peak = sc[:, 0, 12]
        assert np.all(np.diff(prices) >= -1e-9), "Clearing price must be non-decreasing in carbon tax"
        assert np.all(np.diff(co2) <= 1e-9), "CO2 emissions must be non-increasing in carbon tax"
        assert np.all(ps >= -1e-9), "Inframarginal producer surplus must be non-negative"
        assert np.all((lerner_mean >= 0.0) & (lerner_mean <= lerner_peak + 1e-12) & (lerner_peak <= 1.0 + 1e-12))

        # Wind/Solar entry monotonicity at tau=$0: shock 0 (1.0x) -> 3 (1.25x) -> 4 (1.5x) -> 5 (2.0x)
        vre_shocks = [0, 3, 4, 5]
        vre_prices = [sc[0, s, 0] for s in vre_shocks]
        vre_co2 = [sc[0, s, 4] for s in vre_shocks]
        assert all(vre_prices[k] >= vre_prices[k + 1] - 1e-9 for k in range(len(vre_prices) - 1))
        assert all(vre_co2[k] >= vre_co2[k + 1] - 1e-9 for k in range(len(vre_co2) - 1))


def test_deterministic_tie_breaking_and_odd_dimensions_and_scarcity(tmp_path: pathlib.Path) -> None:
    """Test equal-MC tie-breaking, G=1/3/17/33, H=1/3/7, zero net-load, and VOLL scarcity."""
    # Case 1: Equal marginal costs at tau=0 (all MC == $30.0) with distinct CO2 & fuel IDs
    # Stable sort MUST preserve original index order [0, 1, 2, 3, 4] -> coal/gas/CO2 depend strictly on tie order!
    in1 = tmp_path / "ties_odd.bin"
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
        voll=3500.0,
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

    # Case 3: G=33 (> 16 insertion run, triggers multiple bottom-up merge passes + final copy-back)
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
    """Verify exact deterministic exit codes (1, 2, 3, 4, 7) on all adversarial inputs."""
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

    # Exit 4: exact path aliasing AND symlink/hardlink (st_dev, st_ino) aliasing without truncating input!
    assert subprocess.run([str(exe), str(valid), str(valid)], capture_output=True).returncode == 4
    assert hashlib.sha256(valid.read_bytes()).hexdigest() == valid_sha, "Input was mutated on same-path aliasing!"

    sym = tmp_path / f"sym_{exe.name}.bin"
    sym.symlink_to(valid)
    assert subprocess.run([str(exe), str(valid), str(sym)], capture_output=True).returncode == 4
    assert hashlib.sha256(valid.read_bytes()).hexdigest() == valid_sha, "Input was mutated on symlink aliasing!"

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

    # Exit 7: NaN, +Inf, -Inf, negative/zero domain violations, and invalid fuel_id in payload!
    for bad_val in (math.nan, math.inf, -math.inf, -1.0):
        f_cap = tmp_path / "bad_cap.bin"
        _pack_synthetic(f_cap, [bad_val, 100.0], [7.0, 7.0], [3.0, 3.0], [0.4, 0.4], [3, 3], [50.0, 50.0], [0.0, 0.0], [0.0], [1.0], [1.0])
        assert subprocess.run([str(exe), str(f_cap), str(out_ok)], capture_output=True).returncode == 7

        f_dem = tmp_path / "bad_dem.bin"
        _pack_synthetic(f_dem, [100.0, 100.0], [7.0, 7.0], [3.0, 3.0], [0.4, 0.4], [3, 3], [50.0, bad_val], [0.0, 0.0], [0.0], [1.0], [1.0])
        assert subprocess.run([str(exe), str(f_dem), str(out_ok)], capture_output=True).returncode == 7

        f_tau = tmp_path / "bad_tau.bin"
        _pack_synthetic(f_tau, [100.0, 100.0], [7.0, 7.0], [3.0, 3.0], [0.4, 0.4], [3, 3], [50.0, 50.0], [0.0, 0.0], [bad_val], [1.0], [1.0])
        assert subprocess.run([str(exe), str(f_tau), str(out_ok)], capture_output=True).returncode == 7

    # Zero capacity must exit 7
    f_cap0 = tmp_path / "cap0.bin"
    _pack_synthetic(f_cap0, [0.0, 100.0], [7.0, 7.0], [3.0, 3.0], [0.4, 0.4], [3, 3], [50.0, 50.0], [0.0, 0.0], [0.0], [1.0], [1.0])
    assert subprocess.run([str(exe), str(f_cap0), str(out_ok)], capture_output=True).returncode == 7

    # Invalid fuel_id >= n_fuels must exit 7
    f_fid = tmp_path / "bad_fid.bin"
    _pack_synthetic(f_fid, [100.0, 100.0], [7.0, 7.0], [3.0, 3.0], [0.4, 0.4], [3, 6], [50.0, 50.0], [0.0, 0.0], [0.0], [1.0], [1.0])
    assert subprocess.run([str(exe), str(f_fid), str(out_ok)], capture_output=True).returncode == 7
