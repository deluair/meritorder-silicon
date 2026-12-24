"""Independent NumPy/SciPy reference oracle & binary I/O helpers for meritorder-silicon.

Implements the wholesale electricity merit-order dispatch stack, carbon-price
counterfactuals, wind/solar entry shocks, and unilateral withholding residual-demand
slope & Lerner index using pure NumPy vectorized operations (`np.argsort(..., kind='mergesort')`
and `np.searchsorted(..., side='left')`), completely independent of the raw ARM64+NEON
and C implementations.
"""

from __future__ import annotations

import pathlib
import struct
import time
from typing import Any

import numpy as np

MORD_MAGIC = 0x3130303044524F4D  # "MORD0001"
MORDOUT_MAGIC = 0x3154554F44524F4D  # "MORDOUT1"
MORD_VERSION = 1

FUEL_COAL = 2
FUEL_GAS = 3

SCENARIO_METRIC_NAMES = [
    "mean_price_usd_mwh",
    "load_wtd_price_usd_mwh",
    "peak_price_usd_mwh",
    "total_system_cost_musd",
    "total_co2_mt",
    "total_ps_musd",
    "total_consumer_pay_musd",
    "total_vre_rev_musd",
    "total_unmet_gwh",
    "scarcity_hours",
    "mean_slope_usd_per_gw",
    "mean_lerner_index",
    "peak_lerner_index",
    "coal_gen_twh",
    "gas_gen_twh",
    "net_load_twh",
    "total_unserved_loss_musd",
]
N_METRICS = len(SCENARIO_METRIC_NAMES)


def load_input_bin(path: pathlib.Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if len(raw) < 128:
        raise ValueError(f"Input file too short: {len(raw)} B")
    hdr = struct.unpack_from("<QIIIIIIdddQ6d2Q", raw, 0)
    magic, version, g_cnt, h_cnt, n_tau, n_shock, n_fuels = hdr[0:7]
    voll, withhold_mw, firm_share = hdr[7:10]
    base_fuel_prices = np.array(hdr[11:17], dtype=np.float64)
    if magic != MORD_MAGIC or version != MORD_VERSION:
        raise ValueError(f"Invalid header magic/version: {magic:#x} v{version}")

    fid_bytes = ((g_cnt + 1) & ~1) * 4
    expected = 128 + 32 * g_cnt + fid_bytes + 16 * h_cnt + 8 * n_tau + 16 * n_shock
    if len(raw) != expected:
        raise ValueError(f"Input byte size mismatch: got {len(raw)}, expected {expected}")

    off = 128
    cap_mw = np.frombuffer(raw, dtype="<f8", count=g_cnt, offset=off).copy()
    off += 8 * g_cnt
    hr_mmbtu = np.frombuffer(raw, dtype="<f8", count=g_cnt, offset=off).copy()
    off += 8 * g_cnt
    vom_usd = np.frombuffer(raw, dtype="<f8", count=g_cnt, offset=off).copy()
    off += 8 * g_cnt
    co2_rate = np.frombuffer(raw, dtype="<f8", count=g_cnt, offset=off).copy()
    off += 8 * g_cnt
    fuel_id = np.frombuffer(raw, dtype="<u4", count=g_cnt, offset=off).copy()
    off += fid_bytes
    demand_mw = np.frombuffer(raw, dtype="<f8", count=h_cnt, offset=off).copy()
    off += 8 * h_cnt
    vre_mw = np.frombuffer(raw, dtype="<f8", count=h_cnt, offset=off).copy()
    off += 8 * h_cnt
    tau_grid = np.frombuffer(raw, dtype="<f8", count=n_tau, offset=off).copy()
    off += 8 * n_tau
    gas_mult = np.frombuffer(raw, dtype="<f8", count=n_shock, offset=off).copy()
    off += 8 * n_shock
    vre_mult = np.frombuffer(raw, dtype="<f8", count=n_shock, offset=off).copy()

    return {
        "G": g_cnt,
        "H": h_cnt,
        "n_tau": n_tau,
        "n_shock": n_shock,
        "n_fuels": n_fuels,
        "voll": voll,
        "withhold_mw": withhold_mw,
        "firm_share": firm_share,
        "base_fuel_prices": base_fuel_prices,
        "cap_mw": cap_mw,
        "hr_mmbtu": hr_mmbtu,
        "vom_usd": vom_usd,
        "co2_rate": co2_rate,
        "fuel_id": fuel_id,
        "demand_mw": demand_mw,
        "vre_mw": vre_mw,
        "tau_grid": tau_grid,
        "gas_mult": gas_mult,
        "vre_mult": vre_mult,
    }


def parse_output_bin(path: pathlib.Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if len(raw) < 64:
        raise ValueError(f"Output file too short: {len(raw)} B")
    magic, version, g_cnt, h_cnt, n_tau, n_shock, _res, ticks, cntfrq, compute_ns, _res2 = struct.unpack_from(
        "<QIIIIIIQQQQ", raw, 0
    )
    if magic != MORDOUT_MAGIC or version != MORD_VERSION:
        raise ValueError(f"Invalid output magic/version: {magic:#x} v{version}")

    n_scen = n_tau * n_shock
    expected = 64 + n_scen * N_METRICS * 8 + 16 * h_cnt + 24 * g_cnt
    if len(raw) != expected:
        raise ValueError(f"Output size mismatch: got {len(raw)}, expected {expected}")

    off = 64
    scenarios = np.frombuffer(raw, dtype="<f8", count=n_scen * N_METRICS, offset=off).reshape(n_scen, N_METRICS).copy()
    off += n_scen * N_METRICS * 8
    base_hourly_price = np.frombuffer(raw, dtype="<f8", count=h_cnt, offset=off).copy()
    off += 8 * h_cnt
    base_hourly_lerner = np.frombuffer(raw, dtype="<f8", count=h_cnt, offset=off).copy()
    off += 8 * h_cnt
    base_stack_cum_mw = np.frombuffer(raw, dtype="<f8", count=g_cnt, offset=off).copy()
    off += 8 * g_cnt
    base_stack_mc = np.frombuffer(raw, dtype="<f8", count=g_cnt, offset=off).copy()
    off += 8 * g_cnt
    base_stack_fid = np.frombuffer(raw, dtype="<f8", count=g_cnt, offset=off).copy()

    return {
        "G": g_cnt,
        "H": h_cnt,
        "n_tau": n_tau,
        "n_shock": n_shock,
        "ticks": ticks,
        "cntfrq": cntfrq,
        "compute_ns": compute_ns,
        "compute_ms": compute_ns / 1e6,
        "scenarios": scenarios,
        "base_hourly_price": base_hourly_price,
        "base_hourly_lerner": base_hourly_lerner,
        "base_stack_cum_mw": base_stack_cum_mw,
        "base_stack_mc": base_stack_mc,
        "base_stack_fid": base_stack_fid,
    }


def run_oracle(inp: dict[str, Any]) -> dict[str, Any]:
    """Independent vectorized NumPy merit-order counterfactual solver."""
    g_cnt = inp["G"]
    h_cnt = inp["H"]
    n_tau = inp["n_tau"]
    n_shock = inp["n_shock"]
    voll = float(inp["voll"])
    dk = float(inp["withhold_mw"])
    firm_share = float(inp["firm_share"])
    base_fp = inp["base_fuel_prices"]
    cap = inp["cap_mw"]
    hr = inp["hr_mmbtu"]
    vom = inp["vom_usd"]
    co2 = inp["co2_rate"]
    fid = inp["fuel_id"]
    dem = inp["demand_mw"]
    vre = inp["vre_mw"]
    tau_grid = inp["tau_grid"]
    gas_mult = inp["gas_mult"]
    vre_mult = inp["vre_mult"]

    n_scen = n_tau * n_shock
    scenarios = np.zeros((n_scen, N_METRICS), dtype=np.float64)
    base_hourly_price = np.zeros(h_cnt, dtype=np.float64)
    base_hourly_lerner = np.zeros(h_cnt, dtype=np.float64)
    base_stack_cum_mw = np.zeros(g_cnt, dtype=np.float64)
    base_stack_mc = np.zeros(g_cnt, dtype=np.float64)
    base_stack_fid = np.zeros(g_cnt, dtype=np.float64)

    t0 = time.perf_counter_ns()
    for b in range(n_shock):
        # Fuel price vector for shock b (scales Natural Gas fuel_id == 3)
        fp = base_fp.copy()
        fp[FUEL_GAS] *= gas_mult[b]
        mc0 = hr * fp[fid] + vom

        # Hourly net demand Q_t and withheld demand Q+_t
        vre_scaled = vre_mult[b] * vre
        q_net = np.maximum(0.0, dem - vre_scaled)
        q_plus = q_net + dk
        vre_served = np.minimum(dem, vre_scaled)
        total_vre_served = float(np.sum(vre_served))

        for a in range(n_tau):
            mc = mc0 + tau_grid[a] * co2
            # Stable sort breaks equal-MC ties by ascending original index
            order = np.argsort(mc, kind="mergesort")
            s_mc = mc[order]
            s_cap = cap[order]
            s_co2 = co2[order]
            s_fid = fid[order]

            cum_k = np.empty(g_cnt + 1, dtype=np.float64)
            cum_k[0] = 0.0
            np.cumsum(s_cap, out=cum_k[1:])

            cum_c = np.empty(g_cnt + 1, dtype=np.float64)
            cum_c[0] = 0.0
            np.cumsum(s_cap * s_mc, out=cum_c[1:])

            cum_e = np.empty(g_cnt + 1, dtype=np.float64)
            cum_e[0] = 0.0
            np.cumsum(s_cap * s_co2, out=cum_e[1:])

            is_coal = (s_fid == FUEL_COAL).astype(np.float64)
            is_gas = (s_fid == FUEL_GAS).astype(np.float64)
            cum_coal = np.empty(g_cnt + 1, dtype=np.float64)
            cum_coal[0] = 0.0
            np.cumsum(s_cap * is_coal, out=cum_coal[1:])

            cum_gas = np.empty(g_cnt + 1, dtype=np.float64)
            cum_gas[0] = 0.0
            np.cumsum(s_cap * is_gas, out=cum_gas[1:])

            s_max = cum_k[g_cnt]

            # Market clearing across all H hours
            zero_mask = q_net <= 0.0
            scar_mask = q_net > s_max
            norm_mask = (~zero_mask) & (~scar_mask)

            idx = np.searchsorted(cum_k[1:], q_net, side="left")
            idx_safe = np.minimum(idx, g_cnt - 1)

            delta = q_net - cum_k[idx_safe]
            price = np.where(zero_mask, 0.0, np.where(scar_mask, voll, s_mc[idx_safe]))
            cost = np.where(zero_mask, 0.0, np.where(scar_mask, cum_c[g_cnt], cum_c[idx_safe] + delta * s_mc[idx_safe]))
            emiss = np.where(zero_mask, 0.0, np.where(scar_mask, cum_e[g_cnt], cum_e[idx_safe] + delta * s_co2[idx_safe]))
            served = np.where(zero_mask, 0.0, np.where(scar_mask, s_max, q_net))
            ps = price * served - cost
            unmet = np.where(scar_mask, q_net - s_max, 0.0)
            coal_mwh = np.where(
                zero_mask,
                0.0,
                np.where(scar_mask, cum_coal[g_cnt], cum_coal[idx_safe] + delta * is_coal[idx_safe]),
            )
            gas_mwh = np.where(
                zero_mask,
                0.0,
                np.where(scar_mask, cum_gas[g_cnt], cum_gas[idx_safe] + delta * is_gas[idx_safe]),
            )

            # Withholding price P(Q_t + dK), local supply slope, and strategic Lerner index
            zp_mask = q_plus <= 0.0
            sp_mask = q_plus > s_max
            idx_p = np.searchsorted(cum_k[1:], q_plus, side="left")
            idx_p_safe = np.minimum(idx_p, g_cnt - 1)
            price_p = np.where(zp_mask, 0.0, np.where(sp_mask, voll, s_mc[idx_p_safe]))

            slope = (price_p - price) / dk
            valid_l = (price > 0.0) & (q_net > 0.0)
            lerner = np.zeros(h_cnt, dtype=np.float64)
            lerner[valid_l] = np.minimum(1.0, (firm_share * q_net[valid_l] * slope[valid_l]) / price[valid_l])

            # Consumer expenditure is strictly on SERVED energy (VRE served + dispatchable served);
            # unserved energy welfare loss (VOLL * unmet) is accounted separately.
            served_total = vre_served + served
            pay = price * served_total
            vre_rev = price * vre_served
            sum_unmet = float(np.sum(unmet))
            sum_served_disp = float(np.sum(served))
            total_served_dem = total_vre_served + sum_served_disp

            s_idx = a * n_shock + b
            scenarios[s_idx, 0] = float(np.sum(price)) / h_cnt
            scenarios[s_idx, 1] = float(np.sum(pay)) / total_served_dem if total_served_dem > 0.0 else 0.0
            scenarios[s_idx, 2] = float(np.max(price))
            scenarios[s_idx, 3] = float(np.sum(cost)) / 1e6
            scenarios[s_idx, 4] = float(np.sum(emiss)) / 1e6
            scenarios[s_idx, 5] = float(np.sum(ps)) / 1e6
            scenarios[s_idx, 6] = float(np.sum(pay)) / 1e6
            scenarios[s_idx, 7] = float(np.sum(vre_rev)) / 1e6
            scenarios[s_idx, 8] = sum_unmet / 1e3
            scenarios[s_idx, 9] = float(np.sum(scar_mask))
            scenarios[s_idx, 10] = (float(np.sum(slope)) / h_cnt) * 1000.0
            scenarios[s_idx, 11] = float(np.sum(lerner)) / h_cnt
            scenarios[s_idx, 12] = float(np.max(lerner))
            scenarios[s_idx, 13] = float(np.sum(coal_mwh)) / 1e6
            scenarios[s_idx, 14] = float(np.sum(gas_mwh)) / 1e6
            scenarios[s_idx, 15] = sum_served_disp / 1e6
            scenarios[s_idx, 16] = (sum_unmet * voll) / 1e6

            if a == 0 and b == 0:
                base_hourly_price[:] = price
                base_hourly_lerner[:] = lerner
                base_stack_cum_mw[:] = cum_k[1:]
                base_stack_mc[:] = s_mc
                base_stack_fid[:] = s_fid.astype(np.float64)

            _ = norm_mask  # clarify partition

    t1 = time.perf_counter_ns()
    return {
        "G": g_cnt,
        "H": h_cnt,
        "n_tau": n_tau,
        "n_shock": n_shock,
        "compute_ns": t1 - t0,
        "compute_ms": (t1 - t0) / 1e6,
        "scenarios": scenarios,
        "base_hourly_price": base_hourly_price,
        "base_hourly_lerner": base_hourly_lerner,
        "base_stack_cum_mw": base_stack_cum_mw,
        "base_stack_mc": base_stack_mc,
        "base_stack_fid": base_stack_fid,
    }
