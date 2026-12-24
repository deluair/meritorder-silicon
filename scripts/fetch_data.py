#!/usr/bin/env python3
"""Fetch, parse, pack, and verify primary-source US power-fleet & hourly load data.

Default mode (`--verify`, or no flags) is STRICTLY READ-ONLY and fails closed if
`data/manifest.json` is missing, malformed, empty, or if any pinned artifact
mismatches its SHA-256 digest or byte count.

Use `--fetch` to download primary-source federal datasets, build reproducible
PJM and ERCOT generator + 2025 hourly load panels, pack `MORD0001` binary inputs
for `dist/meritorder_arm64`, and write `data/manifest.json`.

Primary Sources (100% US Federal Government Public Domain):
  1. US EPA eGRID2023 Rev. 2 (GEN23 + PLNT23 sheets):
     https://www.epa.gov/system/files/documents/2025-06/egrid2023_data_rev2.xlsx
     - Generator-level nameplate capacity (MW), status (`OP`), prime mover, and
       plant-level nominal heat rate (BTU/kWh -> MMBtu/MWh) & CO2 output emission
       rate (lb/MWh -> metric tons CO2/MWh, exact 0.00045359237 t/lb).
  2. US EIA Form EIA-930 Hourly Electric Grid Monitor (2025 full year, 8,760h):
     https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jan_Jun.csv
     https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jul_Dec.csv
     - Official hourly adjusted demand (MW) and observed wind + solar generation (MW)
       for PJM Interconnection (`PJM`) and ERCOT (`ERCO`).
  3. US EIA Monthly Energy Review Table 9.9 (2025 annual fossil-fuel receipts cost):
     https://www.eia.gov/totalenergy/data/browser/csv.php?tbl=T09.09
     - Delivered electric-power sector fuel costs ($/MMBtu): coal (`CLERDUS`),
       natural gas (`NGERDUS`), total petroleum (`PAERDUS`), distillate (`DKERDUS`).
  4. Federal Reserve Economic Data (FRED) Henry Hub Natural Gas Spot Price (`DHHNGSP`):
     https://fred.stlouisfed.org/graph/fredgraph.csv?id=DHHNGSP
     - Daily Henry Hub spot price cross-check for 2025.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import pathlib
import re
import statistics
import struct
import sys
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"

MORD_MAGIC = 0x3130303044524F4D  # "MORD0001" little-endian
MORD_VERSION = 1
YEAR = 2025
HOURS_IN_YEAR = 8760
LBS_TO_METRIC_TON = 0.00045359237  # exact international avoirdupois pound -> metric ton

# Fuel IDs (0..5)
FUEL_NUCLEAR = 0
FUEL_HYDRO = 1
FUEL_COAL = 2
FUEL_GAS = 3
FUEL_OIL = 4
FUEL_OTHER = 5
N_FUELS = 6

FUEL_NAMES = ["NUCLEAR", "HYDRO", "COAL", "GAS", "OIL", "OTHER"]

# EIA AEO / NREL ATB transparent representative Variable O&M ($/MWh) by fuel/prime mover
# Nuclear fuel cost (~$6.50/MWh) + VOM (~$2.50/MWh) = $9.00/MWh; Hydro VOM = $1.50/MWh
VOM_MAP = {
    "NUCLEAR": 9.00,
    "HYDRO": 1.50,
    "COAL": 4.50,
    "GAS_CC": 2.50,
    "GAS_CT": 5.50,
    "GAS_OTHER": 3.50,
    "OIL": 6.00,
    "OTHER": 5.00,
}

# Physical sanity clamps for extreme CHP/cogeneration plant heat-rate/emission outliers in eGRID
HEAT_RATE_BOUNDS = {
    FUEL_COAL: (7.5, 16.0),
    FUEL_GAS: (5.8, 16.5),
    FUEL_OIL: (7.5, 18.0),
    FUEL_OTHER: (7.0, 18.0),
}
CO2_RATE_BOUNDS = {
    FUEL_COAL: (0.65, 1.50),
    FUEL_GAS: (0.28, 1.10),
    FUEL_OIL: (0.50, 1.40),
    FUEL_OTHER: (0.00, 1.20),
}

# 2D Counterfactual Policy Grid: 31 carbon prices x 7 shocks = 217 scenarios (1,900,920 market-hours)
TAU_GRID = [float(5 * k) for k in range(31)]  # $0, $5, ..., $150 / tCO2
SHOCKS = [
    {"id": 0, "name": "Baseline (2025 Fuels & VRE)", "gas_mult": 1.00, "vre_mult": 1.00},
    {"id": 1, "name": "Low Gas (-40%)", "gas_mult": 0.60, "vre_mult": 1.00},
    {"id": 2, "name": "High Gas (+75%)", "gas_mult": 1.75, "vre_mult": 1.00},
    {"id": 3, "name": "+25% Wind & Solar Entry", "gas_mult": 1.00, "vre_mult": 1.25},
    {"id": 4, "name": "+50% Wind & Solar Entry", "gas_mult": 1.00, "vre_mult": 1.50},
    {"id": 5, "name": "+100% Wind & Solar Entry", "gas_mult": 1.00, "vre_mult": 2.00},
    {"id": 6, "name": "+100% VRE + High Gas (+75%)", "gas_mult": 1.75, "vre_mult": 2.00},
]

SOURCES = {
    "egrid2023_rev2": "https://www.epa.gov/system/files/documents/2025-06/egrid2023_data_rev2.xlsx",
    "eia930_2025_h1": "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jan_Jun.csv",
    "eia930_2025_h2": "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jul_Dec.csv",
    "eia_mer_t09_09": "https://www.eia.gov/totalenergy/data/browser/csv.php?tbl=T09.09",
    "fred_dhhngsp": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DHHNGSP",
}

GRIDS = {
    "pjm": {
        "ba": "PJM",
        "label": "PJM Interconnection",
        "lst_offset_h": -5,
        "voll_usd_mwh": 2000.0,  # PJM FERC Order 831 / scarcity benchmark
        "withhold_mw": 1000.0,
        "firm_share": 0.15,
    },
    "ercot": {
        "ba": "ERCO",
        "label": "ERCOT (Texas)",
        "lst_offset_h": -6,
        "voll_usd_mwh": 5000.0,  # ERCOT High System-Wide Offer Cap (HCAP)
        "withhold_mw": 1000.0,
        "firm_share": 0.15,
    },
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _http_get_bytes(url: str, timeout: int = 180) -> tuple[bytes, dict[str, str]]:
    req = urllib.request.Request(url, headers={"Accept": "*/*", "User-Agent": "curl/8.7.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        meta = {
            "url": url,
            "bytes": len(raw),
            "sha256": sha256_bytes(raw),
            "last_modified": resp.headers.get("Last-Modified", ""),
        }
        return raw, meta


def _parse_float(s: str) -> float:
    s = s.strip().replace(",", "")
    if not s or s in (".", "NA", "N/A", "Not Available", "Not Applicable"):
        return math.nan
    try:
        v = float(s)
        return v if math.isfinite(v) else math.nan
    except ValueError:
        return math.nan


def _fetch_fuel_prices() -> tuple[list[float], dict[str, Any]]:
    """Fetch 2025 US electric-power fuel receipts costs (EIA MER T09.09) + FRED DHHNGSP."""
    mer_bytes, mer_meta = _http_get_bytes(SOURCES["eia_mer_t09_09"], timeout=60)
    mer_rows = list(csv.DictReader(io.StringIO(mer_bytes.decode("utf-8", errors="replace"))))

    def latest_annual(msn: str) -> tuple[str, float]:
        # Prefer 202513 (2025 annual average), fallback to latest available annual (*13)
        cands = []
        for r in mer_rows:
            if r.get("MSN") == msn:
                ym = r.get("YYYYMM", "")
                val = _parse_float(r.get("Value", ""))
                if ym.endswith("13") and math.isfinite(val):
                    cands.append((ym, val))
        if not cands:
            raise RuntimeError(f"Missing annual series {msn} in EIA MER T09.09")
        cands.sort()
        return cands[-1]

    coal_ym, coal_usd = latest_annual("CLERDUS")
    gas_ym, gas_usd = latest_annual("NGERDUS")
    pet_ym, pet_usd = latest_annual("PAERDUS")
    dist_ym, dist_usd = latest_annual("DKERDUS")

    # Cross-check with FRED daily Henry Hub natural gas spot price (DHHNGSP)
    fred_bytes, fred_meta = _http_get_bytes(SOURCES["fred_dhhngsp"], timeout=60)
    hh_2025: list[float] = []
    for r in csv.DictReader(io.StringIO(fred_bytes.decode("utf-8", errors="replace"))):
        d = r.get("observation_date", "")
        if d.startswith(f"{YEAR}-"):
            v = _parse_float(r.get("DHHNGSP", ""))
            if math.isfinite(v) and v > 0:
                hh_2025.append(v)
    hh_mean = statistics.mean(hh_2025) if hh_2025 else math.nan

    # Base fuel prices ($/MMBtu) indexed by FUEL_* (0..5)
    # Nuclear (0) and Hydro (1) have heat_rate = 0 (fuel/VOM carried in VOM_MAP)
    base_fuel_prices = [
        0.0,  # 0: NUCLEAR (carried in $/MWh VOM)
        0.0,  # 1: HYDRO
        round(coal_usd, 4),  # 2: COAL (EIA MER T09.09 CLERDUS)
        round(gas_usd, 4),  # 3: GAS (EIA MER T09.09 NGERDUS)
        round(pet_usd, 4),  # 4: OIL (EIA MER T09.09 PAERDUS total petroleum)
        3.00,  # 5: OTHER / BIOMASS representative feedstock ($/MMBtu)
    ]

    meta = {
        "eia_mer_t09_09": mer_meta,
        "fred_dhhngsp": fred_meta,
        "resolved_2025_prices_usd_per_mmbtu": {
            "coal_CLERDUS": {"period": coal_ym, "value": coal_usd},
            "natural_gas_NGERDUS": {"period": gas_ym, "value": gas_usd},
            "petroleum_PAERDUS": {"period": pet_ym, "value": pet_usd},
            "distillate_DKERDUS": {"period": dist_ym, "value": dist_usd},
            "henry_hub_DHHNGSP_2025_mean": round(hh_mean, 4),
            "henry_hub_DHHNGSP_2025_days": len(hh_2025),
            "biomass_other_assumed": 3.00,
        },
        "base_fuel_prices_vector": base_fuel_prices,
    }
    print(
        f"  [Fuels 2025] Coal=${coal_usd:.2f}/MMBtu ({coal_ym}), Gas=${gas_usd:.2f}/MMBtu ({gas_ym}; "
        f"HH spot mean=${hh_mean:.2f}), Petroleum=${pet_usd:.2f}/MMBtu ({pet_ym})"
    )
    return base_fuel_prices, meta


def _col_idx(cell_ref: str) -> int:
    m = re.match(r"([A-Z]+)", cell_ref)
    assert m is not None
    v = 0
    for ch in m.group(1):
        v = v * 26 + (ord(ch) - 64)
    return v - 1


def _read_egrid_fleets() -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Download eGRID2023 Rev. 2 xlsx and extract PJM & ERCOT operating dispatchable generators."""
    raw_bytes, src_meta = _http_get_bytes(SOURCES["egrid2023_rev2"], timeout=240)
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

    with tempfile.NamedTemporaryFile(suffix=".xlsx") as tf:
        tf.write(raw_bytes)
        tf.flush()
        with zipfile.ZipFile(tf.name) as z:
            # Shared strings
            ss: list[str] = []
            if "xl/sharedStrings.xml" in z.namelist():
                root = ET.fromstring(z.read("xl/sharedStrings.xml"))
                for si in root.findall(f"{ns}si"):
                    ss.append("".join(t.text or "" for t in si.iter(f"{ns}t")))

            wb = ET.fromstring(z.read("xl/workbook.xml"))
            rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
            rel_map = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
            sheet_paths: dict[str, str] = {}
            r_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
            for sh in wb.iter(f"{ns}sheet"):
                sheet_paths[sh.attrib["name"]] = "xl/" + rel_map[sh.attrib[r_ns]].lstrip("/")

            def iter_sheet(sheet_name: str) -> list[dict[int, str]]:
                rows: list[dict[int, str]] = []
                with z.open(sheet_paths[sheet_name]) as f:
                    for _, elem in ET.iterparse(f, events=("end",)):
                        if elem.tag == f"{ns}row":
                            rm: dict[int, str] = {}
                            for c in elem.findall(f"{ns}c"):
                                t = c.attrib.get("t", "")
                                v = c.find(f"{ns}v")
                                val = ""
                                if v is not None and v.text is not None:
                                    val = ss[int(v.text)] if t == "s" else v.text
                                rm[_col_idx(c.attrib["r"])] = val
                            rows.append(rm)
                            elem.clear()
                return rows

            plnt_rows = iter_sheet("PLNT23")
            gen_rows = iter_sheet("GEN23")

    pc = {v: k for k, v in plnt_rows[1].items()}
    gc = {v: k for k, v in gen_rows[1].items()}

    plant_map: dict[str, dict[str, Any]] = {}
    for r in plnt_rows[2:]:
        oris = r.get(pc["ORISPL"], "").strip()
        if not oris:
            continue
        htrt_btu = _parse_float(r.get(pc["PLHTRT"], ""))
        co2_lb = _parse_float(r.get(pc["PLCO2RTA"], ""))
        plant_map[oris] = {
            "pname": r.get(pc["PNAME"], "").strip(),
            "state": r.get(pc["PSTATABB"], "").strip(),
            "ba": r.get(pc["BACODE"], "").strip(),
            "fuel_cat": r.get(pc["PLFUELCT"], "").strip(),
            "heat_rate_mmbtu": (htrt_btu / 1000.0) if (math.isfinite(htrt_btu) and htrt_btu > 0) else math.nan,
            "co2_t_mwh": (co2_lb * LBS_TO_METRIC_TON) if (math.isfinite(co2_lb) and co2_lb >= 0) else math.nan,
        }

    target_bas = {cfg["ba"]: key for key, cfg in GRIDS.items()}
    raw_fleets: dict[str, list[dict[str, Any]]] = {k: [] for k in GRIDS}
    imputation_stats: dict[str, dict[str, int]] = {
        k: {"imputed_hr": 0, "clamped_hr": 0, "imputed_co2": 0, "clamped_co2": 0} for k in GRIDS
    }

    for r in gen_rows[2:]:
        if r.get(gc["GENSTAT"], "").strip() != "OP":
            continue
        oris = r.get(gc["ORISPL"], "").strip()
        pi = plant_map.get(oris)
        if pi is None or pi["ba"] not in target_bas:
            continue
        grid_key = target_bas[pi["ba"]]
        cap = _parse_float(r.get(gc["NAMEPCAP"], ""))
        if not math.isfinite(cap) or cap <= 0.0:
            continue
        fc = pi["fuel_cat"]
        prmvr = r.get(gc["PRMVR"], "").strip()
        # Exclude intermittent VRE (entered on hourly load side) and storage
        if fc in ("WIND", "SOLAR") or prmvr in ("BA", "ES", "FW", "CP"):
            continue

        if fc == "NUCLEAR":
            fid = FUEL_NUCLEAR
            vom = VOM_MAP["NUCLEAR"]
        elif fc == "HYDRO":
            fid = FUEL_HYDRO
            vom = VOM_MAP["HYDRO"]
        elif fc == "COAL":
            fid = FUEL_COAL
            vom = VOM_MAP["COAL"]
        elif fc == "GAS":
            fid = FUEL_GAS
            if prmvr in ("CA", "CT", "CS", "CC"):
                vom = VOM_MAP["GAS_CC"] if prmvr in ("CA", "CS", "CC") else VOM_MAP["GAS_CT"]
            elif prmvr in ("GT", "IC"):
                vom = VOM_MAP["GAS_CT"]
            else:
                vom = VOM_MAP["GAS_OTHER"]
        elif fc == "OIL":
            fid = FUEL_OIL
            vom = VOM_MAP["OIL"]
        else:
            fid = FUEL_OTHER
            vom = VOM_MAP["OTHER"]

        raw_fleets[grid_key].append(
            {
                "orispl": int(oris) if oris.isdigit() else 0,
                "genid": r.get(gc["GENID"], "").strip(),
                "pname": pi["pname"],
                "state": pi["state"],
                "prmvr": prmvr,
                "fuel_cat": fc,
                "fuel_id": fid,
                "capacity_mw": cap,
                "raw_hr": pi["heat_rate_mmbtu"],
                "raw_co2": pi["co2_t_mwh"],
                "vom_usd_mwh": vom,
            }
        )

    # Compute observed fuel-group medians per grid for transparent missing-value fallback
    default_hr = {FUEL_COAL: 10.5, FUEL_GAS: 7.8, FUEL_OIL: 11.5, FUEL_OTHER: 12.0}
    default_co2 = {FUEL_COAL: 0.98, FUEL_GAS: 0.42, FUEL_OIL: 0.85, FUEL_OTHER: 0.15}

    fleets: dict[str, list[dict[str, Any]]] = {}
    grid_summaries: dict[str, Any] = {}
    for gk, units in raw_fleets.items():
        # Deterministic canonical order by (orispl, genid)
        units.sort(key=lambda u: (u["orispl"], u["genid"]))

        hr_by_fid: dict[int, list[float]] = defaultdict(list)
        co2_by_fid: dict[int, list[float]] = defaultdict(list)
        for u in units:
            fid = u["fuel_id"]
            if fid in HEAT_RATE_BOUNDS:
                lo, hi = HEAT_RATE_BOUNDS[fid]
                if math.isfinite(u["raw_hr"]) and lo <= u["raw_hr"] <= hi:
                    hr_by_fid[fid].append(u["raw_hr"])
                clo, chi = CO2_RATE_BOUNDS[fid]
                if math.isfinite(u["raw_co2"]) and clo <= u["raw_co2"] <= chi:
                    co2_by_fid[fid].append(u["raw_co2"])

        med_hr = {
            fid: statistics.median(hr_by_fid[fid]) if hr_by_fid[fid] else default_hr[fid]
            for fid in HEAT_RATE_BOUNDS
        }
        med_co2 = {
            fid: statistics.median(co2_by_fid[fid]) if co2_by_fid[fid] else default_co2[fid]
            for fid in CO2_RATE_BOUNDS
        }

        clean: list[dict[str, Any]] = []
        fuel_mw: dict[str, float] = defaultdict(float)
        fuel_cnt: dict[str, int] = defaultdict(int)
        st = imputation_stats[gk]

        for u in units:
            fid = u["fuel_id"]
            if fid in (FUEL_NUCLEAR, FUEL_HYDRO):
                hr = 0.0
                co2 = 0.0
            else:
                lo, hi = HEAT_RATE_BOUNDS[fid]
                if not math.isfinite(u["raw_hr"]):
                    hr = med_hr[fid]
                    st["imputed_hr"] += 1
                elif u["raw_hr"] < lo or u["raw_hr"] > hi:
                    hr = min(max(u["raw_hr"], lo), hi)
                    st["clamped_hr"] += 1
                else:
                    hr = u["raw_hr"]

                clo, chi = CO2_RATE_BOUNDS[fid]
                if not math.isfinite(u["raw_co2"]):
                    co2 = med_co2[fid]
                    st["imputed_co2"] += 1
                elif u["raw_co2"] < clo or u["raw_co2"] > chi:
                    co2 = min(max(u["raw_co2"], clo), chi)
                    st["clamped_co2"] += 1
                else:
                    co2 = u["raw_co2"]

            fuel_mw[FUEL_NAMES[fid]] += u["capacity_mw"]
            fuel_cnt[FUEL_NAMES[fid]] += 1
            clean.append(
                {
                    "orispl": u["orispl"],
                    "genid": u["genid"],
                    "pname": u["pname"],
                    "state": u["state"],
                    "prmvr": u["prmvr"],
                    "fuel_name": FUEL_NAMES[fid],
                    "fuel_id": fid,
                    "capacity_mw": round(u["capacity_mw"], 4),
                    "heat_rate_mmbtu_mwh": round(hr, 6),
                    "vom_usd_mwh": round(u["vom_usd_mwh"], 4),
                    "co2_t_mwh": round(co2, 6),
                }
            )

        fleets[gk] = clean
        tot_mw = sum(u["capacity_mw"] for u in clean)
        grid_summaries[gk] = {
            "n_generators": len(clean),
            "total_dispatchable_mw": round(tot_mw, 2),
            "capacity_by_fuel_mw": {k: round(v, 2) for k, v in sorted(fuel_mw.items())},
            "count_by_fuel": dict(sorted(fuel_cnt.items())),
            "heat_rate_and_co2_cleaning": st,
        }
        print(
            f"  [eGRID {gk.upper():5s}] {len(clean):4d} dispatchable OP gens | {tot_mw:10,.1f} MW | "
            f"Gas={fuel_mw['GAS']:,.0f} Coal={fuel_mw['COAL']:,.0f} Nuc={fuel_mw['NUCLEAR']:,.0f} MW"
        )

    return fleets, {"source": src_meta, "fleets": grid_summaries}


def _fetch_eia930_hourly() -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Download 2025 full-year EIA-930 balance CSVs and extract 8,760h PJM & ERCOT profiles."""
    target_bas = {cfg["ba"]: key for key, cfg in GRIDS.items()}
    series: dict[str, dict[str, list[float]]] = {}
    for gk in GRIDS:
        series[gk] = {
            "demand_mw": [math.nan] * HOURS_IN_YEAR,
            "wind_mw": [0.0] * HOURS_IN_YEAR,
            "solar_mw": [0.0] * HOURS_IN_YEAR,
        }

    src_meta: dict[str, Any] = {}
    for key in ("eia930_2025_h1", "eia930_2025_h2"):
        raw_bytes, meta = _http_get_bytes(SOURCES[key], timeout=240)
        src_meta[key] = meta
        reader = csv.reader(io.TextIOWrapper(io.BytesIO(raw_bytes), encoding="utf-8", errors="replace"))
        hdr = next(reader)
        col = {h.strip(): i for i, h in enumerate(hdr)}

        i_ba = col["Balancing Authority"]
        i_utc = col["UTC Time at End of Hour"]
        i_dem_adj = col["Demand (MW) (Adjusted)"]
        i_dem_raw = col["Demand (MW)"]
        # Exact column lookups (robust to EIA's known 'witho' typo on col 55)
        sol_cols = [
            i for i, h in enumerate(hdr)
            if h.strip().startswith("Net Generation (MW) from Solar") and "(Adjusted)" in h
        ]
        wind_cols = [
            i for i, h in enumerate(hdr)
            if h.strip().startswith("Net Generation (MW) from Wind") and "(Adjusted)" in h
        ]
        assert len(sol_cols) == 2 and len(wind_cols) == 2, f"Unexpected VRE columns: {sol_cols}, {wind_cols}"

        for row in reader:
            if len(row) <= max(i_dem_adj, max(sol_cols), max(wind_cols)):
                continue
            ba = row[i_ba].strip()
            if ba not in target_bas:
                continue
            gk = target_bas[ba]
            utc_str = row[i_utc].strip()
            if not utc_str:
                continue
            utc_end = dt.datetime.strptime(utc_str, "%m/%d/%Y %I:%M:%S %p")
            # Start-of-hour in fixed Local Standard Time (no DST jumps -> exact 8,760h)
            lst_start = utc_end - dt.timedelta(hours=1) + dt.timedelta(hours=GRIDS[gk]["lst_offset_h"])
            if lst_start.year != YEAR:
                continue
            h_idx = (lst_start.date() - dt.date(YEAR, 1, 1)).days * 24 + lst_start.hour
            if not (0 <= h_idx < HOURS_IN_YEAR):
                continue

            dem = _parse_float(row[i_dem_adj])
            if not math.isfinite(dem) or dem <= 0.0:
                dem = _parse_float(row[i_dem_raw])
            if math.isfinite(dem) and dem > 0.0:
                series[gk]["demand_mw"][h_idx] = dem

            sol = sum(max(0.0, v) for c in sol_cols if math.isfinite(v := _parse_float(row[c])))
            wnd = sum(max(0.0, v) for c in wind_cols if math.isfinite(v := _parse_float(row[c])))
            series[gk]["solar_mw"][h_idx] = sol
            series[gk]["wind_mw"][h_idx] = wnd

    hourly_out: dict[str, list[dict[str, Any]]] = {}
    hourly_meta: dict[str, Any] = {}
    start_dt = dt.datetime(YEAR, 1, 1, 0, 0)

    for gk, s in series.items():
        dem = s["demand_mw"]
        missing_hours = 0
        for h in range(HOURS_IN_YEAR):
            if not math.isfinite(dem[h]) or dem[h] <= 0.0:
                missing_hours += 1
                # Linearly interpolate between nearest valid neighbors
                prev_v = next((dem[j] for j in range(h - 1, -1, -1) if math.isfinite(dem[j]) and dem[j] > 0), math.nan)
                next_v = next((dem[j] for j in range(h + 1, HOURS_IN_YEAR) if math.isfinite(dem[j]) and dem[j] > 0), math.nan)
                if math.isfinite(prev_v) and math.isfinite(next_v):
                    dem[h] = 0.5 * (prev_v + next_v)
                elif math.isfinite(prev_v):
                    dem[h] = prev_v
                elif math.isfinite(next_v):
                    dem[h] = next_v
                else:
                    raise RuntimeError(f"No valid demand rows for {gk}")

        rows: list[dict[str, Any]] = []
        for h in range(HOURS_IN_YEAR):
            ts = (start_dt + dt.timedelta(hours=h)).strftime("%Y-%m-%d %H:00")
            d_val = round(dem[h], 3)
            w_val = round(s["wind_mw"][h], 3)
            so_val = round(s["solar_mw"][h], 3)
            vre = round(w_val + so_val, 3)
            rows.append(
                {
                    "hour_idx": h,
                    "lst_timestamp": ts,
                    "demand_mw": d_val,
                    "wind_mw": w_val,
                    "solar_mw": so_val,
                    "vre_mw": vre,
                }
            )
        hourly_out[gk] = rows
        tot_d = sum(r["demand_mw"] for r in rows)
        tot_vre = sum(r["vre_mw"] for r in rows)
        net_d = [max(0.0, r["demand_mw"] - r["vre_mw"]) for r in rows]
        hourly_meta[gk] = {
            "hours": HOURS_IN_YEAR,
            "interpolated_missing_demand_hours": missing_hours,
            "gross_demand_twh": round(tot_d / 1e6, 4),
            "peak_gross_demand_mw": round(max(r["demand_mw"] for r in rows), 2),
            "wind_solar_twh": round(tot_vre / 1e6, 4),
            "wind_solar_share_pct": round(100.0 * tot_vre / tot_d, 2),
            "peak_net_demand_mw": round(max(net_d), 2),
            "mean_net_demand_mw": round(sum(net_d) / HOURS_IN_YEAR, 2),
        }
        print(
            f"  [EIA930 {gk.upper():5s}] 8,760h | Gross={tot_d/1e6:6.2f} TWh (peak {max(r['demand_mw'] for r in rows):,.0f} MW) | "
            f"VRE={tot_vre/1e6:5.2f} TWh ({100*tot_vre/tot_d:4.1f}%) | PeakNet={max(net_d):,.0f} MW | interp={missing_hours}h"
        )

    return hourly_out, {"sources": src_meta, "hourly_summary": hourly_meta}


def pack_mord_binary(
    out_path: pathlib.Path,
    fleet: list[dict[str, Any]],
    hourly: list[dict[str, Any]],
    base_fuel_prices: list[float],
    voll: float,
    withhold_mw: float,
    firm_share: float,
    tau_grid: list[float],
    shocks: list[dict[str, Any]],
) -> None:
    """Pack canonical `MORD0001` flat binary input file."""
    g_cnt = len(fleet)
    h_cnt = len(hourly)
    n_tau = len(tau_grid)
    n_shock = len(shocks)
    assert len(base_fuel_prices) == N_FUELS

    header = struct.pack(
        "<QIIIIIIdddQ6d2Q",
        MORD_MAGIC,
        MORD_VERSION,
        g_cnt,
        h_cnt,
        n_tau,
        n_shock,
        N_FUELS,
        voll,
        withhold_mw,
        firm_share,
        0,
        *base_fuel_prices,
        0,
        0,
    )
    assert len(header) == 128

    parts = [header]
    parts.append(struct.pack(f"<{g_cnt}d", *(u["capacity_mw"] for u in fleet)))
    parts.append(struct.pack(f"<{g_cnt}d", *(u["heat_rate_mmbtu_mwh"] for u in fleet)))
    parts.append(struct.pack(f"<{g_cnt}d", *(u["vom_usd_mwh"] for u in fleet)))
    parts.append(struct.pack(f"<{g_cnt}d", *(u["co2_t_mwh"] for u in fleet)))
    parts.append(struct.pack(f"<{g_cnt}I", *(u["fuel_id"] for u in fleet)))
    if g_cnt % 2 == 1:
        parts.append(struct.pack("<I", 0))  # 8-byte alignment pad for following f64 arrays
    parts.append(struct.pack(f"<{h_cnt}d", *(r["demand_mw"] for r in hourly)))
    parts.append(struct.pack(f"<{h_cnt}d", *(r["vre_mw"] for r in hourly)))
    parts.append(struct.pack(f"<{n_tau}d", *tau_grid))
    parts.append(struct.pack(f"<{n_shock}d", *(s["gas_mult"] for s in shocks)))
    parts.append(struct.pack(f"<{n_shock}d", *(s["vre_mult"] for s in shocks)))

    out_path.write_bytes(b"".join(parts))


def do_fetch() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Fetching US Federal primary-source energy datasets (eGRID2023 Rev.2, EIA-930 2025, EIA MER T09.09, FRED DHHNGSP)...")
    base_fuel_prices, fuel_meta = _fetch_fuel_prices()
    fleets, egrid_meta = _read_egrid_fleets()
    hourly, eia_meta = _fetch_eia930_hourly()

    pinned_files: dict[str, dict[str, Any]] = {}
    for gk, cfg in GRIDS.items():
        gen_csv = DATA_DIR / f"{gk}_generators.csv"
        with gen_csv.open("w", encoding="utf-8", newline="\n") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "orispl",
                    "genid",
                    "pname",
                    "state",
                    "prmvr",
                    "fuel_name",
                    "fuel_id",
                    "capacity_mw",
                    "heat_rate_mmbtu_mwh",
                    "vom_usd_mwh",
                    "co2_t_mwh",
                ],
                lineterminator="\n",
            )
            w.writeheader()
            w.writerows(fleets[gk])

        hr_csv = DATA_DIR / f"{gk}_hourly_2025.csv"
        with hr_csv.open("w", encoding="utf-8", newline="\n") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["hour_idx", "lst_timestamp", "demand_mw", "wind_mw", "solar_mw", "vre_mw"],
                lineterminator="\n",
            )
            w.writeheader()
            w.writerows(hourly[gk])

        bin_path = DATA_DIR / f"{gk}_2025.bin"
        pack_mord_binary(
            bin_path,
            fleets[gk],
            hourly[gk],
            base_fuel_prices,
            voll=cfg["voll_usd_mwh"],
            withhold_mw=cfg["withhold_mw"],
            firm_share=cfg["firm_share"],
            tau_grid=TAU_GRID,
            shocks=SHOCKS,
        )

        for p in (gen_csv, hr_csv, bin_path):
            rel = p.relative_to(ROOT).as_posix()
            pinned_files[rel] = {
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }

    manifest = {
        "schema_version": 1,
        "year": YEAR,
        "binary_format": "MORD0001",
        "policy_grid": {
            "n_tau": len(TAU_GRID),
            "tau_min_usd_tco2": TAU_GRID[0],
            "tau_max_usd_tco2": TAU_GRID[-1],
            "tau_step_usd_tco2": TAU_GRID[1] - TAU_GRID[0],
            "n_shock": len(SHOCKS),
            "total_scenarios": len(TAU_GRID) * len(SHOCKS),
            "cleared_market_hours_per_grid": len(TAU_GRID) * len(SHOCKS) * HOURS_IN_YEAR,
            "shocks": SHOCKS,
        },
        "grids": GRIDS,
        "fuel_prices": fuel_meta,
        "egrid2023": egrid_meta,
        "eia930_2025": eia_meta,
        "files": pinned_files,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {MANIFEST_PATH.relative_to(ROOT)} with {len(pinned_files)} SHA-256 pinned files.")
    return 0


def do_verify() -> int:
    """Strictly read-only verification failing closed on missing, empty, or mismatched manifest."""
    if not MANIFEST_PATH.exists():
        print(f"FAIL: missing manifest {MANIFEST_PATH}", file=sys.stderr)
        return 1
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL: invalid JSON in {MANIFEST_PATH}: {exc}", file=sys.stderr)
        return 1

    files = manifest.get("files")
    if not isinstance(files, dict) or len(files) == 0:
        print("FAIL: manifest contains no pinned files (fail closed)", file=sys.stderr)
        return 1

    required = [
        "data/pjm_generators.csv",
        "data/pjm_hourly_2025.csv",
        "data/pjm_2025.bin",
        "data/ercot_generators.csv",
        "data/ercot_hourly_2025.csv",
        "data/ercot_2025.bin",
    ]
    for req in required:
        if req not in files:
            print(f"FAIL: manifest missing required pinned file {req}", file=sys.stderr)
            return 1

    for rel, meta in sorted(files.items()):
        p = ROOT / rel
        if not p.exists():
            print(f"FAIL: missing pinned file {rel}", file=sys.stderr)
            return 1
        actual_bytes = p.stat().st_size
        actual_sha = sha256_file(p)
        if actual_bytes != meta.get("bytes") or actual_sha != meta.get("sha256"):
            print(
                f"FAIL: checksum mismatch for {rel}: expected {meta.get('sha256')} ({meta.get('bytes')} B), "
                f"got {actual_sha} ({actual_bytes} B)",
                file=sys.stderr,
            )
            return 1

    print(f"OK: verified {len(files)} pinned dataset files against data/manifest.json (read-only)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch or verify pinned meritorder-silicon primary datasets.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Read-only SHA-256 verification (default)")
    mode.add_argument("--fetch", action="store_true", help="Download primary US federal sources and build data/")
    args = parser.parse_args()
    if args.fetch:
        return do_fetch()
    return do_verify()


if __name__ == "__main__":
    raise SystemExit(main())
