# meritorder-silicon

![meritorder-silicon header](assets/header.jpg)

**Wholesale Electricity Merit-Order Dispatch Supply Stack, Carbon-Price Counterfactuals ($0–$150/tCO₂), Wind/Solar Entry Price Suppression, and System-Stack Withholding Market-Power Proxy in Raw Apple Silicon ARM64+NEON Machine Code.**

`dist/meritorder_arm64` is a **16,637-byte** standalone macOS ARM64 Mach-O executable emitted directly from raw 32-bit AArch64+NEON instruction words in Python ([`silicon/build_meritorder.py`](silicon/build_meritorder.py)): **zero `clang`, zero `as`, zero `ld`, zero `codesign`, and zero `libc`/`libm` symbol imports** (direct XNU `svc #0x80` syscalls and inline SHA-256 `LC_CODE_SIGNATURE`).

On a single core of **Apple M5** (original published benchmark in `data/benchmark_results.json`), `dist/meritorder_arm64` clears **1,900,920 market-hours** (`31 carbon prices × 7 fuel/renewable shocks = 217 full-year 8,760-hour counterfactuals`) in:
- **29.09 ms** on **PJM Interconnection** (`2,312` operating dispatchable generators, `189.6 GW`) — **65.35M cleared market-hours/sec** (**6.04×** faster than vectorized NumPy; **1.37×** faster than the initial un-remediated NEON-C baseline and **1.33×** faster than Scalar-C).
- **24.11 ms** on **ERCOT (Texas)** (`1,424` operating dispatchable generators, `86.9 GW`, `37.4%` observed wind+solar share) — **78.83M cleared market-hours/sec** (**6.80×** faster than NumPy; **1.28×** faster than the initial NEON-C baseline and **1.23×** faster than Scalar-C).
- **Fair-C Re-Audit (`RECLASSIFIED_PARITY` / `LLVM_WINS`):** Removing two Clang codegen handicaps in `baselines/c/meritorder_c_simd.c` (mergesort `csel`/`cinc` serialization and non-inlined `bsearch4_cum` + spills) flips the comparison in LLVM's favor under strict IEEE-754 `clang -O3 -mcpu=native`: **`24.78 ms` vs `27.25 ms` (`0.909×`)** on PJM and **`20.47 ms` vs `22.53 ms` (`0.909×`)** on ERCOT (Apple M5 Max; live Apple M4 check: `29.96 ms` vs `32.91 ms` = **`0.910×`** PJM, `24.81 ms` vs `27.74 ms` = **`0.894×`** ERCOT). See [Pure ARM64+NEON vs. Rust / C (LLVM)](#pure-arm64neon-vs-rust--c-llvm-does-it-make-sense-here).
- **Class A FP64 Parity** against the independent NumPy reference oracle: max relative error **`9.63e-14`** (PJM) and **`7.73e-14`** (ERCOT) across all `3,689` scenario metrics (`217 × 17`), and **`7.11e-15`** max absolute error across all `8,760` hourly clearing prices (**bit-exact `0.0`** against matched NEON-C on all `8,760` hourly prices and Lerner proxy traces).

![meritorder-silicon benchmark and counterfactual dashboard](assets/meritorder_benchmark.png)

---

## 1. Primary-Source US Federal Data, Assumed Inputs & Data Cleaning

Fleet capacities, hourly load/VRE telemetry, and fossil fuel prices come from four US Federal Government public-domain primary sources, SHA-256 pinned in [`data/manifest.json`](data/manifest.json) (verified read-only—including all five upstream source hashes, pinned `202513` fuel receipts, and observed 2025 generation receipts—by `python3 scripts/fetch_data.py --verify`):

1. **US EPA eGRID2023 Rev. 2** (`GEN23` + `PLNT23`, June 2025 release):
   - Operating (`GENSTAT = OP`) dispatchable generators in **PJM** (`2,312` units, `189,612.9 MW`: `102.7 GW` gas, `39.3 GW` coal, `34.5 GW` nuclear, `7.3 GW` oil, `3.3 GW` conventional hydro, `2.6 GW` biomass/other) and **ERCOT** (`1,424` units, `86,855.1 MW`: `64.1 GW` gas, `15.6 GW` coal, `5.1 GW` nuclear, `1.2 GW` biomass/other, `0.6 GW` hydro, `0.2 GW` oil).
   - **Technology filtering:** Excludes plant-level `WIND`/`SOLAR`, generator-level intermittent VRE prime movers (`PV`, `WT`, `WS` — entered on the hourly EIA-930 load side), and all storage prime movers including pumped-storage hydro (`PS`), batteries (`BA`), energy storage (`ES`), flywheels (`FW`), compressed air (`CP`, `CE`). Generator-level conventional hydro (`HY`) always maps to `HYDRO` rather than inheriting co-located plant-level gas or nuclear fuel categories.
   - Joins plant-level nominal heat rates (`PLHTRT`, converted `BTU/kWh -> MMBtu/MWh`) and CO₂ output emission rates (`PLCO2RTA`, converted `lb/MWh -> metric tons CO₂/MWh` via exact `0.00045359237 t/lb`).
2. **US EIA Form EIA-930 Hourly Electric Grid Monitor (2025 Full Year, 8,760 Hours)**:
   - Official hourly adjusted gross demand (`Demand (MW) (Adjusted)`) and observed hourly wind + solar net generation for **PJM** (`843.19 TWh` gross load, `160.6 GW` peak, `56.80 TWh` / `6.74%` VRE) and **ERCOT** (`487.96 TWh` gross load, `83.6 GW` peak, `182.61 TWh` / `37.42%` VRE).
   - Fixed Local Standard Time (EST/CST) alignment yields `365 × 24 = 8,760` chronological hours with zero DST discontinuities. Contiguous missing telemetry gaps (`1h` in PJM; `24h` on Dec 5 in ERCOT) are filled via exact linear interpolation across demand, wind, and solar separately, with interpolated hour counts logged in `data/manifest.json`.
   - Observed 2025 EIA-930 adjusted net generation by fuel (coal, natural gas, nuclear, conventional hydro, oil, and net interchange) is extracted directly from the same pinned CSVs and recorded in `data/manifest.json`.
3. **US EIA Monthly Energy Review Table 9.9 (`T09.09`, strictly pinned to `202513` Annual Average)**:
   - Delivered electric-power sector fossil fuel costs: **Coal `$2.42/MMBtu`** (`CLERDUS`), **Natural Gas `$3.87/MMBtu`** (`NGERDUS`), **Petroleum `$13.18/MMBtu`** (`PAERDUS`, distillate `$18.01/MMBtu` `DKERDUS`).
4. **FRED Henry Hub Daily Natural Gas Spot Price (`DHHNGSP`)**:
   - 2025 cross-check across `248` trading days (2025 mean `$3.52/MMBtu`, consistent with `$3.87/MMBtu` delivered electric-plant gas cost).

### Assumed Engineering Inputs & eGRID Outlier Cleaning (Transparent Disclosure)
Because eGRID does not report generator-level Variable O&M, nuclear fuel cost, or biomass feedstock prices—and contains missing/CHP-distorted plant heat-rate and CO₂ outliers—the extractor applies the following fixed, uncalibrated engineering assumptions (all recorded in `data/manifest.json`):

- **Assumed VOM & Non-Fossil Cost Schedule (`$/MWh`):** Nuclear `$9.00` (fuel + VOM, `HR = 0`), Conventional Hydro `$1.50` (`HR = 0`), Coal `$4.50`, Gas Combined-Cycle (`CA`, `CT`, `CS`, `CC` in EIA/eGRID coding) `$2.50`, Gas Peaker (`GT`, `IC`) `$5.50`, Gas Other (`ST`, `FC`, etc.) `$3.50`, Oil `$6.00`, Other/Biomass `$5.00` (with assumed `$3.00/MMBtu` biomass/other feedstock cost).
- **Physical Sanity Clamps & Within-Grid Fuel-Group Median Imputation:**

| Grid | Heat-Rate Bounds Clamped | Missing Heat Rates Imputed | CO₂-Rate Bounds Clamped | Missing CO₂ Rates Imputed |
|---|---:|---:|---:|---:|
| **PJM** (`2,312` units) | 312 | 128 | 166 | 125 |
| **ERCOT** (`1,424` units) | 127 | 64 | 33 | 61 |

*(Clamp ranges: Coal HR `7.5–16.0`, Gas HR `5.8–16.5`, Oil HR `7.5–18.0`, Other HR `7.0–18.0` MMBtu/MWh; Coal CO₂ `0.65–1.50`, Gas CO₂ `0.28–1.10`, Oil CO₂ `0.50–1.40`, Other CO₂ `0.00–1.20` tCO₂/MWh.)*

---

## 2. Economic & Mathematical Specification

### 2.1 Short-Run Marginal Cost Stack & Deterministic Merit Order
For each dispatchable generator $i \in \{0, \dots, G-1\}$ with nameplate capacity $K_i > 0$ (MW), heat rate $HR_i \ge 0$ (MMBtu/MWh), variable O&M $VOM_i \ge 0$ ($/MWh), CO₂ emission intensity $e_i \ge 0$ (tCO₂/MWh), and fuel category $f(i) \in \{0,\dots,5\}$:

$$MC_i(\tau, m_{\text{gas}}) = HR_i \cdot F_{f(i)}(m_{\text{gas}}) + VOM_i + \tau \cdot e_i$$

where $\tau \in [\$0, \$150/\text{tCO}_2]$ is the carbon price (`31` points in `$5` increments) and $m_{\text{gas}}$ scales delivered natural gas prices (`fuel_id = 3`). Generators are ordered via **deterministic stable InsertionSort(16) + Bottom-Up MergeSort** on $MC_i$, breaking equal-marginal-cost ties strictly by ascending original generator index $i$. Prefix sums build cumulative capacity $S_k = \sum_{j < k} K_j$, cumulative dispatch cost $C_k = \sum_{j < k} K_j MC_j$ *(which includes carbon-price payments $\tau \cdot e_j$ rather than separating carbon revenue as a distinct line item)*, cumulative emissions $E_k = \sum_{j < k} K_j e_j$, and fuel-specific coal/gas cumulative capacities.

### 2.2 Exact Hourly Market Clearing & Served-Demand Accounting
For hour $t \in \{0, \dots, 8759\}$ under renewable entry multiplier $v \in \{1.00, 1.25, 1.50, 2.00\}$, scaled VRE is $V_t = v \cdot R_t$, served VRE is $V_{\text{srv}, t} = \min(D_t, V_t)$, and net dispatchable load is:

$$Q_t(v) = \max\big(0,\; D_t - V_t\big)$$

- If $Q_t = 0$: clearing price $P_t = 0$, dispatchable served $Q_{\text{srv}, t} = 0$, cost $= 0$, CO₂ $= 0$.
- If $0 < Q_t \le S_G$: exact lower-bound binary search locates marginal unit $i^* = \min\{i : S_{i+1} \ge Q_t\}$ with partial dispatch $\delta = Q_t - S_{i^*} \in (0, K_{i^*}]$, giving:
  $$P_t = MC_{i^*}, \qquad Q_{\text{srv}, t} = Q_t, \qquad \text{Cost}_t = C_{i^*} + \delta \cdot MC_{i^*}, \qquad \text{CO2}_t = E_{i^*} + \delta \cdot e_{i^*}, \qquad \text{PS}_t = P_t Q_{\text{srv}, t} - \text{Cost}_t$$
- If $Q_t > S_G$ (scarcity): $P_t = \text{VOLL}$ (`$2,000/MWh` PJM, `$5,000/MWh` ERCOT HCAP), $Q_{\text{srv}, t} = S_G$, $\text{Cost}_t = C_G$, $\text{CO2}_t = E_G$, and unserved energy is $U_t = Q_t - S_G$.
- **Exact Expenditure Reconciliation:** Consumer electricity expenditure is evaluated strictly on **served** energy $D_{\text{srv}, t} = V_{\text{srv}, t} + Q_{\text{srv}, t} = D_t - U_t$, so that $\text{Pay}_t = P_t D_{\text{srv}, t} \equiv \text{VRE Rev}_t + \text{Cost}_t + \text{PS}_t$ holds identically in every hour (including scarcity). Unserved-energy welfare loss $\text{VOLL} \cdot U_t$ is reported separately as metric 17 (`total_unserved_loss_musd`).

### 2.3 System-Stack Withholding Slope & Hypothetical Lerner Proxy
To probe local supply-stack steepness in the spirit of Borenstein, Bushnell & Wolak (2002) and Wolak (2003), we evaluate a unilateral system-stack shift of $\Delta K = 1,000\;\text{MW}$ ($Q_t^+ = Q_t + \Delta K$):

$$\sigma_t = \frac{P(Q_t + \Delta K) - P(Q_t)}{\Delta K} \;\Big(\frac{\text{\$/MWh}}{\text{MW}}\Big), \qquad L_t = \begin{cases} \min\!\Big(1,\; \dfrac{s_{\text{firm}} \cdot Q_t \cdot \sigma_t}{P_t}\Big), & P_t > 0 \text{ and } Q_t > 0 \\ 0, & \text{otherwise} \end{cases}$$

where $s_{\text{firm}} = 0.15$ is an illustrative 15% share parameter. Because eGRID does not separate firm-level ownership portfolios or fringe vs. strategic capacity, $L_t$ is a **hypothetical system-stack withholding proxy** measuring local stack convexity rather than a firm-identified residual-demand or Nash Supply-Function Equilibrium markup.

---

## 3. Empirical Counterfactual Findings (2025 US Grids)

### 3.1 Baseline Comparison Against Observed 2025 EIA-930 Generation Receipts
All observed 2025 EIA-930 adjusted generation totals below are extracted directly from the pinned EIA-930 CSVs and recorded in [`data/manifest.json`](data/manifest.json):

| Grid | Coal Modeled vs Observed (TWh) | Gas Modeled vs Observed (TWh) | Nuclear 100% Nameplate vs Observed (TWh) | Hydro 100% Nameplate vs Observed (TWh) | Observed Net Interchange (TWh) | Modeled Avg / Load-Wtd Price |
|---|---:|---:|---:|---:|---:|---:|
| **PJM** | `110.3` vs `145.9` (`-24.4%`) | `334.4` vs `366.6` (`-8.8%`) | `301.9` vs `270.8` | `28.8` vs `15.5` | `+18.0` (net export) | `$30.28` / `$30.45/MWh` |
| **ERCOT** | `41.8` vs `63.2` (`-33.8%`) | `205.5` vs `199.6` (`+2.9%`) | `45.0` vs `41.9` | `4.8` vs `0.5` | `-0.3` | `$30.56` / `$30.73/MWh` |

The baseline deviations reflect three structural abstractions of a pure convex single-node merit-order model: (1) nuclear and conventional hydro run at 100% of nameplate (`+44.4 TWh` above observed PJM nuclear+hydro and `+7.4 TWh` above observed ERCOT nuclear+hydro), displacing fossil output; (2) PJM exported `+18.0 TWh` net in 2025, which raises observed in-footprint fossil output relative to in-footprint load; and (3) without coal minimum-load/startup unit-commitment constraints, combined-cycle gas (`$2.50/MWh` VOM) displaces coal whenever $MC_{\text{CCGT}} < MC_{\text{coal}}$.

### 3.2 Carbon-Price Abatement & Coal-to-Gas Switching (`$0 -> $150/tCO₂`, Baseline Fuels & VRE)

| Carbon Price $\tau$ | PJM Avg Price | PJM CO₂ (Mt) | PJM Coal (TWh) | PJM Gas (TWh) | PJM Proxy $L$ | ERCOT Avg Price | ERCOT CO₂ (Mt) | ERCOT Coal (TWh) | ERCOT Gas (TWh) | ERCOT Slope ($/GW) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **$0/tCO₂** | $30.28 | 228.32 | 110.3 | 334.4 | 0.0279 | $30.56 | 114.86 | 41.8 | 205.5 | $0.16 |
| **$10/tCO₂** | $35.78 | 181.13 | 28.1 | 416.7 | 0.0533 | $35.71 | 94.76 | 7.2 | 240.0 | $0.27 |
| **$25/tCO₂** | $43.20 | **174.87** | **17.3** | 425.5 | 0.0817 | $42.33 | **91.68** | **2.1** | 244.1 | $0.41 |
| **$50/tCO₂** | $54.72 | 169.38 | 5.8 | 435.0 | 0.0967 | $52.66 | 90.27 | 0.1 | 245.1 | $0.55 |
| **$100/tCO₂** | $76.47 | 167.41 | 1.4 | 438.2 | 0.1080 | $72.72 | 89.81 | 0.0 | 245.1 | $0.75 |
| **$150/tCO₂** | $97.99 | **167.24** | 0.7 | 438.8 | 0.1114 | $92.62 | **89.27** | 0.0 | 245.1 | $0.96 |

- **Sharp coal-to-gas cliff at `$10–$25/tCO₂`:** At 2025 fuel prices (`$2.42` coal vs `$3.87/MMBtu` gas), **`$25/tCO₂`** cuts modeled PJM coal output by **84.3%** (`110.3 -> 17.3 TWh`) and PJM annual CO₂ by **53.45 Mt (-23.4%)** (and ERCOT coal by **95.0%**, cutting CO₂ by **23.18 Mt / -20.2%**).
- **Gas-floor abatement plateau:** Raising the carbon price 6× further from `$25` to `$150/tCO₂` yields only **7.63 Mt** of additional PJM abatement (and **2.41 Mt** in ERCOT) because fixed dispatchable capacity has already exhausted coal-to-gas switching—deeper decarbonization requires zero-carbon entry or demand response.

### 3.3 Wind/Solar Entry Price Suppression & Renewable Cannibalization ($\tau = \$0/\text{tCO}_2$)

| Counterfactual Shock ($\tau = \$0$) | PJM Price | PJM CO₂ (Mt) | PJM Gross Pay ($B) | PJM Proxy $L$ | ERCOT Price | ERCOT CO₂ (Mt) | ERCOT Gross Pay ($B) | ERCOT VRE Rev ($M) | ERCOT Stack PS ($M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (1.00× Gas, 1.00× VRE)** | $30.28 | 228.32 | $25.67 | 0.0279 | $30.56 | 114.86 | $15.00 | $5,507.1 | $1,834.1 |
| **+25% Wind & Solar Entry** | $30.18 | 219.75 | $25.58 | 0.0259 | $29.28 | 91.33 | $14.40 | $6,478.1 | $1,614.3 |
| **+50% Wind & Solar Entry** | $30.09 | 211.30 | $25.50 | 0.0246 | $26.62 | 71.64 | $13.19 | $6,715.5 | $1,376.3 |
| **+100% Wind & Solar Entry** | $29.90 | 195.17 | $25.33 | 0.0239 | **$19.52** | **45.04** | **$9.75** | **$5,499.1** | **$943.5** |
| **Low Gas (-40%)** | $21.46 | 175.81 | $18.57 | 0.1017 | $20.77 | 92.76 | $10.28 | $3,687.3 | $1,451.8 |
| **High Gas (+75%)** | $44.40 | 381.03 | $38.21 | **0.1153** | $45.73 | 176.99 | $22.67 | $8,036.3 | $4,541.6 |

- **Merit-Order Price Suppression & Gross Expenditure Decomposition (Sensfuß et al. 2008):** Doubling ERCOT wind+solar (`37.4%` base share) cuts average wholesale prices by **-36.1%** (`$30.56 -> $19.52/MWh`) and reduces modeled **gross electricity expenditure** by **`$5.25B/year`** (`$15.00B -> $9.75B`), while cutting CO₂ by **-60.8%** (`114.86 -> 45.04 Mt`). That `$5.246B` gross expenditure reduction decomposes exactly into: **`$4.348B`** in avoided dispatchable generation cost (`$7,656.1M -> $3,308.5M`), **`$0.891B`** (`-48.6%`) reduction in dispatchable stack producer surplus (`$1,834.1M -> $943.5M` — note: stack producer surplus includes nuclear and hydro as well as fossil thermal units), and **`$0.008B`** (`-0.1%`) lower aggregate VRE revenue (`$5,507.1M -> $5,499.1M`). Capital costs of building the additional renewable capacity are omitted, so gross expenditure reduction is not a net consumer welfare gain.
- **Renewable Revenue Cannibalization (Hirth 2013):** Doubling ERCOT VRE from `1.00×` to `2.00×` actually leaves aggregate VRE market revenue slightly *below* baseline (**`-0.1%`**, `$5,507.1M -> $5,499.1M`)—after peaking at `1.50×` (`$6,715.5M`)—because incremental solar/wind pushes midday and windy clearing prices down to the nuclear/zero-marginal-cost floor.
- **Fuel-Price-Driven Stack Steepening:** A `+75%` natural gas spike pushes coal below gas in PJM, steepening the mean system-stack slope by **`7.14×`** (`$0.0600 -> $0.4284/GW`) and raising the mean hypothetical withholding proxy **`4.13×`** (`0.0279 -> 0.1153`).

---

## 4. Matched Benchmarks & FP64 Parity Audit (Apple M5)

Interleaved `15`-repetition native benchmark (`5` warmups, rotating `[ARM64+NEON, NEON-C, Scalar-C]` every rep) + `5`-rep single-threaded NumPy oracle (`OPENBLAS_NUM_THREADS=1`). All three native engines implement the **exact same algorithm and data layout**: deterministic InsertionSort(16)+MergeSort, 64-byte `UnitRec` AoS records, and lockstep 4-way branchless binary search. Full receipts live in [`data/benchmark_results.json`](data/benchmark_results.json).

### PJM Interconnection (`G = 2,312`, `H = 8,760`, `217` scenarios = `1,900,920` cleared market-hours)

| Engine | Compiler / Flags | Live `CNTFRQ_EL0` | Median Compute | Throughput | Speedup vs ARM64 | Max Rel Err (Scenarios) | Max Abs Err (8,760h Price) | Parity Class |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| **`dist/meritorder_arm64`** | Raw Python AArch64+NEON (`16,637 B`) | `24 MHz` | **29.09 ms** | **65.35 M hr/s** | **1.00×** | `9.63e-14` | `7.11e-15` | **A** |
| `build/meritorder_c_simd` | `clang -O3 -mcpu=native` (`<arm_neon.h>`) | `1,000 MHz` | 39.74 ms | 47.83 M hr/s | 1.37× slower | `9.63e-14` | `7.11e-15` | **A** |
| `build/meritorder_c` | `clang -O3 -fno-tree-vectorize -fno-slp-vectorize` | `1,000 MHz` | 38.76 ms | 49.04 M hr/s | 1.33× slower | `1.27e-13` | `7.11e-15` | **A** |
| Python NumPy Oracle | `numpy 2.5.5` (`mergesort` + `searchsorted`) | wall `ns` | 175.66 ms | 10.82 M hr/s | 6.04× slower | reference | reference | — |

### ERCOT Texas Grid (`G = 1,424`, `H = 8,760`, `217` scenarios = `1,900,920` cleared market-hours)

| Engine | Compiler / Flags | Live `CNTFRQ_EL0` | Median Compute | Throughput | Speedup vs ARM64 | Max Rel Err (Scenarios) | Max Abs Err (8,760h Price) | Parity Class |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| **`dist/meritorder_arm64`** | Raw Python AArch64+NEON (`16,637 B`) | `24 MHz` | **24.11 ms** | **78.83 M hr/s** | **1.00×** | `7.73e-14` | `7.11e-15` | **A** |
| `build/meritorder_c_simd` | `clang -O3 -mcpu=native` (`<arm_neon.h>`) | `1,000 MHz` | 30.82 ms | 61.68 M hr/s | 1.28× slower | `7.73e-14` | `7.11e-15` | **A** |
| `build/meritorder_c` | `clang -O3 -fno-tree-vectorize -fno-slp-vectorize` | `1,000 MHz` | 29.67 ms | 64.07 M hr/s | 1.23× slower | `1.37e-13` | `7.11e-15` | **A** |
| Python NumPy Oracle | `numpy 2.5.5` (`mergesort` + `searchsorted`) | wall `ns` | 163.87 ms | 11.60 M hr/s | 6.80× slower | reference | reference | — |

> **Hardware Counter Verification Note:** On Apple M5 / macOS 27, binaries built with `LC_BUILD_VERSION` macOS 14.0 (`dist/meritorder_arm64`) observe a virtualized `CNTFRQ_EL0 = 24,000,000 Hz`, while binaries linked against the native macOS SDK (`build/meritorder_c*`) observe `CNTFRQ_EL0 = 1,000,000,000 Hz`. Reading live `CNTFRQ_EL0` per binary with overflow-safe `(ticks / freq) * 1e9 + ((ticks % freq) * 1e9) / freq` produces exact nanosecond timings matching external Python wall-clock timing (`31.36 ms` wall vs `29.09 ms` compute on PJM, `26.26 ms` vs `24.11 ms` on ERCOT, + ~2.2 ms process spawn/I/O).
>
> **Fair-C Baseline Remediation Note:** The Apple M5 tables above preserve the original published `data/benchmark_results.json` receipt taken against the initial `baselines/c/meritorder_c_simd.c`. That C source has since been remediated to remove two Clang codegen pathologies (mergesort `csel`/`cinc` serialization and non-inlined `bsearch4_cum` + register spills); see the full Apple M5 Max fair-C re-audit (`0.909×` PJM & ERCOT) and live Apple M4 verification (`0.910×` PJM, `0.894×` ERCOT) under [Pure ARM64+NEON vs. Rust / C (LLVM)](#pure-arm64neon-vs-rust--c-llvm-does-it-make-sense-here).

---

## 5. ARM64+NEON Architecture & Native Safety Guarantees

- **Binary Footprint:** `16,637 B` total (`6,816 B` `__text` = `1,704` instructions, `73 B` `__const`, SHA-256 `e8c0c72473138a314cb2d65c46c918717a91d6f8a30697058ab85b5f7b4a28cc`), **112 genuine NEON `.2d` opcodes** + **72 NEON `.16b` opcodes**, zero undefined symbols (`nm -u` empty), valid ad-hoc `codesign -vvv`.
  - *Mach-O loader note:* `silicon/macho.py` emits the macOS-required `LC_LOAD_DYLIB` entry for `/usr/lib/libSystem.B.dylib` so `dyld` initializes the process cleanly on modern macOS, while importing **zero** `libc`/`libm` symbols—every file, memory, and exit operation calls XNU directly via `svc #0x80`.
- **Single-Cache-Line `UnitRec` + 4-Way Branchless Binary Search:**
  - `cum_k[1..G]` (`18.5 KB` for PJM, `11.4 KB` for ERCOT) is searched in lockstep 4-way branchless binary searches (`fcmp` + `csel mi`, fixed `bit_length(G-1)` steps + strict `[0, G-1]` index clamp) for `(Q_t, Q_{t+1}, Q_t+\Delta K, Q_{t+1}+\Delta K)`.
  - Per-unit gather fields (`cum_k, s_mc, cum_c, cum_e, s_co2, cum_coal, cum_gas, fid`) are packed into one **64-byte aligned record**.
  - All 15 scenario accumulators stay pinned in `v16..v30` and 7 scenario constants in `v8..v15`, while `cum_gas[G]` and `q_plus` use 2 stack slots (`[SP+128]` and `[SP+144]`). (Subsequent `H=4` vs. `H=8,760` ablation and disassembly proved that the initial `1.28–1.37×` gap against `meritorder_c_simd.c` stemmed from Clang if-converting the mergesort comparison into serial `csel`/`cinc` plus failing to inline `bsearch4_cum`, not from an inherent LLVM ceiling; fixing both in `baselines/c/meritorder_c_simd.c` flips the ratio to `0.909×` in fair C's favor.)
- **Hardened Input/Output Safety & Deterministic Exit Codes (Identical Across All 3 Native Engines):**
  - **Private Immutable Input Copy:** Reads the input file into private `MAP_PRIVATE | MAP_ANON` memory before validation and closes the file descriptor—eliminating post-validation TOCTOU mutation and `SIGBUS` truncation hazards.
  - **TOCTOU-Free Output Aliasing Guard:** Opens the destination **without** `O_TRUNC` (`O_WRONLY | O_CREAT`), calls `fstat64` on the open descriptor (failing closed on any `fstat` error), compares `(st_dev, st_ino)` against the input descriptor, and calls `ftruncate(ofd, 0)` only after proving distinct inodes—preventing symlink/hardlink/race truncation. All read/ftruncate/write loops retry `EINTR`.
  - **Post-Compute Finiteness Guard:** Checks both intermediate per-scenario stack totals (`s_max`, `cum_c[G]`, `cum_e[G]`, `s_mc[G-1]`) and every output FP64 word before writing to disk; any `NaN` or `±Inf` arithmetic overflow exits with code `7` (never writes corrupt output or exits `0`).
  - **Exact Exit Codes:** `0` success; `1` usage (`argc != 3`); `2` input open/fstat/read/EOF/too-short error; `3` invalid header/bounds/size mismatch; `4` output aliasing or output open/`fstat` error; `5` `ftruncate`/write error; `6` anonymous `mmap` failure; `7` input domain violation or input/output `NaN`/`±Inf`.
  - **Disassembly Audit (`tests/test_binary_hygiene.py`):** Zero `.long`/`udf` encodings, zero `fmaxnm`/`fminnm`/`b.lt`/`b.le`, zero `x18` misuse, exhaustive `sp`/reg-31 validation across every opcode, zero `[xzr]`/`[wzr]` memory bases, and verified `mmap` carry-flag exit-6 guards.

---

## 6. Scope, Limitations & Where We Lose

1. **Single-Node Copper-Plate Approximation (No Transmission / DC-OPF or Net Interchange):** Both PJM and ERCOT are modeled as single balancing zones without nodal transmission constraints, congestion spreads, or inter-regional imports/exports (in 2025, EIA-930 observed net interchange was `+18.0 TWh` net exports in PJM and `-0.3 TWh` in ERCOT).
2. **No Unit Commitment, Ramping, Startup Costs, or Minimum Stable Load:** Generators dispatch continuously from `0` to `NAMEPCAP` hour-by-hour. In practice, coal plants frequently self-schedule overnight at minimum stable load rather than shutting down, which is why observed 2025 coal generation exceeds our pure convex merit-order baseline.
3. **100% Nameplate Nuclear & Conventional Hydro, Average Plant Heat Rates, Zero Forced Outages:** Nuclear (`34.5 GW` PJM -> `301.9 TWh` vs `270.8 TWh` observed; `5.1 GW` ERCOT -> `45.0 TWh` vs `41.9 TWh` observed) and conventional hydro (`3.3 GW` PJM -> `28.8 TWh` vs `15.5 TWh` observed; `0.6 GW` ERCOT -> `4.8 TWh` vs `0.5 TWh` observed) are dispatched up to 100% of nameplate capacity without refueling outages, hydro seasonality, ambient thermal derates, or stochastic forced outages (EFOR). Consequently, modeled baseline scarcity hours are `0` (`Peak Net Load < Nameplate`), whereas real grids experience occasional outage-driven scarcity spikes.
4. **No Storage Arbitrage & Excluded Technologies:** Grid-scale batteries (`BA`/`ES`/`FW`/`CP`/`CE`), pumped-storage hydro (`PS`), and generator-level VRE (`PV`/`WT`/`WS`) are excluded from the dispatchable stack (wind and solar enter through observed hourly EIA-930 telemetry).
5. **Non-Equilibrium Static Bids, Exogenous Demand & Omitted Capex:** Counterfactuals hold competitive cost-based offers and hourly gross load fixed, omit capital costs of new VRE entry, and compute a hypothetical system-stack withholding proxy ($L_t$) rather than a firm-identified Nash Supply-Function Equilibrium.
6. **Where We Lose to Compilers & General Tools:**
   - **Portability:** `dist/meritorder_arm64` targets macOS Apple Silicon (`arm64` XNU) exclusively. On Linux/x86-64/Windows, use the matched C implementations (`baselines/c/meritorder_c*.c`) or `baselines/python/oracle_meritorder.py`.
   - **Engineering Maintainability & Fair-C Parity:** Against the remediated fair `clang -O3 -mcpu=native` NEON-C baseline (`baselines/c/meritorder_c_simd.c`), LLVM edges out hand-emitted ARM64 (`0.909×` on Apple M5 Max for both PJM and ERCOT; `0.910×` / `0.894×` on Apple M4), while adding irregular control flow, multi-threaded fan-out, MILP unit commitment, or DC-OPF nodal constraints is far faster to develop and maintain in C/Rust/Julia/Gurobi than in hand-emitted AArch64 machine code.

---

## 7. Quick Start & Verification

```bash
# Run all 6 local verification gates (pinned data, build, binary hygiene, parity, lint, receipts)
bash scripts/verify.sh

# Run standalone raw ARM64+NEON binary directly on PJM or ERCOT
./dist/meritorder_arm64 data/pjm_2025.bin /tmp/pjm.out
./dist/meritorder_arm64 data/ercot_2025.bin /tmp/ercot.out

# Re-run interleaved benchmarks and regenerate dark-editorial figures
python3 scripts/benchmark.py --warmup 5 --native-reps 15 --python-reps 5
python3 scripts/plot_benchmark.py

# Re-fetch primary federal sources from EPA eGRID, EIA-930, EIA MER, and FRED (optional)
python3 scripts/fetch_data.py --fetch
```

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (meritorder-silicon — Fair-C Re-Audit): `RECLASSIFIED_PARITY` (`LLVM_WINS`, `0.909×` on PJM & ERCOT) — Pure raw ARM64+NEON is NOT faster than fair `-O3 -mcpu=native` C/LLVM here.** The original published `1.37×` (PJM) / `1.28×` (ERCOT) speedup did not survive an algorithmic/codegen parity re-audit on Apple M5 Max (`clang 21.0.0`, strict IEEE-754 `-O3 -mcpu=native -Wall -Wextra`, zero `-ffast-math`, zero inline compute asm). Worse, the prior verdict's explanation—*"branchless `csel` binary search + register-pinned marginal unit dispatch eliminates branch mispredictions Clang keeps"*—was the **exact inversion of reality**: Clang *already* emitted branchless `csel` in `bsearch4_cum` (and fair C beats hand-emitted ASM on the 8,760h clearing kernel, `21.05 ms` vs. `22.52 ms`), whereas Clang mistakenly emitted branchless `csel`/`cinc` inside mergesort where ASM used a well-predicted branch. `baselines/c/meritorder_c_simd.c` has been updated with the fair implementation; for production dispatch engines, portable Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) strictly dominates raw machine-code emission.

| Comparison Dimension | Raw ARM64+NEON (`dist/meritorder_arm64`) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Original Published Receipt (Apple M5, initial `meritorder_c_simd.c`)** | PJM **`29.09 ms`** (`1.00×`) · ERCOT **`24.11 ms`** (`1.00×`) | PJM `39.74 ms` (`1.37×`) · ERCOT `30.82 ms` (`1.28×`) | PJM `38.76 ms` (`1.33×`) · ERCOT `29.67 ms` (`1.23×`) | NumPy: PJM `175.66 ms` (`6.04×`) · ERCOT `163.87 ms` (`6.80×`) |
| **Fair-C Re-Audit (Apple M5 Max, 9 interleaved reps, `clang 21.0.0`, strict IEEE-754)** | PJM **`27.25 ms`** (`1.00×`) · ERCOT **`22.53 ms`** (`1.00×`) | **Orig C:** PJM `37.26 ms` (`1.367×`) · ERCOT `28.83 ms` (`1.280×`)<br>**Fair C:** PJM **`24.78 ms` (`0.909×`)** · ERCOT **`20.47 ms` (`0.909×`)** | — | — |
| **Live Remediation Check (Apple M4, 9 interleaved reps, updated `meritorder_c_simd.c`)** | PJM **`32.91 ms`** (`1.00×`) · ERCOT **`27.74 ms`** (`1.00×`) | **Fair C:** PJM **`29.96 ms` (`0.910×`)** · ERCOT **`24.81 ms` (`0.894×`)** *(down from `46.78 ms` / `1.389×` and `35.28 ms` / `1.271×`)* | — | — |
| **Fair-C vs. ARM64 Parity (Full Binary Output)** | Reference (`Class A` vs. NumPy) | **M5 Max:** PJM `max_abs = 2.18e-11`, `max_rel = 5.82e-16` (`28,145` f64); ERCOT `max_abs = 7.28e-12`, `max_rel = 1.17e-15` (`25,481` f64)<br>**M4 live:** PJM `max_abs = 2.91e-11`, `max_rel = 4.05e-16`; ERCOT `max_abs = 2.18e-11`, `max_rel = 5.84e-16`; **bit-exact `0.0`** on all `8,760` hourly prices, Lerner traces, and base stack | `Class A` (`1.27e-13` PJM / `1.37e-13` ERCOT vs. NumPy) | Reference (`numpy 2.5.5`) |
| **Binary Footprint & Imports** | **`16,637 B`**, `234` NEON/Q ops, **`0` libc/libm imports** | `34,224 B` (`clang`/LLVM; same backend as `rustc`) | `34,176 B` (`libSystem`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

**Root Cause of the Original `1.37×` Gap (`LLVM_IFCONV_SERIALIZATION_AND_MISSED_INLINE`):** `scripts/verify.sh` already passed `-mcpu=native` (no compiler-flag omission). `H=4` vs. `H=8,760` ablation on PJM (`G=2,312`, `217` scenarios) isolated two independent Clang codegen pathologies on the identical algorithm:
1. **Primary (`+8.8 ms`, `2.63×` sort slowdown: `14.16 ms` C vs. `5.38 ms` ASM):** In `stable_sort_indices`, Clang if-converted `if (mc[src[i]] <= mc[src[j]])` into branchless `csel`/`cinc`, creating a 12-cycle serial pointer-chasing dependency chain (`i -> src[i] -> mc[src[i]] -> fcmp -> cinc i`) per comparison, whereas ASM's branched merge (`b.gt _ss_m_take_j`) predicts clustered fuel-block runs >95% accurately and breaks the dependency chain. Replacing the merge inner loop with a textbook cached-key branched merge preserves exact `InsertionSort(16) + Bottom-Up MergeSort` stability while eliminating `csel` serialization.
2. **Secondary (`+2.5 ms`):** Clang failed to inline `bsearch4_cum` inside monolithic `main()`, emitting `bl _bsearch4_cum` (`950,460` calls/run) and `405` stack spills across 15 NEON accumulators + 10 simultaneously materialized gather vectors. Marking `bsearch4_cum` `always_inline`, extracting `clear_hours_neon()` with `restrict` pointers, hoisting `save_base` out of the hot loop, and reordering gather-and-consume eliminates the call overhead and collapses vector register spills.

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* Before re-audit, raw published numbers showed median `1.005×` (geomean `1.025×`, IQR `[0.925×, 1.113×]`, `9` clear wins `>= 1.20×`, `20` LLVM wins `< 0.95×`). After live fair-C re-audit of all `9` published `ARM64_CLEAR_WIN` repos on Apple M5 Max, **`0 / 9`** survive above `1.05×` (`RECLASSIFIED_PARITY` across all 9; fair C beats hand-emitted ARM64 on `7 / 9`), moving suite median to **`0.990×`**, geomean to **`0.957×`**, IQR to **`[0.910×, 1.030×]`**, clear wins `>= 1.20×` from **`9` → `0`**, ties `0.95×–1.09×` to **`28`**, and LLVM wins `< 0.95×` from **`20` → `24`**. Across the program, **nearly 100% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, designing cache-friendly algorithms, and writing explicit 128-bit NEON vectorization** — all of which portable Rust or C captures at or above hand-emitted ARM64 speed.

---

## License

MIT License — see [LICENSE](LICENSE).
