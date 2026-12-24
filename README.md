# meritorder-silicon

![meritorder-silicon header](assets/header.jpg)

**Wholesale Electricity Merit-Order Dispatch Supply Stack, Carbon-Price Counterfactuals ($0–$150/tCO₂), Wind/Solar Entry Price Suppression, and Residual-Demand Market Power in Raw Apple Silicon ARM64+NEON Machine Code.**

`dist/meritorder_arm64` is a **16,637-byte** standalone macOS ARM64 Mach-O executable emitted directly from raw 32-bit AArch64+NEON instruction words in Python ([`silicon/build_meritorder.py`](silicon/build_meritorder.py)): **zero `clang`, zero `as`, zero `ld`, zero `codesign`, and zero `libc`/`libm` imports** (direct XNU `svc #0x80` syscalls and inline SHA-256 `LC_CODE_SIGNATURE`).

On a single core of **Apple M5**, `dist/meritorder_arm64` clears **1,900,920 market-hours** (`31 carbon prices × 7 fuel/renewable shocks = 217 full-year 8,760-hour counterfactuals`) in:
- **28.28 ms** on **PJM Interconnection** (`2,344` operating dispatchable generators, `194.7 GW`) — **67.2M cleared market-hours/sec** (**1.25×** faster than matched NEON-C `-O3 -mcpu=native`, **2.56×** faster than Scalar-C `-O3 -fno-tree-vectorize`, **6.10×** faster than vectorized NumPy).
- **23.33 ms** on **ERCOT (Texas)** (`1,424` operating dispatchable generators, `86.9 GW`, `37.4%` observed wind+solar share) — **81.5M cleared market-hours/sec** (**1.15×** faster than matched NEON-C, **3.31×** faster than Scalar-C, **6.92×** faster than NumPy).
- **Class A FP64 Parity** against the independent NumPy reference oracle: max relative error **`7.40e-14`** (PJM) and **`7.73e-14`** (ERCOT) across all `3,472` scenario metrics, and **`7.11e-15`** max absolute error across all `8,760` hourly clearing prices (**bit-exact `0.0`** against matched NEON-C on all `8,760` hourly prices and Lerner indices).

![meritorder-silicon benchmark and counterfactual dashboard](assets/meritorder_benchmark.png)

---

## 1. Primary-Source US Federal Data (Zero Mock Data)

All inputs are constructed directly from four US Federal Government public-domain primary sources and SHA-256 pinned in [`data/manifest.json`](data/manifest.json) (verified read-only by `python3 scripts/fetch_data.py --verify`):

1. **US EPA eGRID2023 Rev. 2** (`GEN23` + `PLNT23`, June 2025 release):
   - All operating (`GENSTAT = OP`) dispatchable generators in **PJM** (`2,344` units, `194,680.3 MW`: `102.7 GW` gas, `39.3 GW` coal, `34.5 GW` nuclear, `8.3 GW` hydro, `7.3 GW` oil, `2.6 GW` biomass/other) and **ERCOT** (`1,424` units, `86,855.1 MW`: `64.1 GW` gas, `15.6 GW` coal, `5.1 GW` nuclear, `1.9 GW` hydro/oil/biomass/other).
   - Joins plant-level nominal heat rates (`PLHTRT`, converted `BTU/kWh -> MMBtu/MWh`) and CO₂ output emission rates (`PLCO2RTA`, converted `lb/MWh -> metric tons CO₂/MWh` via exact factor `0.00045359237`).
2. **US EIA Form EIA-930 Hourly Electric Grid Monitor (2025 Full Year, 8,760 Hours)**:
   - Official hourly adjusted gross demand (`Demand (MW) (Adjusted)`) and observed hourly wind + solar net generation for **PJM** (`843.19 TWh` gross load, `160.6 GW` peak, `56.79 TWh` / `6.7%` VRE) and **ERCOT** (`487.91 TWh` gross load, `83.6 GW` peak, `182.28 TWh` / `37.4%` VRE).
   - Fixed Local Standard Time (EST/CST) alignment yields exact `365 × 24 = 8,760` chronological hours with zero DST discontinuities. Missing telemetry hours (`1h` PJM, `24h` ERCOT) are linearly interpolated and logged in `data/manifest.json`.
3. **US EIA Monthly Energy Review Table 9.9 (`T09.09`, 2025 Annual Average `202513`)**:
   - Delivered electric-power sector fossil fuel costs: **Coal `$2.42/MMBtu`** (`CLERDUS`), **Natural Gas `$3.87/MMBtu`** (`NGERDUS`), **Petroleum `$13.18/MMBtu`** (`PAERDUS`, distillate `$18.01/MMBtu` `DKERDUS`).
4. **FRED Henry Hub Daily Natural Gas Spot Price (`DHHNGSP`)**:
   - 2025 cross-check across `248` trading days (2025 mean `$3.52/MMBtu`, consistent with `$3.87/MMBtu` delivered electric-plant gas cost).

---

## 2. Economic & Mathematical Specification

### 2.1 Short-Run Marginal Cost Stack & Deterministic Merit Order
For each dispatchable generator $i \in \{0, \dots, G-1\}$ with nameplate capacity $K_i > 0$ (MW), heat rate $HR_i \ge 0$ (MMBtu/MWh), variable O&M $VOM_i \ge 0$ ($/MWh), CO₂ emission intensity $e_i \ge 0$ (tCO₂/MWh), and fuel category $f(i) \in \{0,\dots,5\}$:

$$MC_i(\tau, m_{\text{gas}}) = HR_i \cdot F_{f(i)}(m_{\text{gas}}) + VOM_i + \tau \cdot e_i$$

where $\tau \in [\$0, \$150/\text{tCO}_2]$ is the carbon price (`31` points in `$5` increments) and $m_{\text{gas}}$ scales delivered natural gas prices (`fuel_id = 3`). Generators are ordered via **deterministic stable InsertionSort(16) + Bottom-Up MergeSort** on $MC_i$, breaking equal-marginal-cost ties strictly by ascending original generator index $i$. Prefix sums build cumulative capacity $S_k = \sum_{j < k} K_j$, cumulative cost $C_k = \sum_{j < k} K_j MC_j$, cumulative emissions $E_k = \sum_{j < k} K_j e_j$, and fuel-specific coal/gas cumulative capacities.

### 2.2 Exact Hourly Market Clearing (with Partial Marginal Dispatch)
For hour $t \in \{0, \dots, 8759\}$ under renewable entry multiplier $v \in \{1.00, 1.25, 1.50, 2.00\}$, net dispatchable load is:

$$Q_t(v) = \max\big(0,\; D_t - v \cdot R_t\big)$$

where $D_t$ is observed 2025 gross demand and $R_t = W_t + S_t$ is observed 2025 hourly wind + solar generation (preserving exact diurnal solar duck-curve and wind-demand covariance).

- If $Q_t = 0$: clearing price $P_t = 0$, dispatchable cost $= 0$, CO₂ $= 0$.
- If $0 < Q_t \le S_G$: exact lower-bound binary search locates marginal unit $i^* = \min\{i : S_{i+1} \ge Q_t\}$ with partial dispatch $\delta = Q_t - S_{i^*} \in (0, K_{i^*}]$, giving:
  $$P_t = MC_{i^*}, \qquad \text{Cost}_t = C_{i^*} + \delta \cdot MC_{i^*}, \qquad \text{CO2}_t = E_{i^*} + \delta \cdot e_{i^*}, \qquad \text{PS}_t = P_t Q_t - \text{Cost}_t$$
- If $Q_t > S_G$ (scarcity): $P_t = \text{VOLL}$ (`$2,000/MWh` PJM, `$5,000/MWh` ERCOT HCAP), $\text{Cost}_t = C_G$, $\text{CO2}_t = E_G$, unmet energy $= Q_t - S_G$.

### 2.3 Residual-Demand Slope & Strategic Withholding Lerner Index
Following the wholesale market-power framework of Borenstein, Bushnell & Wolak (2002) and Wolak (2003), we probe unilateral physical capacity withholding of $\Delta K = 1,000\;\text{MW}$ (shifting residual load facing the competitive fringe to $Q_t^+ = Q_t + \Delta K$):

$$\sigma_t = \frac{P(Q_t + \Delta K) - P(Q_t)}{\Delta K} \;\Big(\frac{\text{\$/MWh}}{\text{MW}}\Big), \qquad L_t = \begin{cases} \min\!\Big(1,\; \dfrac{s_{\text{firm}} \cdot Q_t \cdot \sigma_t}{P_t}\Big), & P_t > 0 \text{ and } Q_t > 0 \\ 0, & \text{otherwise} \end{cases}$$

where $s_{\text{firm}} = 0.15$ represents a 15% strategic dominant-supplier share. On flat combined-cycle plateaus $\sigma_t \approx \$0.07/\text{GW}$ and $L_t \approx 0.02\text{–}0.03$; near steep gas-peaker/oil hockey-stick elbows, $\sigma_t$ spikes and hourly $L_t$ reaches `0.58–0.81`.

---

## 3. Empirical Counterfactual Findings (2025 US Grids)

### 3.1 Baseline Validation Against Observed 2025 EIA-930 Generation
Without any empirical calibration parameters, the pure first-principles merit-order model closely reproduces observed 2025 EIA-930 coal dispatch:
- **PJM**: Modeled baseline coal = **`156.2 TWh`** vs observed 2025 EIA-930 coal = **`145.9 TWh`** (`+7.1%`); baseline average clearing price = **`$30.87/MWh`** (load-weighted `$31.05/MWh`).
- **ERCOT**: Modeled baseline coal = **`66.4 TWh`** vs observed 2025 EIA-930 coal = **`63.2 TWh`** (`+5.1%`); modeled gas = **`181.1 TWh`** vs observed **`199.6 TWh`**; baseline average clearing price = **`$31.58/MWh`**.

### 3.2 Carbon-Price Abatement & Coal-to-Gas Switching (`$0 -> $150/tCO₂`, Baseline Fuels & VRE)

| Carbon Price $\tau$ | PJM Avg Price | PJM CO₂ (Mt) | PJM Coal (TWh) | PJM Gas (TWh) | PJM Lerner $L$ | ERCOT Avg Price | ERCOT CO₂ (Mt) | ERCOT Coal (TWh) | ERCOT Gas (TWh) | ERCOT Slope ($/GW) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **$0/tCO₂** | $30.87 | 241.30 | 156.2 | 244.2 | 0.0291 | $31.58 | 131.11 | 66.4 | 181.1 | $0.15 |
| **$10/tCO₂** | $36.58 | 164.12 | 28.3 | 372.1 | 0.0449 | $37.08 | 96.83 | 10.3 | 236.8 | $0.25 |
| **$25/tCO₂** | $43.57 | **155.00** | **12.4** | 385.8 | 0.0662 | $43.81 | **92.15** | **2.4** | 243.9 | $0.40 |
| **$50/tCO₂** | $54.44 | 150.50 | 3.7 | 392.6 | 0.0811 | $54.15 | 90.52 | 0.1 | 245.4 | $0.54 |
| **$100/tCO₂** | $75.28 | 148.92 | 0.7 | 394.6 | 0.0886 | $74.22 | 90.00 | 0.0 | 245.3 | $0.74 |
| **$150/tCO₂** | $95.97 | **148.71** | 0.4 | 395.0 | 0.0922 | $94.12 | **89.37** | 0.0 | 245.3 | $0.91 |

- **Sharp coal-to-gas cliff at `$10–$25/tCO₂`:** At 2025 fuel prices (`$2.42` coal vs `$3.87/MMBtu` gas), just **`$25/tCO₂`** slashes PJM coal output by **92%** (`156.2 -> 12.4 TWh`) and cuts PJM annual CO₂ by **86.30 Mt (-35.8%)** (and ERCOT coal by **96%**, cutting CO₂ by **38.96 Mt / -29.7%**).
- **Gas-floor abatement plateau:** Raising the carbon tax 6× further from `$25` to `$150/tCO₂` yields only **6.29 Mt** of additional PJM abatement (and **2.78 Mt** in ERCOT) because fixed dispatchable capacity has already exhausted coal-to-gas switching—further decarbonization requires zero-carbon entry or demand response.

### 3.3 Wind/Solar Entry Price Suppression & Renewable Cannibalization ($\tau = \$0/\text{tCO}_2$)

| Counterfactual Shock ($\tau = \$0$) | PJM Price | PJM CO₂ (Mt) | PJM Pay ($B) | PJM Lerner | ERCOT Price | ERCOT CO₂ (Mt) | ERCOT Pay ($B) | ERCOT VRE Rev ($M) | ERCOT Thermal PS ($M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (1.00× Gas, 1.00× VRE)** | $30.87 | 241.30 | $26.18 | 0.0291 | $31.58 | 131.11 | $15.49 | $5,680.8 | $1,845.5 |
| **+25% Wind & Solar Entry** | $30.77 | 231.72 | $26.09 | 0.0284 | $30.34 | 104.56 | $14.92 | $6,709.0 | $1,630.1 |
| **+50% Wind & Solar Entry** | $30.66 | 222.20 | $26.00 | 0.0275 | $27.61 | 82.26 | $13.68 | $6,962.3 | $1,393.8 |
| **+100% Wind & Solar Entry** | $30.40 | 203.85 | $25.78 | 0.0283 | **$20.27** | **51.81** | **$10.12** | **$5,700.0** | **$958.5** |
| **Low Gas (-40%)** | $22.44 | 157.37 | $19.30 | 0.0866 | $22.28 | 93.68 | $11.01 | $3,954.3 | $1,521.3 |
| **High Gas (+75%)** | $42.71 | 353.23 | $37.00 | **0.1327** | $47.10 | 177.14 | $23.36 | $8,251.4 | $4,802.4 |

- **Merit-Order Price Suppression (Sensfuß et al. 2008):** Doubling ERCOT wind+solar (`37.4%` base share) cuts average wholesale prices by **-35.8%** (`$31.58 -> $20.27/MWh`), transfers **$5.37 Billion/year** to consumers (`$15.49B -> $10.12B`), halves thermal producer surplus (`$1,845.5M -> $958.5M`, `-48.1%`), and cuts CO₂ by **-60.5%** (`131.11 -> 51.81 Mt`).
- **Renewable Revenue Cannibalization (Hirth 2013):** Doubling ERCOT VRE from `1.00×` to `2.00×` increases aggregate VRE market revenue by only **+0.3%** (`$5,680.8M -> $5,700.0M`)—after peaking at `1.50×` (`$6,962.3M`)—because incremental solar/wind pushes midday/windy clearing prices to the nuclear/zero-marginal-cost floor.
- **Fuel-Price-Driven Market Power:** A `+75%` natural gas spike pushes coal below gas in PJM, steepening the marginal gas-peaker slope by **6.7×** (`$0.07 -> $0.47/GW`) and jumping mean strategic Lerner index **4.6×** (`0.0291 -> 0.1327`).

---

## 4. Matched Benchmarks & FP64 Parity Audit (Apple M5)

Interleaved `15`-repetition native benchmark (`5` warmups, rotating `[ARM64+NEON, NEON-C, Scalar-C]` every rep) + `5`-rep single-threaded NumPy oracle (`OPENBLAS_NUM_THREADS=1`). Full receipts live in [`data/benchmark_results.json`](data/benchmark_results.json).

### PJM Interconnection (`G = 2,344`, `H = 8,760`, `217` scenarios = `1,900,920` cleared market-hours)

| Engine | Compiler / Flags | Live `CNTFRQ_EL0` | Median Compute | Throughput | Speedup vs ARM64 | Max Rel Err (Scenarios) | Max Abs Err (8,760h Price) | Parity Class |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| **`dist/meritorder_arm64`** | Raw Python AArch64+NEON (`16,637 B`) | `24 MHz` | **28.28 ms** | **67.22 M hr/s** | **1.00×** | `7.40e-14` | `7.11e-15` | **A** |
| `build/meritorder_c_simd` | `clang -O3 -mcpu=native` (`<arm_neon.h>`) | `1,000 MHz` | 35.28 ms | 53.88 M hr/s | 1.25× slower | `7.40e-14` | `7.11e-15` | **A** |
| `build/meritorder_c` | `clang -O3 -fno-tree-vectorize -fno-slp-vectorize` | `1,000 MHz` | 72.33 ms | 26.28 M hr/s | 2.56× slower | `1.36e-13` | `7.11e-15` | **A** |
| Python NumPy Oracle | `numpy 2.5.5` (`mergesort` + `searchsorted`) | wall `ns` | 172.53 ms | 11.02 M hr/s | 6.10× slower | reference | reference | — |

### ERCOT Texas Grid (`G = 1,424`, `H = 8,760`, `217` scenarios = `1,900,920` cleared market-hours)

| Engine | Compiler / Flags | Live `CNTFRQ_EL0` | Median Compute | Throughput | Speedup vs ARM64 | Max Rel Err (Scenarios) | Max Abs Err (8,760h Price) | Parity Class |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| **`dist/meritorder_arm64`** | Raw Python AArch64+NEON (`16,637 B`) | `24 MHz` | **23.33 ms** | **81.48 M hr/s** | **1.00×** | `7.73e-14` | `7.11e-15` | **A** |
| `build/meritorder_c_simd` | `clang -O3 -mcpu=native` (`<arm_neon.h>`) | `1,000 MHz` | 26.85 ms | 70.79 M hr/s | 1.15× slower | `7.73e-14` | `7.11e-15` | **A** |
| `build/meritorder_c` | `clang -O3 -fno-tree-vectorize -fno-slp-vectorize` | `1,000 MHz` | 77.31 ms | 24.59 M hr/s | 3.31× slower | `1.36e-13` | `7.11e-15` | **A** |
| Python NumPy Oracle | `numpy 2.5.5` (`mergesort` + `searchsorted`) | wall `ns` | 161.33 ms | 11.78 M hr/s | 6.92× slower | reference | reference | — |

> **Hardware Counter Verification Note:** On Apple M5 / macOS 27, binaries built with `LC_BUILD_VERSION` macOS 14.0 (`dist/meritorder_arm64`) observe a virtualized `CNTFRQ_EL0 = 24,000,000 Hz`, while binaries linked against the native macOS SDK (`build/meritorder_c*`) observe `CNTFRQ_EL0 = 1,000,000,000 Hz`. Reading live `CNTFRQ_EL0` per binary with overflow-safe `(ticks / freq) * 1e9 + ((ticks % freq) * 1e9) / freq` guarantees exact nanosecond timing on every SDK target and agrees with external Python wall-clock timing (`30.26 ms` vs `28.28 ms` compute + ~2.0 ms process spawn/I/O).

---

## 5. ARM64+NEON Microarchitecture & Safety Guarantees

- **Binary Footprint:** `16,637 B` total (`6,224 B` `__text` = `1,556` instructions, `73 B` `__const`, SHA-256 `4ecb87ddb9ebec449f182cfd34ff59533751eeb50d04705431b0c5cc9fb59f05`), **108 genuine NEON `.2d` opcodes** + **71 NEON `.16b` opcodes**, zero undefined symbols (`nm -u` empty), valid ad-hoc `codesign -vvv`.
- **Single-Cache-Line `UnitRec` + 4-Way Branchless Binary Search:**
  - `cum_k[1..G]` (`18.7 KB` for PJM) stays 100% resident in Apple M5's L1D cache.
  - Each 2-hour lockstep iteration executes **4 interleaved branchless binary searches** (`fcmp` + `csel mi`, fixed `bit_length(G-1)` iterations, zero branch mispredictions) for `(Q_t, Q_{t+1}, Q_t+\Delta K, Q_{t+1}+\Delta K)`.
  - Per-unit prefix-sum gather fields (`cum_k, s_mc, cum_c, cum_e, s_co2, cum_coal, cum_gas, fid`) are packed into one **64-byte cache-line-aligned record**, eliminating 8× scattered cache-line misses.
  - All 15 scenario accumulators stay permanently pinned in `v16..v30` with constants in `v8..v15`—zero register spilling inside the 8,760-hour clearing loop (the primary source of our **1.15–1.25×** lead over matched `clang -O3` NEON-C using the exact same `UnitRec` layout).
- **Hardened Input Validation & Deterministic Exit Codes:**
  - `0`: success; `1`: usage (`argc != 3`); `2`: input open/fstat/lseek/mmap error; `3`: invalid header/bounds/size mismatch; `4`: input==output aliasing (`strcmp` + `(st_dev, st_ino)` `stat64` check *before* `O_TRUNC`) or output open error; `5`: write error; `6`: scratchpad `mmap` error; `7`: payload finiteness (`(bits & 0x7FF0000000000000) == 0x7FF0000000000000` rejecting both `NaN` and `±Inf`) or domain violation (`cap <= 0`, negative load/VRE/cost, `fuel_id >= n_fuels`).
  - Zero `.long`/`udf` encodings, zero `fmaxnm`/`fminnm`/`b.lt`/`b.le`, zero `x18` misuse, zero `reg-31`/`SP` hazards verified across the entire `otool -tvj` disassembly.

---

## 6. Scope, Limitations & Where We Lose

1. **Single-Node Convex Merit-Order Approximation (No Transmission / DC-OPF):** Both PJM and ERCOT are modeled as single copper-plate balancing zones without nodal transmission constraints, line losses, or locational marginal price (LMP) congestion spreads (e.g., West Texas wind curtailment pockets or PJM Eastern Hub constraints).
2. **No Unit Commitment, Ramping, Startup Costs, or Minimum Stable Load:** Generators dispatch continuously from `0` to `NAMEPCAP` hour-by-hour without inter-temporal constraints (minimum up/down times, coal/nuclear start-up costs, or ramp-rate limits). In reality, coal plants often self-schedule at minimum load overnight rather than cycling off, which dampens short-run coal-to-gas switching slightly relative to a pure convex merit-order stack.
3. **Average Plant Heat Rates & Nameplate Capacity:** eGRID2023 reports annual plant-level average heat rates (`PLHTRT`) and generator nameplate capacities (`NAMEPCAP`) rather than multi-segment incremental heat-rate curves, ambient seasonal derates, or stochastic forced-outage draws (EFOR). Consequently, modeled scarcity hours are `0` at baseline (`Peak Net Load < Nameplate`), whereas real markets experience occasional forced-outage scarcity spikes.
4. **No Battery Storage Arbitrage or Hydro Reservoir Optimization:** Grid-scale batteries (rapidly expanding in ERCOT) and pumped-storage/conventional hydro are not inter-temporally optimized across hours; storage is excluded from the thermal stack and hydro dispatches at fixed low VOM.
5. **Non-Equilibrium Static Bids & Exogenous Demand:** Carbon-price and VRE-entry counterfactuals hold competitive cost-based offers and hourly gross load fixed. Our Lerner index $L_t$ measures the *local unilateral withholding incentive* (first-order markup implied by residual-demand slope at competitive dispatch) rather than solving a full Nash Supply-Function Equilibrium (SFE) or multi-firm Cournot game.
6. **Where We Lose to Compilers & General Tools:**
   - **Portability:** `dist/meritorder_arm64` targets macOS Apple Silicon (`arm64` XNU) exclusively. On Linux/x86-64/Windows, use the matched C implementations (`baselines/c/meritorder_c*.c`, which include `#if defined(__aarch64__)` portable guards) or `baselines/python/oracle_meritorder.py`.
   - **Honest NEON-C Comparison:** On our matched 64-byte `UnitRec` algorithm, `dist/meritorder_arm64` beats `clang -O3 -mcpu=native` NEON-C by **1.25×** (PJM) and **1.15×** (ERCOT) because hand-allocated `v16..v30` accumulators avoid register spills inside the 8,760-hour clearing loop. However, for problems with irregular control flow, multi-threaded OpenMP/GCD fan-out, or frequent schema evolution (e.g., adding MILP unit commitment or DC-OPF nodal constraints), maintaining a hand-emitted AArch64 binary has much higher engineering cost than C/Rust/Julia/Gurobi.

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

## License

MIT License — see [LICENSE](LICENSE).
