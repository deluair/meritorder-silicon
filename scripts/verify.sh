#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# Resolve a Python environment with numpy, pytest, matplotlib
if [ -x ".venv/bin/python" ] && .venv/bin/python -c "import pytest, numpy, matplotlib" >/dev/null 2>&1; then
    PY_RUN=(.venv/bin/python)
elif python3 -c "import pytest, numpy, matplotlib" >/dev/null 2>&1; then
    PY_RUN=(python3)
elif command -v uv >/dev/null 2>&1; then
    PY_RUN=(uv run --no-project --with pytest --with numpy --with matplotlib python3)
else
    echo "ERROR: Python environment missing pytest/numpy/matplotlib and uv not found"
    exit 1
fi

echo "=== Gate 1: Pinned Dataset Integrity (READ-ONLY) ==="
python3 scripts/fetch_data.py --verify

echo "=== Gate 2: Build Raw ARM64+NEON Binary & Matched C Baselines ==="
PYTHONPATH=. python3 silicon/build_meritorder.py
mkdir -p build
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -mcpu=native -Wall -Wextra -Werror baselines/c/meritorder_c.c -o build/meritorder_c
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/meritorder_c_simd.c -o build/meritorder_c_simd
nm -u dist/meritorder_arm64
codesign -vvv dist/meritorder_arm64

echo "=== Gate 3: Binary Hygiene, Disassembly Safety & Leak Audit ==="
PYTHONPATH=. "${PY_RUN[@]}" -m pytest -q tests/test_binary_hygiene.py

echo "=== Gate 4: Strict FP64 Parity, Tie-Breaking & Adversarial Safety Suite ==="
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=. "${PY_RUN[@]}" -m pytest -q tests/test_parity.py

echo "=== Gate 5: Linter & Local CI Hygiene Guard ==="
if [ -x ".venv/bin/ruff" ]; then
    .venv/bin/ruff check .
elif command -v ruff >/dev/null 2>&1; then
    ruff check .
elif command -v uvx >/dev/null 2>&1; then
    uvx ruff check .
else
    echo "ERROR: ruff (or uvx ruff) is required for Gate 5 lint"
    exit 1
fi
if [ -d ".github/workflows" ]; then
    echo "ERROR: .github/workflows must not exist (CI Local rule)"
    exit 1
fi

echo "=== Gate 6: Benchmark JSON, Binary Receipt & Visual Consistency Check ==="
python3 - <<'PY'
import hashlib, json, pathlib, struct

b = json.loads(pathlib.Path("data/benchmark_results.json").read_text(encoding="utf-8"))
m = json.loads(pathlib.Path("data/manifest.json").read_text(encoding="utf-8"))
arm_bin = pathlib.Path("dist/meritorder_arm64")
actual_sha = hashlib.sha256(arm_bin.read_bytes()).hexdigest()
actual_sz = arm_bin.stat().st_size
assert b["binary"]["sha256"] == actual_sha, (
    f"benchmark_results.json binary sha256 mismatch: {b['binary']['sha256']} != {actual_sha}"
)
assert b["binary"]["total_bytes"] == actual_sz, (
    f"benchmark_results.json binary size mismatch: {b['binary']['total_bytes']} != {actual_sz}"
)
assert actual_sz <= 65536, f"Binary size {actual_sz} exceeds 65,536 B"

# Verify benchmark JSON matches manifest fleet dimensions 1:1
for gk in ("pjm", "ercot"):
    assert b["grids"][gk]["workload"]["G_generators"] == m["egrid2023"]["fleets"][gk]["n_generators"], (
        f"{gk} generator count mismatch between benchmark_results.json and manifest.json"
    )
    assert abs(
        b["grids"][gk]["workload"]["total_dispatchable_gw"]
        - m["egrid2023"]["fleets"][gk]["total_dispatchable_mw"] / 1000.0
    ) < 1e-2, f"{gk} GW mismatch between benchmark_results.json and manifest.json"

png = pathlib.Path("assets/meritorder_benchmark.png")
assert png.exists() and png.stat().st_size > 20000, "Missing or tiny benchmark PNG"
raw_png = png.read_bytes()
assert raw_png[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG magic"
w, h = struct.unpack(">II", raw_png[16:24])
assert w >= 2000 and h >= 1000, f"Unexpected PNG dimensions: {w}x{h}"

jpg = pathlib.Path("assets/header.jpg")
assert jpg.exists() and jpg.stat().st_size > 10000, "Missing or tiny header JPG"
assert jpg.read_bytes()[:3] == b"\xff\xd8\xff", "Invalid JPEG magic"

for gk in ("pjm", "ercot"):
    g = b["grids"][gk]
    pa = g["parity"]["arm64_vs_oracle"]
    assert pa["parity_class"] == "A", f"{gk} parity class is {pa['parity_class']}, expected A"
    assert pa["scenarios_max_rel_err"] < 1e-12
    assert pa["base_hourly_price_max_abs_err"] < 1e-12
    assert pa["base_hourly_lerner_max_abs_err"] < 1e-12
    assert g["timings"]["arm64_neon"]["cntfrq_hz"] > 0
    assert g["timings"]["c_neon"]["cntfrq_hz"] > 0

print(
    f"  OK binary={actual_sz:,} B sha256={actual_sha[:12]}... | {png.name} ({w}x{h}, {png.stat().st_size:,} B) | "
    f"PJM={b['grids']['pjm']['timings']['arm64_neon']['median_ms']:.2f}ms (Class A) | "
    f"ERCOT={b['grids']['ercot']['timings']['arm64_neon']['median_ms']:.2f}ms (Class A)"
)
PY

echo "=== ALL 6 GATES PASSED ==="
