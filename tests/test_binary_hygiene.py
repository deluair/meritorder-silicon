"""Binary hygiene, disassembly safety, manifest integrity, and leak audit tests."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN_PATH = REPO_ROOT / "dist" / "meritorder_arm64"


def test_binary_size_and_macho_hygiene() -> None:
    assert BIN_PATH.exists(), "dist/meritorder_arm64 missing"
    size = BIN_PATH.stat().st_size
    assert 0 < size <= 65536, f"Binary size {size} exceeds 65,536 B cap"

    # Zero undefined libc/libm symbols
    nm = subprocess.run(["nm", "-u", str(BIN_PATH)], capture_output=True, text=True, timeout=10)
    assert nm.returncode == 0 and nm.stdout.strip() == "", (
        f"Undefined symbols found (rc={nm.returncode}): stdout={nm.stdout!r} stderr={nm.stderr!r}"
    )

    # Valid inline SHA-256 Mach-O code signature
    cs = subprocess.run(["codesign", "-vvv", str(BIN_PATH)], capture_output=True, text=True, timeout=10)
    assert cs.returncode == 0, f"codesign verification failed: {cs.stderr}"


def test_disassembly_neon_and_safety_guards() -> None:
    otool = subprocess.run(
        ["otool", "-tvj", str(BIN_PATH)], capture_output=True, text=True, check=True, timeout=10
    )
    instr_lines = [ln for ln in otool.stdout.splitlines() if ln.startswith("0000")]
    assert len(instr_lines) > 400, f"Unexpectedly small instruction stream: {len(instr_lines)}"

    # Zero undecodable / illegal instructions
    bad_enc = [ln for ln in instr_lines if ".long" in ln or "\tudf" in ln]
    assert not bad_enc, "Undecodable / UDF instructions found:\n" + "\n".join(bad_enc[:10])

    # Genuine 128-bit NEON FP64 vector opcodes
    neon_2d = [ln for ln in instr_lines if ".2d" in ln]
    assert len(neon_2d) >= 60, f"Expected >= 60 NEON .2d opcodes, got {len(neon_2d)}"

    # Forbidden NaN-swallowing or unordered FP branch instructions
    forbidden_fp = re.compile(r"\b(fmaxnm|fminnm|b\.lt|b\.le)\b")
    bad_fp = [ln for ln in instr_lines if forbidden_fp.search(ln)]
    assert not bad_fp, "Forbidden FP instructions found:\n" + "\n".join(bad_fp[:10])

    # Forbidden macOS reserved platform register x18/w18
    x18_re = re.compile(r"\b[xw]18\b")
    bad_x18 = [ln for ln in instr_lines if x18_re.search(ln)]
    assert not bad_x18, "Platform register x18/w18 misuse found:\n" + "\n".join(bad_x18[:10])

    # Exhaustive reg-31 / SP / XZR / WZR hazard audit across EVERY opcode in the binary:
    # `sp` is permitted ONLY in immediate stack adjustment (`add/sub sp|xN, sp, #imm`)
    # or as the base register inside `[sp...]` for `stp/ldp/str/ldr`.
    sp_word_re = re.compile(r"\bsp\b")
    valid_sp_re = re.compile(
        r"^\t(add|sub)\t(sp|x\d+),\s*sp,\s*#0x[0-9a-fA-F]+$"
        r"|^\t(stp|ldp|str|ldr)\t[^[]+\[sp(?:,\s*#-?0x[0-9a-fA-F]+)?\](?:!|,\s*#0x[0-9a-fA-F]+)?$"
    )
    bad_sp: list[str] = []
    for ln in instr_lines:
        parts = ln.split("\t", 2)
        body = parts[2] if len(parts) >= 3 else ""
        # Re-prefix single tab so regex matches mnemonic\toperands cleanly
        norm = "\t" + body.strip()
        if sp_word_re.search(norm) and not valid_sp_re.match(norm):
            bad_sp.append(ln)
    assert not bad_sp, "Disallowed SP / reg-31 usages found:\n" + "\n".join(bad_sp[:10])

    # Never dereference xzr/wzr as a memory base pointer
    bad_zr_mem = [ln for ln in instr_lines if re.search(r"\[[xw]zr\b", ln)]
    assert not bad_zr_mem, "XZR/WZR used as memory base:\n" + "\n".join(bad_zr_mem[:10])

    # Verify every SYS_mmap (#0xc5) syscall checks carry flag (b.lo) and routes failure to exit(6)
    mmap_idxs = [i for i, ln in enumerate(instr_lines) if "#0xc5" in ln]
    assert len(mmap_idxs) >= 3, f"Expected >= 3 SYS_mmap sites, got {len(mmap_idxs)}"
    for idx in mmap_idxs:
        window = "\n".join(instr_lines[idx : idx + 7])
        assert "svc\t#0x80" in window and "b.lo" in window and "#0x6" in window, (
            f"SYS_mmap at line {idx} missing carry-flag exit(6) guard:\n{window}"
        )

    # Hardware timer instructions present
    cntvct = [ln for ln in instr_lines if "CNTVCT_EL0" in ln]
    cntfrq = [ln for ln in instr_lines if "CNTFRQ_EL0" in ln]
    assert len(cntvct) >= 2, f"Expected >= 2 CNTVCT_EL0 reads, got {len(cntvct)}"
    assert len(cntfrq) >= 1, f"Expected >= 1 CNTFRQ_EL0 read, got {len(cntfrq)}"


def test_manifest_pinned_hashes_readonly() -> None:
    manifest_path = REPO_ROOT / "data" / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest["files"]
    for req in (
        "data/pjm_generators.csv",
        "data/pjm_hourly_2025.csv",
        "data/pjm_2025.bin",
        "data/ercot_generators.csv",
        "data/ercot_hourly_2025.csv",
        "data/ercot_2025.bin",
    ):
        assert req in files, f"Missing required pinned entry: {req}"
    for rel, meta in files.items():
        p = REPO_ROOT / rel
        assert p.exists(), f"Missing pinned file: {rel}"
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        actual_bytes = p.stat().st_size
        assert actual_sha == meta["sha256"] and actual_bytes == meta["bytes"], (
            f"Hash/size mismatch for {rel}: expected {meta['sha256']} ({meta['bytes']} B), "
            f"got {actual_sha} ({actual_bytes} B)"
        )

    # Run read-only verifier to enforce upstream source metadata & pinned 202513 receipts
    vproc = subprocess.run(
        ["python3", str(REPO_ROOT / "scripts" / "fetch_data.py"), "--verify"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert vproc.returncode == 0, f"fetch_data.py --verify failed: {vproc.stderr}"


def test_zero_workflows_and_zero_personal_leaks() -> None:
    wf_dir = REPO_ROOT / ".github" / "workflows"
    assert not wf_dir.exists(), ".github/workflows must not exist (CI Local rule)"

    # Scan ALL text, source, config, and CSV files (including this test file) using generic leak regexes
    leak_re = re.compile(
        "/" + "Users" + r"/[A-Za-z0-9_.-]+|"
        + "/" + "Volumes" + r"/[A-Za-z0-9_.-]+|"
        + "/" + "home" + r"/[A-Za-z0-9_.-]+|"
        + "@gmail" + r"\.com|"
        + r"(\$HOME|~)/" + "dot" + "files"
    )
    exts = {".py", ".c", ".h", ".md", ".toml", ".json", ".sh", ".csv"}
    leaks: list[str] = []
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file() or p.suffix not in exts:
            continue
        if any(part in {".git", ".venv", "build", "__pycache__", ".pytest_cache", ".ruff_cache"} for part in p.parts):
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for idx, line in enumerate(text.splitlines(), 1):
            if leak_re.search(line):
                leaks.append(f"{p.relative_to(REPO_ROOT)}:{idx}: {line.strip()[:120]}")
    assert not leaks, "Personal path, email, or dotfiles leaks found:\n" + "\n".join(leaks)

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "deluair@users.noreply.github.com" in pyproject
