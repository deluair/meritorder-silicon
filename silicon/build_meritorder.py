#!/usr/bin/env python3
"""Raw Apple Silicon ARM64+NEON Mach-O generator for meritorder-silicon.

Emits `dist/meritorder_arm64` directly from Python-encoded AArch64 machine code:
zero clang, zero as, zero ld, zero codesign, zero libc/libm imports (direct XNU svc #0x80).

Exit codes (exact & deterministic):
  0 = success
  1 = usage error (argc != 3)
  2 = input open/fstat/lseek/size/mmap error
  3 = invalid header (magic/version/bounds/overflow/non-finite header params/size mismatch)
  4 = output aliasing (in_path == out_path or same (st_dev, st_ino)) or output open error
  5 = output write error
  6 = anonymous scratchpad/output mmap error
  7 = input payload validation error (NaN, +/-Inf, negative/non-positive domain violation, bad fuel_id)
"""

from __future__ import annotations

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from silicon.arm64 import FP, LR, SP, Arm64Asm  # noqa: E402
from silicon.macho import emit_macho_arm64  # noqa: E402
from silicon.runtime_helpers import (  # noqa: E402
    emit_check_not_same_path_subroutine,
    emit_exit,
    emit_mmap_anon,
    emit_print_newline,
    emit_print_u64_subroutine,
    emit_read_input_private_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

# Binary format constants
MORD_MAGIC = 0x3130303044524F4D  # "MORD0001"
MORDOUT_MAGIC = 0x3154554F44524F4D  # "MORDOUT1"
MORD_VERSION = 1
MAX_G = 100_000
MAX_H = 1_000_000
MAX_TAU = 256
MAX_SHOCK = 256
MAX_FUELS = 6
FUEL_COAL = 2
FUEL_GAS = 3
N_METRICS = 17
SCEN_STRIDE_BYTES = N_METRICS * 8  # 136 bytes per scenario

# Stack context struct offsets (pointed to by callee-saved x19, 512 B frame)
CTX_RAW_IN = 0
CTX_FSIZE = 8
CTX_G = 16
CTX_H = 24
CTX_N_TAU = 32
CTX_N_SHOCK = 40
CTX_N_FUELS = 48
CTX_BSTEPS = 56
CTX_VOLL = 64
CTX_DK = 72
CTX_FSHARE = 80
CTX_INV_DK = 88
CTX_INV_H = 96
CTX_TOT_DEM = 104
CTX_CAP = 112
CTX_HR = 120
CTX_VOM = 128
CTX_CO2 = 136
CTX_FID = 144
CTX_DEM = 152
CTX_VRE = 160
CTX_TAU = 168
CTX_GAS_MULT = 176
CTX_VRE_MULT = 184
CTX_BASE_FP = 192
CTX_SCRATCH = 200
CTX_OUT_BUF = 208
CTX_OUT_BYTES = 216
CTX_OUT_SCEN = 224
CTX_OUT_H_PRICE = 232
CTX_OUT_H_LERNER = 240
CTX_OUT_S_CUM = 248
CTX_OUT_S_MC = 256
CTX_OUT_S_FID = 264
CTX_MC0 = 272
CTX_MC = 280
CTX_S_CAP = 288
CTX_S_MC = 296
CTX_S_CO2 = 304
CTX_S_KC = 312
CTX_S_KE = 320
CTX_CUM_K = 328
CTX_UNIT_REC = 336  # (G + 1) * 64 B cache-line-packed sorted unit records
CTX_Q_NET = 344
CTX_Q_PLUS = 352
CTX_VRE_SRV = 360
CTX_IDX = 368
CTX_TMP = 376
CTX_CUR_FP = 384  # 48 B: cur_fp[0..5]
CTX_IN_PATH = 432
CTX_OUT_PATH = 440
CTX_T0 = 448
CTX_T1 = 456
CTX_SAVE_BASE = 464
CTX_CUR_DST = 472
CTX_N_SCEN = 480
CTX_IN_DEV = 488
CTX_IN_INO = 496
CTX_TOT_VRE_SRV = 504
CTX_FRAME_SIZE = 512

# Per-unit 64-byte cache-line record offsets inside unit_rec[i]
REC_CUM_K = 0
REC_S_MC = 8
REC_CUM_C = 16
REC_CUM_E = 24
REC_S_CO2 = 32
REC_CUM_COAL = 40
REC_CUM_GAS = 48
REC_FID = 56  # u64 fuel_id (2 = COAL, 3 = GAS)


def emit_check_single_f64(
    asm: Arm64Asm,
    val_xreg: int,
    tmp_xreg: int,
    mask_xreg: int,
    err_code: int,
    mode: str,
    tag: str,
) -> None:
    """Reject NaN, +/-Inf (via 0x7FF0000000000000 mask), and domain violation on f64 bits in val_xreg.

    mode:
      'gt0'   -> require finite and > 0.0
      'ge0'   -> require finite and >= 0.0
      '01'    -> require finite and 0.0 <= x <= 1.0
    Uses only ordered branches (gt/ge/mi/ne), zero b.lt/b.le.
    """
    asm.and_reg(tmp_xreg, val_xreg, mask_xreg)
    asm.cmp(tmp_xreg, mask_xreg)
    fin_ok = f"_fin_ok_{tag}"
    asm.b_cond("ne", fin_ok)
    emit_exit(asm, err_code)
    asm.label(fin_ok)

    asm.fmov_d_x(0, val_xreg)
    asm.fcmp_d_zero(0)
    dom_ok = f"_dom_ok_{tag}"
    if mode == "gt0":
        asm.b_cond("gt", dom_ok)
        emit_exit(asm, err_code)
    elif mode == "ge0":
        asm.b_cond("ge", dom_ok)
        emit_exit(asm, err_code)
    elif mode == "01":
        ge0_ok = f"_ge0_ok_{tag}"
        asm.b_cond("ge", ge0_ok)
        emit_exit(asm, err_code)
        asm.label(ge0_ok)
        asm.ldr_d_lit(1, "_c_one")
        asm.fcmp_d(0, 1)
        asm.b_cond("ls", dom_ok)  # finite d0 <= 1.0 (C==0 or Z==1 -> ls!)
        emit_exit(asm, err_code)
    else:
        raise ValueError(f"Unknown mode {mode}")
    asm.label(dom_ok)


def emit_validate_f64_array_subroutine(asm: Arm64Asm) -> None:
    """Validate array of FP64 values: finite (no NaN, no +/-Inf) and >=0 or >0.

    Input:  x0 = ptr, x1 = count, x2 = require_gt0 (0 => >=0, 1 => >0)
    Output: d0 = sum of elements (useful for total_gross_demand)
    Exits with code 7 on any violation. Preserves x19-x28, FP, LR.
    """
    asm.label("_validate_f64_array")
    asm.stp_pre(FP, LR, SP, -16)
    asm.mov_imm64(9, 0x7FF0000000000000)  # IEEE-754 exponent mask
    asm.movz(10, 0)
    asm.fmov_d_x(2, 10)  # d2 = running sum = 0.0

    loop = "_vfa_loop"
    done = "_vfa_done"
    asm.label(loop)
    asm.cbz(1, done)
    asm.ldr_post(11, 0, 8)  # x11 = raw f64 bits, x0 += 8
    asm.and_reg(12, 11, 9)
    asm.cmp(12, 9)
    asm.b_cond("ne", "_vfa_finite")
    emit_exit(asm, 7)
    asm.label("_vfa_finite")
    asm.fmov_d_x(1, 11)
    asm.fcmp_d_zero(1)
    asm.cbnz(2, "_vfa_gt0")
    asm.b_cond("ge", "_vfa_ok")
    emit_exit(asm, 7)
    asm.label("_vfa_gt0")
    asm.b_cond("gt", "_vfa_ok")
    emit_exit(asm, 7)
    asm.label("_vfa_ok")
    asm.fadd_d(2, 2, 1)
    asm.sub_imm(1, 1, 1)
    asm.b(loop)

    asm.label(done)
    asm.fmov_d(0, 2)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_validate_f64_finite_only_subroutine(asm: Arm64Asm) -> None:
    """Verify every FP64 in [ptr, ptr + 8*count) is finite (neither NaN nor +/-Inf).

    Input:  x0 = ptr, x1 = count
    Exits with code 7 if any output value overflowed or became NaN. Preserves x19-x28, FP, LR.
    """
    asm.label("_validate_f64_finite_only")
    asm.stp_pre(FP, LR, SP, -16)
    asm.mov_imm64(9, 0x7FF0000000000000)
    asm.label("_vff_loop")
    asm.cbz(1, "_vff_done")
    asm.ldr_post(10, 0, 8)
    asm.and_reg(11, 10, 9)
    asm.cmp(11, 9)
    asm.b_cond("ne", "_vff_ok")
    emit_exit(asm, 7)
    asm.label("_vff_ok")
    asm.sub_imm(1, 1, 1)
    asm.b("_vff_loop")
    asm.label("_vff_done")
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_stable_sort_subroutine(asm: Arm64Asm) -> None:
    """Deterministic stable InsertionSort(16) + Bottom-Up MergeSort on u32 index array.

    Input:  x0 = idx_ptr, x1 = tmp_ptr, x2 = mc_ptr, x3 = G
    Stable tie-breaking: equal MC preserves ascending original generator index.
    Zero recursion, strict O(G log G) worst-case, zero b.lt/b.le.
    Preserves x19-x28, FP, LR.
    """
    asm.label("_stable_sort_indices")
    asm.stp_pre(FP, LR, SP, -16)

    # Save args in x4..x7? No, use x4=idx_orig, x5=tmp_orig, x6=mc_ptr, x7=G
    asm.mov(4, 0)  # x4 = idx_orig
    asm.mov(5, 1)  # x5 = tmp_orig
    asm.mov(6, 2)  # x6 = mc_ptr
    asm.mov(7, 3)  # x7 = G

    # 1. Initialize idx[i] = i for i = 0..G-1
    asm.movz(8, 0)
    asm.label("_ss_init")
    asm.cmp(8, 7)
    asm.b_cond("hs", "_ss_init_done")
    asm.str_w_reg_lsl2(8, 4, 8)
    asm.add_imm(8, 8, 1)
    asm.b("_ss_init")
    asm.label("_ss_init_done")

    # If G <= 1, done immediately
    asm.cmp_imm(7, 1)
    asm.b_cond("ls", "_ss_ret")

    # 2. InsertionSort on 16-element runs: start = 0, 16, 32, ...
    asm.movz(8, 0)  # x8 = start
    asm.label("_ss_ins_outer")
    asm.cmp(8, 7)
    asm.b_cond("hs", "_ss_ins_done")
    asm.add_imm(9, 8, 16)  # x9 = end = min(start + 16, G)
    asm.cmp(9, 7)
    asm.csel(9, 7, 9, "hi")

    asm.add_imm(10, 8, 1)  # x10 = i = start + 1
    asm.label("_ss_ins_i")
    asm.cmp(10, 9)
    asm.b_cond("hs", "_ss_ins_next_run")
    asm.ldr_w_reg_lsl2(11, 4, 10)  # x11 = key_idx = idx[i]
    asm.ldr_d_reg_lsl3(0, 6, 11)  # d0 = key_val = mc[key_idx]
    asm.mov(12, 10)  # x12 = j = i

    asm.label("_ss_ins_j")
    asm.cmp(12, 8)
    asm.b_cond("ls", "_ss_ins_place")  # j <= start -> stop
    asm.sub_imm(13, 12, 1)  # x13 = j - 1
    asm.ldr_w_reg_lsl2(14, 4, 13)  # x14 = prev_idx = idx[j - 1]
    asm.ldr_d_reg_lsl3(1, 6, 14)  # d1 = mc[prev_idx]
    asm.fcmp_d(1, 0)  # if mc[prev_idx] > key_val -> shift (strict > keeps stability!)
    asm.b_cond("gt", "_ss_ins_shift")
    asm.b("_ss_ins_place")

    asm.label("_ss_ins_shift")
    asm.str_w_reg_lsl2(14, 4, 12)  # idx[j] = prev_idx
    asm.mov(12, 13)  # j = j - 1
    asm.b("_ss_ins_j")

    asm.label("_ss_ins_place")
    asm.str_w_reg_lsl2(11, 4, 12)  # idx[j] = key_idx
    asm.add_imm(10, 10, 1)
    asm.b("_ss_ins_i")

    asm.label("_ss_ins_next_run")
    asm.add_imm(8, 8, 16)
    asm.b("_ss_ins_outer")
    asm.label("_ss_ins_done")

    # 3. Bottom-Up MergeSort: width = 16, 32, 64, ... < G
    # x0 = src, x1 = dst, x8 = width
    asm.mov(0, 4)  # src = idx
    asm.mov(1, 5)  # dst = tmp
    asm.movz(8, 16)  # width = 16

    asm.label("_ss_m_width")
    asm.cmp(8, 7)
    asm.b_cond("hs", "_ss_m_done")

    asm.movz(9, 0)  # x9 = left = 0
    asm.label("_ss_m_left")
    asm.cmp(9, 7)
    asm.b_cond("hs", "_ss_m_swap")

    asm.add(10, 9, 8)  # x10 = mid = min(left + width, G)
    asm.cmp(10, 7)
    asm.csel(10, 7, 10, "hi")

    asm.lsl_imm(11, 8, 1)  # 2 * width
    asm.add(11, 9, 11)  # x11 = right = min(left + 2*width, G)
    asm.cmp(11, 7)
    asm.csel(11, 7, 11, "hi")

    asm.mov(12, 9)  # x12 = i = left
    asm.mov(13, 10)  # x13 = j = mid
    asm.mov(14, 9)  # x14 = k = left

    asm.label("_ss_m_merge")
    asm.cmp(12, 10)
    asm.b_cond("hs", "_ss_m_rem_j")
    asm.cmp(13, 11)
    asm.b_cond("hs", "_ss_m_rem_i")

    asm.ldr_w_reg_lsl2(2, 0, 12)  # x2 = src[i]
    asm.ldr_w_reg_lsl2(3, 0, 13)  # x3 = src[j]
    asm.ldr_d_reg_lsl3(0, 6, 2)  # d0 = mc[src[i]]
    asm.ldr_d_reg_lsl3(1, 6, 3)  # d1 = mc[src[j]]
    asm.fcmp_d(0, 1)
    asm.b_cond("gt", "_ss_m_take_j")  # if d0 > d1 take right; else (d0 <= d1) take left (STABLE!)
    asm.str_w_reg_lsl2(2, 1, 14)
    asm.add_imm(12, 12, 1)
    asm.add_imm(14, 14, 1)
    asm.b("_ss_m_merge")

    asm.label("_ss_m_take_j")
    asm.str_w_reg_lsl2(3, 1, 14)
    asm.add_imm(13, 13, 1)
    asm.add_imm(14, 14, 1)
    asm.b("_ss_m_merge")

    asm.label("_ss_m_rem_i")
    asm.cmp(12, 10)
    asm.b_cond("hs", "_ss_m_next_left")
    asm.ldr_w_reg_lsl2(2, 0, 12)
    asm.str_w_reg_lsl2(2, 1, 14)
    asm.add_imm(12, 12, 1)
    asm.add_imm(14, 14, 1)
    asm.b("_ss_m_rem_i")

    asm.label("_ss_m_rem_j")
    asm.cmp(13, 11)
    asm.b_cond("hs", "_ss_m_next_left")
    asm.ldr_w_reg_lsl2(3, 0, 13)
    asm.str_w_reg_lsl2(3, 1, 14)
    asm.add_imm(13, 13, 1)
    asm.add_imm(14, 14, 1)
    asm.b("_ss_m_rem_j")

    asm.label("_ss_m_next_left")
    asm.lsl_imm(15, 8, 1)
    asm.add(9, 9, 15)
    asm.b("_ss_m_left")

    asm.label("_ss_m_swap")
    asm.mov(15, 0)
    asm.mov(0, 1)
    asm.mov(1, 15)
    asm.lsl_imm(8, 8, 1)
    asm.b("_ss_m_width")

    asm.label("_ss_m_done")
    # If final src (x0) != idx_orig (x4), copy G uint32 words back to idx_orig
    asm.cmp(0, 4)
    asm.b_cond("eq", "_ss_ret")
    asm.movz(8, 0)
    asm.label("_ss_copy")
    asm.cmp(8, 7)
    asm.b_cond("hs", "_ss_ret")
    asm.ldr_w_reg_lsl2(2, 0, 8)
    asm.str_w_reg_lsl2(2, 4, 8)
    asm.add_imm(8, 8, 1)
    asm.b("_ss_copy")

    asm.label("_ss_ret")
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_clear_scenario_subroutine(asm: Arm64Asm) -> None:
    """Batched 8,760-hour lockstep 2-wide NEON .2d market clearing + withholding Lerner engine.

    Uses x19 (CTX pointer). Preserves x19-x28, q8-q15, FP, LR.
    15 NEON .2d accumulators live in v16..v30; v31 = 0.0.
    Constants live in v8..v15 (loaded once per scenario):
      v8  = voll (2d)
      v9  = s_max (2d)
      v10 = inv_dk (2d)
      v11 = firm_share (2d)
      v12 = 1.0 (2d)
      v13 = cum_c[G] (2d)
      v14 = cum_e[G] (2d)
      v15 = [cum_coal[G], cum_gas[G]]? Keep cum_coal[G] & cum_gas[G] in stack/rec[G] -> v15 = cum_coal[G] (2d)
    """
    asm.label("_clear_scenario")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)
    asm.stp_pre(28, 19, SP, -16)
    asm.sub_imm(SP, SP, 160)  # save q8..q15 (128 B) + 32 B local scratch for cum_gas[G] etc.
    for k, q in enumerate(range(8, 16)):
        asm.str_q(q, SP, k * 16)

    # Zero all 15 NEON .2d accumulators v16..v30 + v31=0.0
    for v in range(16, 32):
        asm.movi_v16b(v, 0)

    # Load invariant pointers & constants
    asm.ldr(20, 19, CTX_CUM_K)
    asm.add_imm(20, 20, 8)  # x20 = cum_k1 = cum_k + 1
    asm.ldr(21, 19, CTX_UNIT_REC)  # x21 = unit_rec
    asm.ldr(22, 19, CTX_S_MC)  # x22 = s_mc
    asm.ldr(23, 19, CTX_BSTEPS)  # x23 = bsearch_steps
    asm.ldr(24, 19, CTX_G)
    asm.sub_imm(24, 24, 1)  # x24 = G - 1
    asm.ldr(26, 19, CTX_H)  # x26 = H
    asm.ldr(27, 19, CTX_Q_NET)  # x27 = q_net
    asm.ldr(28, 19, CTX_Q_PLUS)  # x28 = q_plus

    # Broadcast scenario constants into v8..v15
    asm.ldr_d(8, 19, CTX_VOLL)
    asm.dup_2d_elem0(8, 8)  # v8 = voll
    asm.ldr(9, 19, CTX_G)
    asm.lsl_imm(9, 9, 6)  # G * 64
    asm.add(9, 21, 9)  # x9 = &unit_rec[G]
    asm.ldr_d(9, 9, REC_CUM_K)
    asm.dup_2d_elem0(9, 9)  # v9 = s_max
    asm.ldr_d(10, 19, CTX_INV_DK)
    asm.dup_2d_elem0(10, 10)  # v10 = inv_dk
    asm.ldr_d(11, 19, CTX_FSHARE)
    asm.dup_2d_elem0(11, 11)  # v11 = firm_share
    asm.ldr_d_lit(12, "_c_one")
    asm.dup_2d_elem0(12, 12)  # v12 = 1.0

    # Reload x9 = &unit_rec[G] and load cum_c[G], cum_e[G], cum_coal[G], cum_gas[G]
    asm.ldr(9, 19, CTX_G)
    asm.lsl_imm(9, 9, 6)
    asm.add(9, 21, 9)
    asm.ldr_d(13, 9, REC_CUM_C)
    asm.dup_2d_elem0(13, 13)  # v13 = cum_c[G]
    asm.ldr_d(14, 9, REC_CUM_E)
    asm.dup_2d_elem0(14, 14)  # v14 = cum_e[G]
    asm.ldr_d(15, 9, REC_CUM_COAL)
    asm.dup_2d_elem0(15, 15)  # v15 = cum_coal[G]
    asm.ldr_d(0, 9, REC_CUM_GAS)
    asm.dup_2d_elem0(0, 0)
    asm.str_q(0, SP, 128)  # [SP + 128] = cum_gas[G] (2d)

    # ---------------- 2-HOUR LOCKSTEP NEON .2d LOOP ----------------
    asm.movz(25, 0)  # x25 = t = 0
    asm.label("_cs_loop2")
    asm.add_imm(9, 25, 1)
    asm.cmp(9, 26)
    asm.b_cond("hs", "_cs_tail")  # if t + 1 >= H -> tail

    # Load v0 = [q0, q1], v1 = [qp0, qp1]
    asm.lsl_imm(9, 25, 3)  # byte offset t * 8
    asm.add(10, 27, 9)
    asm.ldr_q(0, 10, 0)  # v0 = q_net[t..t+1]
    asm.add(11, 28, 9)
    asm.ldr_q(1, 11, 0)  # v1 = q_plus[t..t+1]

    # Extract scalars q0(d2), q1(d3), qp0(d4), qp1(d5) for 4-way branchless binary search
    asm.ldr_d(2, 10, 0)
    asm.ldr_d(3, 10, 8)
    asm.ldr_d(4, 11, 0)
    asm.ldr_d(5, 11, 8)

    # 4-way lockstep branchless binary search on cum_k1 (x20)
    # (lo0=x0, hi0=x1), (lo1=x2, hi1=x3), (lp0=x4, hp0=x5), (lp1=x6, hp1=x7)
    asm.movz(0, 0)
    asm.mov(1, 24)
    asm.movz(2, 0)
    asm.mov(3, 24)
    asm.movz(4, 0)
    asm.mov(5, 24)
    asm.movz(6, 0)
    asm.mov(7, 24)
    asm.mov(8, 23)  # x8 = steps

    asm.label("_cs_bs4")
    asm.cbz(8, "_cs_bs4_done")

    # Lane 0 (q0 in d2)
    asm.add(9, 0, 1)
    asm.lsr_imm(9, 9, 1)
    asm.ldr_d_reg_lsl3(6, 20, 9)
    asm.add_imm(10, 9, 1)
    # Lane 1 (q1 in d3)
    asm.add(11, 2, 3)
    asm.lsr_imm(11, 11, 1)
    asm.ldr_d_reg_lsl3(7, 20, 11)
    asm.add_imm(12, 11, 1)

    asm.fcmp_d(6, 2)
    asm.csel(0, 10, 0, "mi")
    asm.csel(1, 1, 9, "mi")

    asm.fcmp_d(7, 3)
    asm.csel(2, 12, 2, "mi")
    asm.csel(3, 3, 11, "mi")

    # Lane 2 (qp0 in d4)
    asm.add(9, 4, 5)
    asm.lsr_imm(9, 9, 1)
    asm.ldr_d_reg_lsl3(6, 20, 9)
    asm.add_imm(10, 9, 1)
    # Lane 3 (qp1 in d5)
    asm.add(11, 6, 7)
    asm.lsr_imm(11, 11, 1)
    asm.ldr_d_reg_lsl3(7, 20, 11)
    asm.add_imm(12, 11, 1)

    asm.fcmp_d(6, 4)
    asm.csel(4, 10, 4, "mi")
    asm.csel(5, 5, 9, "mi")

    asm.fcmp_d(7, 5)
    asm.csel(6, 12, 6, "mi")
    asm.csel(7, 7, 11, "mi")

    asm.sub_imm(8, 8, 1)
    asm.b("_cs_bs4")
    asm.label("_cs_bs4_done")

    # Clamp all 4 search indices strictly to [0, G - 1] (x24 = G - 1) on scarcity queries
    for r in (0, 2, 4, 6):
        asm.cmp(r, 24)
        asm.csel(r, 24, r, "hi")

    # Results: i0=x0, i1=x2, ip0=x4, ip1=x6
    # Compute cache-line pointers: x10 = &unit_rec[i0], x11 = &unit_rec[i1]
    asm.lsl_imm(10, 0, 6)
    asm.add(10, 21, 10)
    asm.lsl_imm(11, 2, 6)
    asm.add(11, 21, 11)

    # Gather v_ck (v2) and v_m (v3) from single cache line per unit
    asm.ldr_d(2, 10, REC_CUM_K)
    asm.ldr_d(7, 11, REC_CUM_K)
    asm.ins_d_from_d0(2, 1, 7)  # v2 = [cum_k[i0], cum_k[i1]]

    asm.ldr_d(3, 10, REC_S_MC)
    asm.ldr_d(7, 11, REC_S_MC)
    asm.ins_d_from_d0(3, 1, 7)  # v3 = [s_mc[i0], s_mc[i1]]

    # v_delta = v0 - v2 (keep in v2)
    asm.fsub_2d(2, 0, 2)  # v2 = delta

    # Masks: m_pos (v4) = (vq > 0), m_scar (v5) = (vq > s_max)
    asm.fcmgt_2d(4, 0, 31)  # v4 = m_pos
    asm.fcmgt_2d(5, 0, 9)   # v5 = m_scar

    # v_p (v6) = m_pos ? (m_scar ? voll : v_m) : 0.0
    asm.orr_v16b(6, 5, 5)
    asm.bsl_16b(6, 8, 3)
    asm.and_v16b(6, 6, 4)
    asm.fadd_2d(16, 16, 6)   # a_p += v_p
    asm.fmax_2d(18, 18, 6)   # a_peak_p = max(a_peak_p, v_p)

    # v_srv (v7) = m_pos ? (m_scar ? s_max : vq) : 0.0
    asm.orr_v16b(7, 5, 5)
    asm.bsl_16b(7, 9, 0)
    asm.and_v16b(7, 7, 4)
    asm.fadd_2d(30, 30, 7)   # a_srv += v_srv

    # Save q_plus (v1) to [SP + 144] to free v1 for served expenditure & prefix gathers
    asm.str_q(1, SP, 144)

    # Consumer expenditure on SERVED demand (vre_srv + srv) & VRE revenue
    asm.lsl_imm(9, 25, 3)  # t * 8
    asm.ldr(12, 19, CTX_VRE_SRV)
    asm.add(12, 12, 9)
    asm.ldr_q(1, 12, 0)     # v1 = vre_srv[t..t+1]
    asm.fmla_2d(22, 6, 1)   # a_vrev += v_p * vre_srv
    asm.fadd_2d(1, 1, 7)    # v1 = vre_srv + v_srv = total_served_demand
    asm.fmla_2d(17, 6, 1)   # a_pay += v_p * total_served_demand

    # Dispatchable revenue p*srv in v7; v_cost = m_pos ? (m_scar ? cum_c[G] : (cum_c + delta * v_m)) : 0
    asm.fmul_2d(7, 6, 7)    # v7 = v_p * v_srv
    asm.fmul_2d(3, 2, 3)    # v3 = delta * s_mc
    asm.ldr_d(1, 10, REC_CUM_C)
    asm.ldr(12, 11, REC_CUM_C)
    asm.ins_d_from_x(1, 1, 12)  # v1 = [cum_c[i0], cum_c[i1]]
    asm.fadd_2d(3, 1, 3)    # v3 = cum_c + delta * s_mc
    asm.orr_v16b(1, 5, 5)
    asm.bsl_16b(1, 13, 3)   # m_scar ? cum_c[G] : (cum_c + delta * s_mc)
    asm.and_v16b(1, 1, 4)   # v1 = v_cost
    asm.fadd_2d(19, 19, 1)  # a_cost += v_cost
    asm.fsub_2d(7, 7, 1)    # v7 = v_p * v_srv - v_cost = v_ps
    asm.fadd_2d(21, 21, 7)  # a_ps += v_ps

    # Unmet energy & scarcity hour counter
    asm.fsub_2d(1, 0, 9)    # vq - s_max
    asm.and_v16b(1, 1, 5)   # m_scar ? (vq - s_max) : 0
    asm.fadd_2d(23, 23, 1)  # a_unm += v_unm
    asm.and_v16b(1, 12, 5)  # m_scar ? 1.0 : 0.0
    asm.fadd_2d(24, 24, 1)  # a_scar += v_scar_inc

    # v_em (CO2): v1 = cum_e, v3 = s_co2
    asm.ldr_d(1, 10, REC_CUM_E)
    asm.ldr(12, 11, REC_CUM_E)
    asm.ins_d_from_x(1, 1, 12)
    asm.ldr_d(3, 10, REC_S_CO2)
    asm.ldr(12, 11, REC_S_CO2)
    asm.ins_d_from_x(3, 1, 12)
    asm.fmla_2d(1, 2, 3)
    asm.orr_v16b(3, 5, 5)
    asm.bsl_16b(3, 14, 1)
    asm.and_v16b(3, 3, 4)
    asm.fadd_2d(20, 20, 3)

    # Coal & Gas generation: load s_fid[i0] (x12), s_fid[i1] (x13)
    asm.ldr(12, 10, REC_FID)
    asm.ldr(13, 11, REC_FID)
    asm.mov_imm64(14, 0x3FF0000000000000)  # IEEE-754 1.0 bits
    asm.movz(15, 0)  # IEEE-754 0.0 bits

    # is_coal vector in v3
    asm.cmp_imm(12, FUEL_COAL)
    asm.csel(0, 14, 15, "eq")
    asm.cmp_imm(13, FUEL_COAL)
    asm.csel(1, 14, 15, "eq")
    asm.ins_d_from_x(3, 0, 0)
    asm.ins_d_from_x(3, 1, 1)
    asm.ldr_d(1, 10, REC_CUM_COAL)
    asm.ldr(0, 11, REC_CUM_COAL)
    asm.ins_d_from_x(1, 1, 0)
    asm.fmla_2d(1, 2, 3)
    asm.orr_v16b(3, 5, 5)
    asm.bsl_16b(3, 15, 1)
    asm.and_v16b(3, 3, 4)
    asm.fadd_2d(28, 28, 3)

    # is_gas vector in v3
    asm.cmp_imm(12, FUEL_GAS)
    asm.csel(0, 14, 15, "eq")
    asm.cmp_imm(13, FUEL_GAS)
    asm.csel(1, 14, 15, "eq")
    asm.ins_d_from_x(3, 0, 0)
    asm.ins_d_from_x(3, 1, 1)
    asm.ldr_d(1, 10, REC_CUM_GAS)
    asm.ldr(0, 11, REC_CUM_GAS)
    asm.ins_d_from_x(1, 1, 0)
    asm.fmla_2d(1, 2, 3)
    asm.ldr_q(7, SP, 128)  # v7 = cum_gas[G]
    asm.orr_v16b(3, 5, 5)
    asm.bsl_16b(3, 7, 1)
    asm.and_v16b(3, 3, 4)
    asm.fadd_2d(29, 29, 3)

    # Withholding Price P(Q+dK), Slope, and System-Stack Lerner Proxy
    # Reload q_plus into v1; gather s_mc[ip0] (x4), s_mc[ip1] (x6) from s_mc (x22)
    asm.lsl_imm(9, 25, 3)  # t * 8 (used below for optional baseline hourly trace store)
    asm.ldr_q(1, SP, 144)  # v1 = q_plus
    asm.ldr_d_reg_lsl3(2, 22, 4)  # d2 = s_mc[ip0]
    asm.lsl_imm(12, 6, 3)
    asm.add(12, 22, 12)
    asm.ldr(12, 12, 0)
    asm.ins_d_from_x(2, 1, 12)  # v2 = [s_mc[ip0], s_mc[ip1]]

    asm.fcmgt_2d(3, 1, 31)  # v3 = mp_pos (q_plus > 0)
    asm.fcmgt_2d(5, 1, 9)  # v5 = mp_scar (q_plus > s_max)
    asm.orr_v16b(7, 5, 5)
    asm.bsl_16b(7, 8, 2)  # mp_scar ? voll : v_mp
    asm.and_v16b(7, 7, 3)  # v7 = v_pp

    # v_slope (v1) = (v_pp - v_p) * inv_dk
    asm.fsub_2d(1, 7, 6)
    asm.fmul_2d(1, 1, 10)  # v1 = v_slope
    asm.fadd_2d(25, 25, 1)  # a_slope += v_slope

    # m_valid_l (v3) = (v_p > 0) & m_pos (v4)
    asm.fcmgt_2d(3, 6, 31)
    asm.and_v16b(3, 3, 4)  # v3 = m_valid_l
    asm.orr_v16b(5, 3, 3)
    asm.bsl_16b(5, 6, 12)  # v5 = m_valid_l ? v_p : 1.0 (safe denom)
    asm.fmul_2d(2, 11, 0)  # firm_share * vq
    asm.fmul_2d(2, 2, 1)  # firm_share * vq * v_slope
    asm.fdiv_2d(2, 2, 5)  # raw lerner
    asm.fmin_2d(2, 12, 2)  # min(1.0, raw_lerner) (IEEE fmin, finite inputs!)
    asm.and_v16b(2, 2, 3)  # v2 = v_lerner = m_valid_l ? min(1, ...) : 0.0
    asm.fadd_2d(26, 26, 2)  # a_lern += v_lerner
    asm.fmax_2d(27, 27, 2)  # a_peak_l = max(a_peak_l, v_lerner)

    # Save baseline hourly traces if save_base != 0
    asm.ldr(12, 19, CTX_SAVE_BASE)
    asm.cbz(12, "_cs_next2")
    asm.ldr(10, 19, CTX_OUT_H_PRICE)
    asm.add(10, 10, 9)
    asm.str_q(6, 10, 0)
    asm.ldr(10, 19, CTX_OUT_H_LERNER)
    asm.add(10, 10, 9)
    asm.str_q(2, 10, 0)

    asm.label("_cs_next2")
    asm.add_imm(25, 25, 2)
    asm.b("_cs_loop2")

    # ---------------- OPTIONAL ODD-H SCALAR TAIL ----------------
    asm.label("_cs_tail")
    asm.cmp(25, 26)
    asm.b_cond("hs", "_cs_reduce")

    # Single-hour clear at t = x25 (runs only if H is odd!)
    asm.lsl_imm(9, 25, 3)
    asm.ldr_d_reg_lsl3(0, 27, 25)  # d0 = q
    asm.ldr_d_reg_lsl3(1, 28, 25)  # d1 = qp

    # 2-way branchless search for q (x0..x1) and qp (x4..x5)
    asm.movz(0, 0)
    asm.mov(1, 24)
    asm.movz(4, 0)
    asm.mov(5, 24)
    asm.mov(8, 23)
    asm.label("_cs_bst")
    asm.cbz(8, "_cs_bst_done")
    asm.add(10, 0, 1)
    asm.lsr_imm(10, 10, 1)
    asm.ldr_d_reg_lsl3(2, 20, 10)
    asm.add_imm(11, 10, 1)
    asm.fcmp_d(2, 0)
    asm.csel(0, 11, 0, "mi")
    asm.csel(1, 1, 10, "mi")

    asm.add(10, 4, 5)
    asm.lsr_imm(10, 10, 1)
    asm.ldr_d_reg_lsl3(2, 20, 10)
    asm.add_imm(11, 10, 1)
    asm.fcmp_d(2, 1)
    asm.csel(4, 11, 4, "mi")
    asm.csel(5, 5, 10, "mi")
    asm.sub_imm(8, 8, 1)
    asm.b("_cs_bst")
    asm.label("_cs_bst_done")

    # Clamp tail search indices strictly to [0, G - 1]
    for r in (0, 4):
        asm.cmp(r, 24)
        asm.csel(r, 24, r, "hi")

    # Pack single hour into lane 0 of vectors with lane 1 = 0.0
    asm.movz(12, 0)
    asm.ins_d_from_x(0, 1, 12)  # v0 = [q, 0.0]
    asm.ins_d_from_x(1, 1, 12)  # v1 = [qp, 0.0]
    asm.lsl_imm(10, 0, 6)
    asm.add(10, 21, 10)  # &unit_rec[i0]

    # v2 = [delta, 0], v3 = [s_mc[i0], 0]
    asm.ldr_d(2, 10, REC_CUM_K)
    asm.ins_d_from_x(2, 1, 12)
    asm.fsub_2d(2, 0, 2)
    asm.ldr_d(3, 10, REC_S_MC)
    asm.ins_d_from_x(3, 1, 12)

    asm.fcmgt_2d(4, 0, 31)  # m_pos (lane 1 is 0 since q1=0)
    asm.fcmgt_2d(5, 0, 9)   # m_scar (lane 1 is 0)

    asm.orr_v16b(6, 5, 5)
    asm.bsl_16b(6, 8, 3)
    asm.and_v16b(6, 6, 4)  # v6 = [p, 0]
    asm.fadd_2d(16, 16, 6)
    asm.fmax_2d(18, 18, 6)

    asm.orr_v16b(7, 5, 5)
    asm.bsl_16b(7, 9, 0)
    asm.and_v16b(7, 7, 4)  # v7 = [srv, 0]
    asm.fadd_2d(30, 30, 7)

    # Save [qp, 0] to [SP+144]; compute VRE revenue & served consumer expenditure
    asm.str_q(1, SP, 144)
    asm.ldr(13, 19, CTX_VRE_SRV)
    asm.ldr_d_reg_lsl3(1, 13, 25)
    asm.ins_d_from_x(1, 1, 12)  # v1 = [vre_srv, 0]
    asm.fmla_2d(22, 6, 1)       # a_vrev += p * vre_srv
    asm.fadd_2d(1, 1, 7)        # v1 = [vre_srv + srv, 0]
    asm.fmla_2d(17, 6, 1)       # a_pay += p * (vre_srv + srv)

    asm.fmul_2d(7, 6, 7)  # p * srv
    asm.fmul_2d(3, 2, 3)
    asm.ldr_d(1, 10, REC_CUM_C)
    asm.ins_d_from_x(1, 1, 12)
    asm.fadd_2d(3, 1, 3)
    asm.orr_v16b(1, 5, 5)
    asm.bsl_16b(1, 13, 3)
    asm.and_v16b(1, 1, 4)
    asm.fadd_2d(19, 19, 1)
    asm.fsub_2d(7, 7, 1)
    asm.fadd_2d(21, 21, 7)

    asm.fsub_2d(1, 0, 9)
    asm.and_v16b(1, 1, 5)
    asm.fadd_2d(23, 23, 1)
    asm.and_v16b(1, 12, 5)
    asm.fadd_2d(24, 24, 1)

    asm.ldr_d(1, 10, REC_CUM_E)
    asm.ins_d_from_x(1, 1, 12)
    asm.ldr_d(3, 10, REC_S_CO2)
    asm.ins_d_from_x(3, 1, 12)
    asm.fmla_2d(1, 2, 3)
    asm.orr_v16b(3, 5, 5)
    asm.bsl_16b(3, 14, 1)
    asm.and_v16b(3, 3, 4)
    asm.fadd_2d(20, 20, 3)

    asm.ldr(13, 10, REC_FID)
    asm.mov_imm64(14, 0x3FF0000000000000)
    asm.cmp_imm(13, FUEL_COAL)
    asm.csel(0, 14, 12, "eq")
    asm.ins_d_from_x(3, 0, 0)
    asm.ins_d_from_x(3, 1, 12)
    asm.ldr_d(1, 10, REC_CUM_COAL)
    asm.ins_d_from_x(1, 1, 12)
    asm.fmla_2d(1, 2, 3)
    asm.orr_v16b(3, 5, 5)
    asm.bsl_16b(3, 15, 1)
    asm.and_v16b(3, 3, 4)
    asm.fadd_2d(28, 28, 3)

    asm.cmp_imm(13, FUEL_GAS)
    asm.csel(0, 14, 12, "eq")
    asm.ins_d_from_x(3, 0, 0)
    asm.ins_d_from_x(3, 1, 12)
    asm.ldr_d(1, 10, REC_CUM_GAS)
    asm.ins_d_from_x(1, 1, 12)
    asm.fmla_2d(1, 2, 3)
    asm.ldr_q(7, SP, 128)
    asm.orr_v16b(3, 5, 5)
    asm.bsl_16b(3, 7, 1)
    asm.and_v16b(3, 3, 4)
    asm.fadd_2d(29, 29, 3)

    asm.ldr_q(1, SP, 144)  # [qp, 0]
    asm.ldr_d_reg_lsl3(2, 22, 4)
    asm.ins_d_from_x(2, 1, 12)
    asm.fcmgt_2d(3, 1, 31)
    asm.fcmgt_2d(5, 1, 9)
    asm.orr_v16b(7, 5, 5)
    asm.bsl_16b(7, 8, 2)
    asm.and_v16b(7, 7, 3)
    asm.fsub_2d(1, 7, 6)
    asm.fmul_2d(1, 1, 10)
    asm.fadd_2d(25, 25, 1)

    asm.fcmgt_2d(3, 6, 31)
    asm.and_v16b(3, 3, 4)
    asm.orr_v16b(5, 3, 3)
    asm.bsl_16b(5, 6, 12)
    asm.fmul_2d(2, 11, 0)
    asm.fmul_2d(2, 2, 1)
    asm.fdiv_2d(2, 2, 5)
    asm.fmin_2d(2, 12, 2)
    asm.and_v16b(2, 2, 3)
    asm.fadd_2d(26, 26, 2)
    asm.fmax_2d(27, 27, 2)

    asm.ldr(13, 19, CTX_SAVE_BASE)
    asm.cbz(13, "_cs_reduce")
    asm.ldr(10, 19, CTX_OUT_H_PRICE)
    asm.str_d_reg_lsl3(6, 10, 25)
    asm.ldr(10, 19, CTX_OUT_H_LERNER)
    asm.str_d_reg_lsl3(2, 10, 25)

    # ---------------- HORIZONTAL REDUCTION & STORE 17 METRICS ----------------
    asm.label("_cs_reduce")
    asm.ldr(10, 19, CTX_CUR_DST)  # x10 = dst (17 f64 = 136 B)
    asm.ldr_d(1, 19, CTX_INV_H)  # d1 = 1/H
    asm.ldr_d_lit(2, "_c_inv_1e6")  # d2 = 1e-6
    asm.ldr_d_lit(3, "_c_inv_1e3")  # d3 = 1e-3
    asm.ldr_d_lit(4, "_c_1000")  # d4 = 1000.0

    # Compute sum_srv (d7) and total_served_demand (d5 = total_vre_srv + sum_srv)
    asm.faddp_d(7, 30)  # d7 = sum_srv
    asm.ldr_d(5, 19, CTX_TOT_VRE_SRV)
    asm.fadd_d(5, 5, 7)  # d5 = total_served_demand

    # 15: net_load_twh = sum_srv * 1e-6
    asm.fmul_d(0, 7, 2)
    asm.str_d(0, 10, 120)

    # 0: mean_price = sum_p * inv_h
    asm.faddp_d(0, 16)
    asm.fmul_d(0, 0, 1)
    asm.str_d(0, 10, 0)

    # 1: load_wtd_price = (total_served_dem > 0) ? sum_pay / total_served_dem : 0.0
    asm.faddp_d(6, 17)  # d6 = sum_pay (also used for metric 6)
    asm.fcmp_d_zero(5)
    asm.b_cond("gt", "_cs_lw_pos")
    asm.movz(11, 0)
    asm.fmov_d_x(0, 11)
    asm.b("_cs_lw_store")
    asm.label("_cs_lw_pos")
    asm.fdiv_d(0, 6, 5)
    asm.label("_cs_lw_store")
    asm.str_d(0, 10, 8)

    # 2: peak_price
    asm.fmaxp_d(0, 18)
    asm.str_d(0, 10, 16)

    # 3: total_system_cost_musd
    asm.faddp_d(0, 19)
    asm.fmul_d(0, 0, 2)
    asm.str_d(0, 10, 24)

    # 4: total_co2_mt
    asm.faddp_d(0, 20)
    asm.fmul_d(0, 0, 2)
    asm.str_d(0, 10, 32)

    # 5: total_ps_musd
    asm.faddp_d(0, 21)
    asm.fmul_d(0, 0, 2)
    asm.str_d(0, 10, 40)

    # 6: total_consumer_pay_musd (on served demand)
    asm.fmul_d(0, 6, 2)
    asm.str_d(0, 10, 48)

    # 7: total_vre_rev_musd
    asm.faddp_d(0, 22)
    asm.fmul_d(0, 0, 2)
    asm.str_d(0, 10, 56)

    # 8: total_unmet_gwh & 16: total_unserved_loss_musd = (sum_unmet * voll) * 1e-6
    asm.faddp_d(7, 23)  # d7 = sum_unmet
    asm.fmul_d(0, 7, 3)
    asm.str_d(0, 10, 64)
    asm.fmul_d(0, 7, 8)  # d8 holds voll (lane 0 of v8)
    asm.fmul_d(0, 0, 2)
    asm.str_d(0, 10, 128)

    # 9: scarcity_hours
    asm.faddp_d(0, 24)
    asm.str_d(0, 10, 72)

    # 10: mean_slope_usd_per_gw = (sum_slope * inv_h) * 1000.0
    asm.faddp_d(0, 25)
    asm.fmul_d(0, 0, 1)
    asm.fmul_d(0, 0, 4)
    asm.str_d(0, 10, 80)

    # 11: mean_lerner_index
    asm.faddp_d(0, 26)
    asm.fmul_d(0, 0, 1)
    asm.str_d(0, 10, 88)

    # 12: peak_lerner_index
    asm.fmaxp_d(0, 27)
    asm.str_d(0, 10, 96)

    # 13: coal_gen_twh
    asm.faddp_d(0, 28)
    asm.fmul_d(0, 0, 2)
    asm.str_d(0, 10, 104)

    # 14: gas_gen_twh
    asm.faddp_d(0, 29)
    asm.fmul_d(0, 0, 2)
    asm.str_d(0, 10, 112)

    # Restore callee-saved q8..q15 and x20..x28
    for k, q in enumerate(range(8, 16)):
        asm.ldr_q(q, SP, k * 16)
    asm.add_imm(SP, SP, 160)
    asm.ldp_post(28, 19, SP, 16)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def build_meritorder_binary(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()

    # Constants in rodata
    asm.add_f64_const("_c_one", 1.0)
    asm.add_f64_const("_c_inv_1e6", 1e-6)
    asm.add_f64_const("_c_inv_1e3", 1e-3)
    asm.add_f64_const("_c_1000", 1000.0)

    # ==================== _start (LC_MAIN entry) ====================
    # x0 = argc, x1 = argv
    asm.label("_start")
    asm.cmp_imm(0, 3)
    asm.b_cond("eq", "_argc_ok")
    emit_exit(asm, 1)
    asm.label("_argc_ok")

    asm.sub_imm(SP, SP, CTX_FRAME_SIZE + 16)
    asm.add_imm(19, SP, 16)  # x19 = CTX (16-byte aligned; avoids `mov x19, sp` alias)

    asm.ldr(20, 1, 8)  # argv[1] = in_path
    asm.ldr(21, 1, 16)  # argv[2] = out_path
    asm.str(20, 19, CTX_IN_PATH)
    asm.str(21, 19, CTX_OUT_PATH)

    # Open, fstat64, and read input into private anonymous memory (min_size = 128)
    asm.mov(0, 20)
    asm.movz(1, 128)
    asm.bl("_read_input_private")
    # x0 = raw_in (private copy), x1 = fsize, x2 = in_dev, x3 = in_ino
    asm.str(0, 19, CTX_RAW_IN)
    asm.str(1, 19, CTX_FSIZE)
    asm.str(2, 19, CTX_IN_DEV)
    asm.str(3, 19, CTX_IN_INO)
    asm.mov(22, 0)  # x22 = raw_in
    asm.mov(23, 1)  # x23 = fsize

    # Fast-path same-path check; authoritative fd (st_dev, st_ino) check happens in _write_file before ftruncate
    asm.mov(0, 20)
    asm.mov(1, 21)
    asm.bl("_check_not_same_path")

    # ---------------- Validate Header (exit 3 on failure) ----------------
    asm.ldr(0, 22, 0)
    asm.mov_imm64(1, MORD_MAGIC)
    asm.cmp(0, 1)
    asm.b_cond("eq", "_hdr_magic_ok")
    emit_exit(asm, 3)
    asm.label("_hdr_magic_ok")

    asm.ldr_w(0, 22, 8)
    asm.cmp_imm(0, MORD_VERSION)
    asm.b_cond("eq", "_hdr_ver_ok")
    emit_exit(asm, 3)
    asm.label("_hdr_ver_ok")

    # Load G, H, n_tau, n_shock, n_fuels and range-check
    asm.ldr_w(24, 22, 12)  # G
    asm.ldr_w(25, 22, 16)  # H
    asm.ldr_w(26, 22, 20)  # n_tau
    asm.ldr_w(27, 22, 24)  # n_shock
    asm.ldr_w(28, 22, 28)  # n_fuels

    for reg, hi_val, tag in [
        (24, MAX_G, "G"),
        (25, MAX_H, "H"),
        (26, MAX_TAU, "tau"),
        (27, MAX_SHOCK, "shock"),
        (28, MAX_FUELS, "fuels"),
    ]:
        asm.cbnz(reg, f"_nz_{tag}")
        emit_exit(asm, 3)
        asm.label(f"_nz_{tag}")
        asm.mov_imm64(9, hi_val)
        asm.cmp(reg, 9)
        asm.b_cond("ls", f"_le_{tag}")
        emit_exit(asm, 3)
        asm.label(f"_le_{tag}")

    asm.str(24, 19, CTX_G)
    asm.str(25, 19, CTX_H)
    asm.str(26, 19, CTX_N_TAU)
    asm.str(27, 19, CTX_N_SHOCK)
    asm.str(28, 19, CTX_N_FUELS)
    asm.mul(9, 26, 27)
    asm.str(9, 19, CTX_N_SCEN)

    # Validate header f64 params: voll > 0, dk > 0, 0 <= firm_share <= 1, base_fp[0..5] >= 0
    asm.mov_imm64(15, 0x7FF0000000000000)
    asm.ldr(10, 22, 32)  # voll
    emit_check_single_f64(asm, 10, 11, 15, 3, "gt0", "voll")
    asm.str(10, 19, CTX_VOLL)

    asm.ldr(10, 22, 40)  # withhold_mw (dk)
    emit_check_single_f64(asm, 10, 11, 15, 3, "gt0", "dk")
    asm.str(10, 19, CTX_DK)
    asm.ldr_d_lit(1, "_c_one")
    asm.fmov_d_x(2, 10)
    asm.fdiv_d(1, 1, 2)
    asm.str_d(1, 19, CTX_INV_DK)

    asm.ldr(10, 22, 48)  # firm_share
    emit_check_single_f64(asm, 10, 11, 15, 3, "01", "fshare")
    asm.str(10, 19, CTX_FSHARE)

    # inv_h = 1.0 / H
    asm.ldr_d_lit(1, "_c_one")
    asm.ucvtf_d_x(2, 25)
    asm.fdiv_d(1, 1, 2)
    asm.str_d(1, 19, CTX_INV_H)

    # Check base_fuel_prices[0..5] at raw_in + 64
    asm.add_imm(9, 22, 64)
    asm.str(9, 19, CTX_BASE_FP)
    for f_i in range(MAX_FUELS):
        asm.ldr(10, 9, f_i * 8)
        emit_check_single_f64(asm, 10, 11, 15, 3, "ge0", f"bfp{f_i}")

    # Exact overflow-safe expected input byte length check (G<=1e5, H<=1e6, n_tau/n_shock<=256 -> max < 20 MB!)
    # expected = 128 + 32*G + ((G+1)&~1)*4 + 16*H + 8*n_tau + 16*n_shock
    asm.add_imm(9, 24, 1)
    asm.lsr_imm(9, 9, 1)
    asm.lsl_imm(9, 9, 3)  # x9 = fid_bytes = ((G+1)//2)*8
    asm.lsl_imm(10, 24, 5)  # 32*G
    asm.add(10, 10, 9)  # 32*G + fid_bytes
    asm.add_imm(10, 10, 128)
    asm.lsl_imm(11, 25, 4)  # 16*H
    asm.add(10, 10, 11)
    asm.lsl_imm(11, 26, 3)  # 8*n_tau
    asm.add(10, 10, 11)
    asm.lsl_imm(11, 27, 4)  # 16*n_shock
    asm.add(10, 10, 11)
    asm.cmp(23, 10)
    asm.b_cond("eq", "_hdr_sz_ok")
    emit_exit(asm, 3)
    asm.label("_hdr_sz_ok")

    # Compute bsearch_steps = bit_length(G - 1)
    asm.sub_imm(10, 24, 1)
    asm.movz(11, 0)
    asm.label("_bsteps_loop")
    asm.cbz(10, "_bsteps_done")
    asm.lsr_imm(10, 10, 1)
    asm.add_imm(11, 11, 1)
    asm.b("_bsteps_loop")
    asm.label("_bsteps_done")
    asm.str(11, 19, CTX_BSTEPS)

    # Set input payload pointers
    asm.add_imm(10, 22, 128)  # x10 = running ptr
    asm.lsl_imm(11, 24, 3)  # 8 * G
    asm.str(10, 19, CTX_CAP)
    asm.add(10, 10, 11)
    asm.str(10, 19, CTX_HR)
    asm.add(10, 10, 11)
    asm.str(10, 19, CTX_VOM)
    asm.add(10, 10, 11)
    asm.str(10, 19, CTX_CO2)
    asm.add(10, 10, 11)
    asm.str(10, 19, CTX_FID)
    asm.add(10, 10, 9)  # + fid_bytes
    asm.lsl_imm(12, 25, 3)  # 8 * H
    asm.str(10, 19, CTX_DEM)
    asm.add(10, 10, 12)
    asm.str(10, 19, CTX_VRE)
    asm.add(10, 10, 12)
    asm.str(10, 19, CTX_TAU)
    asm.lsl_imm(13, 26, 3)  # 8 * n_tau
    asm.add(10, 10, 13)
    asm.str(10, 19, CTX_GAS_MULT)
    asm.lsl_imm(14, 27, 3)  # 8 * n_shock
    asm.add(10, 10, 14)
    asm.str(10, 19, CTX_VRE_MULT)

    # ---------------- Validate ALL Payload Arrays (exit 7 on NaN/+Inf/-Inf/domain) ----------------
    asm.ldr(0, 19, CTX_CAP)
    asm.mov(1, 24)
    asm.movz(2, 1)  # cap > 0
    asm.bl("_validate_f64_array")

    for ctx_off in (CTX_HR, CTX_VOM, CTX_CO2):
        asm.ldr(0, 19, ctx_off)
        asm.mov(1, 24)
        asm.movz(2, 0)  # >= 0
        asm.bl("_validate_f64_array")

    # Validate fuel_id[0..G-1] < n_fuels
    asm.ldr(9, 19, CTX_FID)
    asm.mov(10, 24)
    asm.label("_val_fid_loop")
    asm.cbz(10, "_val_fid_done")
    asm.ldr_w_post(11, 9, 4)
    asm.cmp(11, 28)
    asm.b_cond("lo", "_val_fid_ok")
    emit_exit(asm, 7)
    asm.label("_val_fid_ok")
    asm.sub_imm(10, 10, 1)
    asm.b("_val_fid_loop")
    asm.label("_val_fid_done")

    # Validate demand_mw (returns sum in d0 = total_gross_demand!)
    asm.ldr(0, 19, CTX_DEM)
    asm.mov(1, 25)
    asm.movz(2, 0)
    asm.bl("_validate_f64_array")
    asm.str_d(0, 19, CTX_TOT_DEM)

    asm.ldr(0, 19, CTX_VRE)
    asm.mov(1, 25)
    asm.movz(2, 0)
    asm.bl("_validate_f64_array")

    asm.ldr(0, 19, CTX_TAU)
    asm.mov(1, 26)
    asm.movz(2, 0)
    asm.bl("_validate_f64_array")

    asm.ldr(0, 19, CTX_GAS_MULT)
    asm.mov(1, 27)
    asm.movz(2, 0)
    asm.bl("_validate_f64_array")

    asm.ldr(0, 19, CTX_VRE_MULT)
    asm.mov(1, 27)
    asm.movz(2, 0)
    asm.bl("_validate_f64_array")

    # ---------------- Allocate Scratchpad & Output Buffers via mmap ----------------
    # g_blk = ((G + 3) & ~1) * 8  (16-byte aligned!)
    asm.add_imm(9, 24, 3)
    asm.lsr_imm(9, 9, 1)
    asm.lsl_imm(9, 9, 4)  # x9 = g_blk (multiple of 16, >= (G+2)*8)
    # h_blk = ((H + 3) & ~1) * 8
    asm.add_imm(10, 25, 3)
    asm.lsr_imm(10, 10, 1)
    asm.lsl_imm(10, 10, 4)  # x10 = h_blk
    # rec_blk = (G + 1) * 64
    asm.add_imm(11, 24, 1)
    asm.lsl_imm(11, 11, 6)  # x11 = rec_blk
    # idx_blk = ((G + 4) & ~3) * 4
    asm.add_imm(12, 24, 4)
    asm.lsr_imm(12, 12, 2)
    asm.lsl_imm(12, 12, 4)  # x12 = idx_blk

    # total_scratch = 8*g_blk + rec_blk + 3*h_blk + 2*idx_blk + 4096
    asm.lsl_imm(13, 9, 3)  # 8 * g_blk
    asm.add(13, 13, 11)  # + rec_blk
    asm.add(13, 13, 10)
    asm.add(13, 13, 10)
    asm.add(13, 13, 10)  # + 3 * h_blk
    asm.lsl_imm(14, 12, 1)
    asm.add(13, 13, 14)  # + 2 * idx_blk
    asm.movz(14, 4096)
    asm.add(13, 13, 14)

    # Save sizes across mmap_anon (clobbers x0-x5, x16) -> keep in x20..x23
    asm.mov(20, 9)  # g_blk
    asm.mov(21, 10)  # h_blk
    asm.mov(22, 11)  # rec_blk
    asm.mov(23, 12)  # idx_blk

    emit_mmap_anon(asm, 13, 14, err_code=6)
    asm.str(14, 19, CTX_SCRATCH)

    # Partition scratchpad (x14 = running ptr, all 16-byte aligned)
    for ctx_off in (CTX_MC0, CTX_MC, CTX_S_CAP, CTX_S_MC, CTX_S_CO2, CTX_S_KC, CTX_S_KE, CTX_CUM_K):
        asm.str(14, 19, ctx_off)
        asm.add(14, 14, 20)
    asm.str(14, 19, CTX_UNIT_REC)
    asm.add(14, 14, 22)
    for ctx_off in (CTX_Q_NET, CTX_Q_PLUS, CTX_VRE_SRV):
        asm.str(14, 19, ctx_off)
        asm.add(14, 14, 21)
    asm.str(14, 19, CTX_IDX)
    asm.add(14, 14, 23)
    asm.str(14, 19, CTX_TMP)

    # Output buffer: 64 + 136 * n_scen + 16 * H + 24 * G
    asm.ldr(9, 19, CTX_N_SCEN)
    asm.movz(11, SCEN_STRIDE_BYTES)
    asm.mul(10, 9, 11)  # 136 * n_scen
    asm.add_imm(10, 10, 64)
    asm.lsl_imm(11, 25, 4)  # 16 * H
    asm.add(10, 10, 11)
    asm.lsl_imm(11, 24, 3)  # 8 * G
    asm.add(10, 10, 11)
    asm.add(10, 10, 11)
    asm.add(10, 10, 11)  # + 24 * G
    asm.str(10, 19, CTX_OUT_BYTES)

    emit_mmap_anon(asm, 10, 14, err_code=6)
    asm.str(14, 19, CTX_OUT_BUF)
    asm.add_imm(14, 14, 64)
    asm.str(14, 19, CTX_OUT_SCEN)
    asm.ldr(9, 19, CTX_N_SCEN)
    asm.movz(11, SCEN_STRIDE_BYTES)
    asm.mul(9, 9, 11)  # 136 * n_scen
    asm.add(14, 14, 9)
    asm.str(14, 19, CTX_OUT_H_PRICE)
    asm.lsl_imm(11, 25, 3)  # 8 * H
    asm.add(14, 14, 11)
    asm.str(14, 19, CTX_OUT_H_LERNER)
    asm.add(14, 14, 11)
    asm.str(14, 19, CTX_OUT_S_CUM)
    asm.lsl_imm(12, 24, 3)  # 8 * G
    asm.add(14, 14, 12)
    asm.str(14, 19, CTX_OUT_S_MC)
    asm.add(14, 14, 12)
    asm.str(14, 19, CTX_OUT_S_FID)

    # ==================== TIMED COMPUTE CORE START ====================
    asm.isb()
    asm.mrs_cntvct(0)
    asm.str(0, 19, CTX_T0)

    # Outer loop: shock b = 0 .. n_shock - 1 (x20 = b, x21 = n_shock)
    asm.movz(20, 0)
    asm.ldr(21, 19, CTX_N_SHOCK)
    asm.label("_shock_loop")
    asm.cmp(20, 21)
    asm.b_cond("hs", "_compute_done")

    # 1. Build cur_fp[0..5] = base_fp[0..5], with cur_fp[FUEL_GAS] *= gas_mult[b]
    asm.ldr(9, 19, CTX_BASE_FP)
    for f_i in range(MAX_FUELS):
        asm.ldr_d(0, 9, f_i * 8)
        asm.str_d(0, 19, CTX_CUR_FP + f_i * 8)
    asm.ldr(9, 19, CTX_GAS_MULT)
    asm.ldr_d_reg_lsl3(1, 9, 20)  # d1 = gas_mult[b]
    asm.ldr_d(0, 19, CTX_CUR_FP + FUEL_GAS * 8)
    asm.fmul_d(0, 0, 1)
    asm.str_d(0, 19, CTX_CUR_FP + FUEL_GAS * 8)

    # 2. Vectorized NEON .2d mc0[i] = hr[i] * cur_fp[fid[i]] + vom[i]
    asm.ldr(9, 19, CTX_HR)
    asm.ldr(10, 19, CTX_VOM)
    asm.ldr(11, 19, CTX_FID)
    asm.ldr(12, 19, CTX_MC0)
    asm.add_imm(13, 19, CTX_CUR_FP)
    asm.movz(14, 0)  # i = 0
    # x24 = G
    asm.label("_mc0_loop2")
    asm.add_imm(15, 14, 1)
    asm.cmp(15, 24)
    asm.b_cond("hs", "_mc0_tail")
    asm.ldr_q(0, 9, 0)  # v0 = hr[i..i+1]
    asm.ldr_q(1, 10, 0)  # v1 = vom[i..i+1]
    asm.ldr_w(0, 11, 0)
    asm.ldr_w(1, 11, 4)
    asm.ldr_d_reg_lsl3(2, 13, 0)
    asm.lsl_imm(1, 1, 3)
    asm.add(1, 13, 1)
    asm.ldr(1, 1, 0)
    asm.ins_d_from_x(2, 1, 1)  # v2 = [fp[fid[i]], fp[fid[i+1]]]
    asm.fmla_2d(1, 0, 2)  # v1 = vom + hr * fp
    asm.str_q(1, 12, 0)
    asm.add_imm(9, 9, 16)
    asm.add_imm(10, 10, 16)
    asm.add_imm(11, 11, 8)
    asm.add_imm(12, 12, 16)
    asm.add_imm(14, 14, 2)
    asm.b("_mc0_loop2")

    asm.label("_mc0_tail")
    asm.cmp(14, 24)
    asm.b_cond("hs", "_mc0_done")
    asm.ldr_d(0, 9, 0)
    asm.ldr_d(1, 10, 0)
    asm.ldr_w(0, 11, 0)
    asm.ldr_d_reg_lsl3(2, 13, 0)
    asm.fmadd_d(1, 0, 2, 1)
    asm.str_d(1, 12, 0)
    asm.label("_mc0_done")

    # 3. Vectorized NEON .2d 8,760h net-demand & VRE-served preparation (+ total_vre_srv reduction)
    asm.ldr(9, 19, CTX_VRE_MULT)
    asm.ldr_d_reg_lsl3(4, 9, 20)
    asm.dup_2d_elem0(4, 4)  # v4 = vre_mult[b]
    asm.ldr_d(5, 19, CTX_DK)
    asm.dup_2d_elem0(5, 5)  # v5 = dk
    asm.movi_v16b(6, 0)     # v6 = 0.0
    asm.movi_v16b(16, 0)    # v16 = total_vre_srv accumulator (2d)

    asm.ldr(9, 19, CTX_DEM)
    asm.ldr(10, 19, CTX_VRE)
    asm.ldr(11, 19, CTX_Q_NET)
    asm.ldr(12, 19, CTX_Q_PLUS)
    asm.ldr(13, 19, CTX_VRE_SRV)
    asm.movz(14, 0)  # t = 0
    # x25 = H
    asm.label("_qprep_loop2")
    asm.add_imm(15, 14, 1)
    asm.cmp(15, 25)
    asm.b_cond("hs", "_qprep_tail")
    asm.ldr_q(0, 9, 0)  # v0 = dem[t..t+1]
    asm.ldr_q(1, 10, 0)  # v1 = vre[t..t+1]
    asm.fmul_2d(2, 4, 1)  # v2 = vs = vm * vre
    asm.fsub_2d(3, 0, 2)  # v3 = dem - vs
    asm.fmax_2d(3, 6, 3)  # v3 = q_net = max(0, dem - vs)
    asm.fadd_2d(7, 3, 5)  # v7 = q_plus = q_net + dk
    asm.fmin_2d(2, 0, 2)  # v2 = vre_srv = min(dem, vs)
    asm.fadd_2d(16, 16, 2)  # v16 += vre_srv
    asm.str_q(3, 11, 0)
    asm.str_q(7, 12, 0)
    asm.str_q(2, 13, 0)
    asm.add_imm(9, 9, 16)
    asm.add_imm(10, 10, 16)
    asm.add_imm(11, 11, 16)
    asm.add_imm(12, 12, 16)
    asm.add_imm(13, 13, 16)
    asm.add_imm(14, 14, 2)
    asm.b("_qprep_loop2")

    asm.label("_qprep_tail")
    asm.faddp_d(16, 16)  # d16 = horizontal sum of even pairs
    asm.cmp(14, 25)
    asm.b_cond("hs", "_qprep_done")
    asm.ldr_d(0, 9, 0)
    asm.ldr_d(1, 10, 0)
    asm.fmul_d(2, 4, 1)
    asm.fsub_d(3, 0, 2)
    asm.fmax_d(3, 6, 3)
    asm.fadd_d(7, 3, 5)
    asm.fmin_d(2, 0, 2)
    asm.fadd_d(16, 16, 2)
    asm.str_d(3, 11, 0)
    asm.str_d(7, 12, 0)
    asm.str_d(2, 13, 0)
    asm.label("_qprep_done")
    asm.str_d(16, 19, CTX_TOT_VRE_SRV)

    # Inner loop: carbon price a = 0 .. n_tau - 1 (x22 = a, x23 = n_tau)
    asm.movz(22, 0)
    asm.ldr(23, 19, CTX_N_TAU)
    asm.label("_tau_loop")
    asm.cmp(22, 23)
    asm.b_cond("hs", "_shock_next")

    # 4. Vectorized NEON .2d (2x unrolled = 4 units/iter): mc[i] = mc0[i] + tau * co2[i]
    asm.ldr(9, 19, CTX_TAU)
    asm.ldr_d_reg_lsl3(4, 9, 22)
    asm.dup_2d_elem0(4, 4)  # v4 = tau (2d)
    asm.ldr(9, 19, CTX_MC0)
    asm.ldr(10, 19, CTX_CO2)
    asm.ldr(11, 19, CTX_MC)
    asm.movz(14, 0)

    asm.label("_mc_loop4")
    asm.add_imm(15, 14, 3)
    asm.cmp(15, 24)
    asm.b_cond("hs", "_mc_loop2")
    asm.ldr_q(0, 9, 0)
    asm.ldr_q(1, 10, 0)
    asm.ldr_q(2, 9, 16)
    asm.ldr_q(3, 10, 16)
    asm.fmla_2d(0, 4, 1)
    asm.fmla_2d(2, 4, 3)
    asm.str_q(0, 11, 0)
    asm.str_q(2, 11, 16)
    asm.add_imm(9, 9, 32)
    asm.add_imm(10, 10, 32)
    asm.add_imm(11, 11, 32)
    asm.add_imm(14, 14, 4)
    asm.b("_mc_loop4")

    asm.label("_mc_loop2")
    asm.add_imm(15, 14, 1)
    asm.cmp(15, 24)
    asm.b_cond("hs", "_mc_tail")
    asm.ldr_q(0, 9, 0)
    asm.ldr_q(1, 10, 0)
    asm.fmla_2d(0, 4, 1)
    asm.str_q(0, 11, 0)
    asm.add_imm(9, 9, 16)
    asm.add_imm(10, 10, 16)
    asm.add_imm(11, 11, 16)
    asm.add_imm(14, 14, 2)
    asm.b("_mc_loop2")

    asm.label("_mc_tail")
    asm.cmp(14, 24)
    asm.b_cond("hs", "_mc_done")
    asm.ldr_d(0, 9, 0)
    asm.ldr_d(1, 10, 0)
    asm.fmadd_d(0, 4, 1, 0)
    asm.str_d(0, 11, 0)
    asm.label("_mc_done")

    # 5. Deterministic stable InsertionSort(16) + Bottom-Up MergeSort
    asm.ldr(0, 19, CTX_IDX)
    asm.ldr(1, 19, CTX_TMP)
    asm.ldr(2, 19, CTX_MC)
    asm.mov(3, 24)
    asm.bl("_stable_sort_indices")

    # 6. Gather sorted SoA (s_cap, s_mc, s_co2) & NEON .2d products (s_kc = K*MC, s_ke = K*CO2)
    asm.ldr(0, 19, CTX_IDX)
    asm.ldr(1, 19, CTX_CAP)
    asm.ldr(2, 19, CTX_MC)
    asm.ldr(3, 19, CTX_CO2)
    asm.ldr(4, 19, CTX_S_CAP)
    asm.ldr(5, 19, CTX_S_MC)
    asm.ldr(6, 19, CTX_S_CO2)
    asm.movz(9, 0)
    asm.label("_gather_loop")
    asm.cmp(9, 24)
    asm.b_cond("hs", "_gather_done")
    asm.ldr_w_reg_lsl2(10, 0, 9)  # u = idx[i]
    asm.ldr_d_reg_lsl3(0, 1, 10)
    asm.ldr_d_reg_lsl3(1, 2, 10)
    asm.ldr_d_reg_lsl3(2, 3, 10)
    asm.str_d_reg_lsl3(0, 4, 9)
    asm.str_d_reg_lsl3(1, 5, 9)
    asm.str_d_reg_lsl3(2, 6, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_gather_loop")
    asm.label("_gather_done")

    # Vectorized NEON .2d products: s_kc = s_cap * s_mc, s_ke = s_cap * s_co2
    asm.ldr(4, 19, CTX_S_CAP)
    asm.ldr(5, 19, CTX_S_MC)
    asm.ldr(6, 19, CTX_S_CO2)
    asm.ldr(7, 19, CTX_S_KC)
    asm.ldr(8, 19, CTX_S_KE)
    asm.movz(9, 0)
    asm.label("_prod_loop2")
    asm.add_imm(10, 9, 1)
    asm.cmp(10, 24)
    asm.b_cond("hs", "_prod_tail")
    asm.ldr_q(0, 4, 0)
    asm.ldr_q(1, 5, 0)
    asm.ldr_q(2, 6, 0)
    asm.fmul_2d(3, 0, 1)
    asm.fmul_2d(4, 0, 2)
    asm.str_q(3, 7, 0)
    asm.str_q(4, 8, 0)
    asm.add_imm(4, 4, 16)
    asm.add_imm(5, 5, 16)
    asm.add_imm(6, 6, 16)
    asm.add_imm(7, 7, 16)
    asm.add_imm(8, 8, 16)
    asm.add_imm(9, 9, 2)
    asm.b("_prod_loop2")

    asm.label("_prod_tail")
    asm.cmp(9, 24)
    asm.b_cond("hs", "_prod_done")
    asm.ldr_d(0, 4, 0)
    asm.ldr_d(1, 5, 0)
    asm.ldr_d(2, 6, 0)
    asm.fmul_d(3, 0, 1)
    asm.fmul_d(4, 0, 2)
    asm.str_d(3, 7, 0)
    asm.str_d(4, 8, 0)
    asm.label("_prod_done")

    # 7. Build prefix sums & pack 64-byte cache-line unit_rec[0..G] + cum_k[0..G]
    asm.ldr(0, 19, CTX_CUM_K)
    asm.ldr(1, 19, CTX_UNIT_REC)
    asm.ldr(2, 19, CTX_S_CAP)
    asm.ldr(3, 19, CTX_S_MC)
    asm.ldr(4, 19, CTX_S_CO2)
    asm.ldr(5, 19, CTX_S_KC)
    asm.ldr(6, 19, CTX_S_KE)
    asm.ldr(7, 19, CTX_IDX)
    asm.ldr(8, 19, CTX_FID)

    asm.movz(9, 0)
    asm.fmov_d_x(0, 9)  # rk = 0.0
    asm.fmov_d_x(1, 9)  # rc = 0.0
    asm.fmov_d_x(2, 9)  # re = 0.0
    asm.fmov_d_x(3, 9)  # rcoal = 0.0
    asm.fmov_d_x(4, 9)  # rgas = 0.0
    asm.str_d(0, 0, 0)  # cum_k[0] = 0.0

    asm.movz(10, 0)  # i = 0
    asm.label("_psum_loop")
    asm.cmp(10, 24)
    asm.b_cond("hs", "_psum_end")

    asm.ldr_d_reg_lsl3(5, 2, 10)  # k_u = s_cap[i]
    asm.ldr_d_reg_lsl3(6, 3, 10)  # m_u = s_mc[i]
    asm.ldr_d_reg_lsl3(7, 4, 10)  # e_u = s_co2[i]
    asm.ldr_w_reg_lsl2(11, 7, 10)  # u = idx[i]
    asm.ldr_w_reg_lsl2(12, 8, 11)  # fu = fid[u]

    # Store unit_rec[i] (prefix values BEFORE unit i + unit i's own mc, co2, fid)
    asm.str_d(0, 1, REC_CUM_K)
    asm.str_d(6, 1, REC_S_MC)
    asm.str_d(1, 1, REC_CUM_C)
    asm.str_d(2, 1, REC_CUM_E)
    asm.str_d(7, 1, REC_S_CO2)
    asm.str_d(3, 1, REC_CUM_COAL)
    asm.str_d(4, 1, REC_CUM_GAS)
    asm.str(12, 1, REC_FID)

    # Update running prefix sums
    asm.fadd_d(0, 0, 5)  # rk += k_u
    asm.ldr_d_reg_lsl3(6, 5, 10)  # s_kc[i]
    asm.fadd_d(1, 1, 6)  # rc += s_kc[i]
    asm.ldr_d_reg_lsl3(7, 6, 10)  # s_ke[i]
    asm.fadd_d(2, 2, 7)  # re += s_ke[i]

    asm.cmp_imm(12, FUEL_COAL)
    asm.b_cond("ne", "_psum_not_coal")
    asm.fadd_d(3, 3, 5)
    asm.label("_psum_not_coal")

    asm.cmp_imm(12, FUEL_GAS)
    asm.b_cond("ne", "_psum_not_gas")
    asm.fadd_d(4, 4, 5)
    asm.label("_psum_not_gas")

    asm.add_imm(10, 10, 1)
    asm.str_d_reg_lsl3(0, 0, 10)  # cum_k[i + 1] = rk
    asm.add_imm(1, 1, 64)  # unit_rec ptr += 64
    asm.b("_psum_loop")

    asm.label("_psum_end")
    # Store total fleet sums in unit_rec[G]
    asm.str_d(0, 1, REC_CUM_K)
    asm.str_d(1, 1, REC_CUM_C)
    asm.str_d(2, 1, REC_CUM_E)
    asm.str_d(3, 1, REC_CUM_COAL)
    asm.str_d(4, 1, REC_CUM_GAS)

    # Reject intermediate stack overflow (NaN / +/-Inf in s_max, cum_c[G], cum_e[G], or s_mc[G-1])
    asm.mov_imm64(15, 0x7FF0000000000000)
    for dreg, tag in ((0, "rk"), (1, "rc"), (2, "re")):
        asm.fmov_x_d(11, dreg)
        asm.and_reg(12, 11, 15)
        asm.cmp(12, 15)
        asm.b_cond("ne", f"_psum_fin_{tag}")
        emit_exit(asm, 7)
        asm.label(f"_psum_fin_{tag}")
    asm.ldr(10, 19, CTX_S_MC)
    asm.sub_imm(11, 24, 1)
    asm.ldr_reg_lsl3(11, 10, 11)  # raw bits of s_mc[G-1]
    asm.and_reg(12, 11, 15)
    asm.cmp(12, 15)
    asm.b_cond("ne", "_psum_fin_smc")
    emit_exit(asm, 7)
    asm.label("_psum_fin_smc")

    # Compute save_base = (a == 0 && b == 0) and cur_scen_dst = out_scen + (a*n_shock + b)*136
    asm.orr_reg(9, 20, 22)
    asm.cmp_imm(9, 0)
    asm.cset(10, "eq")
    asm.str(10, 19, CTX_SAVE_BASE)

    asm.mul(11, 22, 21)  # a * n_shock
    asm.add(11, 11, 20)  # + b
    asm.movz(12, SCEN_STRIDE_BYTES)
    asm.mul(11, 11, 12)  # * 136 bytes
    asm.ldr(12, 19, CTX_OUT_SCEN)
    asm.add(12, 12, 11)
    asm.str(12, 19, CTX_CUR_DST)

    # 8. Clear all H=8,760 hours via lockstep 2-wide NEON .2d kernel
    asm.bl("_clear_scenario")

    # If baseline (a == 0 && b == 0), save sorted merit-order stack arrays
    asm.ldr(10, 19, CTX_SAVE_BASE)
    asm.cbz(10, "_tau_next")
    asm.ldr(0, 19, CTX_CUM_K)
    asm.add_imm(0, 0, 8)  # cum_k + 1
    asm.ldr(1, 19, CTX_S_MC)
    asm.ldr(2, 19, CTX_IDX)
    asm.ldr(3, 19, CTX_FID)
    asm.ldr(4, 19, CTX_OUT_S_CUM)
    asm.ldr(5, 19, CTX_OUT_S_MC)
    asm.ldr(6, 19, CTX_OUT_S_FID)
    asm.movz(9, 0)
    asm.label("_save_stack_loop")
    asm.cmp(9, 24)
    asm.b_cond("hs", "_tau_next")
    asm.ldr_d_reg_lsl3(0, 0, 9)
    asm.ldr_d_reg_lsl3(1, 1, 9)
    asm.ldr_w_reg_lsl2(11, 2, 9)
    asm.ldr_w_reg_lsl2(12, 3, 11)
    asm.ucvtf_d_x(2, 12)
    asm.str_d_reg_lsl3(0, 4, 9)
    asm.str_d_reg_lsl3(1, 5, 9)
    asm.str_d_reg_lsl3(2, 6, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_save_stack_loop")

    asm.label("_tau_next")
    asm.add_imm(22, 22, 1)
    asm.b("_tau_loop")

    asm.label("_shock_next")
    asm.add_imm(20, 20, 1)
    asm.b("_shock_loop")

    # ==================== TIMED COMPUTE CORE END ====================
    asm.label("_compute_done")
    asm.isb()
    asm.mrs_cntvct(0)
    asm.str(0, 19, CTX_T1)

    # Read live CNTFRQ_EL0 and compute overflow-safe exact integer nanoseconds
    asm.ldr(9, 19, CTX_T0)
    asm.sub(20, 0, 9)  # x20 = ticks = t1 - t0
    asm.mrs_cntfrq(21)  # x21 = freq
    asm.mov_imm64(10, 1_000_000_000)
    asm.udiv(11, 20, 21)  # q = ticks / freq
    asm.msub(12, 11, 21, 20)  # r = ticks - q * freq
    asm.mul(13, 11, 10)  # q * 1e9
    asm.mul(14, 12, 10)  # r * 1e9 (never overflows since r < freq)
    asm.udiv(14, 14, 21)  # (r * 1e9) / freq
    asm.add(22, 13, 14)  # x22 = compute_ns

    # Post-compute output finiteness guard: reject NaN or +/-Inf across all output f64 values (exit 7)
    asm.ldr(0, 19, CTX_OUT_SCEN)
    asm.ldr(1, 19, CTX_N_SCEN)
    asm.movz(9, N_METRICS)
    asm.mul(1, 1, 9)  # n_scen * 17
    asm.lsl_imm(9, 25, 1)  # 2 * H
    asm.add(1, 1, 9)
    asm.add(1, 1, 24)
    asm.add(1, 1, 24)
    asm.add(1, 1, 24)  # + 3 * G
    asm.bl("_validate_f64_finite_only")

    # Populate MORDOUT1 64-byte output header
    asm.ldr(10, 19, CTX_OUT_BUF)
    asm.mov_imm64(11, MORDOUT_MAGIC)
    asm.str(11, 10, 0)
    asm.movz(11, MORD_VERSION)
    asm.str_w(11, 10, 8)
    asm.str_w(24, 10, 12)  # G
    asm.str_w(25, 10, 16)  # H
    asm.ldr(11, 19, CTX_N_TAU)
    asm.str_w(11, 10, 20)
    asm.ldr(11, 19, CTX_N_SHOCK)
    asm.str_w(11, 10, 24)
    asm.movz(11, 0)
    asm.str_w(11, 10, 28)
    asm.str(20, 10, 32)  # ticks
    asm.str(21, 10, 40)  # cntfrq
    asm.str(22, 10, 48)  # compute_ns
    asm.str(11, 10, 56)  # reserved2 = 0

    # TOCTOU-free write output file (open without O_TRUNC, fstat64 check, ftruncate, EINTR-safe write)
    asm.ldr(0, 19, CTX_OUT_PATH)
    asm.mov(1, 10)
    asm.ldr(2, 19, CTX_OUT_BYTES)
    asm.ldr(3, 19, CTX_IN_DEV)
    asm.ldr(4, 19, CTX_IN_INO)
    asm.bl("_write_file")

    # Print compact stdout receipt (zero printf!)
    emit_write_literal(asm, "_msg_hdr", b"MORD_ARM64_NEON ok ticks=")
    asm.mov(0, 20)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_msg_freq", b" freq=")
    asm.mov(0, 21)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_msg_ns", b" ns=")
    asm.mov(0, 22)
    asm.bl("_print_u64")
    emit_print_newline(asm, "_msg_nl")

    emit_exit(asm, 0)

    # ==================== SUBROUTINES ====================
    emit_read_input_private_subroutine(asm)
    emit_check_not_same_path_subroutine(asm)
    emit_write_file_subroutine(asm)
    emit_print_u64_subroutine(asm)
    emit_validate_f64_array_subroutine(asm)
    emit_validate_f64_finite_only_subroutine(asm)
    emit_stable_sort_subroutine(asm)
    emit_clear_scenario_subroutine(asm)

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, out_path, identifier="meritorder_arm64")


def main() -> None:
    out_path = REPO_ROOT / "dist" / "meritorder_arm64"
    info = build_meritorder_binary(out_path)
    print(
        f"Built {info['binary']} ({info['total_bytes']:,} B total, "
        f"{info['code_bytes']:,} B code = {info['instruction_count']:,} instrs, "
        f"{info['rodata_bytes']:,} B rodata, sha256={info['sha256'][:16]}...)"
    )


if __name__ == "__main__":
    main()
