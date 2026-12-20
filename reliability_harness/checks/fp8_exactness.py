"""Check 3: FP8 E4M3FN byte-exactness (Triton double rounding vs PTX cvt.rn.satfinite.e4m3x2.f32)."""

from __future__ import annotations

import math
import time
from typing import Any, Sequence

from reliability_harness.schema import CheckResult, CheckStatus

FP8_E4M3_MAX = 448.0
MIN_ABSMAX = 1e-12


def fp32_to_e4m3fn_byte(value: float) -> int:
    """Pure-Python IEEE-like round-to-nearest-even FP32 -> FP8 E4M3FN (byte) encoder.

    Follows NVIDIA/OCP FP8 E4M3FN format (1 sign bit, 4 exp bits, bias=7,
    3 mantissa bits, no infinities, max finite = 448.0, NaN = 0x7F/0xFF).
    """
    if math.isnan(value):
        return 0x7F
    sign = 1 if math.copysign(1.0, value) < 0 else 0
    ax = abs(float(value))
    if ax >= FP8_E4M3_MAX:
        return (sign << 7) | 0x7E  # saturating clamp to +/-448.0

    # Normal range starts at 2^(1 - 7) = 2^-6 = 0.015625
    if ax < 2.0**-6:
        # Subnormal: value = m * 2^-9, m in 0..8
        scaled = ax * (2.0**9)
        m = int(round(scaled))  # Python round() is round-half-to-even
        if m >= 8:
            # Rounds up to smallest normal (exp=1, mant=0)
            return (sign << 7) | (1 << 3)
        return (sign << 7) | m

    mant_f, exp_unbiased = math.frexp(ax)
    # frexp gives ax = mant_f * 2^exp_unbiased with mant_f in [0.5, 1.0)
    # Normalize to [1.0, 2.0): significand = mant_f * 2, e = exp_unbiased - 1
    sig = mant_f * 2.0
    exp_biased = (exp_unbiased - 1) + 7
    frac = (sig - 1.0) * 8.0  # 3 mantissa bits
    q_mant = int(round(frac))
    if q_mant >= 8:
        q_mant = 0
        exp_biased += 1
    if exp_biased > 15 or (exp_biased == 15 and q_mant == 7):
        return (sign << 7) | 0x7E
    return (sign << 7) | (exp_biased << 3) | q_mant


def compare_fp8_byte_arrays(
    ref_bytes: Sequence[int],
    cand_bytes: Sequence[int],
    *,
    ref_vals: Sequence[float] | None = None,
    cand_vals: Sequence[float] | None = None,
    ref_scales: Sequence[float] | None = None,
    cand_scales: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compare FP8 raw byte sequences and optional dequantized values/scales."""
    if len(ref_bytes) != len(cand_bytes):
        raise ValueError(
            f"Length mismatch: ref={len(ref_bytes)} vs cand={len(cand_bytes)}"
        )
    total = len(ref_bytes)
    if total == 0:
        return {
            "total_elements": 0,
            "exact_matches": 0,
            "mismatch_count": 0,
            "byte_match_rate": 1.0,
            "max_abs_diff": 0.0,
            "max_scale_err": 0.0,
        }

    exact = sum(1 for a, b in zip(ref_bytes, cand_bytes) if a == b)
    mismatch = total - exact
    max_abs_diff = 0.0
    if ref_vals is not None and cand_vals is not None:
        max_abs_diff = max(
            (abs(float(a) - float(b)) for a, b in zip(ref_vals, cand_vals)),
            default=0.0,
        )
    max_scale_err = 0.0
    if ref_scales is not None and cand_scales is not None:
        max_scale_err = max(
            (abs(float(a) - float(b)) for a, b in zip(ref_scales, cand_scales)),
            default=0.0,
        )
    return {
        "total_elements": total,
        "exact_matches": exact,
        "mismatch_count": mismatch,
        "byte_match_rate": exact / total,
        "max_abs_diff": max_abs_diff,
        "max_scale_err": max_scale_err,
    }


def verify_cpu_metrics_engine() -> dict[str, Any]:
    """Pure-Python/CPU test of FP8 E4M3FN byte encoder and comparison metrics."""
    samples = [0.0, 1.0, -1.0, 0.5, 448.0, 500.0, -600.0, 1.234375, 0.0078125]
    encoded = [fp32_to_e4m3fn_byte(v) for v in samples]
    # 448.0 and 500.0 both saturate to 0x7E (sign=0, exp=15, mant=6)
    sat_ok = encoded[4] == 0x7E and encoded[5] == 0x7E and encoded[6] == 0xFE

    exact_cmp = compare_fp8_byte_arrays(encoded, encoded)
    perturbed = list(encoded)
    perturbed[0] ^= 0x01
    diff_cmp = compare_fp8_byte_arrays(
        encoded,
        perturbed,
        ref_vals=samples,
        cand_vals=[samples[0] + 0.001953125] + samples[1:],
        ref_scales=[0.1, 0.2],
        cand_scales=[0.1, 0.2 + 1e-8],
    )
    empty_cmp = compare_fp8_byte_arrays([], [])

    ok = (
        sat_ok
        and exact_cmp["byte_match_rate"] == 1.0
        and diff_cmp["mismatch_count"] == 1
        and abs(diff_cmp["byte_match_rate"] - (len(samples) - 1) / len(samples)) < 1e-12
        and diff_cmp["max_abs_diff"] > 0.0
        and diff_cmp["max_scale_err"] > 0.0
        and empty_cmp["byte_match_rate"] == 1.0
    )
    return {
        "case": "cpu_metrics_engine",
        "cpu_metrics_engine_ok": ok,
        "saturation_ok": sat_ok,
        "sample_bytes_hex": [hex(b) for b in encoded],
    }


_KERNELS_CACHE: dict[str, Any] | None = None


def _get_triton_kernels() -> dict[str, Any]:
    """Lazily compile/build clean Triton kernels authored from scratch."""
    global _KERNELS_CACHE
    if _KERNELS_CACHE is not None:
        return _KERNELS_CACHE

    import triton
    import triton.language as tl

    @triton.jit
    def _ptx_cvt_f32_to_e4m3(x):
        packed = tl.inline_asm_elementwise(
            "{ .reg .b16 r16; cvt.rn.satfinite.e4m3x2.f32 r16, $1, $1; cvt.u32.u16 $0, r16; }",
            constraints="=r,f",
            args=[x],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        return packed.to(tl.uint8).to(tl.float8e4nv, bitcast=True)

    @triton.jit
    def _rmsnorm_fp8_kernel(
        x_ptr,
        w_ptr,
        q_ptr,
        s_ptr,
        stride_x,
        stride_q,
        K,
        eps,
        BLOCK_K: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        OFFSET_ONE: tl.constexpr,
        STATIC_SCALE: tl.constexpr,
        USE_PTX_CVT: tl.constexpr,
        FP8_MAX: tl.constexpr,
        MIN_AMAX: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        x_row = x_ptr + row * stride_x
        q_row = q_ptr + row * stride_q

        if SINGLE_TILE:
            cols = tl.arange(0, BLOCK_K)
            mask = cols < K
            x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            sum_sq = tl.sum(x * x, axis=0)
            inv_rms = tl.rsqrt(sum_sq / K + eps)
            w_eff = (1.0 + w) if OFFSET_ONE else w
            y = tl.where(mask, x * inv_rms * w_eff, 0.0)
            if STATIC_SCALE:
                scale = tl.maximum(tl.load(s_ptr).to(tl.float32), MIN_AMAX)
            else:
                amax = tl.maximum(tl.max(tl.abs(y), axis=0), MIN_AMAX)
                scale = amax * (1.0 / FP8_MAX)
                tl.store(s_ptr + row, scale)
            qf = tl.minimum(tl.maximum(tl.div_rn(y, scale), -FP8_MAX), FP8_MAX)
            q = _ptx_cvt_f32_to_e4m3(qf) if USE_PTX_CVT else qf.to(tl.float8e4nv)
            tl.store(q_row + cols, q, mask=mask)
        else:
            sum_sq = 0.0
            for k0 in range(0, K, BLOCK_K):
                cols = k0 + tl.arange(0, BLOCK_K)
                mask = cols < K
                x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
                sum_sq += tl.sum(x * x, axis=0)
            inv_rms = tl.rsqrt(sum_sq / K + eps)

            if STATIC_SCALE:
                scale = tl.maximum(tl.load(s_ptr).to(tl.float32), MIN_AMAX)
            else:
                amax = MIN_AMAX
                for k0 in range(0, K, BLOCK_K):
                    cols = k0 + tl.arange(0, BLOCK_K)
                    mask = cols < K
                    x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
                    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                    w_eff = (1.0 + w) if OFFSET_ONE else w
                    y = tl.where(mask, x * inv_rms * w_eff, 0.0)
                    amax = tl.maximum(amax, tl.max(tl.abs(y), axis=0))
                scale = amax * (1.0 / FP8_MAX)
                tl.store(s_ptr + row, scale)

            for k0 in range(0, K, BLOCK_K):
                cols = k0 + tl.arange(0, BLOCK_K)
                mask = cols < K
                x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
                w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                w_eff = (1.0 + w) if OFFSET_ONE else w
                y = x * inv_rms * w_eff
                qf = tl.minimum(tl.maximum(tl.div_rn(y, scale), -FP8_MAX), FP8_MAX)
                q = _ptx_cvt_f32_to_e4m3(qf) if USE_PTX_CVT else qf.to(tl.float8e4nv)
                tl.store(q_row + cols, q, mask=mask)

    @triton.jit
    def _silu_mul_fp8_kernel(
        g_ptr,
        u_ptr,
        q_ptr,
        s_ptr,
        stride_g,
        stride_u,
        stride_q,
        K,
        BLOCK_K: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        IS_PACKED: tl.constexpr,
        STATIC_SCALE: tl.constexpr,
        USE_PTX_CVT: tl.constexpr,
        FP8_MAX: tl.constexpr,
        MIN_AMAX: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        g_row = g_ptr + row * stride_g
        u_row = (g_row + K) if IS_PACKED else (u_ptr + row * stride_u)
        q_row = q_ptr + row * stride_q

        if SINGLE_TILE:
            cols = tl.arange(0, BLOCK_K)
            mask = cols < K
            g = tl.load(g_row + cols, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(u_row + cols, mask=mask, other=0.0).to(tl.float32)
            v = tl.where(mask, (g * tl.sigmoid(g)) * u, 0.0)
            if STATIC_SCALE:
                scale = tl.maximum(tl.load(s_ptr).to(tl.float32), MIN_AMAX)
            else:
                amax = tl.maximum(tl.max(tl.abs(v), axis=0), MIN_AMAX)
                scale = amax * (1.0 / FP8_MAX)
                tl.store(s_ptr + row, scale)
            qf = tl.minimum(tl.maximum(tl.div_rn(v, scale), -FP8_MAX), FP8_MAX)
            q = _ptx_cvt_f32_to_e4m3(qf) if USE_PTX_CVT else qf.to(tl.float8e4nv)
            tl.store(q_row + cols, q, mask=mask)
        else:
            if STATIC_SCALE:
                scale = tl.maximum(tl.load(s_ptr).to(tl.float32), MIN_AMAX)
            else:
                amax = MIN_AMAX
                for k0 in range(0, K, BLOCK_K):
                    cols = k0 + tl.arange(0, BLOCK_K)
                    mask = cols < K
                    g = tl.load(g_row + cols, mask=mask, other=0.0).to(tl.float32)
                    u = tl.load(u_row + cols, mask=mask, other=0.0).to(tl.float32)
                    v = tl.where(mask, (g * tl.sigmoid(g)) * u, 0.0)
                    amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
                scale = amax * (1.0 / FP8_MAX)
                tl.store(s_ptr + row, scale)

            for k0 in range(0, K, BLOCK_K):
                cols = k0 + tl.arange(0, BLOCK_K)
                mask = cols < K
                g = tl.load(g_row + cols, mask=mask, other=0.0).to(tl.float32)
                u = tl.load(u_row + cols, mask=mask, other=0.0).to(tl.float32)
                v = (g * tl.sigmoid(g)) * u
                qf = tl.minimum(tl.maximum(tl.div_rn(v, scale), -FP8_MAX), FP8_MAX)
                q = _ptx_cvt_f32_to_e4m3(qf) if USE_PTX_CVT else qf.to(tl.float8e4nv)
                tl.store(q_row + cols, q, mask=mask)

    _KERNELS_CACHE = {
        "rmsnorm": _rmsnorm_fp8_kernel,
        "silu_mul": _silu_mul_fp8_kernel,
    }
    return _KERNELS_CACHE


def fused_rmsnorm_fp8(
    x: Any,
    weight: Any,
    *,
    eps: float = 1e-6,
    scale: Any = None,
    out_q: Any = None,
    out_s: Any = None,
    offset_one: bool = False,
    use_ptx: bool = True,
) -> tuple[Any, Any]:
    """Fused RMSNorm + static/dynamic FP8 E4M3FN quantization."""
    import torch
    import triton

    orig_shape = tuple(x.shape)
    k = orig_shape[-1]
    x2 = x.reshape(-1, k)
    m = x2.shape[0]
    if out_q is None:
        out_q = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    is_static = scale is not None
    s_buf = (
        scale
        if is_static
        else (
            out_s
            if out_s is not None
            else torch.empty((m, 1), device=x.device, dtype=torch.float32)
        )
    )
    if m == 0:
        return out_q.view(orig_shape), s_buf

    block_k = min(triton.next_power_of_2(max(k, 128)), 4096)
    single_tile = k <= block_k
    num_warps = 4 if block_k <= 2048 else 8
    kernels = _get_triton_kernels()
    kernels["rmsnorm"][(m,)](
        x2,
        weight,
        out_q,
        s_buf,
        x2.stride(0),
        out_q.stride(0),
        k,
        eps,
        BLOCK_K=block_k,
        SINGLE_TILE=single_tile,
        OFFSET_ONE=offset_one,
        STATIC_SCALE=is_static,
        USE_PTX_CVT=use_ptx,
        FP8_MAX=FP8_E4M3_MAX,
        MIN_AMAX=MIN_ABSMAX,
        num_warps=num_warps,
    )
    return out_q.view(orig_shape), s_buf


def fused_silu_mul_fp8(
    gate: Any,
    up: Any = None,
    *,
    scale: Any = None,
    out_q: Any = None,
    out_s: Any = None,
    packed: bool = False,
    use_ptx: bool = True,
) -> tuple[Any, Any]:
    """Fused SwiGLU (SiLU(gate)*up) + static/dynamic FP8 E4M3FN quantization."""
    import torch
    import triton

    if packed:
        orig_shape = tuple(gate.shape)
        assert orig_shape[-1] % 2 == 0
        k = orig_shape[-1] // 2
        g2 = gate.reshape(-1, 2 * k)
        u2 = g2
        out_shape = (*orig_shape[:-1], k)
    else:
        if up is None:
            raise ValueError("up tensor required when packed=False")
        orig_shape = tuple(gate.shape)
        k = orig_shape[-1]
        g2 = gate.reshape(-1, k)
        u2 = up.reshape(-1, k)
        out_shape = orig_shape

    m = g2.shape[0]
    if out_q is None:
        out_q = torch.empty((m, k), device=gate.device, dtype=torch.float8_e4m3fn)
    is_static = scale is not None
    s_buf = (
        scale
        if is_static
        else (
            out_s
            if out_s is not None
            else torch.empty((m, 1), device=gate.device, dtype=torch.float32)
        )
    )
    if m == 0:
        return out_q.view(out_shape), s_buf

    block_k = min(triton.next_power_of_2(max(k, 128)), 4096)
    single_tile = k <= block_k
    num_warps = 4 if block_k <= 2048 else 8
    kernels = _get_triton_kernels()
    kernels["silu_mul"][(m,)](
        g2,
        u2,
        out_q,
        s_buf,
        g2.stride(0),
        u2.stride(0),
        out_q.stride(0),
        k,
        BLOCK_K=block_k,
        SINGLE_TILE=single_tile,
        IS_PACKED=packed,
        STATIC_SCALE=is_static,
        USE_PTX_CVT=use_ptx,
        FP8_MAX=FP8_E4M3_MAX,
        MIN_AMAX=MIN_ABSMAX,
        num_warps=num_warps,
    )
    return out_q.view(out_shape), s_buf


def _pytorch_ref_rmsnorm_fp8(
    x: Any,
    w: Any,
    *,
    eps: float = 1e-6,
    scale: Any = None,
    offset_one: bool = False,
) -> tuple[Any, Any]:
    import torch

    xf = x.float()
    wf = w.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * rstd * ((1.0 + wf) if offset_one else wf)
    if scale is None:
        amax = y.abs().amax(dim=-1, keepdim=True).clamp(min=MIN_ABSMAX)
        s = amax / FP8_E4M3_MAX
    else:
        s = scale.float().clamp(min=MIN_ABSMAX)
    q = (y / s).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q, s


def _pytorch_ref_silu_mul_fp8(
    gate: Any,
    up: Any = None,
    *,
    scale: Any = None,
    packed: bool = False,
) -> tuple[Any, Any]:
    import torch
    import torch.nn.functional as F

    if packed:
        k = gate.shape[-1] // 2
        g = gate[..., :k].float()
        u = gate[..., k:].float()
    else:
        g = gate.float()
        u = up.float()
    v = F.silu(g) * u
    if scale is None:
        amax = v.abs().amax(dim=-1, keepdim=True).clamp(min=MIN_ABSMAX)
        s = amax / FP8_E4M3_MAX
    else:
        s = scale.float().clamp(min=MIN_ABSMAX)
    q = (v / s).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q, s


def _compare_tensors(
    q_ref: Any, q_cand: Any, s_ref: Any, s_cand: Any
) -> dict[str, Any]:
    import torch

    ref_u8 = q_ref.view(torch.uint8)
    cand_u8 = q_cand.view(torch.uint8)
    total = int(ref_u8.numel())
    exact = int((ref_u8 == cand_u8).sum().item())
    max_abs = float((q_ref.float() - q_cand.float()).abs().max().item()) if total else 0.0
    max_scale_err = (
        float((s_ref.float() - s_cand.float()).abs().max().item())
        if s_ref.numel() and s_cand.numel()
        else 0.0
    )
    return {
        "total_elements": total,
        "exact_matches": exact,
        "mismatch_count": total - exact,
        "byte_match_rate": exact / total if total else 1.0,
        "max_abs_diff": max_abs,
        "max_scale_err": max_scale_err,
    }


def _run_gpu_exactness_suite() -> dict[str, Any]:
    import torch

    torch.manual_seed(42)
    m, k = 128, 3072  # non-power-of-two K=3072
    device = torch.device("cuda:0")

    x = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    w = torch.randn((k,), device=device, dtype=torch.bfloat16) * 0.1
    gate = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    up = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    packed_gu = torch.cat([gate, up], dim=-1).contiguous()
    static_scale = torch.tensor([0.05], device=device, dtype=torch.float32)

    cases: list[dict[str, Any]] = []

    # 1. RMSNorm dynamic (standard & offset 1+w)
    for offset_one in (False, True):
        q_ref, s_ref = _pytorch_ref_rmsnorm_fp8(x, w, offset_one=offset_one)
        q_def, s_def = fused_rmsnorm_fp8(x, w, offset_one=offset_one, use_ptx=False)
        q_ptx, s_ptx = fused_rmsnorm_fp8(x, w, offset_one=offset_one, use_ptx=True)
        torch.cuda.synchronize()
        cmp_def = _compare_tensors(q_ref, q_def, s_ref, s_def)
        cmp_ptx = _compare_tensors(q_ref, q_ptx, s_ref, s_ptx)
        cases.append(
            {
                "case": f"rmsnorm_dynamic_{'offset1p' if offset_one else 'std'}_K{k}",
                "triton_default": cmp_def,
                "ptx_cvt": cmp_ptx,
            }
        )

    # 2. RMSNorm static scale
    q_ref_s, s_ref_s = _pytorch_ref_rmsnorm_fp8(x, w, scale=static_scale, offset_one=True)
    q_def_s, s_def_s = fused_rmsnorm_fp8(
        x, w, scale=static_scale, offset_one=True, use_ptx=False
    )
    q_ptx_s, s_ptx_s = fused_rmsnorm_fp8(
        x, w, scale=static_scale, offset_one=True, use_ptx=True
    )
    torch.cuda.synchronize()
    cases.append(
        {
            "case": f"rmsnorm_static_offset1p_K{k}",
            "triton_default": _compare_tensors(q_ref_s, q_def_s, s_ref_s, s_def_s),
            "ptx_cvt": _compare_tensors(q_ref_s, q_ptx_s, s_ref_s, s_ptx_s),
        }
    )

    # 3. SiLU*Mul dynamic (separate & packed)
    for is_packed in (False, True):
        if is_packed:
            q_ref_g, s_ref_g = _pytorch_ref_silu_mul_fp8(packed_gu, packed=True)
            q_def_g, s_def_g = fused_silu_mul_fp8(packed_gu, packed=True, use_ptx=False)
            q_ptx_g, s_ptx_g = fused_silu_mul_fp8(packed_gu, packed=True, use_ptx=True)
        else:
            q_ref_g, s_ref_g = _pytorch_ref_silu_mul_fp8(gate, up, packed=False)
            q_def_g, s_def_g = fused_silu_mul_fp8(gate, up, packed=False, use_ptx=False)
            q_ptx_g, s_ptx_g = fused_silu_mul_fp8(gate, up, packed=False, use_ptx=True)
        torch.cuda.synchronize()
        cases.append(
            {
                "case": f"silu_mul_dynamic_{'packed' if is_packed else 'separate'}_K{k}",
                "triton_default": _compare_tensors(q_ref_g, q_def_g, s_ref_g, s_def_g),
                "ptx_cvt": _compare_tensors(q_ref_g, q_ptx_g, s_ref_g, s_ptx_g),
            }
        )

    # 4. M=0 empty-batch edge test
    x_empty = torch.empty((0, k), device=device, dtype=torch.bfloat16)
    g_empty = torch.empty((0, k), device=device, dtype=torch.bfloat16)
    u_empty = torch.empty((0, k), device=device, dtype=torch.bfloat16)
    q_e1, s_e1 = fused_rmsnorm_fp8(x_empty, w, use_ptx=True)
    q_e2, s_e2 = fused_silu_mul_fp8(g_empty, u_empty, use_ptx=True)
    m0_ok = tuple(q_e1.shape) == (0, k) and tuple(q_e2.shape) == (0, k) and tuple(s_e1.shape) == (0, 1) and tuple(s_e2.shape) == (0, 1)
    cases.append({"case": "empty_batch_M0", "passed": m0_ok})

    # 5. 20-replay CUDA Graph determinism check
    out_q_rms = torch.empty((m, k), device=device, dtype=torch.float8_e4m3fn)
    out_s_rms = torch.empty((m, 1), device=device, dtype=torch.float32)
    out_q_silu = torch.empty((m, k), device=device, dtype=torch.float8_e4m3fn)
    out_s_silu = torch.empty((m, 1), device=device, dtype=torch.float32)
    # Warmup before capture
    fused_rmsnorm_fp8(x, w, out_q=out_q_rms, out_s=out_s_rms, offset_one=True, use_ptx=True)
    fused_silu_mul_fp8(gate, up, out_q=out_q_silu, out_s=out_s_silu, use_ptx=True)
    torch.cuda.synchronize()

    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        fused_rmsnorm_fp8(x, w, out_q=out_q_rms, out_s=out_s_rms, offset_one=True, use_ptx=True)
        fused_silu_mul_fp8(gate, up, out_q=out_q_silu, out_s=out_s_silu, use_ptx=True)
    torch.cuda.synchronize()

    cg.replay()
    torch.cuda.synchronize()
    baseline_rms = out_q_rms.view(torch.uint8).clone()
    baseline_silu = out_q_silu.view(torch.uint8).clone()

    deterministic = True
    for _ in range(20):
        out_q_rms.zero_()
        out_q_silu.zero_()
        cg.replay()
        torch.cuda.synchronize()
        if not torch.equal(out_q_rms.view(torch.uint8), baseline_rms):
            deterministic = False
            break
        if not torch.equal(out_q_silu.view(torch.uint8), baseline_silu):
            deterministic = False
            break

    cases.append(
        {
            "case": "cuda_graph_20_replay_determinism",
            "replays": 20,
            "cuda_graph_deterministic": deterministic,
        }
    )

    return {
        "cases": cases,
        "m0_ok": m0_ok,
        "cuda_graph_deterministic": deterministic,
    }


def _check_sm89_ptx_fp8_prereqs() -> tuple[bool, str | None, list[int] | None]:
    try:
        import torch
        import triton  # noqa: F401
    except Exception as exc:
        return False, f"PyTorch/Triton unavailable: {type(exc).__name__}", None

    if not torch.cuda.is_available():
        return False, "CUDA unavailable", None
    if not hasattr(torch, "float8_e4m3fn"):
        return False, "torch.float8_e4m3fn unavailable", None
    major, minor = torch.cuda.get_device_capability(0)
    cc = [int(major), int(minor)]
    if (major, minor) < (8, 9):
        return (
            False,
            f"SM {major}.{minor} lacks SM89+ PTX cvt.rn.satfinite.e4m3x2.f32",
            cc,
        )
    return True, None, cc


def run_check(
    *,
    timeout_s: float = 30.0,
    skip_gpu_reason: str | None = None,
    **_: Any,
) -> CheckResult:
    """Execute Check 3 (FP8 exactness + CPU metrics verification)."""
    _ = timeout_s
    t0 = time.perf_counter()
    cpu_case = verify_cpu_metrics_engine()
    cases: list[dict[str, Any]] = [cpu_case]
    metrics: dict[str, Any] = {
        "cpu_metrics_engine_ok": cpu_case["cpu_metrics_engine_ok"],
    }

    if not cpu_case["cpu_metrics_engine_ok"]:
        return CheckResult(
            check_id="fp8_exactness",
            status=CheckStatus.FAIL,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary="CPU FP8 metrics engine failed verification",
            metrics=metrics,
            cases=cases,
        )

    if skip_gpu_reason is not None:
        metrics["skip_reason"] = skip_gpu_reason
        return CheckResult(
            check_id="fp8_exactness",
            status=CheckStatus.SKIPPED,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary=f"CPU FP8 metrics engine passed; GPU/PTX sub-cases skipped ({skip_gpu_reason})",
            metrics=metrics,
            cases=cases,
        )

    ok, reason, cc = _check_sm89_ptx_fp8_prereqs()
    if cc is not None:
        metrics["compute_capability"] = cc
    if not ok:
        metrics["skip_reason"] = reason
        return CheckResult(
            check_id="fp8_exactness",
            status=CheckStatus.SKIPPED,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary=f"CPU FP8 metrics engine passed; GPU/PTX sub-cases skipped ({reason})",
            metrics=metrics,
            cases=cases,
        )

    gpu_res = _run_gpu_exactness_suite()
    cases.extend(gpu_res["cases"])

    quant_cases = [c for c in gpu_res["cases"] if "triton_default" in c]
    min_default_rate = min(c["triton_default"]["byte_match_rate"] for c in quant_cases)
    max_default_rate = max(c["triton_default"]["byte_match_rate"] for c in quant_cases)
    min_ptx_rate = min(c["ptx_cvt"]["byte_match_rate"] for c in quant_cases)
    max_ptx_rate = max(c["ptx_cvt"]["byte_match_rate"] for c in quant_cases)

    metrics.update(
        {
            "triton_default_byte_match_min": round(min_default_rate, 6),
            "triton_default_byte_match_max": round(max_default_rate, 6),
            "ptx_cvt_byte_match_min": round(min_ptx_rate, 6),
            "ptx_cvt_byte_match_max": round(max_ptx_rate, 6),
            "empty_batch_m0_ok": gpu_res["m0_ok"],
            "cuda_graph_deterministic": gpu_res["cuda_graph_deterministic"],
        }
    )

    if not gpu_res["m0_ok"] or not gpu_res["cuda_graph_deterministic"] or min_ptx_rate < 0.9999:
        return CheckResult(
            check_id="fp8_exactness",
            status=CheckStatus.FAIL,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary=(
                f"FP8 exactness or determinism threshold failed "
                f"(ptx_min={min_ptx_rate:.6f}, m0={gpu_res['m0_ok']}, "
                f"cg_det={gpu_res['cuda_graph_deterministic']})"
            ),
            metrics=metrics,
            cases=cases,
        )

    findings: list[str] = []
    if min_default_rate < 0.999:
        findings.append(
            f"Triton default FP8 cast exhibits FP32->FP16->E4M3 double rounding "
            f"({min_default_rate * 100:.2f}%-{max_default_rate * 100:.2f}% byte match vs FP32 ref); "
            f"PTX cvt.rn.satfinite.e4m3x2.f32 achieves "
            f"{min_ptx_rate * 100:.4f}%-{max_ptx_rate * 100:.4f}%."
        )
        status = CheckStatus.FINDING
        summary = (
            f"Detected Triton double-rounding gap ({min_default_rate * 100:.2f}% vs "
            f"PTX {min_ptx_rate * 100:.4f}%); M=0 and 20-replay CUDA Graph determinism passed"
        )
    else:
        status = CheckStatus.PASS
        summary = (
            f"FP8 exactness passed (default={min_default_rate * 100:.4f}%, "
            f"ptx={min_ptx_rate * 100:.4f}%), M=0 and 20-replay CUDA Graph determinism passed"
        )

    return CheckResult(
        check_id="fp8_exactness",
        status=status,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        summary=summary,
        metrics=metrics,
        cases=cases,
        findings=findings,
        remediation=(
            "Use SM89+ inline PTX cvt.rn.satfinite.e4m3x2.f32 inside fused FP8 "
            "quantization kernels to avoid Triton's FP32->FP16->E4M3 double rounding."
        ),
    )
