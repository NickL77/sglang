"""Routing of bf16 GEMMs between the CuTe DSL TGV kernel and cuBLAS.

Plain Python, importable without the CuTe DSL, so the policy is unit-tested on
CPU; ``cutedsl_bf16_gemm`` re-exports it for its callers.
"""

# MuseSpark TP4/TP8 projections using TGV on GB300; other M use cuBLAS.
_MUSE_SPARK_TGV_M_RANGES = {
    (4096, 8192): (1, 16),  # replicated pooler
    (8192, 4096): (1, 128),  # replicated unpooler
    (4608, 8192): (1, 256),  # TP4 qkvg
    (8192, 2048): (1, 128),  # TP4 o_proj
    (1024, 8192): (1, 256),  # TP4 pooler slice
    (2048, 4096): (1, 256),  # TP4 unpooler slice
    (2304, 8192): (40, 512),  # TP8 qkvg
    (8192, 1024): (1, 64),  # TP8 o_proj
    (512, 8192): (256, 512),  # TP8 pooler slice
    (1024, 4096): (1, 512),  # TP8 unpooler slice
}


# Qwen3.8-27B (hidden 5120, inter 17408, GDN 16x128 k / 48x128 v) verify shapes that the generic rules below hand
# back to cuBLAS above m=16. Measured on B200 inside a CUDA graph (Dec 2026): TGV beats cuBLAS by 3-4 us/call on
# mlp.gate_up / mlp.down and ties on gdn.in_proj_qkvz for 17 <= m <= 64 (mlp.down to 96), so a 20-32-row speculative verify
# (tree-20/24/28/32) no longer pays a per-layer kernel switch. Env SGLANG_SKINNY_VERIFY_TGV=0 restores the old routing.
_SKINNY_VERIFY_TGV_M_RANGES = {
    (34816, 5120): (1, 64),  # mlp.gate_up: TGV -4 us/call to m=64, ties 80-96, loses from 112
    (5120, 17408): (1, 96),  # mlp.down: TGV -4..-5 us/call to m=96, loses from 112
    (16384, 5120): (1, 64),  # gdn.in_proj_qkvz: tie to m=64, loses from 80
    (16480, 5120): (1, 64),  # gdn in_proj fused qkvz+ba (the served shape; qwen3_5 fuses them at load)
    (14336, 5120): (1, 64),  # attn.qkv_proj with the q output gate (24*2*256 + 2*4*256)
    (248320, 5120): (1, 64),  # lm_head: -16..-25 us to m=64, loses from 80
}


import os as _os

_SKINNY_VERIFY_TGV = _os.environ.get("SGLANG_SKINNY_VERIFY_TGV", "1") != "0"  # read once: this runs on every linear dispatch


def _skinny_verify_tgv_enabled() -> bool:
    return _SKINNY_VERIFY_TGV


def use_cutedsl_bf16_gemm(m: int, n: int, k: int) -> bool:
    """TGV-vs-cuBLAS (``F.linear``) decision, measured on B300 under CUDA graph
    capture (cold L2). Decode batches (``m <= 16``, ``n >= 1024``) run TGV; for
    larger batches, ties and unmeasured regions fall back to cuBLAS."""
    if m <= 0:
        # Empty batch: DP-attention idle groups run a 0-token dummy forward to
        # keep the mlp-sync lockstep. A 0-CTA TGV grid is a driver-level
        # CUDA_ERROR_INVALID_VALUE, so leave empty inputs to cuBLAS.
        return False
    if k % 8 != 0:  # TMA requires 16B-aligned rows
        return False
    m_range = _MUSE_SPARK_TGV_M_RANGES.get((n, k))
    if m_range is not None:
        return m_range[0] <= m <= m_range[1]
    m_range = _SKINNY_VERIFY_TGV_M_RANGES.get((n, k)) if _skinny_verify_tgv_enabled() else None
    if m_range is not None:
        return m_range[0] <= m <= m_range[1]
    if m <= 16 and n >= 1024:
        # Decode batches only stream the weight, and TGV starts streaming it
        # while it waits on the previous kernel (PDL): it beat cuBLAS on every
        # dense decode shape swept (k 512-28672, n 1024-57344), also outside
        # the k / n bounds below. Narrower n leaves TGV too few CTAs.
        return True
    if n < 1024 or k < 2048 or k > 6144:
        return False
    ragged = m % 16 != 0
    if n <= 1024:
        return m <= 512 and (m >= 48 or m % 16 >= 9)
    if n <= 2624:
        return m <= 128 and k >= 4096
    if n <= 4096:
        return m <= 64
    if k < 4096:
        return k >= 3072 and 25 <= m <= 48 and ragged
    if n <= 6144:
        if m <= 64:
            return m <= 32 or k >= 6144 or ragged
        return m <= 72 and k >= 6144 and ragged
    if n <= 8192:
        return m <= 48 or (m <= 63 and ragged)
    return n <= 12288 and k >= 6144 and (m <= 32 or (m <= 48 and ragged))
