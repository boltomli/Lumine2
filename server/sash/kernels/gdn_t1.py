"""Single-token GDN decode kernels: the T=1 counterpart of gdn_t4.py.

The MTP-off decode path runs the target model one token per step, so it needs
a one-token version of the fused gated-delta-rule recurrence, of the depthwise
causal conv1d and of the gated RMSNorm.

The parameterisation, the arithmetic and the state layout are byte-for-byte the
same as the T=4 kernels -- only the token loop is unrolled once instead of
four times:

  * the conv state is (oldest, middle, newest) of the last three inputs,
  * the recurrent state h is [HV, K, V] float32 and is updated in place,
  * q/k are normalised per head, v is gated by beta = sigmoid(b),
  * the decay is g = -exp(A_log) * softplus(a + dt_bias).

Keeping the layouts identical means the MTP-off path can reuse the same
snapshots, evictions and rollback helpers as the speculative path.
"""
import torch
import triton
import triton.language as tl

from sash.kernels.arch_profile import get_arch_profile
from sash.kernels.gdn_t4 import _rms_gated_t4_kernel


@triton.jit
def _gdn_t1_kernel(
    A_log, a, b, dt_bias,
    q, k, v, o,
    h0,
    scale,
    H: tl.constexpr, HV: tl.constexpr,
    K_: tl.constexpr, V: tl.constexpr,
    BK: tl.constexpr, BV: tl.constexpr,
):
    """One gated-delta-rule step: h <- decay(h), v <- beta(v - h^T k), h <- h + k v^T."""
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_hv = i_nh % HV
    i_h  = i_hv // (HV // H)      # 2:1 value:key head mapping, as in § 3a

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K_
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    p_q = q + i_h * K_ + o_k
    p_k = k + i_h * K_ + o_k
    p_v = v + i_hv * V + o_v
    p_a = a + i_hv
    p_b = b + i_hv
    p_o = o + i_hv * V + o_v

    b_A_log = tl.load(A_log + i_hv).to(tl.float32)
    b_dt    = tl.load(dt_bias + i_hv).to(tl.float32)

    st_off = i_hv * K_ * V + o_k[:, None] * V + o_v[None, :]
    b_h = tl.load(h0 + st_off, mask=mask_h, other=0).to(tl.float32)

    b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
    b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
    b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
    b_a = tl.load(p_a).to(tl.float32)
    b_b = tl.load(p_b).to(tl.float32)

    x   = b_a + b_dt
    sp  = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    b_g = -tl.exp(b_A_log) * sp
    b_beta = tl.sigmoid(b_b)

    b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6) * scale
    b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)

    b_h *= tl.exp(b_g)
    b_v  = b_beta * (b_v - tl.sum(b_h * b_k[:, None], 0))
    b_h += b_k[:, None] * b_v
    b_o  = tl.sum(b_h * b_q[:, None], 0)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

    # The live state after a single token; the speculative path keeps three
    # snapshots instead because it may have to roll a rejected draft back.
    tl.store(h0 + st_off, b_h, mask=mask_h)


def gdn_t1(A_log, a, b, dt_bias, q, k, v, h0, scale=1.0,
           BV=None, num_warps=1, num_stages=1):
    """One-token GDN recurrence.  `h0` is updated IN PLACE to the state after the token.

    q/k: [B, 1, H, K] ; v: [B, 1, HV, V] ; h0: [HV, K, V] float32.
    Returns o [B, 1, HV, V].
    """
    if BV is None:
        BV = get_arch_profile(v.device).gdn_bv
    B, _, H, Kd = k.shape
    V  = v.shape[-1]
    HV = v.shape[2]
    BK = triton.next_power_of_2(Kd)
    o = torch.empty(B, 1, HV, V, dtype=v.dtype, device=v.device)
    _gdn_t1_kernel[(triton.cdiv(V, BV), B * HV)](
        A_log, a, b, dt_bias, q, k, v, o,
        h0.view(HV, Kd, V),
        scale,
        H=H, HV=HV, K_=Kd, V=V, BK=BK, BV=BV,
        num_warps=num_warps, num_stages=num_stages,
    )
    return o


@triton.jit
def _conv_t1_kernel(
    x, state, weight, out,
    stride_x_tok, stride_s_w,
    DIM: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """One-token width-4 depthwise causal conv1d with SiLU."""
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < DIM

    ps = state + pid_b * DIM * 3 + offs_d
    s0 = tl.load(ps + 0 * stride_s_w, mask=mask_d).to(tl.float32)
    s1 = tl.load(ps + 1 * stride_s_w, mask=mask_d).to(tl.float32)
    s2 = tl.load(ps + 2 * stride_s_w, mask=mask_d).to(tl.float32)

    pw = weight + offs_d * 4
    w0 = tl.load(pw + 0, mask=mask_d).to(tl.float32)
    w1 = tl.load(pw + 1, mask=mask_d).to(tl.float32)
    w2 = tl.load(pw + 2, mask=mask_d).to(tl.float32)
    w3 = tl.load(pw + 3, mask=mask_d).to(tl.float32)

    px = x + pid_b * stride_x_tok + offs_d
    x0 = tl.load(px, mask=mask_d).to(tl.float32)

    y = w0*s0 + w1*s1 + w2*s2 + w3*x0
    y = y * tl.sigmoid(y)

    # The window slides by one: (oldest, middle, newest) <- (s1, s2, x0).
    tl.store(ps + 0 * stride_s_w, s1.to(tl.bfloat16), mask=mask_d)
    tl.store(ps + 1 * stride_s_w, s2.to(tl.bfloat16), mask=mask_d)
    tl.store(ps + 2 * stride_s_w, x0.to(tl.bfloat16), mask=mask_d)

    po = out + pid_b * DIM + offs_d
    tl.store(po, y.to(tl.bfloat16), mask=mask_d)


def causal_conv1d_t1(x, state, weight, BLOCK_D=256, num_warps=4):
    """T=1 depthwise causal conv1d (width=4), updating the live state in place.

    x:     [B, 1, DIM] bf16 (token dim may be non-contiguous)
    state: [B, DIM, 3] bf16, updated in place
    """
    B, _, DIM = x.shape
    BD = min(BLOCK_D, triton.next_power_of_2(DIM))
    out = torch.empty(B, 1, DIM, dtype=x.dtype, device=x.device)
    _conv_t1_kernel[(B, triton.cdiv(DIM, BD))](
        x=x, state=state, weight=weight, out=out,
        stride_x_tok=x.stride(1), stride_s_w=state.stride(2),
        DIM=DIM, BLOCK_D=BD, num_warps=num_warps,
    )
    return out


def fused_rms_norm_gated_t1(o, z, w, eps=1e-6):
    """Per-head RMSNorm * silu(z) for a single token.

    o: [B, 1, H, D] bf16 contiguous ; z: [B, 1, H*D] bf16 ; -> [1, H*D] bf16
    """
    H, D = o.shape[-2], o.shape[-1]
    out = torch.empty(1, H * D, dtype=torch.bfloat16, device=w.device)
    BLOCK = triton.next_power_of_2(D)
    _rms_gated_t4_kernel[(1, H)](
        o, z, w, out,
        stride_z_tok=z.stride(-2), stride_o_tok=H * D,
        H=H, D=D, BLOCK=BLOCK, EPS=eps,
        num_warps=max(1, min(16, BLOCK // 64)),
    )
    return out
