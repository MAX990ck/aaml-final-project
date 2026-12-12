"""Shrink GEMMs to the tokens that can change the output (dynamic skip).

Why it is exact for any input (bert_medium_int8.tflite):
  * attention mask -> (1 - mask) * -10000, added to Q.K^T / 8 whose int8 scale
    is ~39.3 (zp 127). A valid score is bounded (|Q.K| <= 64*128*128*sQ*sK
    ~ 1.5e3, /8 ~ 194 -> q >= 122); a masked one clamps to -128. Softmax
    sees a gap >= 250 steps * 39.3 ~ 9.8e3, so exp() underflows and a masked
    key gets probability exactly 0: padded K / V rows never reach a valid row.
  * Every other op (FC, layernorm MEAN over the last axis, ReLU, add) is
    per token, so padded query rows only feed padded rows.
  * Only token 0 (CLS) leaves the encoder (STRIDED_SLICE -> pooler), so the
    last layer needs K / V for all valid tokens but Q, attention output and
    the FFN for one row.
Before relying on this in C, check it against the reference kernels on
random masks (soc_sim / host build), not just the 5 public cases.
"""

from dataclasses import replace

PUBLIC_VALID_TOKENS = [12, 2, 20, 45, 125]   # public_testbench.h attention masks


def skip_tokens(gemms, n_valid: int, cls_only_last: bool = True):
    last = max(g.layer for g in gemms)
    out = []
    for g in gemms:
        M, K, N = g.M, g.K, g.N
        if g.layer >= 0:
            q_rows = 1 if (cls_only_last and g.layer == last) else n_valid
            if g.role in ("k_proj", "v_proj"):
                M = n_valid
            elif g.role in ("q_proj", "attn_out", "ffn_up", "ffn_down"):
                M = q_rows
            elif g.role == "attn_qk":       # Q rows x valid keys
                M, N = q_rows, n_valid
            elif g.role == "attn_av":       # probs over valid keys x V rows
                M, K = q_rows, n_valid
        if (M, K, N) != (g.M, g.K, g.N):
            scale_a, scale_c = M * K / (g.M * g.K), M * N / (g.M * g.N)
            g = replace(g, M=M, K=K, N=N, macs=g.batch * M * K * N,
                        a_bytes=int(g.a_bytes * scale_a), c_bytes=int(g.c_bytes * scale_c),
                        b_bytes=g.b_bytes if g.b_const else g.batch * K * N)
        out.append(g)
    return out
