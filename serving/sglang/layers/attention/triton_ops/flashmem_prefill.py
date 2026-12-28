# SPDX-License-Identifier: Apache-2.0
"""Causal attention for the contiguous end of a FlashMEM prefill."""

import torch
from torch.backends.cuda import SDPAParams, can_use_flash_attention
from torch.nn.attention.bias import causal_lower_right


def flash_suffix(plan, layer, q, k, v):
    """Return the trailing attention rows, or defer the whole call to Triton."""
    start = -1 if layer.layer_id == plan.final_layer else plan.split
    q = q[start:].view(-1, layer.tp_q_head_num, layer.qk_head_dim)
    q, k, v = (x.transpose(0, 1).unsqueeze(0) for x in (q, k, v))
    gqa = q.size(1) != k.size(1)
    # Avoid materializing a quadratic attention matrix on the math backend.
    if not can_use_flash_attention(SDPAParams(q, k, v, None, 0.0, False, gqa)):
        return None
    # For rectangular attention the first query ends at K - Q, not at zero.
    mask = causal_lower_right(q.size(2), k.size(2)) if q.size(2) > 1 else None
    out = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, scale=layer.scaling, enable_gqa=gqa
    )
    return out[0].transpose(0, 1).flatten(1)
