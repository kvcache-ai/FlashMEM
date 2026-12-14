# SPDX-License-Identifier: Apache-2.0
# Adapted for FlashMEM. See serving/NOTICE.
"""Compare Triton rotary embeddings and attention scores against PyTorch on GPU."""

import argparse
import json
from pathlib import Path


def torch_reference(values, cache, start):
    import torch

    positions = torch.arange(start, start + values.shape[0], device=values.device)
    cs = cache.index_select(0, positions).to(values.dtype)
    c, s = cs.chunk(2, -1)
    c = torch.cat((c, c), -1)[:, None]
    s = torch.cat((s, s), -1)[:, None]
    a, b = values.chunk(2, -1)
    return values * c + torch.cat((-b, a), -1) * s


def main():
    import torch
    from sglang.srt.layers.attention.triton_ops.flashmem_score import (
        paper_attention_scores,
    )
    from sglang.srt.layers.rotary_embedding.triton_kernels import paper_rope_neox

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(1234)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for cache_dtype in (torch.float32, dtype):
            for n, h, d, start in (
                (1, 1, 64, 0),
                (17, 8, 128, 3),
                (129, 32, 96, 711),
                (7, 3, 80, 4090),
            ):
                angles = torch.randn(start + n + 1, d // 2, device="cuda")
                cache = torch.cat((angles.cos(), angles.sin()), -1).to(cache_dtype)
                for layout in ("contiguous", "qkv_view", "strided_dims"):
                    if layout == "contiguous":
                        x = torch.randn(n, h, d, dtype=dtype, device="cuda")
                    elif layout == "qkv_view":
                        packed = torch.randn(n, (h + 4) * d, dtype=dtype, device="cuda")
                        x = packed[:, : h * d].view(n, h, d)
                    else:
                        x = torch.randn(n, h, d * 2, dtype=dtype, device="cuda")[
                            :, :, ::2
                        ]
                    before, cache_before = x.clone(), cache.clone()
                    expected = torch_reference(x, cache, start)
                    actual = paper_rope_neox(x, cache, start)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    assert torch.equal(x, before) and torch.equal(cache, cache_before)
                    rows.append(
                        dict(
                            dtype=str(dtype),
                            cache_dtype=str(cache_dtype),
                            tokens=n,
                            heads=h,
                            dim=d,
                            start=start,
                            layout=layout,
                            max_abs=float((actual - expected).abs().max()),
                        )
                    )
    # Test position boundaries without launching an out-of-bounds kernel.
    for start in (-1, len(cache)):
        try:
            paper_rope_neox(x, cache, start)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid position accepted")
    # Compare scores and entropy after rotation in both implementations.
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for m, n, h, hk, d in (
            (3, 65, 8, 2, 64),
            (17, 137, 8, 4, 128),
            (33, 4097, 4, 1, 96),
        ):
            angles = torch.randn(m + n, d // 2, device="cuda")
            cache = torch.cat((angles.cos(), angles.sin()), -1)
            q = torch.randn(m, h, d, device="cuda", dtype=dtype)
            k = torch.randn(n, hk, d, device="cuda", dtype=dtype)
            oldq, oldk = torch_reference(q, cache, n), torch_reference(k, cache, 0)
            newq, newk = paper_rope_neox(q, cache, n), paper_rope_neox(k, cache, 0)
            old, olde = paper_attention_scores(oldq, oldk, "torch")
            new, newe = paper_attention_scores(newq, newk, "triton")
            torch.testing.assert_close(old, new, rtol=2e-5, atol=2e-7)
            torch.testing.assert_close(olde, newe, rtol=2e-5, atol=2e-5)
    result = dict(rope_cases=rows, downstream_score_cases=9)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2))
    print(
        f"{len(rows)} bitwise RoPE comparisons, source immutability, boundary checks, and 9 score comparisons passed",
        flush=True,
    )


if __name__ == "__main__":
    main()
