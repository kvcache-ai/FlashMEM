# SPDX-License-Identifier: Apache-2.0
# Adapted for FlashMEM. See serving/NOTICE.
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Check FlashMEM attention scores and GPU cache behavior"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    import json

    import torch
    from sglang.srt.layers.attention.triton_ops.flashmem_score import (
        paper_attention_scores,
    )
    from sglang.srt.models.flashmem_selection import FlashMemKeyCache, stable_positions

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(123)
    rows = []
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for m, n, h, hk, d in [
            (1, 1, 4, 1, 64),
            (3, 65, 8, 2, 64),
            (17, 137, 8, 4, 128),
            (33, 4097, 8, 2, 64),
            (65, 1023, 4, 1, 128),
            (19, 257, 4, 4, 96),
            (129, 10001, 8, 2, 64),
        ]:
            for scale in (1.0, 5.0):
                packed = torch.randn(m, h * d * 2, device="cuda", dtype=dtype)
                q = packed[:, : h * d].view(m, h, d)
                q.mul_(scale)
                k = torch.randn(n, hk, d, device="cuda", dtype=dtype)
                a, ae = paper_attention_scores(q, k, "torch")
                b, be = paper_attention_scores(q, k, "triton")
                torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-7)
                torch.testing.assert_close(ae, be, rtol=2e-5, atol=2e-5)
                torch.testing.assert_close(
                    b.sum(), torch.tensor(1.0, device="cuda"), rtol=2e-5, atol=2e-6
                )
                row = dict(
                    dtype=str(dtype),
                    query=m,
                    docs=n,
                    heads=h,
                    kv_heads=hk,
                    dim=d,
                    scale=scale,
                    max_abs=float((a - b).abs().max()),
                    entropy_error=float(abs(ae - be)),
                )
                rows.append(row)
                print(json.dumps(row), flush=True)
    cache = FlashMemKeyCache(max_bytes=32)
    x = {0: torch.zeros(2, 2)}
    assert cache.put("a", [1, 2], x)
    assert not cache.put("a", [1, 2], x)
    cache.put("b", [2, 3], x)
    cache.get("a")
    cache.put("c", [3, 4], x)
    assert list(cache.entries) == ["a", "c"] and cache.bytes == 32
    try:
        cache.put("oversize", [], {0: torch.zeros(100)})
    except ValueError:
        pass
    else:
        raise AssertionError("Oversize entry accepted")
    assert list(cache.entries) == ["a", "c"]
    assert stable_positions([1.0, 1.0, 1.0, 1.0], 0.5, [3]) == [0, 3]
    assert stable_positions([1.0, 1.0], 0) == [] and stable_positions(
        [1.0, 1.0], 1
    ) == [0, 1]
    cache.clear()
    assert cache.bytes == 0 and not cache.entries
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2))
    print("42 GPU comparisons and CPU cache/selection checks passed", flush=True)


if __name__ == "__main__":
    main()
