# SPDX-License-Identifier: Apache-2.0
# Adapted for FlashMEM. See serving/NOTICE.
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Compare PyTorch and Triton scores on a live FlashMEM worker. "
        "This test clears the worker's selector cache."
    )
    parser.add_argument("--url", default="http://127.0.0.1:32275")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    import json

    import numpy as np
    import requests

    url = args.url.rstrip("/") + "/generate"
    session = requests.Session()
    rows = []

    def call(text, **params):
        r = session.post(
            url,
            json=dict(
                text=text,
                sampling_params=dict(max_new_tokens=1, temperature=0),
                fusionrag_params=dict(flashmem_selection=params),
            ),
            timeout=120,
        )
        r.raise_for_status()
        v = r.json()["meta_info"]["flashmem_selection"][0]
        return v

    assert call("clear", op="clear")["cleared"]
    cases = [
        (
            ["Caroline wants to become a counselor.", "Melanie likes painting."],
            "What career does Caroline want?",
        ),
        (
            [
                "你好，世界。 Café and emoji 🧠.\n",
                "First document.\n" * 30,
                "Second document has timestamps 2023-05-08.\n" * 40,
            ],
            "Find the date and summarize the second document.\n" * 3,
        ),
        (["Identical repeated evidence.\n" * 60] * 3, "What evidence is repeated?"),
        (
            [
                "One token X.",
                "Long memory about adoption, counseling, charity and family.\n" * 150,
            ],
            "When did she adopt a child?",
        ),
    ]
    for ci, (docs, query) in enumerate(cases):
        prepared = [call(t, op="prepare", layers="all") for t in docs]
        assert all("error" not in x for x in prepared), prepared
        ids = [x["chunk_id"] for x in prepared]
        for mode in ("last", "last_half", "all", "top_entropy"):
            for order in (list(range(len(ids))), list(reversed(range(len(ids))))):
                values = [
                    call(
                        query,
                        op="score",
                        chunks=[ids[i] for i in order],
                        layers=mode,
                        backend=b,
                        entropy_top_k=3,
                        rate=0.3,
                        mandatory_positions=[0],
                    )
                    for b in ("torch", "triton")
                ]
                assert all("error" not in x for x in values), values
                a, b = [np.asarray(v["scores"]) for v in values]
                np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-7)
                assert values[0]["layers"] == values[1]["layers"]
                assert values[0]["positions"] == values[1]["positions"], (
                    ci,
                    mode,
                    "position mismatch",
                )
                assert values[0]["chunk_lengths"] == [
                    len(prepared[i]["token_ids"]) for i in order
                ]
                assert abs(a.sum() - 1) < 1e-5
                row = dict(
                    case=ci,
                    layers=mode,
                    order=order,
                    tokens=len(a),
                    max_abs=float(abs(a - b).max()),
                    positions_equal=True,
                    torch_result=values[0],
                    triton_result=values[1],
                )
                rows.append(row)
                print(
                    json.dumps(
                        {k: v for k, v in row.items() if not k.endswith("_result")}
                    ),
                    flush=True,
                )
    # Clear/missing keys/invalid layer coverage must not crash the worker.
    assert call("clear", op="clear")["cleared"]
    assert "error" in call("question", op="score", chunks=ids)
    a = call("A new independent chunk.", op="prepare", layers="last")
    assert "error" in call("question", op="score", chunks=[a["chunk_id"]], layers="all")
    replay = session.post(
        url,
        json=dict(
            text="A new independent chunk.",
            sampling_params=dict(max_new_tokens=1, temperature=0),
            fusionrag_params=dict(flashmem_selection=dict(op="prepare", layers="last")),
        ),
        timeout=120,
    )
    replay.raise_for_status()
    meta = replay.json()["meta_info"]
    hit = meta["flashmem_selection"][0]
    assert hit["cache_hit"] and hit["chunk_id"] == a["chunk_id"]
    assert meta["completion_tokens"] == 0
    for p in [
        dict(op="score", chunks=[]),
        dict(op="score", chunks=["x"], rate=-1),
        dict(op="score", chunks=["x"], entropy_top_k=0),
        dict(op="prepare", layers="top_entropy"),
    ]:
        r = session.post(
            url,
            json=dict(
                text="test",
                sampling_params=dict(max_new_tokens=1),
                fusionrag_params=dict(flashmem_selection=p),
            ),
        )
        assert r.status_code == 400, (r.status_code, r.text)
    assert session.get(args.url.rstrip("/") + "/health").status_code == 200
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2))
    print(
        "32 service Torch/Triton pairs, order, duplicate, Unicode and error-recovery checks passed",
        flush=True,
    )


if __name__ == "__main__":
    main()
