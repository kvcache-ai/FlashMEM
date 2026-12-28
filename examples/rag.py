"""Retrieve LoCoMo passages and reuse cached KV across questions."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from flashmem import FlashMEM, FlashMEMConfig

EXAMPLE = Path(__file__).resolve().parent / "locomo"
CORPUS = EXAMPLE / "passages.json"
QUESTIONS_FILE = EXAMPLE / "questions.json"


def run(args, sdk=None):
    documents = json.loads(args.corpus.read_text(encoding="utf-8"))
    if args.question:
        items = [{"question": question} for question in args.question]
    else:
        items = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    config = FlashMEMConfig(
        server_url=args.url,
        model=args.model or "flashmem",
        recompute_rate=args.rate,
        backend=args.backend,
        selector_device=args.selector_device,
        selector_model=args.selector_model,
    )
    rag = FlashMEM(
        documents, config=config, openai_client=sdk if args.mode == "openai" else None
    )
    cached = args.mode in ("reuse", "openai")
    if cached:
        rag.save_kv()
        print(f"Saved KV for {len(documents)} passages on {args.url}")

    for number, item in enumerate(items, start=1):
        question = item["question"]
        passages = rag.retrieve(question, args.top_k)
        print(f"\nQ{number}. {question}")
        print("Sources  " + " → ".join(passages))
        if args.mode == "retrieve":
            for text in passages.values():
                print(f"\n{text.rstrip()}")
        elif args.mode == "select":
            selected = rag.client.select(
                list(passages.values()), question, args.rate, args.backend
            )
            print(json.dumps(selected, indent=2))
        elif cached:
            answer = rag.query(question, doc_ids=list(passages))
            print(
                f"KV       {answer.matched_tokens} matched · "
                f"{answer.recomputed_tokens} recomputed · {answer.reused_tokens} reused"
            )
            print(f"Answer   {answer.text.strip()}")
        else:
            prompt = "".join(passages.values()) + f"Question: {question}\nAnswer:"
            if args.mode == "chat":
                response = sdk.chat.completions.create(
                    model=args.model, messages=[{"role": "user", "content": prompt}]
                )
                text = response.choices[0].message.content
            else:
                text = rag.client.generate(prompt, config.max_tokens)["text"]
            print(f"Answer   {text.strip()}")
        if "answer" in item and args.corpus.resolve() == CORPUS:
            print(f"Reference  {item['answer']}  ({', '.join(item['evidence'])})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["retrieve", "generate", "select", "reuse", "openai", "chat"],
        default="retrieve",
        help="retrieve offline, select tokens on the server, CPU or GPU (select), "
        "use SGLang natively (generate/reuse), "
        "use its OpenAI Completions endpoint (openai), or send retrieved text "
        "to OPENAI_BASE_URL via Chat Completions (chat, no KV controls)",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=CORPUS,
        help="JSON object mapping titles to passages",
    )
    parser.add_argument(
        "--question", action="append", help="Repeat to ask more than one question"
    )
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument(
        "--url", default=FlashMEMConfig.server_url, help="SGLang root URL without /v1"
    )
    parser.add_argument(
        "--model",
        help="SGLang alias (flashmem) or a Chat Completions model for --mode chat",
    )
    parser.add_argument("--rate", type=float, default=0.3)
    parser.add_argument(
        "--selector-device",
        choices=["server", "cpu", "cuda"],
        default=FlashMEMConfig.selector_device,
        help="Select tokens on the SGLang worker (default) or locally on CPU or CUDA",
    )
    parser.add_argument(
        "--selector-model",
        default=FlashMEMConfig.selector_model,
        help="Qwen checkpoint ID or local directory for local selectors (default: %(default)s)",
    )
    parser.add_argument(
        "--backend",
        choices=["triton", "torch"],
        default="triton",
        help="Scoring backend on the SGLang worker. Local selectors use PyTorch on CPU and Triton on CUDA.",
    )
    args = parser.parse_args()

    try:
        if args.mode not in ("openai", "chat"):
            run(args)
            return
        try:
            import httpx
            from openai import OpenAI, OpenAIError
        except ImportError:
            parser.error("Install the SDK with python -m pip install -e '.[openai]'")

        options = {}
        if args.mode == "chat":
            args.model = args.model or os.getenv("OPENAI_MODEL")
            if not args.model:
                parser.error("Set OPENAI_MODEL or supply --model for Chat Completions")
        else:
            options = {
                "base_url": args.url.rstrip("/") + "/v1",
                "api_key": "EMPTY",
                "max_retries": 0,
                "http_client": httpx.Client(trust_env=False, timeout=180),
            }
        try:
            with OpenAI(**options) as sdk:
                run(args, sdk)
        except OpenAIError as error:
            parser.exit(1, f"OpenAI request failed. {error}\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Demo failed. {error}\n")


if __name__ == "__main__":
    main()
