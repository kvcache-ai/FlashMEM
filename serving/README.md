# Document KV reuse on SGLang

Two LoCoMo questions retrieve the same conversation passages in different orders. FlashMEM saves each passage independently and corrects the positions of its cached keys when the passage moves in the prompt.

## Start the server

From the repository root on Linux, use Python 3.12, Git, a CUDA toolchain and a BF16-capable NVIDIA GPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
bash serving/prepare.sh
python -m pip install -e build/sglang/python -e '.[openai]'
CUDA_VISIBLE_DEVICES=0 bash serving/serve.sh
```

`prepare.sh` fetches the Python subtree of SGLang at `d2b3c7fb14d97d744b8df198ef45c767237720f6`. It applies `serving/sglang.patch` and copies the FlashMEM modules into `python/sglang/srt/`. Run preparation once per checkout. To build another version, pass an unused directory to the script and install its `python` subdirectory.

The launcher above runs the following command with its default settings. Use either launch method.

```bash
export CUDA_VISIBLE_DEVICES=0
export SGLANG_FLASHMEM_CACHE_SIZE_GB=1

python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --served-model-name flashmem \
    --host 127.0.0.1 --port 30014 \
    --tp-size 1 --dtype bfloat16 --attention-backend triton --page-size 1 \
    --max-running-requests 1 --max-total-tokens 16000 --schedule-policy fcfs \
    --chunked-prefill-size -1 --disable-overlap-schedule --disable-cuda-graph \
    --enable-hierarchical-cache --hicache-ratio 2 --hicache-io-backend kernel \
    --hicache-write-policy write_back --disable-hicache-numa-detect
```

Set `MODEL` to a local Qwen2 or Qwen3 text checkpoint, `MODEL_NAME` to the served alias and `PORT` to the desired port when calling `serve.sh`. Keep the example on one worker with one request per batch. By default, the worker caches selector keys on the GPU with a 1 GB budget. The reader stores document KV in host memory.

## Retrieve and answer

Open a second terminal at the repository root. Wait for the server to respond to the health check.

```bash
source .venv/bin/activate
curl --fail http://127.0.0.1:30014/health
python demo.py --mode retrieve
python demo.py --mode reuse --rate 0.30
```

The six passages in LoCoMo `conv-44`, session 5 cover 22 turns. The two queries below illustrate how retrieval order changes the positions of cached tokens.

| Question | BM25 rank 1 | BM25 rank 2 | Annotated turn |
| --- | --- | --- | --- |
| Dog size | `D5:1-D5:4` | `D5:5-D5:8` | `D5:3` |
| Location | `D5:5-D5:8` | `D5:1-D5:4` | `D5:7` |

BM25 indexes the dialogue. The demo prints reference answers and evidence IDs alongside the results. See `examples/locomo/README.md` for the source and license.

| Mode | What the command does |
| :--- | :--- |
| `retrieve` | Print the top BM25 passages locally. |
| `generate` | Send the passages and question to `/generate` for ordinary full prefill. |
| `select` | Print attention scores, chunk lengths and recomputation positions. |
| `reuse` | Save the corpus once and use the selected positions for every answer over `/generate`. |
| `openai` | Perform the same save and reuse operations through the OpenAI SDK and `/v1/completions`. |
| `chat` | Send the retrieved text and question to a standard Chat Completions provider. |

To use your own data, supply a JSON object mapping unique titles to passage strings. Repeat `--question` to use one cache for multiple requests.

```bash
python demo.py --mode reuse --corpus examples/locomo/passages.json --top-k 2 \
    --question "What type of dog was Andrew looking to adopt based on his living space?" \
    --question "Where does Andrew want to live to give their dog a large, open space to run around?"
```

## Fast Qwen3 prefill

The optional fast path targets Qwen3-8B BF16 on one SM89 GPU (RTX 4090 or 4090 D), with TP 1, a single request and the pinned PyTorch 2.9.1 runtime. Prepare a fresh runtime as above. To replace an older build without overwriting it, run `bash serving/prepare.sh build/sglang-fast` and install `build/sglang-fast/python` instead.

Start the reader on an idle GPU. Allow enough KV slots for the prompt and generated tokens.

```bash
CUDA_VISIBLE_DEVICES=0 MODEL=Qwen/Qwen3-8B FLASHMEM_FAST_PREFILL=1 \
  MAX_TOTAL_TOKENS=21504 bash serving/serve.sh
```

In a second terminal, run the native example in the same environment.

```bash
CUDA_VISIBLE_DEVICES=0 python demo.py --mode reuse --draft-device cuda --rate 0.20
```

The reader and draft are independent options. Omit `--draft-device cuda` to use the server selector. In Python, set `FlashMEMConfig(draft_device="cuda", recompute_rate=0.20)`. The local CUDA draft requires the prepared SGLang package and Qwen2.5-0.5B-Instruct. It keeps document keys on the GPU, scores four layers together and captures a query graph on first use of each length from 4 to 48 tokens. Other lengths run eagerly. Allow extra GPU memory for the draft, its key bank and graph buffers. Use one request at a time. The native client checks document token IDs at save time and sends the cached IDs in retrieval order. The reader still tokenizes the question suffix.

For a full document cache hit, the reader corrects RoPE as each layer loads and uses a view for contiguous KV slots. Scattered queries use a Triton kernel with absolute positions. The contiguous suffix uses causal FlashAttention. Every query can attend to its full causal history. When at least 480 trailing rows are contiguous and the prefill is longer, the last layer writes all new KV but computes attention outputs and the MLP for only those 480 rows. Dense prefill uses the same suffix optimization. Unsupported layouts, partial hits, logprob and hidden-state requests stay on the original attention path.

The launcher also enables batch-one decode graphs in fast mode. Unset `FLASHMEM_FAST_PREFILL` to restore the default launcher. Compare dense and reuse requests on the same warmed reader with the same inputs and selection policy. The short LoCoMo example checks the API. The README video used long HotpotQA prompts and reserved part of the recomputation budget for the prompt header and trailing documents. The example uses ordinary score ranking, so its timing and selection will differ.

## Run the draft on CPU

The CPU draft runs in the client process. To inspect the two LoCoMo questions without starting SGLang, run the following from the repository root.

```bash
python -m pip install -e '.[cpu]'
python demo.py --mode select --draft-device cpu --rate 0.30
```

The first run loads `Qwen/Qwen2.5-0.5B-Instruct` from Hugging Face. Pass `--draft-model /path/to/checkpoint` to use local Qwen2, Qwen2.5 or Qwen3 text weights. The draft keeps pre-RoPE keys in CPU memory and reuses them when the passage order changes. The output reports `cache_device`, `cache_entries` and `cache_bytes`.

For a Qwen3-8B reader, start the server with `MODEL=Qwen/Qwen3-8B bash serving/serve.sh`. The client supports both the native and OpenAI endpoints.

```bash
python -m pip install -e '.[cpu,openai]'
python demo.py --mode reuse --draft-device cpu
python demo.py --mode openai --draft-device cpu
```

`--draft-model` chooses the local draft. `MODEL` in `serve.sh` chooses the reader. During `save_kv()`, the client checks each passage against `/v1/tokenize` and requires identical token IDs before saving reader KV. If IDs differ, select a compatible checkpoint or use `--draft-device server`. CPU scoring always uses PyTorch. The local CUDA draft requires the Triton backend.

## Save and reuse from Python

```python
import json
from pathlib import Path
from flashmem import FlashMEM, FlashMEMConfig

sample = Path("examples/locomo")
documents = json.loads((sample / "passages.json").read_text(encoding="utf-8"))
questions = json.loads((sample / "questions.json").read_text(encoding="utf-8"))
config = FlashMEMConfig(
    server_url="http://127.0.0.1:30014",
    model="flashmem",
    recompute_rate=0.30,
    backend="triton",
    max_tokens=96,
)
rag = FlashMEM(documents, config=config)
rag.save_kv()

for item in questions:
    answer = rag.query(item["question"], top_k=2)
    print(answer.sources, answer.text)
    print("reference", item["answer"])
    print("matched", answer.matched_tokens)
    print("recomputed", answer.recomputed_tokens)
    print("reused", answer.reused_tokens)
```

- `save_kv()` prepares selector keys before rotary position embeddings (RoPE), then saves each passage's reader KV with zero output tokens. Calling it again on the same instance skips saved passages. To cache a subset, pass the names in `doc_ids`.
- `query()` uses BM25 by default. With an external retriever, pass its ordered document names in `doc_ids`. Keep the passage text and separators fixed, even if the order changes.
- The draft scores all document tokens together. At rate 0.30, a match of 100 tokens leads to 30 recomputed tokens and 70 reused tokens. The question is always processed in full. Ties favor earlier positions.
- The client checks the reader's matched token count and recomputation rate against the selector. A missing selector ID or partial reader match can indicate eviction or a restart. Run `rag.save_kv(refresh=True)` on the current worker before retrying. Saving KV does not write a snapshot to disk.

To run just the draft locally, use the same `documents` and `questions` with a CPU configuration. You can call `save_kv()` and `query()` on this instance once the reader is running.

```python
config = FlashMEMConfig(draft_device="cpu", draft_model="Qwen/Qwen2.5-0.5B-Instruct")
rag = FlashMEM(documents, config=config)
selected = rag.select(questions[0]["question"])
print(selected["cache_device"], selected["positions"])
```

## OpenAI Python SDK

### Use FlashMEM through Completions

Run `python demo.py --mode openai --rate 0.30` against the server above. The following code uses the same `documents`, `questions` and `config` from the Python example.

```python
from openai import OpenAI

local = OpenAI(base_url=f"{config.server_url}/v1", api_key="EMPTY", max_retries=0)
rag = FlashMEM(documents, config=config, openai_client=local)
rag.save_kv()
print(rag.query(questions[0]["question"]))
```

The SDK sends FlashMEM parameters through `extra_body`. The following requests run selection on the server, save each passage once and read the cached passages in BM25 order for each question.

```python
def complete(text, max_tokens, **params):
    response = local.completions.create(
        model=config.model,
        prompt=text,
        temperature=0,
        max_tokens=max_tokens,
        stream=False,
        extra_body={"fusionrag_params": params},
    )
    return response.choices[0]


def select(text, **params):
    choice = complete(text, 1, flashmem_selection={"layers": "last_half", **params})
    result = choice.metadata["flashmem_selection"][0]
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


# Prepare each passage once, with the same boundaries used by FlashMEM.
handles = {}
for name, text in documents.items():
    chunk = f"{name}\n{text}\n\n"
    handles[name] = select(chunk, op="prepare")["chunk_id"]
    complete(chunk, 0, save_cache=True, prefix_prompt="",
             prefix_prompt_list=[], prompt_list=[chunk])

for item in questions:
    question = item["question"]
    passages = rag.retrieve(question, top_k=2)
    chunks = list(passages.values())
    scores = select(question, op="score", chunks=[handles[name] for name in passages],
                    rate=0.30, backend="triton", return_token_ids=False)
    prefix = "".join(chunks)
    suffix = f"Question: {question}\nAnswer:"
    choice = complete(
        prefix + suffix, 96, save_cache=False, rope=True, load_preprocess_cache=False,
        prefix_prompt=prefix, prefix_prompt_list=chunks, prompt_list=[*chunks, suffix],
        recompute_idx=scores["positions"],
    )
    print(choice.text, choice.metadata["cached_tokens"], choice.metadata["recomputation_rate"])
```

The native `POST /generate` interface takes the same `fusionrag_params` alongside `text` and `sampling_params`. Read metadata from `meta_info` on that route and `choices[0].metadata` on `/v1/completions`. Selector errors can appear inside `flashmem_selection[0]` even when HTTP succeeds.

### Use a standard Chat Completions provider

For ordinary RAG, set `OPENAI_API_KEY` and `OPENAI_MODEL` for your provider. Optionally set `OPENAI_BASE_URL` to its OpenAI-compatible API root. Running `python demo.py --mode chat` sends the selected passages and question to that provider. This path does not start SGLang or send cache parameters.

```python
import os
from openai import OpenAI

question = questions[1]["question"]
passages = FlashMEM(documents).retrieve(question, top_k=1)
response = OpenAI().chat.completions.create(
    model=os.environ["OPENAI_MODEL"],
    messages=[{"role": "user", "content": "".join(passages.values()) + question}],
)
print(response.choices[0].message.content)
```

## Verification

With `.[cpu,openai]` installed, run `python -m unittest discover -s tests`. The CPU tests build tiny Qwen2 and Qwen3 checkpoints locally and compare token scores with independent Transformers forward passes.

Use a dedicated server for the service test because it clears that worker's selector cache. The kernel and RoPE tests require CUDA. The two demo runs check the native and OpenAI-compatible KV paths.

```bash
python serving/tests/test_flashmem_selection_kernel.py
python serving/tests/test_flashmem_selection_rope.py
python serving/tests/test_flashmem_selection_service.py --url http://127.0.0.1:30014
python demo.py --mode reuse
python demo.py --mode openai
```

On an idle SM89 GPU, run `python serving/tests/test_flashmem_prefill.py` in the prepared environment. It checks the dense and split paths against FP32 attention, including shuffled KV slots, a partial query tile, the final layer and four-layer scoring. No model download is required.

## Source and license

The SGLang patch, runtime modules and GPU tests derive from SGLang and the FlashMEM serving implementation at revision `3819e51`. They follow the Apache License 2.0. See `serving/LICENSE` and `serving/NOTICE` for the upstream revision and modifications.
