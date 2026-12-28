<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/heading-logo-dark.svg">
    <img src="assets/brand/heading-logo.svg" width="300" alt="FlashMEM">
  </picture>
  <p><strong>Bridging Agent Memory and Efficient LLM Inference</strong></p>
  <p>
    <a href="https://arxiv.org/abs/2612.11982"><img src="https://img.shields.io/badge/arXiv-2612.11982-B31B1B?logo=arxiv&amp;logoColor=white" alt="FlashMEM paper on arXiv, 2612.11982"></a>
    <a href="https://github.com/kvcache-ai/FlashMEM"><img src="https://img.shields.io/badge/GitHub-kvcache--ai%2FFlashMEM-007EC6?logo=github&amp;logoColor=white" alt="FlashMEM on GitHub"></a>
  </p>
</div>

FlashMEM pairs compact, source-linked memory with efficient LLM serving in SGLang to help agents reason over long interaction histories.

**Demo Video** FlashMEM's performance with Qwen3-8B on RTX 4090D.

https://github.com/user-attachments/assets/3693df36-cd2c-42d5-bb11-c4c4c673b628

## 🚀 Why FlashMEM?

An agent must decide what to remember before it knows what it will be asked. Capturing every detail makes memory expensive to build and to read.

**A detail can stay in the original conversation if the agent knows where to find it.** FlashMEM builds compact summaries in one pass. The agent can reason from a summary or follow its links to the original evidence.

The same summaries recur across prompts, often in a different order. FlashMEM keeps persistent key-value (KV) states only for the summaries and reuses them even when the prompts share no prefix.

## Quick Start

### 1. Retrieve evidence locally

Run from the repository root with Python 3.10 or newer. The local BM25 retriever and offline evaluator use the standard library.

```bash
python demo.py --mode retrieve
```

In LoCoMo conversation `conv-44`, Andrew and Audrey discuss adopting a dog. BM25 retrieves the same two passages in reverse order for the second question. FlashMEM can reuse both passages even though the prompt prefix changes.

| LoCoMo question | Reference answer | Evidence |
| :--- | :--- | :--- |
| What type of dog was Andrew looking to adopt based on his living space? | smaller dog | `D5:3` |
| Where does Andrew want to live to give their dog a large, open space to run around? | near a park or woods | `D5:7` |

#### Try token selection on CPU

The draft model scores the retrieved passages and selects tokens to recompute. Run this step locally without a GPU or SGLang server.

```bash
python -m pip install -e '.[cpu]'
python demo.py --mode select --draft-device cpu --rate 0.30
```

The default draft is `Qwen/Qwen2.5-0.5B-Instruct`. Use `--draft-model` to supply a Qwen2 or Qwen3 model ID or local checkpoint.

### 2. Start SGLang

Use a Linux host with Python 3.12, Git, a CUDA toolchain and a BF16-capable NVIDIA GPU. The setup script prepares a pinned SGLang checkout in `build/sglang`. Run it once in a fresh environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
bash serving/prepare.sh
python -m pip install -e build/sglang/python -e '.[openai]'
CUDA_VISIBLE_DEVICES=0 bash serving/serve.sh
```

The launcher serves `Qwen/Qwen2.5-0.5B-Instruct` as `flashmem` on `127.0.0.1:30014`. Use `MODEL` to choose another Qwen2 or Qwen3 text checkpoint. See `serving/README.md` for the server settings and request format.

<details>
<summary>Full SGLang command used by the launcher</summary>

```bash
export CUDA_VISIBLE_DEVICES=0
export SGLANG_FLASHMEM_CACHE_SIZE_GB=1

python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --served-model-name flashmem \
    --host 127.0.0.1 --port 30014 \
    --tp-size 1 --dtype bfloat16 --attention-backend triton --page-size 1 \
    --max-running-requests 1 --max-total-tokens 16000 --schedule-policy fcfs \
    --chunked-prefill-size -1 --disable-overlap-schedule \
    --cuda-graph-bs 1 --cuda-graph-max-bs 1 \
    --enable-hierarchical-cache --hicache-ratio 2 --hicache-io-backend kernel \
    --hicache-write-policy write_back --disable-hicache-numa-detect
```

</details>

### 3. Save KV once and ask two questions

In a second terminal, activate the same environment and run the example.

```bash
source .venv/bin/activate
python demo.py --mode reuse --rate 0.30
```

By default, SGLang runs both selection and generation. Use `--draft-device cpu` or [`--draft-device cuda`](serving/README.md#qwen3-prefill-and-local-cuda-draft) with `reuse` or `openai` to run the draft locally. The SGLang reader still saves KV and generates answers.

In Python, `save_kv()` caches each passage independently. Each `query()` ranks passages and selects tokens in the retrieved order before generation.

```python
import json
from pathlib import Path
from flashmem import FlashMEM, FlashMEMConfig

sample = Path("examples/locomo")
documents = json.loads((sample / "passages.json").read_text(encoding="utf-8"))
questions = json.loads((sample / "questions.json").read_text(encoding="utf-8"))
config = FlashMEMConfig(server_url="http://127.0.0.1:30014", recompute_rate=0.30)
rag = FlashMEM(documents, config=config)
rag.save_kv()

for item in questions:
    answer = rag.query(item["question"], top_k=2)
    print(answer.sources, answer.text)
    print("Reference", item["answer"])
    print(answer.matched_tokens, answer.recomputed_tokens, answer.reused_tokens)
```

The three counts cover the retrieved documents. The question is always computed in full. Run `python demo.py --mode generate` for full prefill.

Set `draft_device="cpu"` or `draft_device="cuda"` in `FlashMEMConfig` for local selection. To inspect scores before saving KV, call `rag.select(questions[0]["question"])`.

After a worker restart or cache eviction, call `rag.save_kv(refresh=True)` to rebuild the cache.

### 4. Use the OpenAI Python SDK

For **KV reuse on the same SGLang worker**, run `python demo.py --mode openai` or pass an OpenAI client to FlashMEM. This uses `/v1/completions` with SGLang's `fusionrag_params` extension for both saving and reading.

```python
from openai import OpenAI

local = OpenAI(base_url="http://127.0.0.1:30014/v1", api_key="EMPTY")
rag = FlashMEM(documents, config=config, openai_client=local)
rag.save_kv()
answer = rag.query(questions[0]["question"])
print(answer.text, answer.reused_tokens)
```

For **standard Chat Completions**, set `OPENAI_API_KEY` and `OPENAI_MODEL` in your environment. Set `OPENAI_BASE_URL` to use a compatible provider. `python demo.py --mode chat` sends the question and retrieved text to that provider. Explicit KV control stays on the patched SGLang server.

```python
import os
from openai import OpenAI

question = questions[1]["question"]
passages = FlashMEM(documents).retrieve(question, top_k=2)
prompt = "".join(passages.values()) + f"Question: {question}\nAnswer:"
reply = OpenAI().chat.completions.create(
    model=os.environ["OPENAI_MODEL"],
    messages=[{"role": "user", "content": prompt}],
)
print(reply.choices[0].message.content)
```

## Evaluation

The offline evaluator computes token F1 from predictions and references, and semantic accuracy from saved judgments. The three synthetic examples below score 83.33% F1 and 66.67% accuracy.

```bash
python -m evaluation examples/qa.jsonl
```

`results/table2.csv` lists the scores, token counts and prediction paths for 27 configurations. For runs stored in the layout described in `results/README.md`, score one JSONL file or compare a directory against Table 2.

```bash
python -m evaluation results/qwen3-8b/locomo/flashmem.jsonl
python -m evaluation results/ --compare --output outputs/scores.json
```

`--compare` checks question counts and reports differences in percentage points.

## Results

### Answer quality and inference cost

Qwen3-8B (Table 2). On LoCoMo, KV reuse cuts prefill from 1.1k to 457 tokens per question.

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th colspan="3">LoCoMo</th>
      <th colspan="3">LongMemEval-S</th>
      <th colspan="3">HaluMem-Medium</th>
    </tr>
    <tr>
      <th>F1 ↑</th><th>Acc. ↑</th><th>Prefill ↓</th>
      <th>F1 ↑</th><th>Acc. ↑</th><th>Prefill ↓</th>
      <th>F1 ↑</th><th>Acc. ↑</th><th>Prefill ↓</th>
    </tr>
  </thead>
  <tbody>
    <tr align="right"><td align="left">Raw RAG</td>
      <td>32.64</td><td>49.14</td><td>3.6k</td>
      <td>26.47</td><td>51.00</td><td>8.6k</td>
      <td>23.87</td><td>65.56</td><td>3.6k</td>
    </tr>
    <tr align="right"><td align="left">SimpleMem</td>
      <td>42.78</td><td>50.78</td><td>16.2k</td>
      <td>25.43</td><td>30.40</td><td>17.3k</td>
      <td>23.87</td><td>53.85</td><td>5.0k</td>
    </tr>
    <tr align="right"><td align="left">LightMem</td>
      <td>39.27</td><td>44.61</td><td>3.0k</td>
      <td>25.89</td><td>51.00</td><td>1.1k</td>
      <td>19.89</td><td>71.30</td><td>4.4k</td>
    </tr>
    <tr align="right"><td align="left">MemoryOS</td>
      <td>37.69</td><td>42.87</td><td>5.9k</td>
      <td>30.56</td><td>47.60</td><td>8.5k</td>
      <td>15.21</td><td>72.72</td><td>6.6k</td>
    </tr>
    <tr align="right"><td align="left">A-MEM</td>
      <td>34.77</td><td>41.23</td><td>4.4k</td>
      <td>33.36</td><td>42.60</td><td>8.5k</td>
      <td>14.20</td><td>44.45</td><td>2.5k</td>
    </tr>
    <tr align="right"><td align="left">StructMem</td>
      <td>41.41</td><td>45.39</td><td>3.0k</td>
      <td>26.92</td><td>49.80</td><td>1.2k</td>
      <td>19.92</td><td>68.68</td><td>4.6k</td>
    </tr>
    <tr align="right"><td align="left"><strong>FlashMEM</strong></td>
      <td>47.46</td><td>62.92</td><td>1.1k</td>
      <td>44.41</td><td>61.40</td><td>1.6k</td>
      <td>38.75</td><td>74.94</td><td>1.1k</td>
    </tr>
    <tr align="right"><td align="left">FlashMEM†</td>
      <td>45.88</td><td>60.39</td><td>457</td>
      <td>40.97</td><td>60.40</td><td>749</td>
      <td>40.29</td><td>73.59</td><td>510</td>
    </tr>
    <tr align="right"><td align="left">FlashMEM‡</td>
      <td>43.79</td><td>54.28</td><td>459</td>
      <td>41.90</td><td>59.60</td><td>749</td>
      <td>36.90</td><td>73.69</td><td>470</td>
    </tr>
  </tbody>
</table>

F1 and accuracy are percentages. Prefill is the mean input token count per question, excluding cache hits.

† Reuse KV when answering. ‡ Reuse KV during both memory construction and answering.

### Quality and latency without PIC

All methods use Qwen3-8B and Qwen3-Embedding-0.6B on LoCoMo. Without position-independent caching (PIC), FlashMEM achieves a P95 time to first token (TTFT) of 7.69 s, a 1.31× speedup over LightMem.

TTFT is in seconds. Speedup is each method’s P95 divided by FlashMEM’s P95.

| Method | F1 ↑ | Acc. ↑ | Mean ↓ | P50 ↓ | P95 ↓ | P99 ↓ | P95 speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SimpleMem | 42.24 | 50.19 | 12.09 | 14.87 | 15.32 | 15.36 | 1.99× |
| LightMem | 39.42 | 43.96 | 8.30 | 9.65 | 10.10 | 10.15 | 1.31× |
| StructMem | 38.50 | 48.25 | 16.67 | 21.57 | 22.02 | 22.06 | 2.86× |
| MemoryOS | 39.25 | 44.16 | 24.51 | 31.62 | 34.00 | 34.04 | 4.42× |
| A-MEM | 44.47 | 53.44 | 23.97 | 31.46 | 31.90 | 33.22 | 4.15× |
| **FlashMEM** | 47.46 | 62.92 | 6.41 | 7.25 | 7.69 | 7.74 | 1.00× |

### PIC recomputation rate

Recomputing 30% of eligible cached tokens cuts P95 TTFT from 7.69 s to 2.42 s at 60.39% accuracy. Speedups are relative to full recomputation.

| Recompute | F1 ↑ | Acc. ↑ | Mean ↓ | P50 ↓ | P95 ↓ | P99 ↓ | P95 speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10% | 45.09 | 59.42 | 0.62 | 0.70 | 0.96 | 1.01 | 7.98× |
| 15% | 45.60 | 60.32 | 0.89 | 0.97 | 1.42 | 1.47 | 5.40× |
| **30%** | 45.88 | 60.39 | 1.66 | 1.84 | 2.42 | 2.47 | 3.18× |
| 45% | 45.88 | 61.49 | 2.76 | 3.49 | 3.94 | 3.98 | 1.95× |
| 60% | 46.04 | 62.53 | 3.31 | 3.04 | 4.73 | 4.78 | 1.62× |
| 80% | 46.66 | 62.66 | 4.85 | 5.36 | 5.94 | 5.98 | 1.30× |
| Full (100%) | 47.46 | 62.92 | 6.41 | 7.25 | 7.69 | 7.74 | 1.00× |

## Code Structure

```text
📦 .
├── 📁 flashmem
│   ├── __init__.py                # Python API
│   ├── rag.py                     # FlashMEM, FlashMEMConfig and Answer
│   ├── retrieval.py               # In-memory BM25 passage ranking
│   ├── draft.py                   # Local Qwen projections and document cache
│   ├── cpu_draft.py               # PyTorch token scoring
│   ├── cuda_draft.py              # Batched Triton scoring and query graphs
│   └── client.py                  # Native SGLang and OpenAI Completions
├── 📁 agent
│   ├── __init__.py                # MemoryStore interface
│   ├── types.py                   # Sources, memories and evidence
│   ├── 📁 construction            # MemoryBuilder interface
│   └── 📁 retrieval               # MemoryRetriever interface
├── 📁 serving
│   ├── prepare.sh                 # Prepare the pinned SGLang runtime
│   ├── serve.sh                   # Launch a single Qwen worker
│   ├── sglang.patch               # Request handling and scheduling
│   ├── 📁 sglang
│   │   ├── 📁 models              # Query-guided token selection
│   │   ├── 📁 mem_cache           # Document KV storage and loading
│   │   └── 📁 layers/attention    # Triton scoring kernels
│   └── 📁 tests                   # CUDA and live server checks
├── 📁 evaluation
│   ├── __main__.py                # Evaluate one file or compare runs
│   ├── metrics.py                 # Token F1 and semantic accuracy
│   └── export.py                  # Export per-question predictions
├── 📁 examples
│   ├── 📁 locomo                  # Dialogue passages, questions and evidence
│   └── qa.jsonl                   # Three offline evaluation examples
├── 📁 results
│   ├── README.md                  # Benchmarks and prediction layout
│   └── table2.csv                 # Paper scores and token counts
├── 📁 assets/brand                # FlashMEM icon and light/dark wordmarks
├── 📁 tests                       # CPU tests for clients and metrics
├── demo.py                        # Retrieval, KV reuse and Chat Completions
└── pyproject.toml                 # Installable Python client
```

Run `python -m unittest discover -s tests -v` for the CPU tests. The GPU checks are described in `serving/README.md`.

## Citation

```bibtex
@article{shen2026flashmem,
  title   = {{FlashMEM}: Bridging Agent Memory and Efficient LLM Inference},
  author  = {Shen, Huanming and Xu, Mengyao and Wang, Jiahao and Zhang, Yifan
             and Chen, Hongtao and Lin, Chen and Li, Peilin and Yuan, Ziwei
             and Wu, Yongwei and Zhang, Mingxing},
  journal = {arXiv preprint arXiv:2612.11982},
  year    = {2026}
}
```

## Acknowledgments and License

FlashMEM builds on SGLang. We thank the authors of LoCoMo, LongMemEval and HaluMem for their benchmarks.

The MIT license covers FlashMEM software except for the SGLang-derived files, which follow Apache 2.0. See `LICENSE`, `serving/LICENSE` and `serving/NOTICE`. The LoCoMo excerpt in `examples/locomo/` is licensed under CC BY-NC 4.0. See `examples/locomo/README.md` for attribution. The preprint, figures and other benchmark data retain their respective terms.
