# LoCoMo dialogue sample

The sample comes from [LoCoMo](https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json), conversation `conv-44`, session 5. Andrew and Audrey discuss adopting a dog.

| File | Source in `conv-44` | Preparation |
| --- | --- | --- |
| `passages.json` | `conversation.session_5` | All 22 turns in chronological order. Each passage contains four turns, except the last two-turn passage. |
| `questions.json` | `qa[66:68]` (zero-based) | Two questions with reference answers, evidence IDs and categories. |

The passage keys give the first and last dialogue IDs. Each line preserves the original speaker and text joined by `: `. Image metadata is omitted. The demo indexes only `passages.json` and displays the reference answers after retrieval or generation.

## Attribution

LoCoMo is from *Evaluating Very Long-Term Conversational Memory of LLM Agents* by Adyasha Maharana, Dong-Ho Lee, Sergey Tulyakov, Mohit Bansal, Francesco Barbieri and Yuwei Fang (2024). The two JSON files follow the [upstream license](https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/LICENSE.txt), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
