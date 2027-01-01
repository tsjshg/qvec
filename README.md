# qvec: document vectors made of answers to questions

<img src="docs/icon.png" alt="qvec icon: a page whose lines are questions, each with a bar showing its answer" width="130" align="right">

**qvec** represents a document by its answers to a fixed set of human-readable questions.
A *decision model* — a non-generative model that returns calibrated probabilities over the options of a question
(here TypeSafe Jev, `jev-1.13.0`) — answers every question for every document and every query, and the
probabilities, after a small expansion, are the vector's dimensions.

![The idea of qvec: ask a text a fixed list of questions; the answers, in order, are its vector, so every dimension has a name](docs/idea.svg)

Because every dimension has a name, every similarity splits exactly into per-question contributions.
In the example below, BM25 confuses two episodes of the same series, and qvec shows why the correct one is closer
(`python3 locov1.py explain --task summscreen --query 124 --against bm25`):

![How qvec explains a match: the answers of a query, the correct transcript and BM25's top transcript, and each question's contribution to the cosine gap](docs/overview.svg)

This repository contains the code, questions, prompts and decision-model answers for the paper
*Asking Documents Questions: Interpretable Decision-Model Vectors that Complement Lexical and Dense Retrieval*
(WSDM 2027, to appear; see [Citation](#citation)).

**Where to go next**

- **See how it works on an example:** the [walkthrough](docs/walkthrough.md) follows one report step by step, from the questions to the fused ranking.
- **Supporting data for the paper:** the [supplement](docs/supplement.md) has the full tables, the significance tests, and details on the questions, splits, and cost.

## Results

Two long-document tasks from LoCoV1, where a summary retrieves its source document
(test split; fusion adds per-query z-scored similarities with equal weight):

| Recall@1 | SummScreenFD (338) | GovReport (972) |
|---|---|---|
| qvec alone (zcos) | .828 | .896 |
| BM25 / + qvec | .947 / **.973** | .958 / .977 |
| Qwen3-Embedding-0.6B / + qvec | .911 / .941 | .962 / **.981** |
| GTE-ModernColBERT-v1 / + qvec | .970 / **.973** | .957 / .975 |
| all three / + qvec | .967 / .979 | .973 / .984 |

qvec alone trails the established retrievers, but adding it raises Recall@1 of all three on both tasks, significantly
(exact McNemar test) except for ColBERT on SummScreenFD. Fusing two established retrievers rarely improves significantly over the stronger one.
BM25 + qvec is on par with ColBERT on SummScreenFD and better on GovReport, and its score splits by word and question.
The gains largely remain when qvec, like the neural baselines, reads only the first 8,192 tokens of each
document: one of the five significant gains is lost.
See the [supplement](docs/supplement.md) for all results.

## Quick start: reproduce the tables

The released answers and baseline scores are enough; no download and no API key are needed.

```bash
pip install -r requirements.txt
python3 locov1.py table --task summscreen      # Table 2 (SummScreenFD)
python3 locov1.py table --task govreport       # Table 2 (GovReport)
python3 locov1.py rescued --task govreport     # misses of each baseline that qvec ranks first
python3 locov1.py explain --task summscreen --query 124 --against bm25   # Table 3
python3 truncation.py table --task govreport   # fusion when qvec also reads only 8,192 tokens
python3 truncation.py repeat --task govreport  # how much answers change when a text is asked again
```

## How the vectors are built (`qvec.py`)

- **Questions.** Yes/no questions (`noul`: one dimension, P(yes)), choice questions (`choice`: one dimension per option),
  and ordered questions (`score`, or `choice` with `ordered`: thermometer dimensions P(level ≥ k), so confusing
  neighbouring levels costs little). Options listed under `null` ("none", "not stated") get no dimension; their
  probability scales the question's other dimensions toward zero, so two documents that both say nothing are not similar
  for that reason.
- **Standardization.** `zcos` standardizes every dimension (agreement on a rare option counts strongly; best alone);
  `gzcos` scales each question to the weight of one yes/no question (best for fusion). Documents and queries are
  standardized separately, because the model answers a long document and a short summary differently.
- **Similarity** is the cosine of the standardized vectors, and `qvec.contributions` splits it by question.

Using it on your own collection takes a question file and the decision model's answers:

```python
import numpy as np, qvec
qs = qvec.load_questions("my_questions.json")         # {id: {"instructions", "criteria", "type"?, "null"?}}
qids = list(qs)
P, K, cols, col_q = qvec.expand(qs, qids, answers)    # answers: one {question id: stored answer} per document
Z = qvec.unit(qvec.standardize(P, K, col_q, "zcos")[0])
S = Z @ Z.T                                           # document x document similarity
why = qvec.contributions(Z[0], Z[1], Z[2], col_q, len(qids))   # why doc 1 is closer to doc 0 than doc 2 is
```

## Repository layout

For a picture of how the parts fit together, see the [map in the walkthrough](docs/walkthrough.md#the-repository-at-a-glance).

| Path | Contents |
|---|---|
| `qvec.py` | Expansion, standardization, contributions, and the decision-model client |
| `locov1.py` | The experiments: `download`, `prepare`, `jev`, `screen`, `select`, `table`, `rescued`, `explain` |
| `truncation.py` | The 8,192-token experiment and the repeated-answer check: `table`, `repeat`, `ask` |
| `cost.py` | Measures the cost and response time of the decision model (Table 1) |
| `baselines.py` | BM25, Qwen3-Embedding-0.6B and GTE-ModernColBERT-v1 |
| `tasks/<task>/questions/` | The drafted questions and the selected sets (see below) |
| `tasks/<task>/data/splits.json` | Document ids of the dev / tune / eval splits, in row order |
| `tasks/<task>/data/jev_<split>.jsonl` | Decision-model answers: `{"id", "kind": "doc" or "sum", "scores": {question id: answer}}`. A yes/no answer is P(yes); a choice answer is `{"probabilities": {option: p}, "confidence": c}` (options with probability 0 omitted) |
| `tasks/<task>/data/jev_eval_8k.jsonl` | Answers for the eval documents longer than 8,192 tokens, cut to 8,192 tokens |
| `tasks/<task>/data/jev_eval_repeat.jsonl` | Answers for 30 eval documents of up to 8,192 tokens, asked a second time without cutting |
| `tasks/<task>/data/sims_<split>_<method>.npy` | Baseline similarities, summaries (rows) x documents (columns), in `splits.json` order. `colbert` is the standard query-to-document score; `colbert_bidir` averages both directions ([why](docs/supplement.md#10-colbert-one-direction-or-both)) |
| `prompts/question_design/` | The verbatim prompts with which an LLM agent drafted the questions |

The [supplement](docs/supplement.md#6-question-sets-selection-and-splits) describes the question sets, how they were selected, and the splits.

## Rebuilding from the source datasets

```bash
python3 locov1.py download --task govreport     # LoCoV1 (test) and SCROLLS (train, test) from Hugging Face
python3 locov1.py prepare --task govreport      # dev / tune / eval; checks the ids against splits.json
pip install -r requirements-baselines.txt
python3 baselines.py --task govreport run --split eval --method colbert
python3 locov1.py jev --task govreport --split eval            # needs TYPESAFE_API_KEY (environment or .env)
python3 locov1.py select --task govreport --qfile candidates_r1.json --out my_selection.json
python3 truncation.py ask --task govreport                     # documents cut to 8,192 tokens
```

- The SCROLLS download for GovReport is about 1 GB.
- Asking everything again takes about 31M (SummScreenFD) and 290M (GovReport) input tokens over all three splits. `jev` only asks
  for answers that are missing, so you can add questions to an existing file.
- The decision model's answers can vary slightly between calls, so a fresh run will not match the released answers exactly.
- More on [cost](docs/supplement.md#8-cost-and-response-time-table-1) and [how the questions were asked](docs/supplement.md#9-how-the-decision-model-was-asked).

## Citation

```bibtex
@inproceedings{tsuji2027qvec,
  author    = {Shingo Tsuji},
  title     = {Asking Documents Questions: Interpretable Decision-Model Vectors that Complement Lexical and Dense Retrieval},
  booktitle = {Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining (WSDM '27)},
  year      = {2027},
  publisher = {ACM},
  doi       = {10.1145/3862322.3877485}
}
```

## Licenses and data sources

- **Code**: MIT (`LICENSE`).
- **Questions, prompts, decision-model answers, baseline similarity matrices and split lists**: CC BY 4.0
  (`LICENSE-DATA.md`). The answers were produced by an AI model (TypeSafe Jev, `jev-1.13.0`).
- **No source text is included.** `download` fetches it from the original datasets, which have their own terms:
  LoCoV1 (Saad-Falcon et al., 2024; `hazyresearch/LoCoV1-Documents`, `hazyresearch/LoCoV1-Queries`),
  SCROLLS (Shaham et al., 2022; `tau/scrolls`), GovReport (Huang et al., 2021; CC BY 4.0) and
  SummScreen (Chen et al., 2022). Please cite the original datasets if you use them.

## Use of AI tools

The questions were drafted by an LLM agent (Claude Opus 5.5) with the prompts in `prompts/question_design/`;
the code was written with an AI coding assistant (Claude Code) under the authors' direction.
