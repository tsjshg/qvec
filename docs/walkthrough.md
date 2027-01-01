# Walkthrough: one report, from questions to ranking

This page follows a single example through the whole method: one government report and its summary, the questions
asked about both, the vectors, their similarity, and the fusion with BM25.

Every number comes from the files in this repository. No download and no API key are needed: install
`requirements.txt`, start Python in the repository root, and paste the code blocks in order.

**Contents:** [The repository](#the-repository-at-a-glance) ·
[1. Questions and answers](#1-questions-and-answers) ·
[2. From answers to numbers](#2-from-answers-to-numbers-expand) ·
[3. Standardization](#3-standardization-standardize) ·
[4. Similarity](#4-similarity-unit-and-a-dot-product) ·
[5. Explanation](#5-explanation-contributions) ·
[6. Fusion](#6-fusion-with-bm25) ·
[7. All queries](#7-all-queries-table-2)

## The repository at a glance

![Map of this repository: three scripts make the data, qvec.py turns questions and answers into vectors, and locov1.py combines them with the baseline similarities](repository.svg)

The answers and the baseline similarities are included, so the blue-outlined parts run as they are. The method itself is
`qvec.py`, which knows nothing about the two datasets; `locov1.py` contains the experiments of the paper
(also `download`, `prepare`, `screen` and `select`, which are not in the map).

## 1. Questions and answers

The task (GovReport): given the summary of a U.S. government report, find the report among 972.

Our example is row 54 of the test split, a short Congressional Research Service report about Fire Management
Assistance Grants, which help states pay for fighting wildfires. The report explains, as questions and answers, how
a state requests a grant, how requests are evaluated, and what assistance is available. Its summary says what the
grants are, who decides on them, and that state and local governments pay 25% of the cost.

The decision model answered the same 98 questions about the report and about the summary. Some of them (questions shortened):

![Answers about the report and its summary: they agree on the main subject, the summary is silent on some details, and most answers are no for both](walkthrough_answers.svg)

- **The main subject agrees**, although the report is about 16 times longer than the summary.
- **The summary leaves things out**, so some answers differ.
- **Most answers are "no"**: 70 of the 89 yes/no questions have a probability below 0.1 for the report.

```python
import numpy as np, locov1, qvec

task = locov1.Task("govreport")
qs, qids, ids = task.questions(), task.qset(None), task.ids("eval")
answers = task.scores("eval")                     # {(document id, "doc" or "sum"): {question id: answer}}
report, summary = answers[(ids[54], "doc")], answers[(ids[54], "sum")]

report["t_disaster_emergency"]                    # 0.98
report["ch_lead_agency"]["probabilities"]         # {'fema': 1.0}
summary["ch_period"]["probabilities"]             # {..., 'y2018_later': 0.05, 'cannot_tell': 0.69}
```

## 2. From answers to numbers (`expand`)

`expand` writes the answers in a fixed order: 98 questions become 476 dimensions. It returns the values `P` and, for
each dimension, how much the question was answered at all, `K` (ω in the paper).

| Question | Answer | `P` | `K` |
|---|---|---|---|
| Yes/no: main subject disasters? | 0.98 | `0.98` (one dimension) | 1 |
| Choice: main agency? | FEMA 1.00 | `1.00` for FEMA, `0` for every other agency | 1 |
| Ordered: when written? (report) | 2018 or later 0.65, 2015–2017 0.34, 2012–2014 0.01 | `0.99` for "2015 or later", `0.65` for "2018 or later", ... | 1 |
| Ordered: when written? (summary) | cannot tell 0.69, ... | `0.16` for "2018 or later" (its share of the remaining 0.31) | 0.31 |

```python
P, K, cols, col_q = qvec.expand(qs, qids, [answers[(i, "doc")] for i in ids])     # the 972 reports
Ps, Ks, _, _      = qvec.expand(qs, qids, [answers[(i, "sum")] for i in ids])     # the 972 summaries
P.shape                                           # (972, 476)
fire = cols.index(("t_disaster_emergency", None))
late = cols.index(("ch_period", ">=y2018_later"))
P[54, fire], Ps[54, late].round(2), Ks[54, late].round(2)     # 0.98, 0.16, 0.31
```

The code calls the dimensions *columns*, because they are the columns of `P`.

## 3. Standardization (`standardize`)

Each value becomes its distance from the mean of the collection, divided by a scale, times `K`: `(P - mean) / scale * K`.

For the report:

| Dimension | `P` | Mean of 972 reports | `zcos` | `gzcos` |
|---|---|---|---|---|
| Main subject disasters? | 0.98 | 0.039 | 7.44 | 7.44 |
| Main subject taxes? | 0.01 | 0.044 | −0.23 | −0.23 |
| Main agency: FEMA | 1.00 | 0.018 | 7.46 | 1.09 |

- A rare "yes" becomes a large value, and a common "no" stays near zero.
- `zcos` scales every dimension separately. `gzcos` scales all dimensions of a question together, so that each question
  weighs as much as one yes/no question; hence the difference for FEMA. We use `zcos` for qvec alone and `gzcos` for fusion.
- Reports and summaries are standardized separately, because the model answers long and short texts differently.

```python
Z  = qvec.standardize(P,  K,  col_q, "gzcos")[0]
Zs = qvec.standardize(Ps, Ks, col_q, "gzcos")[0]
Z[54, fire].round(2)                              # 7.44
```

## 4. Similarity (`unit` and a dot product)

Each vector is divided by its length. The cosine similarity is then the sum of the products, dimension by dimension.
For "main subject disasters?":

- report: 7.443 / 10.90 = 0.683
- summary: 7.177 / 10.93 = 0.657
- product: 0.683 × 0.657 = **0.448**

Adding the products of all 476 dimensions gives **0.937**.

```python
D, Q = qvec.unit(Z), qvec.unit(Zs)
(D[54, fire] * Q[54, fire]).round(3)              # 0.448
(D[54] @ Q[54]).round(3)                          # 0.937
```

## 5. Explanation (`contributions`)

Because the similarity is a sum, it can be split by question:

![Contributions of the questions to the similarity 0.937; the question about disasters contributes 0.448](walkthrough_contributions.svg)

(The rounded values in the figure add up to 0.936.)

The same works for the difference between two documents. BM25's second choice for this query is report 358, about the
federal Disaster Relief Fund. It is also about disasters, so its similarity is high (0.780), but the fire report is closer:

```python
gap = qvec.contributions(Q[54], D[54], D[358], col_q, len(qids))
gap.sum().round(3)                                # 0.157 = 0.937 - 0.780
[(qids[j], gap[j].round(3)) for j in np.argsort(-gap)[:2]]
# [('t_natural_resources', 0.05), ('c_options_for_congress', 0.041)]
```

The largest difference is "Is the main subject of this document the management of public lands, parks, wildlife, or water
resources?": 0.53 for the summary, 0.34 for the fire report, 0.02 for report 358. From the command line:

```bash
python3 locov1.py explain --task govreport --query 54 --against bm25 --how gzcos
```

## 6. Fusion with BM25

BM25 scores and cosines are on different scales: for this query, the correct report gets 152.9 from BM25 and 0.937 from qvec.
So each method's scores are first standardized over the 972 reports, separately for each query, and then added:

- BM25: (152.9 − 20.2) / 11.4 = 11.63
- qvec: (0.937 + 0.002) / 0.147 = 6.37
- sum: **18.00** (report 358, in second place: 11.31)

```python
bm25 = task.baseline("eval", "bm25")              # 972 summaries x 972 reports
qv = Q @ D.T
fused = locov1.zrow(bm25) + locov1.zrow(qv)
fused[54, [54, 358]].round(2)                     # [18.  , 11.31]
```

Every method already ranks the fire report first, so fusion changes nothing here. It matters when a method is undecided.
Query 266 is the summary of a short report that lists cybersecurity bills and hearings:

| Report | BM25 | qvec | Sum |
|---|---|---|---|
| **266: cybersecurity bills and hearings (correct)** | 3.89 (4th) | 6.28 | **10.17 (1st)** |
| 257: suspension of the rules in the House | 3.90 | 2.35 | 6.25 |
| 74: the President's and Vice President's terms of office | 3.98 (1st) | 2.25 | 6.24 |
| 63: the Congressional Gold Medal | 3.94 | 2.16 | 6.10 |

BM25 gives all four almost the same score. For qvec, only the correct report is about cybersecurity, and that decides.

```python
fused[266, [266, 257, 74, 63]].round(2)           # [10.17,  6.25,  6.24,  6.1 ]
```

## 7. All queries (Table 2)

Counting how often the correct report comes first, over all 972 summaries:

| | Recall@1 | Not ranked first |
|---|---|---|
| BM25 | 0.958 | 41 |
| BM25 + qvec | **0.977** | **22** |

Fusion moves 20 correct reports up to first place and 1 down from it (`1/20` in the table). If fusion had no effect, ups and
downs would be equally likely, and the exact McNemar test gives p < .001 for 20 against 1. Ties get the average rank,
so two documents that share the best score both count as not ranked first.

```python
before, after = locov1.metrics(bm25), locov1.metrics(fused)
before["R@1"], after["R@1"]                       # 0.958, 0.977 (rounded)
locov1.mcnemar(before["rank"] == 1, after["rank"] == 1)[:2]    # (1, 20)
```

The full table, and the same analysis for SummScreenFD:

```bash
python3 locov1.py table --task govreport
python3 locov1.py table --task summscreen
```

All results, with the remaining baselines and checks, are in the [supporting data](supplement.md).
To use the method on your own documents, see [How the vectors are built](../README.md#how-the-vectors-are-built-qvecpy).

---

The example report is part of GovReport (Huang et al., 2021; CC BY 4.0). This page describes it in our own words; the text itself
is not in this repository, and `python3 locov1.py download --task govreport` followed by `prepare` fetches it.
