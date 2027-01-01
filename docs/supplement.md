# Supporting data for the paper

Full versions of the results in *Asking Documents Questions: Interpretable Decision-Model Vectors that Complement Lexical
and Dense Retrieval* (WSDM 2027), with the command that reproduces each one. The paper itself reports a selection.
Except for section 8, everything is computed from the files in this repository, without downloads or an API key.
New to the method? Start with the [walkthrough](walkthrough.md).

**Contents:** [1. Full results](#1-full-results-table-2) ·
[2. Significance](#2-significance-and-multiple-comparisons) ·
[3. Missed queries](#3-queries-that-a-baseline-misses) ·
[4. Shorter input](#4-documents-cut-to-8192-tokens) ·
[5. Question types](#5-yesno-and-choice-questions) ·
[6. Questions and splits](#6-question-sets-selection-and-splits) ·
[7. Documents and summaries](#7-how-well-a-document-and-its-summary-agree) ·
[8. Cost and time](#8-cost-and-response-time-table-1) ·
[9. Asking the decision model](#9-how-the-decision-model-was-asked) ·
[10. ColBERT scoring](#10-colbert-one-direction-or-both)

Common to all tables: each query is a summary, and the only relevant document is its source. *a/b* counts the queries that only
the baseline (a) or only the fusion (b) ranks first; *p* is the exact two-sided McNemar test, uncorrected. Tied documents share their average rank.

## 1. Full results (Table 2)

![Recall@1 of BM25, Qwen3, ColBERT and the fusion of all three, alone and after adding qvec, on both tasks; qvec raises every one](supplement_gains.svg)

Compared with Table 2 of the paper, these tables add Recall@5 and Recall@10, qvec alone with `gzcos`, fusion with `zcos`,
and BM25 with qvec against ColBERT, a comparison we made only after seeing the test results.
In fusion, `gzcos` gives a higher Recall@1 than `zcos` in all six cases.
With `zcos`, Recall@1 rises in five of the six cases, and only the gain of BM25 on GovReport is significant (ColBERT on GovReport: p = .0501).
ColBERT uses the standard query-to-document MaxSim; [section 10](#10-colbert-one-direction-or-both) shows what changes with both directions.

**SummScreenFD** (338 queries, 78 questions, 230 dimensions)

| | MRR | Recall@1 | Recall@5 | Recall@10 | a/b | p |
|---|---|---|---|---|---|---|
| qvec (zcos) | .890 | .828 | .970 | .997 |  | |
| qvec (gzcos) | .827 | .760 | .923 | .959 |  | |
| BM25 | .967 | .947 | .985 | .994 |  | |
| Qwen3 | .944 | .911 | .988 | .997 |  | |
| ColBERT | .980 | .970 | .988 | .997 |  | |
| *fusion with qvec (gzcos), compared with the partner alone* | | | | | | |
| + BM25 | .981 | .973 | .991 | 1.000 | 0/9 | .004 |
| + Qwen3 | .964 | .941 | .997 | .997 | 5/15 | .041 |
| + ColBERT | .981 | .973 | .991 | .997 | 2/3 | 1.000 |
| *fusion with qvec (zcos), compared with the partner alone* | | | | | | |
| + BM25 | .976 | .964 | .991 | 1.000 | 1/7 | .070 |
| + Qwen3 | .962 | .935 | .997 | 1.000 | 6/14 | .115 |
| + ColBERT | .977 | .962 | .997 | 1.000 | 6/3 | .508 |
| *fusion of established retrievers, compared with the stronger one* | | | | | | |
| BM25+Qwen3 | .979 | .964 | .994 | 1.000 | 2/8 | .109 |
| BM25+ColBERT | .976 | .964 | .988 | .997 | 4/2 | .688 |
| Qwen3+ColBERT | .980 | .964 | .997 | .997 | 5/3 | .727 |
| All three | .980 | .967 | .994 | 1.000 |  | |
| All three + qvec (gzcos) | .986 | .979 | .997 | 1.000 | 0/4 | .125 |
| *BM25 with qvec (gzcos), compared with ColBERT alone* | | | | | | |
| BM25 + qvec (gzcos) | .981 | .973 | .991 | 1.000 | 3/4 | 1.000 |

**GovReport** (972 queries, 98 questions, 476 dimensions)

| | MRR | Recall@1 | Recall@5 | Recall@10 | a/b | p |
|---|---|---|---|---|---|---|
| qvec (zcos) | .937 | .896 | .990 | .998 |  | |
| qvec (gzcos) | .937 | .896 | .987 | .997 |  | |
| BM25 | .978 | .958 | 1.000 | 1.000 |  | |
| Qwen3 | .981 | .962 | 1.000 | 1.000 |  | |
| ColBERT | .977 | .957 | .999 | 1.000 |  | |
| *fusion with qvec (gzcos), compared with the partner alone* | | | | | | |
| + BM25 | .989 | .977 | 1.000 | 1.000 | 1/20 | <.001 |
| + Qwen3 | .990 | .981 | 1.000 | 1.000 | 2/21 | <.001 |
| + ColBERT | .987 | .975 | 1.000 | 1.000 | 3/21 | <.001 |
| *fusion with qvec (zcos), compared with the partner alone* | | | | | | |
| + BM25 | .988 | .976 | .999 | 1.000 | 2/20 | <.001 |
| + Qwen3 | .984 | .970 | .999 | 1.000 | 12/20 | .215 |
| + ColBERT | .984 | .969 | .999 | 1.000 | 10/22 | .050 |
| *fusion of established retrievers, compared with the stronger one* | | | | | | |
| BM25+Qwen3 | .985 | .969 | 1.000 | 1.000 | 14/21 | .311 |
| BM25+ColBERT | .985 | .969 | 1.000 | 1.000 | 6/17 | .035 |
| Qwen3+ColBERT | .986 | .972 | 1.000 | 1.000 | 8/18 | .076 |
| All three | .987 | .973 | 1.000 | 1.000 |  | |
| All three + qvec (gzcos) | .992 | .984 | 1.000 | 1.000 | 1/11 | .006 |
| *BM25 with qvec (gzcos), compared with ColBERT alone* | | | | | | |
| BM25 + qvec (gzcos) | .989 | .977 | 1.000 | 1.000 | 15/35 | .007 |

```bash
python3 locov1.py table --task summscreen
python3 locov1.py table --task govreport
python3 locov1.py table --task summscreen --split tune     # the tuning split, where zcos is slightly ahead in fusion
```

## 2. Significance and multiple comparisons

The main claim rests on six tests: three baselines on two tasks, each compared with its fusion with qvec (`gzcos`).
Five are below 0.05 uncorrected, and four remain below 0.05 after Holm correction for six tests:

| | a/b | p | Holm-corrected p |
|---|---|---|---|
| GovReport: BM25 + qvec | 1/20 | <.001 | <.001 |
| GovReport: Qwen3 + qvec | 2/21 | <.001 | <.001 |
| GovReport: ColBERT + qvec | 3/21 | <.001 | .001 |
| SummScreenFD: BM25 + qvec | 0/9 | .004 | .012 |
| SummScreenFD: Qwen3 + qvec | 5/15 | .041 | .083 |
| SummScreenFD: ColBERT + qvec | 2/3 | 1.000 | 1.000 |

```python
import numpy as np, locov1
p = {}
for name in ("summscreen", "govreport"):
    S = locov1.all_sims(locov1.Task(name), "eval")[-1]
    for m in locov1.BASELINES:
        alone = locov1.metrics(S[m])["rank"] == 1
        fused = locov1.metrics(locov1.zrow(S[m]) + locov1.zrow(S["qvec_gzcos"]))["rank"] == 1
        p[name, m] = locov1.mcnemar(alone, fused)[2]
holm = 0
for k, key in enumerate(sorted(p, key=p.get)):
    holm = min(1, max(holm, p[key] * (len(p) - k)))
    print(key, f"p = {p[key]:.2g}, Holm = {holm:.2g}")
```

## 3. Queries that a baseline misses

Except for ColBERT on SummScreenFD, most queries that a baseline does not rank first are ones that qvec alone (`zcos`) ranks first.
The fusion (`gzcos`) keeps many, but not all, of them.

| | SummScreenFD: missed | qvec ranks first | of those, fusion too | both miss | GovReport: missed | qvec ranks first | of those, fusion too | both miss |
|---|---|---|---|---|---|---|---|---|
| BM25 | 18 | 11 | 8 | 7 | 41 | 30 | 16 | 11 |
| Qwen3 | 30 | 23 | 13 | 7 | 37 | 29 | 19 | 8 |
| ColBERT | 10 | 4 | 3 | 6 | 42 | 32 | 18 | 10 |

These queries are also harder for qvec: its Recall@1 on them is 0.40–0.78, against 0.83 (SummScreenFD) and 0.90 (GovReport) on all queries.

```bash
python3 locov1.py rescued --task summscreen --list      # --list also prints the query numbers
python3 locov1.py rescued --task govreport --list
```

## 4. Documents cut to 8,192 tokens

Does qvec gain only by reading more text? The decision model reads up to 32k tokens, but Qwen3 and ColBERT read only the first
8,192. We therefore asked the questions again with every longer document cut to 8,192 tokens (177 of 338 transcripts,
601 of 972 reports). With `gzcos`, every fusion but one is still better than the baseline alone
(ColBERT on SummScreenFD: .967 against .970), and four of the five significant gains remain.

**SummScreenFD**

| | full: MRR | Recall@1 | a/b | p | cut: MRR | Recall@1 | a/b | p |
|---|---|---|---|---|---|---|---|---|
| qvec (zcos) | .890 | .828 | | | .890 | .828 | | |
| qvec (gzcos) | .827 | .760 | | | .793 | .707 | | |
| *fusion with qvec (gzcos), compared with the partner alone* | | | | | | | | |
| + BM25 | .981 | .973 | 0/9 | .004 | .979 | .970 | 1/9 | .021 |
| + Qwen3 | .964 | .941 | 5/15 | .041 | .962 | .938 | 5/14 | .064 |
| + ColBERT | .981 | .973 | 2/3 | 1.000 | .978 | .967 | 4/3 | 1.000 |
| *fusion with qvec (zcos), compared with the partner alone* | | | | | | | | |
| + BM25 | .976 | .964 | 1/7 | .070 | .977 | .967 | 1/8 | .039 |
| + Qwen3 | .962 | .935 | 6/14 | .115 | .960 | .932 | 6/13 | .167 |
| + ColBERT | .977 | .962 | 6/3 | .508 | .976 | .962 | 6/3 | .508 |

**GovReport**

| | full: MRR | Recall@1 | a/b | p | cut: MRR | Recall@1 | a/b | p |
|---|---|---|---|---|---|---|---|---|
| qvec (zcos) | .937 | .896 | | | .930 | .884 | | |
| qvec (gzcos) | .937 | .896 | | | .929 | .883 | | |
| *fusion with qvec (gzcos), compared with the partner alone* | | | | | | | | |
| + BM25 | .989 | .977 | 1/20 | <.001 | .988 | .976 | 3/21 | <.001 |
| + Qwen3 | .990 | .981 | 2/21 | <.001 | .990 | .979 | 4/21 | <.001 |
| + ColBERT | .987 | .975 | 3/21 | <.001 | .985 | .971 | 4/18 | .004 |
| *fusion with qvec (zcos), compared with the partner alone* | | | | | | | | |
| + BM25 | .988 | .976 | 2/20 | <.001 | .985 | .971 | 7/20 | .019 |
| + Qwen3 | .984 | .970 | 12/20 | .215 | .984 | .968 | 12/18 | .362 |
| + ColBERT | .984 | .969 | 10/22 | .050 | .982 | .964 | 11/18 | .265 |

```bash
python3 truncation.py table --task summscreen
python3 truncation.py table --task govreport
```

## 5. Yes/no and choice questions

qvec alone with only one kind of question. Each kind works, and together they work better.

| | Questions | Dimensions | MRR | Recall@1 |
|---|---|---|---|---|
| SummScreenFD: yes/no only | 69 | 69 | .748 | .642 |
| SummScreenFD: choice only | 9 | 161 | .719 | .583 |
| SummScreenFD: both | 78 | 230 | .890 | .828 |
| GovReport: yes/no only | 89 | 89 | .906 | .847 |
| GovReport: choice only | 9 | 387 | .889 | .820 |
| GovReport: both | 98 | 476 | .937 | .896 |

```python
import locov1, qvec
t = locov1.Task("govreport")                            # or "summscreen"
qs, qids = t.questions(), t.qset()
yes_no = [q for q in qids if qvec.qtype(qs[q]) == "noul"]
choice = [q for q in qids if q not in yes_no]
for sub in (yes_no, choice, qids):
    _, D, Q = locov1.matrices(t, "eval", sub, qs)
    r = locov1.metrics(locov1.qvec_sims(Q, D, "zcos"))
    print(len(sub), D.P.shape[1], f"{r['MRR']:.3f} {r['R@1']:.3f}")
```

## 6. Question sets, selection, and splits

**Questions.** All drafted questions are in `tasks/<task>/questions/`, and the prompts that drafted them in
[`prompts/question_design/`](../prompts/question_design/README.md).

- **SummScreenFD**: 69 yes/no and 10 choice questions were drafted (`candidates_r1.json`); selection kept 78
  (`selection_r1.json`), for 230 dimensions. The removed question asks for the central character.
- **GovReport**: 98 yes/no questions were drafted (`cand_topic.json` + `cand_cross.json`, merged in `candidates_r1.json`);
  selection kept 89 (`selection_r1.json`); 9 choice questions (`cand_choice.json`) were added, for 98 questions and 476 dimensions.

The `ja` field of a question is a short Japanese label for display; it is not sent to the decision model.

**Selection.** Starting from all questions, we repeatedly removed the one whose removal raised MRR on *dev* most, and kept the set with the best MRR
on *tune*. The full history is in `selection_r1.json`:

![MRR on the dev and tune splits while questions are removed one by one: on both tasks the best tune MRR comes early, with 78 and 89 questions](supplement_selection.svg)

```bash
python3 locov1.py select --task summscreen --qfile candidates_r1.json --out my_selection.json
python3 locov1.py select --task govreport --qfile candidates_r1.json --out my_selection.json
```

**Splits.** The three splits are disjoint; `splits.json` lists the document ids.

| Split | Source | SummScreenFD | GovReport | Used for |
|---|---|---|---|---|
| *dev* | 300 pairs sampled from SCROLLS train, without training documents whose TF-IDF cosine to a tune or eval document is ≥ 0.5 | 300 | 300 | drafting and selecting questions |
| *tune* | SCROLLS test | 337 | 973 | choosing how many questions to keep |
| *eval* | LoCoV1 test (= SCROLLS validation) | 338 | 972 | the final evaluation only |

The LLM agent that drafted the questions read only the dev split.

## 7. How well a document and its summary agree

A summary leaves things out, so its answers differ from those of its document. On *dev*, the correlation between the two
(computed for each drafted yes/no question, then averaged) is 0.85 on GovReport and 0.65 on SummScreenFD, where the summaries are much shorter.
For example, "injury" is answered yes for 64% of the dev transcripts but only 23% of their recaps.

The same statistics for every question, with the drop in MRR when it is removed:

```bash
python3 locov1.py screen --task summscreen --qfile candidates_r1.json
python3 locov1.py screen --task govreport --qfile candidates_r1.json
```

## 8. Cost and response time (Table 1)

One request with all questions per text, 20 random test texts per row, $0.042 per million input tokens (December 2026). Output tokens are free.

| | Input tokens (mean) | Cost per 1,000 texts | Response time (median) |
|---|---|---|---|
| SummScreenFD: documents | 18,271 | $0.77 | 0.21 s |
| SummScreenFD: queries | 10,506 | $0.44 | 0.17 s |
| GovReport: documents | 28,410 | $1.19 | 0.28 s |
| GovReport: queries | 19,357 | $0.81 | 0.22 s |

For a short query, most of the cost is the text of the questions. The response time includes the network, so it depends on where and when it is measured.
Only the decision model is counted: the questions are drafted once per corpus, and the baselines run locally.

`python3 cost.py` repeats this measurement. It needs the source texts (`locov1.py download` and `prepare`) and `TYPESAFE_API_KEY`.

## 9. How the decision model was asked

- **Requests.** For SummScreenFD, all questions went in one request. For GovReport, the yes/no questions were sent in batches of 15
  and the choice questions in one more request (`--chunk` sets the batch size).
- **Long documents.** Documents over 20,000 words are cut (35 GovReport test documents), and a document that still exceeds the
  context is shortened by 20% at a time.
- **Tokens.** Our runs used about 31M (SummScreenFD) and 290M (GovReport) input tokens over all three splits.
- **Repeated answers.** The answers can vary slightly between calls, so a fresh run will not match the released answers exactly.
  We asked about 30 test documents of up to 8,192 tokens a second time, with all questions in one request:

| | Yes/no questions: mean difference | largest | on the other side of 0.5 | All dimensions: mean difference |
|---|---|---|---|---|
| SummScreenFD | 0.008 | 0.110 | 0.4% | 0.003 |
| GovReport | 0.003 | 0.080 | 0.2% | 0.001 |

For GovReport, this also covers the change from batches of 15 to a single request.

```bash
python3 truncation.py repeat --task summscreen
python3 truncation.py repeat --task govreport
```

## 10. ColBERT: one direction or both

ColBERT compares a query and a document token by token. The standard score (MaxSim) takes, for each query token, its most similar
document token, and averages over the query. Until January 2027, this repository and an earlier version of the paper also computed the
reverse, from each document token to the query, and averaged the two. We had taken this over from earlier experiments that compared
documents with documents. It does not suit summaries, because most of a long document has no counterpart in its summary,
so we now use the standard score.

The choice matters, above all on SummScreenFD, where the queries are short:

| Recall@1 | query to document (used) | a/b, p | both directions | a/b, p |
|---|---|---|---|---|
| SummScreenFD: ColBERT alone | .970 |  | .876 |  |
| SummScreenFD: ColBERT + qvec | .973 | 2/3, 1.000 | .953 | 3/29, <.001 |
| SummScreenFD: BM25+ColBERT | .964 | 4/2, .688 | .956 | 1/4, .375 |
| SummScreenFD: Qwen3+ColBERT | .964 | 5/3, .727 | .941 | 2/12, .013 |
| SummScreenFD: All three | .967 |  | .967 |  |
| SummScreenFD: All three + qvec | .979 | 0/4, .125 | .976 | 0/3, .250 |
| GovReport: ColBERT alone | .957 |  | .966 |  |
| GovReport: ColBERT + qvec | .975 | 3/21, <.001 | .978 | 3/15, .008 |
| GovReport: BM25+ColBERT | .969 | 6/17, .035 | .968 | 16/18, .864 |
| GovReport: Qwen3+ColBERT | .972 | 8/18, .076 | .974 | 7/15, .134 |
| GovReport: All three | .973 |  | .975 |  |
| GovReport: All three + qvec | .984 | 1/11, .006 | .983 | 1/8, .039 |

With both directions, adding qvec to ColBERT helps a lot on SummScreenFD; with the standard score, little is left to gain there.
With both directions, all six gains in section 2 are significant, also after Holm correction, and qvec ranks first 29 of
ColBERT's 42 misses on SummScreenFD and 21 of 33 on GovReport. The tuning split of SummScreenFD also favors the standard score:
ColBERT alone reaches Recall@1 0.947 there, against 0.869 with both directions.

Both versions encode the query on the document side, because our queries exceed the default query length of the model (48 tokens).

```bash
python3 locov1.py table --task summscreen --colbert-bidir      # also for: rescued, truncation.py table
python3 locov1.py table --task govreport --colbert-bidir
```
