# GovReport: choice questions

| | |
|---|---|
| Date | 2026-11-09 |
| Model | Claude Opus 5.5 (`claude-opus-5-5`), run as a Claude Code subagent (general-purpose agent; the prompt restricts which files it may read) |
| What the agent could read | The GovReport development split (`tasks/govreport/data/dev.jsonl.gz`: summaries and full reports), the existing yes/no questions, the project README, and an example of the choice-question format from an earlier experiment on medical case reports. |
| Not allowed | The tuning and test splits and the raw downloads (stated in the prompt). |
| Output | `tasks/govreport/questions/cand_choice.json` (9 choice questions, prefix `ch_`) and notes (not released). |
| What we did with it | Used as written; all 9 questions were kept. |

## Prompt (verbatim)

Absolute local paths have been replaced with `<repo>`; nothing else has been changed.

```text
You are helping design questions for "qvec", an explainable retrieval method in <repo>. A fast classifier (TypeSafe Jev) answers a fixed set of questions about each document; the answer probabilities form the vector, and retrieval uses cosine similarity of standardized vectors, so each question's contribution explains a match.

TASK SETTING (LoCoV1 Gov Report): the query is the expert-written SUMMARY of a U.S. government report (GAO or CRS), and the target is the FULL REPORT it summarizes (972 candidates, one correct). Summaries are ~580 words, reports ~7,000 words. Questions are asked of both the summary and the report separately; a question helps only if the summary and its own report get the SAME answer while different reports get different answers. Lexical baselines (BM25) are already near ceiling; qvec's value is as a complementary signal that fixes BM25's mistakes (e.g. when BM25 ranks a report on a different subject first because of shared common words).

Existing yes/no questions: <repo>/govreport/screen/candidates_r1.json (98 questions: 55 "t_*" topic/agency questions like "is the main subject national defense", and 43 "c_*" cross-cutting ones like "GAO audit findings", "congressional testimony"). Results so far are in <repo>/README.md, section "長い文書で試す：LoCoV1 の Gov Report" (topic questions agree 99% between summary and report; cross-cutting ones only 81% because summaries omit details).

NEW CAPABILITY: Jev also answers "choice" questions (pick exactly ONE option from up to 255 unordered options; answer = probability per option). See the format in <repo>/choice/candidates_v2.json (fields: ja, type, instructions, criteria {option: description}, null [list], optional ordered [low→high, excluding nulls]). In a parallel experiment on clinical case reports, the biggest win came from a fine-grained choice with many options (a 73-option detailed anatomical site), because matching on a rare specific option is highly informative; coarse, majority-dominated options helped little.

YOUR TASK: propose about 6–10 choice questions for government reports that (1) a summary and its full report would answer identically, (2) split the 972 reports finely (prefer large, specific option lists, e.g. a detailed policy topic with 60–150 options, the lead federal department/agency with ~40 options, the specific federal program or statute family if feasible, the document type/genre, the issuing organization GAO vs CRS, the main policy instrument, the geographic focus, the time period covered as an ordered choice), and (3) are also useful as UI facet tags. Every question needs a null option ("not determinable / not applicable") listed in "null". Write options to be mutually exclusive, with a rule for what to pick when several apply (the main/primary one). Keep descriptions short and concrete. Avoid near-duplicates of the existing yes/no topic questions unless the choice version is much finer.

Check empirically using ONLY the development split <repo>/govreport/data/dev.jsonl.gz (gzip JSONL; fields id, doc, summary; 300 reports). Do NOT open govreport/data/eval.jsonl.gz, tune.jsonl.gz, or anything in govreport/data/raw/. Read at least 30 summaries and skim the corresponding reports' openings; for each candidate, note how often the summary and the report would get the same option, how many distinct options were used, and ambiguous cases. You may use small Python scripts (python3 with gzip/json) to read the data and count keywords, but do not call any external API.

Write the questions to <repo>/govreport/screen/cand_choice.json (JSON object keyed by id with prefix "ch_"; each value has ja (short Japanese label), type "choice", instructions (English), criteria, null, optional ordered, and "note" in Japanese with the coverage/agreement you observed). Write a short Japanese summary (≤25 lines) to <repo>/govreport/screen/cand_choice_notes.md. Do not modify other files. In your final reply list the question ids with one line each.
```
