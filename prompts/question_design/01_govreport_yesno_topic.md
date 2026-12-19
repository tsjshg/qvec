# GovReport: yes/no questions on policy areas and agencies

| | |
|---|---|
| Date | 2026-11-01 |
| Model | Claude Opus 5.5 (`claude-opus-5-5`), run as a Claude Code subagent (general-purpose agent; the prompt restricts which files it may read) |
| What the agent could read | Summaries of the GovReport development split (`tasks/govreport/data/dev_summaries.md`, 300 summaries from SCROLLS train). The project README and the phrasing guide (`jev_phrasing_guide.md`) were also readable. |
| Not allowed | The tuning and test splits and the raw downloads (stated in the prompt). |
| Output | `tasks/govreport/questions/cand_topic.json` (55 questions, prefix `t_`). |
| What we did with it | Merged with the output of prompt 02 into `tasks/govreport/questions/candidates_r1.json` without changing any question (the bookkeeping fields `est_share` and `tally` were dropped). Selection on the development and tuning splits kept 89 of the 98 questions (`tasks/govreport/questions/selection_r1.json`). |

## Prompt (verbatim)

Absolute local paths have been replaced with `<repo>`; nothing else has been changed.

```text
Context: <repo> is a "question-vector" retrieval method (read README.md briefly). A fixed set of Yes/No questions is asked of every document by a fast classifier ("Jev", returns P(yes) given `instructions` + `criteria`); the probability vector is the embedding and z-scored cosine ranks documents; every dimension is a readable question. We now apply it to the GovReport retrieval task (LoCoV1): the QUERY is a report's summary (~500 words), and the target is the full government report (GAO audits/testimonies and CRS reports, ~6,000 words) among ~970 reports. So each question will be asked of BOTH the summary and the full report, and the answers must agree between the two for the same report, while differing across reports.

Your job: propose candidate questions for the TOPIC axes: the policy area and the federal agencies/programs a report is about. Material: <repo>/govreport/data/dev_summaries.md — 300 summaries from the training split (read at least 120 of them, spread across the file; it's ~950KB so read in chunks). Do not look at any other split.

Design requirements:
- Answers must agree between summary and full report: ask about what the document is MAINLY about (e.g. "Is this document mainly about ...?"), not about details that only the full text would contain. Phrase every question about "this document" so it reads naturally for both a summary and a full report.
- Discrimination: we must single out one report among ~970, so we want many roughly independent axes. Each question's expected share of reports should be about 3–40%. Together, the topic questions should cover nearly every report (aim: each summary you read is "yes" for at least one or two of your questions). Prefer a soft topic code: a set of policy-area questions that are mostly mutually exclusive, plus agency/program questions that cut across them (e.g. Department of Defense, Veterans Affairs, HHS/CMS/Medicare-Medicaid, DHS, Treasury/IRS, State/USAID, Energy, EPA, Agriculture, Transportation/FAA, Education, Justice, NASA, SBA, OPM/federal workforce...). Check against the material what is actually frequent.
- Phrasing rules for Jev (see <repo>/screen/guide_C.md sections b–d): one proposition per question; short positive true/false criteria (1–2 sentences each), no long exclusion lists; Jev treats example lists as closed, so define the category and use examples only as "such as"; avoid vague degree words.
- Tally, for each candidate, how many of the summaries you read would be "yes".

Output: write <repo>/govreport/screen/cand_topic.json (create the folder) — an object keyed by snake_case id with prefix "t_", each {"ja": short Japanese label ending in "の文書" or similar natural Japanese (e.g. "国防・軍事が主題の文書"), "axis": "policy_area" or "agency", "instructions": English question, "criteria": {"true": ..., "false": ...}, "est_share": 0-1, "tally": "k/n of summaries read"}. Aim for 40–55 candidates. Do not modify other files. Final message (≤200 words): coverage (share of summaries with ≥1 yes), the most frequent and the rarest axes, and concerns.
```
