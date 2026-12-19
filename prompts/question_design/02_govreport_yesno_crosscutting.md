# GovReport: cross-cutting yes/no questions

| | |
|---|---|
| Date | 2026-11-01 |
| Model | Claude Opus 5.5 (`claude-opus-5-5`), run as a Claude Code subagent (general-purpose agent; the prompt restricts which files it may read) |
| What the agent could read | Same as prompt 01. Prompts 01 and 02 ran in parallel as two independent agents. |
| Not allowed | The tuning and test splits and the raw downloads (stated in the prompt). |
| Output | `tasks/govreport/questions/cand_cross.json` (43 questions, prefix `c_`). |
| What we did with it | See prompt 01. |

## Prompt (verbatim)

Absolute local paths have been replaced with `<repo>`; nothing else has been changed.

```text
Context: <repo> is a "question-vector" retrieval method (read README.md briefly). A fixed set of Yes/No questions is asked of every document by a fast classifier ("Jev", returns P(yes) given `instructions` + `criteria`); the probability vector is the embedding and z-scored cosine ranks documents; every dimension is a readable question. We now apply it to the GovReport retrieval task (LoCoV1): the QUERY is a report's summary (~500 words), and the target is the full government report (GAO audits/testimonies and CRS reports, ~6,000 words) among ~970 reports. So each question will be asked of BOTH the summary and the full report, and the answers must agree between the two for the same report, while differing across reports.

Another agent covers the TOPIC axes (policy area, agencies, programs). Your job: CROSS-CUTTING questions independent of topic — what kind of document it is and what it does. Examples of axes to explore (verify against the material, don't just copy): GAO audit with recommendations vs CRS background/analysis; testimony; whether the agency agreed with recommendations; evaluates a specific program's performance or oversight; discusses legislation pending in Congress or enacted laws; appropriations/budget figures and funding trends; cost overruns or schedule delays in an acquisition; fraud, improper payments, waste; data reliability or performance measurement; workforce/staffing; information technology or cybersecurity (as a cross-cutting issue); grants to states/localities; international/foreign dimension; regulation/rulemaking; legal/court decisions; tax provisions; historical trends/statistics; options for Congress; risks/challenges lists; tribal, rural, or specific populations (veterans, children, elderly).

Material: <repo>/govreport/data/dev_summaries.md — 300 summaries from the training split (read at least 120 of them, spread across the file; it's ~950KB so read in chunks). Do not look at any other split.

Design requirements:
- Answers must agree between summary and full report: ask about what is central or explicitly stated in the document, phrased about "this document", not about details only the full text would contain (avoid things like "does it include a table"). Note: GAO summaries usually contain "What GAO Found"/"What GAO Recommends"; CRS summaries do not — that's fine as long as the full report agrees.
- Discrimination: we must single out one report among ~970, so prefer roughly independent axes with expected share about 5–50% (questions near 30–50% carry the most information). Avoid near-duplicates of each other.
- Phrasing rules for Jev (see <repo>/screen/guide_C.md sections b–d): one proposition per question; short positive true/false criteria (1–2 sentences each), no long exclusion lists; Jev treats example lists as closed, so define the category and use examples only as "such as"; avoid vague degree words.
- Tally, for each candidate, how many of the summaries you read would be "yes".

Output: write <repo>/govreport/screen/cand_cross.json (create the folder if needed) — an object keyed by snake_case id with prefix "c_", each {"ja": short natural Japanese label (e.g. "改善の提言を含む文書"), "axis": short axis name, "instructions": English question, "criteria": {"true": ..., "false": ...}, "est_share": 0-1, "tally": "k/n of summaries read"}. Aim for 35–45 candidates. Do not modify other files. Final message (≤200 words): the most informative axes (share near 30–50%), any you rejected and why, and concerns about summary–report agreement.
```
