# Prompts used to draft the questions

The questions that define each qvec vector were drafted by an LLM agent and then selected by a fixed procedure. This folder publishes the exact instructions the agent received, as described in the paper's "Use of AI tools" paragraph.

| File | Task | Output (in this repository) |
|---|---|---|
| `01_govreport_yesno_topic.md` | GovReport: yes/no questions on policy areas and agencies | `tasks/govreport/questions/cand_topic.json` (55) |
| `02_govreport_yesno_crosscutting.md` | GovReport: cross-cutting yes/no questions (document type, findings, testimony, ...) | `tasks/govreport/questions/cand_cross.json` (43) |
| `03_govreport_choice.md` | GovReport: choice questions | `tasks/govreport/questions/cand_choice.json` (9) |
| `04_summscreen.md` | SummScreenFD: yes/no and choice questions | `tasks/summscreen/questions/candidates_r1.json` (69 + 10) |
| `jev_phrasing_guide.md` | Phrasing guide for the decision model, read by the agents of 01 and 02 | — |

## Common conditions
- Model: Claude Opus 5.5 (`claude-opus-5-5`), run as a Claude Code subagent.
- The agents could read only the development split (drawn from SCROLLS train), never the tuning split (SCROLLS test) or the test split (LoCoV1).
- The agents did not call the decision model; all decision-model answers were obtained afterwards with `locov1.py jev`.
- Question selection afterwards was deterministic: greedy backward elimination on the development split, with the stopping point chosen on the tuning split (`locov1.py select`).

## Notes
- Absolute local paths in the prompts are replaced with `<repo>`. Nothing else is changed.
- Each prompt file states what the agent could read and what we changed in its output. The only change: for SummScreenFD we added `"null": ["none"]` to the choice questions, because the agent included the `none` option but did not declare it as null.
- `dev_summaries.md` (one per task) are plain listings (id and summary text) of the 300 development summaries, made from `dev.jsonl.gz`; they are not stored in the repository.
- The prompt texts are verbatim, so the paths inside them refer to the layout of our working repository. In this repository: `govreport/screen/*.json` and `summscreen/screen/*.json` → `tasks/<task>/questions/`; `<task>/data/` → `tasks/<task>/data/`; `govreport/gr.py` → `locov1.py`. Files the prompts mention but this repository does not include (`dev_summaries.md`, `dev.jsonl.gz`, the agents' notes, and files from the earlier experiment on medical case reports such as `choice/candidates_v2.json` and `screen/guide_C.md`) are working files; `dev.jsonl.gz` is rebuilt by `locov1.py prepare`. `screen/guide_C.md` is the earlier name of `jev_phrasing_guide.md`.
