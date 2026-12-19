# SummScreenFD: yes/no and choice questions

| | |
|---|---|
| Date | 2026-11-10 |
| Model | Claude Opus 5.5 (`claude-opus-5-5`), run as a Claude Code subagent (general-purpose agent; the prompt restricts which files it may read) |
| What the agent could read | The SummScreenFD development split (`tasks/summscreen/data/dev_summaries.md`, `tasks/summscreen/data/dev.jsonl.gz`), the list of series in SCROLLS train (`tasks/summscreen/data/train_shows.json`), and the GovReport question files as format examples. |
| Not allowed | The tuning and test splits and the raw downloads (stated in the prompt). |
| Output | `tasks/summscreen/questions/candidates_r1.json` (69 yes/no questions, prefix `y_`, and 10 choice questions, prefix `ch_`) and notes (not released). |
| What we did with it | One edit by us: the prompt asked for a null option named `none`, but the agent did not list it under `"null"`, so we added `"null": ["none"]` to every choice question. This changes only how answers are expanded into vector columns, not the text sent to the decision model. Selection removed one question (`ch_main_character`), leaving 78 (`tasks/summscreen/questions/selection_r1.json`). |

## Prompt (verbatim)

Absolute local paths have been replaced with `<repo>`; nothing else has been changed.

```text
You are designing questions for "qvec", an explainable retrieval method. A fixed set of questions is asked of every document by a cheap judge model (TypeSafe Jev). The answer probabilities form the document's vector, and retrieval uses the cosine of those vectors after per-question standardization.

**Task: SummScreenFD (from the LoCoV1 benchmark).**
- The query is a short plot summary of one TV episode: median 84 words, written in third person, naming the main characters and the key plot events.
- The target document is that episode's full transcript: median about 5,400 words, made of dialogue lines like "Phoebe: Hi." plus scene directions in brackets.
- Every question is answered separately on the summary and on the transcript. Retrieval works only when a question gets the **same answer from the summary and from the transcript** of the same episode, and when it **separates episodes** from each other. Many episodes come from the same show: Doctor Who has about 15% of episodes; Frasier, Friends, The Office, The Big Bang Theory, One Tree Hill, Charmed and CSI have about 4–6% each. So questions that separate episodes **within** a show are as valuable as questions that identify the show.

**What you may read (strict):**
- `<repo>/summscreen/data/dev_summaries.md`: the 300 dev summaries.
- `<repo>/summscreen/data/dev.jsonl.gz`: the dev transcripts. Gzip JSONL with fields id, doc, summary. Read it with python. Read the openings or skim maybe 30–40 transcripts to check that the transcript would show what the summary says.
- `<repo>/summscreen/data/train_shows.json`: the list of shows in the training split, with counts.
- Format examples from another task: `<repo>/govreport/screen/candidates_r1.json` (yes/no) and `<repo>/govreport/screen/cand_choice.json` (choice). Their notes are in `<repo>/govreport/screen/cand_choice_notes.md`.

Do NOT open anything else under `summscreen/data/` (eval.jsonl.gz, tune.jsonl.gz and raw/ are held out). Do not call any API.

**Question format:** a JSON object keyed by question id.
- Yes/no questions:
  - Fields: `"ja"` (a short Japanese label), `"axis"` (a short English group name), `"instructions"` (an English question), and `"criteria": {"true": ..., "false": ...}`.
  - Ids are prefixed `y_`.
- Choice questions:
  - Fields: `"ja"`, `"type": "choice"`, `"instructions"`, and `"criteria": {option_id: description, ...}`.
  - At most 255 options. Single choice: the model picks one.
  - Include a null option whose id is exactly `"none"` (meaning "not stated / cannot tell / none applies"), so documents that don't say are not forced into an option.
  - If the options are ordered (for example a time period), add `"ordered": [option ids in order, excluding none]`.
  - Ids are prefixed `ch_`.
- Keep `instructions` and criteria concise and positive. Long negative caveats hurt this judge model.
- Phrase every question so it applies to either a summary or a transcript: say "this episode" (for example "In this episode, does a character get married?"), not "this document".

**What to produce:**
1. About 50–70 yes/no questions about plot events, situations and settings that appear in summaries and would be visible in transcripts. Examples of the kind: a wedding, a character's death, a murder investigated, a pregnancy or birth, a breakup, a new romance begins, a holiday episode, a trip away, someone in hospital, an arrest, a party, a job change, time travel, a supernatural creature, a court case. Choose questions that matter for separating episodes, aiming for prevalences between about 3% and 40% in the dev summaries. Count rough prevalence in the dev summaries by reading them.
2. About 6–10 choice questions. Candidates (your judgment):
   - Which TV series: options from train_shows.json, merging tiny ones into `other_show`, plus none. Think about whether Jev can tell the show from character names alone, and add a short hint of the main characters in each option description so the summary side can be matched.
   - Main setting or location type.
   - Genre.
   - For Doctor Who: which Doctor or which companions.
   - Main plot type.
   - Main focal character type or relationship.
   - Time period or setting era (ordered).
   - Anything else that is in both summary and transcript and separates episodes within a show.
3. Save the questions to `<repo>/summscreen/screen/candidates_r1.json` (create the folder), with all questions in one file.
4. Save notes to `<repo>/summscreen/screen/cand_notes.md`, in Japanese. Include a table of question ids, rough dev-summary prevalence, expected summary/transcript agreement and main risks, plus a short "考え" section on what you expect to work best and why.

Return a short summary in Japanese: how many questions of each type, the most promising 10, and any concern about the task. Examples of concerns: the summary is too short, multi-part Doctor Who serials share a summary, or transcripts never say the show name.
```
