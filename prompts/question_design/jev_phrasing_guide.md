<!-- Copy of screen/guide_C.md (2026-10-21), referenced by prompts 01 and 02. Absolute local paths replaced with <repo> / <local folder>; nothing else changed. It was written for an earlier experiment on medical case reports and refers to files from that experiment. -->

# Phrasing Yes/No questions (noul) for Jev, for use as retrieval-embedding dimensions

Scope: `jev-1.13.0`, `noul` questions with `instructions` and `criteria {true,false}`, state = one English PMC-Patients case report (`full_note`, roughly 900–1,000 tokens). Each noul is one dimension of a document vector.

Sources
- Official docs (docs.typesafe.ai, fetched 2026-10-21): `primitives/noul`, `primitives`, `concepts/how-to-build-with-system-one`, `model-jaggedness/jev-1.13`, `models`, `api/errors`, `cookbooks/consistency_noul_cookbook`, `cookbooks/autoresearch_feature_discovery`. Nothing besides `jev_tf.py` (a CLI wrapper) and the SDK (`typesafe_sdk` 0.7.0, docstrings only) is stored locally in `<local folder>`.
- Earlier experiments: `search/README.md` (77 synthetic Japanese cases: naive vs. criteria, criteria_v2, decomposition, run-to-run noise) and `search/large/README.md` (2,000 + 2,000 English case reports, 20 questions, calibration, Haiku vs. Sonnet).
- My own analysis (section a): `search/large/candidates.json`, Sonnet 5.5 labels `main_label_sonnet20.jsonl` / `rep1_label_sonnet20.jsonl`, and Jev scores `main_jev.jsonl` + `main_jev_new15.jsonl` (and the rep1 equivalents). Haiku labels were used only for the Haiku/Sonnet ratio. Scripts are in the scratchpad (`qstats.py`, `disagree.py`).

---

## (a) Per-question table (main_2000; AUROC and the false-negative rate are also given for rep1_2000)

AUROC = Jev score vs. Sonnet yes/no, with "unclear" excluded. "Sonnet-yes with Jev<0.5" = the share of Sonnet positives that Jev places below 0.5 (missed at the default threshold). "Sonnet-no with Jev≥0.5" = the share of Sonnet negatives at or above 0.5 (false-positive mass). The Haiku/Sonnet ratio is how many yes answers Haiku gives relative to Sonnet; values far from 1 mean the question is open to interpretation.

| question | kind | phrasing feature | Sonnet yes % | unclear % | AUROC main / rep1 | mean Jev \| Sonnet-no | mean Jev \| Sonnet-yes | Sonnet-yes with Jev<0.5 (main / rep1) | Sonnet-no with Jev≥0.5 | Haiku/Sonnet yes ratio | criteria words (true/false) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| icu_mechvent | literal | concrete event; OR of 2 facts | 13.7 | 7.5 | 0.999 / 0.999 | 0.052 | 0.925 | 4.8 / 4.9 % | 0.7 % | 1.03 | 15/9 |
| died | literal | concrete event; "not mentioned→no" | 8.0 | 0.2 | 0.999 / 1.000 | 0.025 | 0.956 | 3.8 / 3.4 % | 0.1 % | 1.01 | 9/16 |
| limit_treatment | interpretive | OR of 3 decisions; rare | 2.6 | 0.3 | 1.000 / 0.999 | 0.020 | 0.815 | 7.5 / 11.8 % | 0.2 % | 0.81 | 24/5 |
| refused_treatment | interpretive | concrete act (refused/declined) | 10.8 | 0.0 | 0.998 / 0.997 | 0.053 | 0.887 | 4.2 / 4.6 % | 1.4 % | 1.15 | 26/7 |
| delayed_diagnosis | interpretive | degree word "notable delay"; OR | 25.1 | 0.0 | 0.952 / 0.956 | 0.260 | 0.795 | 8.0 / 8.0 % | 18.2 % | 1.62 | 31/11 |
| iatrogenic | interpretive | "main condition" + causal attribution | 15.6 | 0.1 | 0.984 / 0.985 | 0.122 | 0.834 | 5.8 / 6.1 % | 5.6 % | 1.03 | 25/12 |
| pediatric | numeric | numeric <18 + semantic buckets | 15.6 | 0.0 | 0.998 / 0.999 | 0.018 | 0.956 | 3.5 / 1.4 % | 0.5 % | 1.00 | 13/7 |
| age80plus | numeric | numeric ≥80; "not stated→no" | 3.0 | 0.0 | 1.000 / 1.000 | 0.012 | 0.979 | 0.0 / 0.0 % | 0.1 % | 1.02 | 9/13 |
| pregnancy | literal | concrete state + 6-week window | 4.0 | 0.0 | 0.999 / 0.999 | 0.031 | 0.950 | 1.3 / 7.7 % | 0.5 % | 1.03 | 15/7 |
| advanced_cancer | literal | concrete (metastasis/recurrence) | 14.4 | 0.1 | 0.999 / 0.999 | 0.040 | 0.907 | 4.5 / 4.8 % | 1.2 % | 1.01 | 10/9 |
| family_involved | interpretive | role-specific (decide/consent) | 7.2 | 0.1 | 0.996 / 0.998 | 0.035 | 0.747 | 18.1 / 13.9 % | 0.8 % | 1.37 | 18/12 |
| psychiatric | literal | category w/ example list | 9.2 | 0.1 | 0.997 / 0.998 | 0.041 | 0.767 | 23.4 / 18.4 % | 0.2 % | 0.78 | 22/9 |
| infection | literal | "main condition", concrete category | 9.7 | 0.0 | 0.996 / 0.996 | 0.042 | 0.822 | 9.8 / 11.6 % | 0.8 % | 0.94 | 16/7 |
| immunocompromised | interpretive | category defined by closed-looking list | 14.6 | 0.2 | 0.975 / 0.980 | 0.090 | 0.712 | 21.8 / 18.8 % | 2.6 % | 0.58 | 32/7 |
| emergency | literal | scope word "first"; "not stated→no" | 20.6 | 6.3 | 0.992 / 0.986 | 0.062 | 0.822 | 15.3 / 15.5 % | 0.5 % | 0.95 | 18/18 |
| mri | literal | concrete test | 34.3 | 0.9 | 1.000 / 1.000 | 0.031 | 0.980 | 0.4 / 0.1 % | 0.1 % | 1.00 | 12/4 |
| followup_1yr | numeric | duration ≥1 yr; "not stated→no" | 32.5 | 1.8 | 0.997 / 0.997 | 0.079 | 0.932 | 2.9 / 2.8 % | 2.6 % | 0.95 | 11/12 |
| surgery | literal | no time scope; exclusion "not just biopsy" | 65.2 | 0.0 | 0.994 / 0.993 | 0.189 | 0.972 | 0.8 / 0.6 % | 14.2 % | 1.02 | 19/5 |
| full_recovery | interpretive | degree word "completely"; outcome | 41.7 | 2.2 | 0.975 / 0.975 | 0.151 | 0.781 | 9.8 / 10.1 % | 7.3 % | 0.93 | 21/16 |
| female | literal | concrete; "not stated→no" | 47.2 | 0.0 | 1.000 / 1.000 | 0.018 | 0.987 | 0.0 / 0.0 % | 0.4 % | 1.00 | 8/14 |

### What the table shows

1. **Sharp questions: a concrete fact that the text states verbatim** (mri, female, age80plus, died, pediatric, icu_mechvent, advanced_cancer, pregnancy). AUROC is 0.998–1.000, under 5% of positives fall below 0.5, and under 1% of negatives reach 0.5 or more. Two kinds of disjunction cause no harm: an OR of concrete synonyms (icu_mechvent: "ICU *or* mechanical ventilation"; limit_treatment: DNR / withdraw / comfort-only) still reaches AUROC 0.999–1.000.
2. **Positives spread downward (high Sonnet-yes<0.5: psychiatric 23%, immunocompromised 22%, family_involved 18%, emergency 15%).** I read the disagreements, and they are almost all *boundary-category* cases where Sonnet read the question more broadly than the criteria text:
   - **psychiatric:** Sonnet said yes for tobacco smoking, "drinks six beers on weekends", intellectual disability or trisomy 21, dementia, and steroid-induced psychosis. Jev gave these 0.1–0.4. None of them is in the criteria's list ("depression, schizophrenia, … substance or alcohol use disorder").
   - **immunocompromised:** Sonnet said yes for active solid cancer, diabetes, and radiotherapy. Jev gave 0.05–0.3. The criteria list (HIV, transplant, chemo, steroids, primary immunodeficiency) does not name these. The Haiku/Sonnet ratio is 0.58, so Haiku, like Jev, followed the list.
   - **family_involved:** Sonnet said yes when family "reported the history" or "came with the child". Jev gave under 0.3, which follows the criteria ("discussing, deciding on, or consenting"). The earlier 45-case Sonnet recheck in `large/README.md` found that the liberal labeller was wrong here.
   - **emergency:** the instruction says "Did the patient **first** present to an ED?" In case 14530 the note says "presented to the emergency department", but the *first* visit was to urgent care, and Jev scored it 0.13. Jev read "first" literally; Sonnet ignored it. Other misses were "presented to labor and delivery" or "the surgical department", which Sonnet counted as an ED.
3. **Negatives spread upward (high Sonnet-no≥0.5: delayed_diagnosis 18%, surgery 14%, full_recovery 7%, iatrogenic 6%).**
   - **delayed_diagnosis:** the degree word "*notable* delay" plus "clearly shows". Jev gave about 0.8 to long, multi-step stories with a differential diagnosis but no misdiagnosis. The mean Jev score among negatives is 0.26, the highest of the 20 questions, and AUROC is the lowest (0.952). Haiku was also loose (ratio 1.62), so the question itself is vague.
   - **surgery:** there is **no time scope**. Jev gave 0.73–0.95 when the only operation was in the past history (a childhood appendectomy, a laminectomy years earlier, a prior colectomy); Sonnet read the question as the reported episode. The biopsy/endoscopy exclusion was a second source of errors (biopsy, wide local excision).
   - **iatrogenic:** "*main* condition … complication of a prior treatment". Jev rose to 0.7–0.9 whenever *some* earlier treatment was mentioned (prior root canal, previous surgery, a fistulogram), even when it was not the main problem. "Main" plus a causal attribution is a two-step judgment.
   - **full_recovery:** "recovered *completely* … no residual problems". "Uneventful at one-week follow-up" and "in good condition after 3 months" got 0.7–0.8.
4. **"Main condition" framing is not harmful in itself.** infection ("main condition is an infection") reaches AUROC 0.996 with only 0.8% of negatives at 0.5 or more. It fails only when "main" is combined with an inferred cause (iatrogenic).
5. **Numeric thresholds work when the number is printed in the text and the threshold is round** (pediatric 0.998, age80plus 1.000). pediatric also translates the number into words ("newborn, infant, child, or adolescent"). A *duration* (followup_1yr: AUROC 0.997, 2.6% of negatives at 0.5 or more, mean among negatives 0.079) is slightly weaker; the docs say dates and durations are read as text.
6. **Handling of "not stated / unclear."** Where Sonnet said *unclear*, the mean Jev score is low for absent facts (icu 0.11 on 150 cases, mri 0.08, followup 0.11, emergency 0.22 on 126 cases) but in the middle when the property can be inferred and is not written (immunocompromised 0.56, psychiatric 0.36, died 0.35). Adding "or … is not stated" to `false` (died, age80plus, emergency, followup_1yr, full_recovery, female) did not hurt: those questions are among the sharpest except where another problem applies (full_recovery uses a degree word; emergency uses "first").
7. **Criteria length is confounded.** The two weakest questions have the longest `true` criteria (immunocompromised 32 words, delayed_diagnosis 31), but refused_treatment (26 words) and limit_treatment (24) are near-perfect. In this set, length matters less than having a vague, degree-based, or inferential definition. The one clear length effect is in the 77-case study (criteria_v2, Rule 3).
8. **Stability across samples.** AUROC differs by at most 0.007 between main and rep1, and the false-negative rates match within about 5 points, so these phrasing effects are systematic, not noise.

---

## (b) Phrasing rules (with evidence)

**R1. One judgment per noul; a disjunction of concrete synonyms is fine, a conjunction or a hidden second judgment is not.**
Docs: "Ask one yes/no question per Noul… combine the results in code"; the jaggedness page lists "multiple judgments in one question" as something to avoid. Data: OR-of-facts questions (icu_mechvent, limit_treatment) reach AUROC ≥0.999. "Has capacity AND is wavering" (77-case patient_ambivalent) improved when split into two nouls whose scores are multiplied (AP 0.64→0.68 on the strict labels, 0.69→0.85 on the lenient ones). iatrogenic ("main" plus "caused by a prior treatment") is one of the four weakest questions.

**R2. Always add short `true`/`false` criteria that set a concrete boundary.**
In the 77 cases, criteria cut Jev's false positives from 13 to 6 (family_conflict), raised keyperson_mismatch AP from 0.65 to 0.92, and raised wish_changed AP from 0.65 to 0.88. Without criteria, Jev reacted to related but different situations ("key person lives far away", "the family is hesitating"). The docs say criteria are optional, to be added "when the boundary is subtle", and to test with and without them.

**R3. Keep criteria short and positive: no exception lists, no "does not count if…" chains.**
criteria_v2, which added the human reviewers' exclusions as long negative clauses, made Jev's scores collapse into 0.4–0.55 and dropped wish_changed AP from 0.88 to 0.34 on the unreviewed cases. A true positive fell from 0.83 to 0.40, and the cases it was meant to exclude stayed near the top. The jaggedness page names negation, indirection, and contradictory criteria as weak spots. Practical limit: about 10–30 words per side (every question in the 20-question set is within this and works). A `false` side that is simply the complement of `true`, plus at most one short "not stated → no" clause, is enough.

**R4. Phrase the question so that a high score means presence. Never ask "Is the report free of X?" or "No evidence of X?"**
The docs say exactly this, with the example "Is the message free of personal data?" → "Does the message contain personal data?". The jaggedness page notes that a noul whose `true` side maps to "no" performs worse. (One negated question in the 77-case study, no_patient_wish_info, produced no false positives, but it had zero positives, so it shows nothing about recall.)

**R5. Ask about what the text says, not what a clinician would infer. Begin `true` with "The report states / describes …".**
The ten sharp questions are verbatim facts. The questions that spread out need inference (immunocompromised from "active cancer", delayed diagnosis from the shape of the story). The jaggedness page: Jev "answers the question you wrote, not the one you meant". The cookbook's screening rule for feature questions: answerable from the note's own words, one meaning under the criteria, and varying across rows.

**R6. Scope words are read literally. State the time window and the subject, and delete scope words you do not mean.**
- surgery had no window, and past-history operations sent 14% of Sonnet negatives to 0.5 or more.
- emergency: "first present" made Jev score an explicit ED presentation at 0.13 because the first visit was elsewhere.
- Write "during the illness episode described in this report (not past history)" or "at any time, including past history", whichever you mean. If both matter, use two separate nouls.
- Name the subject: "the patient" vs. "a family member" (family history otherwise triggers questions about diagnoses).

**R7. Avoid degree and salience words ("main", "notable", "significant", "complete", "strong") unless the category itself is concrete.**
delayed_diagnosis ("notable delay") has the highest mean among negatives (0.26) and the lowest AUROC (0.952). full_recovery ("completely") and iatrogenic ("main") are the next weakest. infection ("main condition is an infection") is fine. The docs: a noul measures the likelihood of yes, not a degree; use a Score for graded questions, or define the term in checkable form. Replace a degree word with a checkable marker: "the report says the diagnosis was initially missed, wrong, or revised"; "the report says the patient had no residual symptoms at the last follow-up".

**R8. Enumerate the boundary cases you want to include. Jev treats a "such as" list as nearly closed and does not extrapolate.**
psychiatric and immunocompromised lose 18–23% of Sonnet positives, all of them categories missing from the list (tobacco, dementia, intellectual disability, active cancer, diabetes). Jev put them at 0.1–0.4 rather than 0. Decide on each frequent boundary case and write it in: "including tobacco use", "excluding dementia". For retrieval it is usually better to give such a category its own noul.

**R9. Numbers: compare a value that is printed in the text against one round threshold, and add the semantic bucket. Do durations, counts, and date arithmetic in code.**
Age questions are near-perfect (0.998–1.000). The duration question is slightly weaker. The jaggedness page lists math, counting, and dates as weaknesses ("do arithmetic in code… pass a named bucket"; "ask one yes/no question per item and sum in code"). Never ask "more than 3 …", "within 2 weeks of …", or "between 40 and 60" as a single noul. Extract with regex, or ask one noul per bucket ("adolescent (13–17)").

**R10. Say what "not stated" means, in one short clause, and choose the meaning the dimension should carry.**
With "not stated → no", the dimension means "X is documented", and absent facts fall near 0 (icu unclear 0.11, mri 0.08). Without that clause, properties that can be inferred drift to 0.35–0.56 (immunocompromised, died, psychiatric). If "explicitly no" carries information (for example "no metastases", "denied alcohol"), add a *separate* positive noul ("The report explicitly states that X is absent or ruled out"). Do not encode three states in one noul (R1, R4). The docs suggest the same idea for dates (a "not stated" option in a Choice).

**R11. Keep the instructions and criteria consistent, and write the full question in `instructions`.**
Docs: question IDs are not sent to the model; mismatched instructions and criteria confuse it. Repeat the key noun phrase from `instructions` in `true`, and make `false` its plain complement.

**R12. Validate each new noul on 100–200 documents before adding it, and read the disagreements before blaming Jev.**
For family_involved, the liberal labeller (Haiku) was wrong in 40 of 45 checked cases, and Jev followed the criteria. For psychiatric and immunocompromised, Sonnet and Jev disagree because the definition is open, not because Jev misread anything. Check spread (sd), prevalence, redundancy with existing dimensions, and a sample of high-score negatives and low-score positives. The cookbook dropped feature columns whose spread on dev rows was below 0.05.

**R13. Treat mid-range values as soft, and cache the scores.**
Repeated runs move scores by up to about 0.1 (mean about 0.01; the docs report an sd of 0.0102). Mid-range values (0.3–0.7) are poorly calibrated: in the 0.4–0.5 band, 25% are actually positive (`large/README.md`). Decomposed products cluster at 0.4–0.6. These values are fine for ranking but not for exact thresholds.

---

## (c) Advice specific to retrieval embeddings (a vector of 15–30 nouls per document)

**Batching and limits**
- The docs give no cap on the number of questions. The limits are 32k tokens for state plus any one question and 64k tokens for state plus all questions (262k with the "Danger-Zone" long-context header, which the docs describe as slower and less accurate).
- Questions are evaluated independently and in parallel ("adding or removing a question doesn't change the others' results"), so 15–30 nouls per request is supported and does not slow the call.
- I found no data here that directly tests whether 30 versus 5 questions changes scores. A cheap check: re-score the 5 `main_jev.jsonl` questions inside a 30-question request on 200 notes. The differences should stay within run noise (mean about 0.01, max about 0.1).

**Cost: questions are billed per document**
- In our logs, 10 extra questions added exactly 690 input tokens per document (`main_jev_new15` vs. `main_jev`), about 69 tokens per noul in this style. The state was about 970 tokens.
- With 30 nouls, the questions (about 2,100 tokens) cost about twice the document. Price is $0.042 per million tokens, so about $0.13 per 1,000 documents for 30 nouls.
- Every word of criteria is paid for once per document, which is another reason for R3. Keep each noul at about 40–60 words in total.

**Dimension choice**
- Prefer **"any mention" nouls over "main problem" nouls**. Add a separate "is the reason for this presentation / the principal diagnosis" noul only where the distinction matters for retrieval.
- Prefer **episode-scoped** nouls (this presentation) for clinical similarity, and a few separate **history** nouls if needed (R6).
- Pick a prevalence of roughly **3–60%**. Rare dimensions (pregnancy 4%, limit_treatment 2.6%) put most of their total score mass on the floor: Jev's score sum is 1.6–1.7 times the true count, compared with about 1.0 for common questions.
- Keep pairwise |r| between dimensions low. The highest among our 20 is 0.43 (died vs. limit_treatment).

**Score transform before computing similarity**
- 64% of all scores are ≤0.05. In that band the true positive rate is about 0.1%, but Jev assigns 0.02–0.06. Summed over thousands of documents and 20–30 dimensions, this floor noise adds up.
- Recommended transform: map scores through the shared calibration table `search/large/calib_main20.json` (score band → actual rate; it transfers across questions and between main and rep1), *or* set scores <0.1 to 0. Then use calibrated probabilities directly.
- Do **not** use raw logits: they magnify differences between 0.01 and 0.03, which are noise.
- For similarity, weight shared *positives* by rarity (for example by −log prevalence). Two documents that are both "no" on a rare feature should count for little.
- The upper end (≥0.8) is slightly *under*-confident (0.95–1.00 band: actual 0.995), so treat 0.9 and 0.99 as equal.

**"Not mentioned" vs. "explicitly no"**
- The default dimension means "documented positive" (R10).
- Add explicit-negative nouls only for findings where a documented negative matters clinically (for example "metastasis ruled out", "denies alcohol use").

**Stability**
- Score each document once and store the vector, because Jev output varies by up to 0.1 between runs.
- Re-score everything if you change the wording of a noul. A paraphrase is a new dimension; the same wording keeps the dimension comparable over time.

**When a dimension is "dull"** (negatives spread upward: delayed_diagnosis, iatrogenic, full_recovery), rewrite it with R5–R7 first. If it stays dull, keep it at a lower weight or drop it: its mid-range mass mostly adds noise to cosine similarity.

---

## (d) Checklist for each new candidate noul

1. [ ] Is it **one** judgment? (An OR of concrete synonyms is OK; AND or "and also caused by" is not.)
2. [ ] Does a high value mean **presence**? Are there no negations in the instruction ("free of", "without", "no evidence of")?
3. [ ] Can it be answered from **words in the report**, without clinical inference? Does `true` begin with "The report states/describes …"?
4. [ ] Is the **subject** explicit (the patient vs. family vs. clinicians)?
5. [ ] Is the **time scope** explicit (this episode vs. past history vs. any time)? Are stray scope words ("first", "initially", "currently") removed unless you mean them?
6. [ ] Is there **no degree or salience word** ("main", "notable", "significant", "complete", "severe"), or is it replaced by a checkable marker?
7. [ ] Are the **frequent boundary cases named** as included or excluded (for example tobacco, dementia, cancer as immunosuppression, biopsy as surgery)?
8. [ ] Are **numbers** limited to a single round threshold on a value printed in the text, with a word bucket? Are durations, counts, and dates handled in code?
9. [ ] Is **"not stated"** handled with one short clause (normally "→ no")? Is an explicit-negative noul added only if needed?
10. [ ] Are the **criteria short** (each side ≤ about 30 words), is `false` the plain complement of `true`, and is there no exception list? Is the noul about 60 words or less in total?
11. [ ] Does the **full question** sit in `instructions` (IDs are not sent), with the same key noun phrase in `true`?
12. [ ] **Pilot on 100–200 documents:** sd ≥ about 0.1, prevalence 3–60%, |r| < 0.6 with existing dimensions, and AUROC against a *strong* labeller (Sonnet or better) ≥ 0.97?
13. [ ] Did you **read about 10 disagreements** of each kind (high-score negatives, low-score positives) and decide whether the wording or the labeller is at fault, then rewrite with R5–R8?
14. [ ] Is the wording **frozen** after acceptance (a change means re-scoring every document), with scores cached?
