"""Cost and response time of the decision model (the last four rows of Table 1 in the paper).

  python3 cost.py        # both tasks, about 1.6M input tokens (about $0.07)

For 20 random documents and 20 random summaries of each eval split, asks the paper's question set in one request,
one text at a time, and reports the median response time and the cost per 1,000 texts. Answers are not saved.
Needs `locov1.py download` and `prepare` for both tasks, and TYPESAFE_API_KEY.

Only the decision model is counted: drafting the questions with an LLM is done once per corpus, and the baselines
run locally. The response time includes the network, so it depends on where and when the script is run.
"""
import sys
import time

import httpx
import numpy as np

import locov1
import qvec

PRICE = 0.042 / 1e6  # US dollars per input token of jev-1.13.0 in December 2026; output tokens are free
N = 20


def main():
    key = qvec.env("TYPESAFE_API_KEY")
    if not key:
        sys.exit("set TYPESAFE_API_KEY (environment or .env)")
    rng = np.random.default_rng(0)
    print("| task | texts | input tokens (mean) | cost per 1,000 | response time (median) |\n|---|---|---|---|---|")
    with httpx.Client() as client:
        for task in ("summscreen", "govreport"):
            t = locov1.Task(task)
            qs = t.questions()
            questions = {q: qvec.jev_question(qs[q]) for q in t.qset()}
            sp = t.load_split("eval")
            for kind, texts, prep in [("documents", sp["docs"], locov1.clip), ("queries", sp["queries"], locov1.norm)]:
                ids = list(texts)
                sec, tokens = [], []
                # one extra text comes first and is not counted, because its request also opens the connection
                for n, k in enumerate(rng.choice(len(ids), N + 1, replace=False)):
                    body = {"state": {"document": prep(texts[ids[k]])}, "model": qvec.JEV_MODEL, "questions": questions}
                    start = time.perf_counter()
                    res = qvec.jev_call(client, key, body)
                    if res is None:
                        print(f"  {ids[k]}: over the context limit, skipped", file=sys.stderr)
                    elif n:
                        sec.append(time.perf_counter() - start)
                        tokens.append(res["usage"]["input_tokens"])
                print(f"| {task} | {len(sec)} {kind} | {np.mean(tokens):,.0f} | ${np.mean(tokens) * 1000 * PRICE:.2f} "
                      f"| {np.median(sec):.2f} s |", flush=True)


if __name__ == "__main__":
    main()
