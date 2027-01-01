"""Does qvec gain only by reading more text? The decision model reads up to 32k tokens, but the two neural
baselines read only the first 8,192 tokens of a document. Here every longer document of the eval split is cut to
8,192 tokens, the decision model answers the paper's question set again, and the fusion results are recomputed.

From the released answers (no downloads, no API key):
  python3 truncation.py table  --task summscreen     # fusion with the full input and with the cut documents
  python3 truncation.py repeat --task govreport      # how much answers change when the same text is asked again

Ask the decision model again (needs `locov1.py download` and `prepare`, requirements-baselines.txt for the two
tokenizers, and TYPESAFE_API_KEY). Only texts that are not in the output file yet are asked:
  python3 truncation.py ask --task summscreen        # → tasks/<task>/data/jev_eval_8k.jsonl
  python3 truncation.py ask --task summscreen --repeat 30    # → tasks/<task>/data/jev_eval_repeat.jsonl

jev_eval_8k.jsonl      answers for the eval documents longer than 8,192 tokens, cut to 8,192 tokens. The other
                       documents, and all summaries, keep their answers in jev_eval.jsonl.
jev_eval_repeat.jsonl  answers for 30 random eval documents of up to 8,192 tokens, asked a second time without
                       cutting. All questions went in one request. In jev_eval.jsonl this was also the case for
                       SummScreenFD, but the GovReport yes/no questions were sent in batches of 15, so for
                       GovReport the comparison also covers the effect of batching.
"""
import argparse
import json
import sys

import numpy as np

import locov1
import qvec

LIMIT = 8192
TOKENIZERS = ["Qwen/Qwen3-Embedding-0.6B", "lightonai/GTE-ModernColBERT-v1"]


def cut_points(docs):
    """{id: number of characters within the first LIMIT tokens, or None if the document fits}. A document is cut
    where the first of the two tokenizers reaches the limit, so that qvec never reads more than either baseline."""
    from transformers import AutoTokenizer
    toks = [AutoTokenizer.from_pretrained(m) for m in TOKENIZERS]
    out = {}
    for i, x in docs.items():
        ends = []
        for tok in toks:
            off = tok(x, truncation=False, return_offsets_mapping=True)["offset_mapping"]
            if len(off) > LIMIT:
                ends.append(off[LIMIT - 2][1])  # leaves room for a special token
        out[i] = min(ends) if ends else None
    return out


def cmd_ask(a):
    """Ask the decision model the paper's question set again, all questions in one request."""
    from concurrent.futures import ThreadPoolExecutor
    import httpx
    t = locov1.Task(a.task)
    key = qvec.env("TYPESAFE_API_KEY")
    if not key:
        sys.exit("set TYPESAFE_API_KEY (environment or .env)")
    qs = t.questions()
    questions = {q: qvec.jev_question(qs[q]) for q in t.qset()}
    docs = t.load_split("eval")["docs"]
    cuts = cut_points({i: docs[i] for i in t.ids("eval")})
    if a.repeat:
        fit = [i for i, c in cuts.items() if c is None]
        items = [(str(i), docs[i]) for i in np.random.default_rng(0).choice(fit, a.repeat, replace=False)]
        split = "eval_repeat"
    else:
        items = [(i, docs[i][:c]) for i, c in cuts.items() if c is not None]
        split = "eval_8k"
    have = t.scores(split)
    items = [x for x in items if (x[0], "doc") not in have]
    print(f"{len(items)} documents to ask")
    tokens = 0

    def one(item):
        body = {"state": {"document": locov1.norm(item[1])}, "model": qvec.JEV_MODEL, "questions": questions}
        return item[0], qvec.jev_call(client, key, body)

    path = t.data / f"jev_{split}.jsonl"
    with httpx.Client() as client, ThreadPoolExecutor(a.workers) as ex, open(path, "a") as f:
        for i, res in ex.map(one, items):
            if res is None:
                print(f"  {i}: over the context limit, skipped")
                continue
            tokens += res["usage"]["input_tokens"]
            scores = {q: qvec.jev_value(v) for q, v in res["answers"].items()}
            f.write(json.dumps({"id": i, "kind": "doc", "scores": scores}) + "\n")
    print(f"→ {path} ({tokens:,} input tokens)")


def cmd_table(a):
    """R@1 of qvec alone and of its fusion with each baseline, with the full input and with cut documents."""
    t = locov1.Task(a.task)
    ids, qs, qids, D, Q, S = locov1.all_sims(t, "eval")
    sc, new = t.scores("eval"), t.scores("eval_8k")
    rows = [new.get((i, "doc"), sc[(i, "doc")]) for i in ids]
    P, K, _, col_q = qvec.expand(qs, qids, rows)
    D8 = locov1.Mat(P, K, col_q, len(qids))
    for how in ("zcos", "gzcos"):
        S[f"cut_{how}"] = locov1.qvec_sims(Q, D8, how)
    top1 = lambda X: locov1.metrics(X)["rank"] == 1
    print(f"{t.name}, eval: {len(ids)} documents, {sum((i, 'doc') in new for i in ids)} of them cut to {LIMIT:,} tokens\n")
    print("| | full: MRR | R@1 | a/b | p | cut: MRR | R@1 | a/b | p |\n|---|---|---|---|---|---|---|---|---|")
    pval = lambda p: "<.001" if p < .001 else f"{p:.3f}"

    def cells(X, base=None):
        m = locov1.metrics(X)
        s = f" {m['MRR']:.3f} | {m['R@1']:.3f} |"
        if base is None:
            return s + " | |"
        x, y, p = locov1.mcnemar(top1(base), top1(X))
        return s + f" {x}/{y} | {pval(p)} |"

    print("| qvec (zcos) |" + cells(S["qvec_zcos"]) + cells(S["cut_zcos"]))
    print("| qvec (gzcos) |" + cells(S["qvec_gzcos"]) + cells(S["cut_gzcos"]))
    for how in ("gzcos", "zcos"):
        print(f"| *fusion with qvec ({how}), compared with the partner alone* | | | | | | | | |")
        for m in locov1.BASELINES:
            z = locov1.zrow(S[m])
            print(f"| + {locov1.NAMES[m]} |" + cells(z + locov1.zrow(S[f"qvec_{how}"]), S[m])
                  + cells(z + locov1.zrow(S[f"cut_{how}"]), S[m]))
    print("\na/b: queries only the baseline (a) or only the fusion (b) ranks first; p: exact McNemar test (two-sided).")


def cmd_repeat(a):
    """Difference between the released answers and the answers to the same documents asked a second time."""
    t = locov1.Task(a.task)
    qs, qids = t.questions(), t.qset()
    old, new = t.scores("eval"), t.scores("eval_repeat")
    keys = list(new)
    yn = [q for q in qids if qvec.qtype(qs[q]) == "noul"]
    x = np.array([[old[k][q] for q in yn] for k in keys])
    y = np.array([[new[k][q] for q in yn] for k in keys])
    d = np.abs(x - y)
    print(f"{t.name}: {len(keys)} documents asked twice")
    print(f"  {len(yn)} yes/no questions: mean difference {d.mean():.4f}, largest {d.max():.3f}, "
          f"answers on the other side of 0.5: {np.mean((x > .5) != (y > .5)):.1%}")
    p = [qvec.expand(qs, qids, [s[k] for k in keys])[0] for s in (old, new)]
    print(f"  all {p[0].shape[1]} dimensions: mean difference {np.abs(p[0] - p[1]).mean():.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    for name, fn in [("table", cmd_table), ("repeat", cmd_repeat), ("ask", cmd_ask)]:
        p = sub.add_parser(name, help=fn.__doc__.split("\n")[0])
        p.add_argument("--task", choices=list(locov1.TASKS), required=True)
        p.set_defaults(fn=fn)
        if name == "table":
            locov1.add_bidir(p)
        if name == "ask":
            p.add_argument("--repeat", type=int, default=0, metavar="N",
                           help="instead of cut documents, ask N random documents that fit, unchanged")
            p.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if getattr(a, "colbert_bidir", False):
        locov1.BASELINES[2] = "colbert_bidir"
    a.fn(a)


if __name__ == "__main__":
    main()
