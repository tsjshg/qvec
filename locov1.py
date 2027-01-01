"""Experiments on two LoCoV1 long-document tasks: a summary (the query) retrieves its source document.

  govreport   GovReport: the summary of a U.S. government report retrieves the full report.
  summscreen  SummScreenFD: a fan-written episode recap retrieves the episode transcript.

Reproduce the paper's tables from the released decision-model answers and baseline scores
(no downloads, no API key):
  python3 locov1.py table --task summscreen          # Table 2, SummScreenFD column
  python3 locov1.py table --task govreport           # Table 2, GovReport column
  python3 locov1.py rescued --task govreport         # queries a baseline misses and qvec ranks first
  python3 locov1.py explain --task summscreen --query 124 --against bm25    # Table 3

Rebuild everything from the source datasets:
  python3 locov1.py download --task govreport        # LoCoV1 + SCROLLS into tasks/<task>/data/raw/
  python3 locov1.py prepare  --task govreport        # dev / tune / eval splits (checked against splits.json)
  python3 locov1.py jev      --task govreport --split dev     # ask the decision model (needs TYPESAFE_API_KEY)
  python3 locov1.py screen   --task govreport        # per-question statistics on the dev split
  python3 locov1.py select   --task govreport --qfile Q --out S   # backward elimination (dev), stop on tune
  python3 baselines.py --task govreport run --split eval --method bm25|qwen3|colbert|colbert_bidir

Splits (all three are disjoint):
  dev   300 documents sampled from SCROLLS train, for drafting and selecting questions. Training documents
        too similar to a tune or eval document (TF-IDF cosine >= 0.5; e.g. a revised version of the same
        report, or another part of a multi-part episode with the same recap) are excluded.
  tune  SCROLLS test, for choosing the number of questions and other settings.
  eval  The LoCoV1 test set (= SCROLLS validation), used only for the final evaluation.
In every split the query is the summary and the only relevant document is its source.
"""
import argparse
import gzip
import itertools
import json
import random
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

import qvec

HERE = Path(__file__).resolve().parent
MAX_WORDS = 20000  # Jev accepts up to 32k tokens (document + questions); longer documents are cut (about 2%)
BASELINES = ["bm25", "qwen3", "colbert"]
NAMES = {"bm25": "BM25", "qwen3": "Qwen3", "colbert": "ColBERT", "colbert_bidir": "ColBERT (both directions)"}

TASKS = {
    "govreport": {
        "loco": "gov_report", "scrolls": "gov_report",
        # 98 drafted yes/no questions (topic + cross-cutting) and 9 choice questions
        "qfiles": ["candidates_r1.json", "cand_choice.json"],
        # the paper's question set: 89 yes/no questions kept by `select`, plus all 9 choice questions
        "qset": ["selection_r1.json", "cand_choice.json"],
        "qwen_instruct": "Instruct: Given the summary of a government report, retrieve the full report it summarizes\nQuery:",
    },
    "summscreen": {
        "loco": "summ_screen_fd", "scrolls": "summ_screen_fd",
        "qfiles": ["candidates_r1.json"],
        # 78 of the 79 drafted questions (69 yes/no + 9 choice) kept by `select`
        "qset": ["selection_r1.json"],
        "qwen_instruct": "Instruct: Given the plot summary of a TV episode, retrieve the transcript of that episode\nQuery:",
    },
}


class Task:
    def __init__(self, name):
        self.name = name
        self.cfg = TASKS[name]
        self.dir = HERE / "tasks" / name
        self.data = self.dir / "data"
        self.raw = self.data / "raw"
        self.qdir = self.dir / "questions"

    def questions(self, files=None):
        return qvec.load_questions(*[self.qpath(f) for f in (files or self.cfg["qfiles"])])

    def qpath(self, f):
        p = Path(f)
        return p if p.exists() else self.qdir / f

    def qset(self, specs=None):
        """Question ids: the union, in order, of question files ({id: ...}), selection files
        ({"chosen": [...]}) or JSON lists of ids."""
        out = []
        for s in specs or self.cfg["qset"]:
            x = json.load(open(self.qpath(s), encoding="utf-8"))
            got = x["chosen"] if isinstance(x, dict) and "chosen" in x else list(x)
            out += [q for q in got if q not in out]
        return out

    def ids(self, split):
        """Document ids of a split in their fixed order (query i belongs to document i)."""
        return json.load(open(self.data / "splits.json"))[split]

    def load_split(self, split):
        """{"docs": {id: text}, "queries": {id: summary}} from the file written by `prepare`."""
        p = self.data / f"{split}.jsonl.gz"
        if not p.exists():
            sys.exit(f"{p} not found: run `download` and `prepare` first")
        with gzip.open(p, "rt", encoding="utf-8") as f:
            rows = [json.loads(l) for l in f]
        return {"docs": {r["id"]: r["doc"] for r in rows}, "queries": {r["id"]: r["summary"] for r in rows}}

    def scores(self, split):
        """{(id, "doc"|"sum"): {question id: stored answer}} from tasks/<task>/data/jev_<split>.jsonl."""
        p = self.data / f"jev_{split}.jsonl"
        out = {}
        if p.exists():
            for r in map(json.loads, open(p)):
                out.setdefault((r["id"], r["kind"]), {}).update(r["scores"])  # later rows add questions
        return out

    def baseline(self, split, method):
        return np.load(self.data / f"sims_{split}_{method}.npy")


def norm(t):
    return " ".join(t.split())


def clip(t):
    w = t.split()
    return " ".join(w[:MAX_WORDS]) if len(w) > MAX_WORDS else norm(t)


# ---- data ----

def fetch(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        print(f"  have {path}")
        return
    print(f"  {url}")
    tmp = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(path)


def cmd_download(a):
    t = Task(a.task)
    hf = "https://huggingface.co/datasets"
    fetch(f"{hf}/hazyresearch/LoCoV1-Documents/resolve/main/documents/{t.cfg['loco']}_test.jsonl", t.raw / "loco_docs.jsonl")
    fetch(f"{hf}/hazyresearch/LoCoV1-Queries/resolve/main/documents/{t.cfg['loco']}_test.jsonl", t.raw / "loco_queries.jsonl")
    z = t.raw / f"{t.cfg['scrolls']}.zip"
    fetch(f"{hf}/tau/scrolls/resolve/main/{t.cfg['scrolls']}.zip", z)
    with zipfile.ZipFile(z) as zf:
        for split in ("train", "test"):
            name = f"{t.cfg['scrolls']}/{split}.jsonl"
            out = t.raw / f"scrolls_{split}.jsonl"
            if not out.exists():
                out.write_bytes(zf.read(name))
    print(f"→ {t.raw}")


def write_split(t, split, rows):
    with gzip.open(t.data / f"{split}.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    w = [len(r["doc"].split()) for r in rows]
    s = [len(r["summary"].split()) for r in rows]
    print(f"  {split}: {len(rows)} pairs; median words: document {int(np.median(w))}, summary {int(np.median(s))}; "
          f"documents over {MAX_WORDS} words: {sum(x > MAX_WORDS for x in w)}")


def cmd_prepare(a):
    from sklearn.feature_extraction.text import TfidfVectorizer
    t = Task(a.task)
    load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
    docs = {r["pid"]: r["passage"] for r in load(t.raw / "loco_docs.jsonl")}
    ev = [{"id": q["answer_pids"][0], "doc": docs[q["answer_pids"][0]], "summary": q["query"]} for q in load(t.raw / "loco_queries.jsonl")]
    tu = [{"id": r["id"], "doc": r["input"], "summary": r["output"]} for r in load(t.raw / "scrolls_test.jsonl")]
    tr = [{"id": r["id"], "doc": r["input"], "summary": r["output"]} for r in load(t.raw / "scrolls_train.jsonl")]
    held = ev + tu
    tfidf = lambda: TfidfVectorizer(stop_words="english", max_features=100000, sublinear_tf=True)
    if a.task == "govreport":
        # sample twice as many as needed, drop those close to a held-out report, keep the first n
        pool = random.Random(a.seed).sample(tr, a.n_dev * 2)
        X = tfidf().fit_transform([r["doc"] for r in held + pool])
        mx = (X[len(held):] @ X[: len(held)].T).max(1).toarray().ravel()
        dev = [r for r, m in zip(pool, mx) if m < a.max_sim][: a.n_dev]
    else:
        # drop training episodes close to a held-out one in transcript or recap, then sample n
        mx = np.zeros(len(tr))
        for key in ("doc", "summary"):
            X = tfidf().fit_transform([r[key] for r in held + tr])
            mx = np.maximum(mx, (X[len(held):] @ X[: len(held)].T).max(1).toarray().ravel())
        dev = random.Random(a.seed).sample([r for r, m in zip(tr, mx) if m < a.max_sim], a.n_dev)
    splits = {"dev": dev, "tune": tu, "eval": ev}
    for name, rows in splits.items():
        write_split(t, name, rows)
    ref = t.data / "splits.json"
    got = {k: [r["id"] for r in v] for k, v in splits.items()}
    if ref.exists():
        same = got == json.load(open(ref))
        print("splits match splits.json" if same else "WARNING: splits differ from splits.json (the released answers refer to splits.json)")
    else:
        json.dump(got, open(ref, "w"))
        print(f"→ {ref}")


# ---- decision model ----

def cmd_jev(a):
    """Ask the decision model every question that is not yet answered, for each document and each summary
    of a split. Answers are appended to tasks/<task>/data/jev_<split>.jsonl."""
    from concurrent.futures import ThreadPoolExecutor
    import httpx
    t = Task(a.task)
    key = qvec.env("TYPESAFE_API_KEY")
    if not key:
        sys.exit("set TYPESAFE_API_KEY (environment or .env)")
    qs = t.questions(a.qfile)
    if a.questions:
        qs = {q: qs[q] for q in a.questions}
    sp = t.load_split(a.split)
    have = t.scores(a.split)
    items = [(i, "doc", clip(x)) for i, x in sp["docs"].items()] + [(i, "sum", norm(x)) for i, x in sp["queries"].items()]
    todo = [(i, k, x, [q for q in qs if q not in have.get((i, k), {})]) for i, k, x in items]
    todo = [x for x in todo if x[3]][: a.limit or None]
    print(f"{len(todo)} texts (documents and summaries) to ask")
    tokens = [0]

    def one(item):
        # billing is per request (one read of the text plus the questions); by default all questions go in one request
        i, k, text, missing = item
        out, words = {}, None
        step = a.chunk or len(missing)
        for c in range(0, len(missing), step):
            body = lambda: {"state": {"document": text}, "model": a.model,
                            "questions": {q: qvec.jev_question(qs[q]) for q in missing[c:c + step]}}
            res = qvec.jev_call(client, key, body())
            while res is None:  # over the context limit: cut 20% of the words and ask again
                w = text.split()
                text = " ".join(w[: int(len(w) * 0.8)])
                words = len(text.split())
                res = qvec.jev_call(client, key, body())
            out.update({q: qvec.jev_value(v) for q, v in res["answers"].items()})
            tokens[0] += res.get("usage", {}).get("input_tokens", 0) or 0
        if words:
            print(f"  {i} ({k}): shortened to {words} words to fit the context", flush=True)
        return i, k, out

    with httpx.Client() as client, ThreadPoolExecutor(a.workers) as ex, open(t.data / f"jev_{a.split}.jsonl", "a") as f:
        for n, (i, k, out) in enumerate(ex.map(one, todo), 1):
            f.write(json.dumps({"id": i, "kind": k, "scores": out}) + "\n")
            if n % 200 == 0:
                f.flush()
                print(f"  {n}/{len(todo)}", flush=True)
    print(f"→ {t.data / f'jev_{a.split}.jsonl'} ({tokens[0]:,} input tokens)")


# ---- vectors and metrics ----

class Mat:
    """Expanded answers (texts x columns), as returned by qvec.expand, with column selection by question."""

    def __init__(self, P, K, col_q, n_q):
        self.P, self.K, self.col_q, self.n_q = P, K, col_q, n_q

    def sub(self, qidx):
        """Only the columns of questions qidx (renumbered in the order of qidx)."""
        m = {q: n for n, q in enumerate(qidx)}
        cols = [c for c, q in enumerate(self.col_q) if q in m]
        return Mat(self.P[:, cols], self.K[:, cols], np.array([m[self.col_q[c]] for c in cols]), len(qidx))

    def cols(self, j):
        return np.flatnonzero(self.col_q == j)

    def unit(self, how):
        return qvec.unit(qvec.standardize(self.P, self.K, self.col_q, how)[0])


def matrices(t, split, qids, qs):
    """Documents D and summaries Q of a split as Mat (row i of both is pair i). Every pair must have all answers."""
    sc = t.scores(split)
    ids = t.ids(split)
    missing = [i for i in ids if not all(q in sc.get((i, k), {}) for k in ("doc", "sum") for q in qids)]
    if missing:
        sys.exit(f"{len(missing)} pairs in {split} lack answers (e.g. {missing[0]}): run `jev` first")
    out = []
    for kind in ("doc", "sum"):
        P, K, _, col_q = qvec.expand(qs, qids, [sc[(i, kind)] for i in ids])
        out.append(Mat(P, K, col_q, len(qids)))
    return ids, out[0], out[1]


def qvec_sims(Q, D, how="zcos"):
    """Summaries x documents cosine. Documents and summaries are standardized separately, which evens out
    the different ways the decision model answers about a long document and about a short summary."""
    return Q.unit(how) @ D.unit(how).T


def metrics(S):
    """Rank of the correct document (the diagonal) for each query; ties get the average rank."""
    d = np.diag(S)[:, None]
    rank = (S > d).sum(1) + 0.5 * ((S == d).sum(1) - 1) + 1
    return {"MRR": float(np.mean(1 / rank)), "R@1": float(np.mean(rank <= 1)), "R@5": float(np.mean(rank <= 5)),
            "R@10": float(np.mean(rank <= 10)), "rank": rank}


def zrow(S):
    """Standardize each query's scores, so that methods with different score scales can be added."""
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def mcnemar(x, y):
    """Exact McNemar test on paired correctness x, y. Returns (only x correct, only y correct, two-sided p)."""
    from scipy.stats import binomtest
    b, c = int((x & ~y).sum()), int((~x & y).sum())
    return b, c, (binomtest(b, b + c).pvalue if b + c else 1.0)


def all_sims(t, split, qset=None):
    qs = t.questions()
    qids = t.qset(qset)
    ids, D, Q = matrices(t, split, qids, qs)
    S = {m: t.baseline(split, m) for m in BASELINES}
    S["qvec_zcos"] = qvec_sims(Q, D, "zcos")
    S["qvec_gzcos"] = qvec_sims(Q, D, "gzcos")
    return ids, qs, qids, D, Q, S


# ---- the paper's tables ----

def cmd_table(a):
    """Table 2 of the paper for one task: single methods, fusion with qvec, and fusion of the established
    retrievers. Fusion adds per-query z-scored similarities with equal weight."""
    t = Task(a.task)
    ids, qs, qids, D, Q, S = all_sims(t, a.split, a.qset)
    M = {m: metrics(X) for m, X in S.items()}
    fuse = lambda ms: metrics(sum(zrow(S[m]) for m in ms))
    top1 = lambda r: r["rank"] == 1
    lines = [f"{t.name}, {a.split}: {len(ids)} queries; qvec: {len(qids)} questions, {D.P.shape[1]} columns\n",
             "| | MRR | R@1 | R@5 | R@10 | a/b | p |", "|---|---|---|---|---|---|---|"]
    row = lambda name, r, test=None: lines.append(
        f"| {name} | {r['MRR']:.3f} | {r['R@1']:.3f} | {r['R@5']:.3f} | {r['R@10']:.3f} | "
        + (f"{test[0]}/{test[1]} | {'<.001' if test[2] < .001 else f'{test[2]:.3f}'} |" if test else " | |"))
    row("qvec (zcos)", M["qvec_zcos"])
    row("qvec (gzcos)", M["qvec_gzcos"])
    for m in BASELINES:
        row(NAMES[m], M[m])
    for how in ("gzcos", "zcos"):
        lines.append(f"| *fusion with qvec ({how}), compared with the partner alone* | | | | | | |")
        for m in BASELINES:
            r = fuse([m, f"qvec_{how}"])
            row(f"+ {NAMES[m]}", r, mcnemar(top1(M[m]), top1(r)))
    lines.append("| *fusion of established retrievers, compared with the stronger one* | | | | | | |")
    for x, y in itertools.combinations(BASELINES, 2):
        r = fuse([x, y])
        best = max((x, y), key=lambda m: M[m]["R@1"])
        row(f"{NAMES[x]}+{NAMES[y]}", r, mcnemar(top1(M[best]), top1(r)))
    three = fuse(BASELINES)
    row("All three", three)
    r = fuse(BASELINES + ["qvec_gzcos"])
    row("All three + qvec (gzcos)", r, mcnemar(top1(three), top1(r)))
    lines.append("| *BM25 with qvec (gzcos), compared with ColBERT alone* | | | | | | |")
    r, late = fuse(["bm25", "qvec_gzcos"]), BASELINES[2]
    row("BM25 + qvec (gzcos)", r, mcnemar(top1(M[late]), top1(r)))
    lines.append("\na/b: queries only the baseline (a) or only the fusion (b) ranks first; p: exact McNemar test (two-sided).")
    out = "\n".join(lines)
    if a.out:
        Path(a.out).write_text(out + "\n", encoding="utf-8")
    print(out)


def cmd_rescued(a):
    """For each baseline: queries it misses at rank 1, how many of them qvec ranks first, and how many of
    those the fusion (baseline + qvec gzcos) ranks first. Also the overlap of qvec's own misses."""
    t = Task(a.task)
    ids, qs, qids, D, Q, S = all_sims(t, a.split, a.qset)
    rq = metrics(S[f"qvec_{a.how}"])["rank"]
    print(f"{t.name}, {a.split}: {len(ids)} queries; qvec ({a.how}) misses {(rq > 1).sum()} at rank 1")
    print("| baseline | misses | of which qvec ranks first | of those, fusion ranks first | both miss |")
    print("|---|---|---|---|---|")
    for m in BASELINES:
        rb = metrics(S[m])["rank"]
        rf = metrics(zrow(S[m]) + zrow(S["qvec_gzcos"]))["rank"]
        miss = rb > 1
        res = miss & (rq == 1)
        print(f"| {NAMES[m]} | {miss.sum()} | {res.sum()} | {(res & (rf == 1)).sum()} | {(miss & (rq > 1)).sum()} |")
        if a.list:
            print("    " + ", ".join(f"{n}" for n in np.flatnonzero(res)))


def answer_str(q, a):
    if qvec.qtype(q) == "noul":
        return f"{a:.2f}"
    p = a["probabilities"]
    best = max(p, key=p.get)
    return f"{best} {p[best]:.2f}"


def cmd_explain(a):
    """Explain why qvec prefers the correct document over another one for a query: the answers of the
    query, the correct document and the other document, and each question's contribution to the cosine gap."""
    t = Task(a.task)
    ids, qs, qids, D, Q, S = all_sims(t, a.split, a.qset)
    i = int(a.query) if a.query.isdigit() else ids.index(a.query)
    if a.against in S:
        j = int(np.argmax(np.where(np.arange(len(ids)) == i, -np.inf, S[a.against][i])))
        label = f"{a.against} top"
    else:
        j = int(a.against) if a.against.isdigit() else ids.index(a.against)
        label = "other"
    zq, zd = Q.unit(a.how), D.unit(a.how)
    con = qvec.contributions(zq[i], zd[i], zd[j], D.col_q, len(qids))
    sc = t.scores(a.split)
    rows = {"query": sc[(ids[i], "sum")], "correct": sc[(ids[i], "doc")], label: sc[(ids[j], "doc")]}
    print(f"query {i} ({ids[i]}); correct = {ids[i]}; {label} = {ids[j]} (row {j}); qvec {a.how}")
    print(f"\n| question | query | correct | {label} | contribution |\n|---|---|---|---|---|")
    order = np.argsort(-con)
    for k in list(order[: a.top]) + ["…"] + list(order[::-1][:1]):
        if k == "…":
            print("| … | | | | |")
            continue
        q = qids[k]
        print(f"| {q}: {qs[q]['instructions']} | " + " | ".join(answer_str(qs[q], r[q]) for r in rows.values()) + f" | {con[k]:+.3f} |")
    ci, cj = float(zq[i] @ zd[i]), float(zq[i] @ zd[j])
    print(f"| cosine | | {ci:.3f} | {cj:.3f} | {ci - cj:+.3f} (sum of contributions {con.sum():+.3f}) |")


# ---- question selection ----

def cmd_screen(a):
    """Per question on a split: share of documents and summaries answered yes (choice: a non-null option
    first), agreement between a document and its own summary, and the MRR drop when the question is removed."""
    t = Task(a.task)
    qs = t.questions(a.qfile)
    qids = list(qs)
    ids, D, Q = matrices(t, a.split, qids, qs)
    full = metrics(qvec_sims(Q, D))
    corr = lambda x, y: float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
    res = []
    for j, q in enumerate(qids):
        c = D.cols(j)
        if qvec.qtype(qs[q]) == "noul":
            d, s = D.P[:, c[0]], Q.P[:, c[0]]
            r, agree, pd_, pq = corr(d, s), float(np.mean((d >= .5) == (s >= .5))), (d >= .5).mean(), (s >= .5).mean()
        else:
            r = float(np.nanmean([corr(D.P[:, k], Q.P[:, k]) for k in c]))
            top = lambda M: np.where(M.K[:, c[0]] >= .5, M.P[:, c].argmax(1), -1)  # -1 = mostly null
            agree, pd_, pq = float(np.mean(top(D) == top(Q))), (top(D) >= 0).mean(), (top(Q) >= 0).mean()
        keep = [k for k in range(len(qids)) if k != j]
        drop = full["MRR"] - metrics(qvec_sims(Q.sub(keep), D.sub(keep)))["MRR"]
        res.append((q, pd_, pq, r, agree, drop))
    lines = [f"{t.name}, {a.split}: {len(ids)} pairs; all {len(qids)} questions: MRR {full['MRR']:.3f}, R@1 {full['R@1']:.3f}\n",
             "| question | yes (documents) | yes (summaries) | correlation | agreement | MRR drop without it |", "|---|---|---|---|---|---|"]
    for q, pd_, pq, r, ag, dr in sorted(res, key=lambda x: -x[5]):
        lines.append(f"| {q} | {pd_:.2f} | {pq:.2f} | {r:.2f} | {ag:.2f} | {dr:+.4f} |")
    out = "\n".join(lines)
    if a.out:
        Path(a.out).write_text(out + "\n", encoding="utf-8")
    print(out)


def cmd_select(a):
    """Greedy backward elimination on dev: repeatedly remove the question whose removal raises dev MRR most,
    recording tune MRR at every step. The kept set is the one with the best tune MRR (dev has only 300 pairs,
    so stopping on dev alone would overfit)."""
    t = Task(a.task)
    qs = t.questions(a.qfile)
    cur = list(qs)
    _, Dd, Qd = matrices(t, "dev", cur, qs)
    _, Dt, Qt = matrices(t, "tune", cur, qs)
    col = {q: j for j, q in enumerate(cur)}
    m = lambda Q, D, keep: metrics(qvec_sims(Q.sub([col[q] for q in keep]), D.sub([col[q] for q in keep])))["MRR"]
    hist = [{"n": len(cur), "removed": None, "dev": m(Qd, Dd, cur), "tune": m(Qt, Dt, cur)}]
    print(f"all {len(cur)} questions: dev MRR {hist[0]['dev']:.4f}, tune MRR {hist[0]['tune']:.4f}")
    while len(cur) > 1:
        best = max(cur, key=lambda q: m(Qd, Dd, [x for x in cur if x != q]))
        nxt = [x for x in cur if x != best]
        dv = m(Qd, Dd, nxt)
        if dv < hist[-1]["dev"] - a.tol and len(cur) <= a.min_keep:
            break
        cur = nxt
        hist.append({"n": len(cur), "removed": best, "dev": dv, "tune": m(Qt, Dt, cur)})
        if len(cur) % 5 == 0 or dv < hist[-2]["dev"]:
            print(f"  {len(cur):3d} questions (removed {best}): dev {dv:.4f}, tune {hist[-1]['tune']:.4f}", flush=True)
    bt = max(hist, key=lambda h: h["tune"])
    removed = [h["removed"] for h in hist[1:hist.index(bt) + 1]]
    chosen = [q for q in qs if q not in removed]
    print(f"best on tune: {bt['n']} questions (tune MRR {bt['tune']:.4f}, dev {bt['dev']:.4f})")
    json.dump({"chosen": chosen, "history": hist}, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"→ {a.out}")


def add_bidir(p):
    p.add_argument("--colbert-bidir", action="store_true", help="ColBERT with the MaxSim of both directions averaged, "
                   "instead of the standard query-to-document MaxSim")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)

    def add(name, fn, split=None):
        p = sub.add_parser(name, help=(fn.__doc__ or "").split("\n")[0])
        p.add_argument("--task", choices=list(TASKS), required=True)
        if split:
            p.add_argument("--split", choices=["dev", "tune", "eval"], default=split)
        p.set_defaults(fn=fn)
        return p

    add("download", cmd_download)
    p = add("prepare", cmd_prepare)
    p.add_argument("--n-dev", type=int, default=300)
    p.add_argument("--max-sim", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p = add("jev", cmd_jev, "dev")
    p.add_argument("--qfile", nargs="+", help="question files (default: all drafted questions of the task)")
    p.add_argument("--questions", nargs="*", help="only these question ids")
    p.add_argument("--limit", type=int)
    p.add_argument("--chunk", type=int, default=0, help="questions per request (0 = all)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--model", default=qvec.JEV_MODEL)
    for name, fn in [("table", cmd_table), ("rescued", cmd_rescued), ("explain", cmd_explain)]:
        p = add(name, fn, "eval")
        p.add_argument("--qset", nargs="+", help="question set (default: the paper's)")
        if name in ("table", "rescued"):
            add_bidir(p)
        if name == "table":
            p.add_argument("--out")
        if name == "rescued":
            p.add_argument("--how", choices=["zcos", "gzcos"], default="zcos")
            p.add_argument("--list", action="store_true", help="print the row numbers of the rescued queries")
        if name == "explain":
            p.add_argument("--query", required=True, help="row number or id of the query")
            p.add_argument("--against", default="bm25", help="a baseline (its top other document) or a row number / id")
            p.add_argument("--how", choices=["zcos", "gzcos"], default="zcos")
            p.add_argument("--top", type=int, default=3)
    p = add("screen", cmd_screen, "dev")
    p.add_argument("--qfile", nargs="+")
    p.add_argument("--out")
    p = add("select", cmd_select)
    p.add_argument("--qfile", nargs="+")
    p.add_argument("--tol", type=float, default=0.0)
    p.add_argument("--min-keep", type=int, default=10)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if getattr(a, "colbert_bidir", False):
        BASELINES[2] = "colbert_bidir"
    a.fn(a)


if __name__ == "__main__":
    main()
