"""qvec: document vectors whose dimensions are answers to human-readable questions.

A decision model (here TypeSafe Jev) answers a fixed set of questions about every document
and every query. The answer probabilities, after a small expansion, are the vector coordinates.

Question types (the "type" field of a question; default "noul"):
  noul    Yes/no. The answer is the probability of "yes". One column.
  choice  One of several unordered options. The answer is {"probabilities": {option: p}, "confidence": c}.
          Options listed in "null" (e.g. "not stated") get no column; their probability scales the
          other columns of the question toward zero (see `expand`). Every other option gets one column.
          If "ordered" lists the non-null options from low to high, the question is encoded like "score".
  score   One of ordered levels "0", "1", ... (low to high). Encoded as thermometer columns:
          column k holds P(level >= k), for k = 1 .. K-1, so confusing neighbouring levels costs little.

The similarity of two vectors is a cosine after standardization (`standardize`), so it decomposes
exactly into per-question contributions (`contributions`).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def env(name):
    """Read a setting from the environment, or else from a .env file next to this script."""
    if os.environ.get(name):
        return os.environ[name]
    p = HERE / ".env"
    if p.exists():
        for line in open(p):
            if line.startswith(name + "="):
                return line.split("=", 1)[1].strip().strip("\"'")
    return None


def load_questions(*paths):
    """Merge one or more question files ({question id: definition}) into one dict, keeping file order."""
    qs = {}
    for p in paths:
        qs.update(json.load(open(p, encoding="utf-8")))
    return qs


# ---- question types and expansion into columns ----

def qtype(q):
    return q.get("type", "noul")


def columns(q):
    """Column names of question q after expansion ([None] for a yes/no question)."""
    t = qtype(q)
    if t == "noul":
        return [None]
    if t == "choice":
        if "ordered" in q:
            return [f">={o}" for o in q["ordered"][1:]]
        return [o for o in q["criteria"] if o not in q.get("null", [])]
    return [f">={k}" for k in range(1, len(q["criteria"]))]


def levels(q):
    """Answer keys of an ordered question (score, or choice with "ordered"), low to high; None if unordered."""
    if qtype(q) == "score":
        return [str(k) for k in range(len(q["criteria"]))]
    return q.get("ordered")


def expand(qs, qids, rows):
    """Expand answers into columns.

    rows: one dict per document, {question id: stored answer} (see `jev_value`).
    Returns
      P      documents x columns, the column values
      K      documents x columns, how much the question is answered at all: 1 - P(null options)
             (always 1 for yes/no and score questions)
      cols   (question id, option) for each column
      col_q  index (into qids) of the question each column belongs to
    """
    cols = [(q, o) for q in qids for o in columns(qs[q])]
    col_q = np.array([qids.index(q) for q, _ in cols])
    P = np.zeros((len(rows), len(cols)))
    K = np.ones((len(rows), len(cols)))
    for n, r in enumerate(rows):
        c = 0
        for q in qids:
            d, a = qs[q], r[q]
            if qtype(d) == "noul":
                P[n, c] = a
                c += 1
                continue
            p = a["probabilities"]
            known = 1.0 - sum(p.get(o, 0.0) for o in d.get("null", []))
            lv = levels(d)
            if lv is None:
                for o in columns(d):
                    P[n, c], K[n, c] = p.get(o, 0.0), known
                    c += 1
            else:
                # thermometer: P(level >= k), renormalized over the non-null options
                x = [p.get(o, 0.0) / max(known, 1e-9) for o in lv]
                for k in range(1, len(lv)):
                    P[n, c], K[n, c] = sum(x[k:]), known
                    c += 1
    return P, K, cols, col_q


def standardize(P, K, col_q, how="zcos", stats=None):
    """Standardize the expanded matrix (before length normalization).

    zcos   each column to mean 0 and variance 1; agreement on a rare option counts strongly.
    gzcos  subtract each column's mean, then divide all columns of a question by the square root of
           the question's total column variance; every question then weighs as much as one yes/no question.
    Both multiply by K, so "not stated" on both sides is not a reason for similarity.
    Means and variances are weighted by K. Pass stats=(mean, scale) to reuse them for another collection.
    Returns (Z, stats).
    """
    if stats is None:
        mean = (P * K).sum(0) / (K.sum(0) + 1e-12)
        var = (K * (P - mean) ** 2).sum(0) / (K.sum(0) + 1e-12)
        if how == "zcos":
            scale = np.sqrt(var) + 1e-9
        elif how == "gzcos":
            gv = np.bincount(col_q, weights=var)
            scale = np.sqrt(gv[col_q]) + 1e-9
        else:
            raise ValueError(f"unknown standardization: {how}")
        stats = (mean, scale)
    mean, scale = stats
    return (P - mean) / scale * K, stats


def unit(Z):
    """Rows scaled to unit length (cosine similarity is then a dot product)."""
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)


def contributions(zq, za, zb, col_q, n_q):
    """Per-question contribution to cos(q, a) - cos(q, b), for unit-length rows zq, za, zb.
    The contributions sum exactly to the cosine gap."""
    return np.bincount(col_q, weights=zq * (za - zb), minlength=n_q)


# ---- decision model (TypeSafe Jev) ----

JEV_URL = "https://api.typesafe.ai/v1/systemone"
JEV_MODEL = "jev-1.13.0"


def jev_question(q):
    """The part of a question definition that is sent to the decision model."""
    return {"type": qtype(q), "instructions": q["instructions"], "criteria": q.get("criteria")}


def jev_value(ans):
    """Convert one answer from the API into the stored form: a number for yes/no questions;
    {"probabilities", "confidence"} otherwise. Options with probability 0 are dropped (read them as 0)."""
    if ans["type"] == "noul":
        return ans["noul"]
    return {"probabilities": {str(k): v for k, v in ans["probabilities"].items() if v}, "confidence": ans.get("confidence")}


def jev_call(client, key, body, tries=6, timeout=180):
    """POST one request with retries on transient errors. Returns the JSON response, or None when the
    document is longer than the model's context (HTTP 400 max_tokens_exceeded) so the caller can shorten it."""
    import time
    import httpx
    err = None
    for i in range(tries):
        try:
            r = client.post(JEV_URL, json=body, headers={"Authorization": f"Bearer {key}"}, timeout=timeout)
        except httpx.HTTPError as e:
            err = repr(e)
        else:
            if r.status_code == 200:
                return r.json()
            if r.status_code == 400 and "max_tokens_exceeded" in r.text:
                return None
            if r.status_code not in (429, 500, 502, 503, 529):
                sys.exit(f"Jev {r.status_code}: {r.text[:500]}")
            err = str(r.status_code)
        time.sleep(min(30, 2 ** i))
    sys.exit(f"Jev: retries exhausted ({err})")
