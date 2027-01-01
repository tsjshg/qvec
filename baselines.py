"""Baseline retrievers for the LoCoV1 tasks: summaries (queries) x documents similarity matrices.

  python3 baselines.py --task govreport run --split eval --method bm25|qwen3|colbert|colbert_bidir
      → tasks/<task>/data/sims_<split>_<method>.npy   (row i = summary i, column j = document j)

  bm25     BM25 (k1=1.2, b=0.75) over the document's words; each distinct query word counts once.
  qwen3    Qwen3-Embedding-0.6B. The query gets a task instruction (as the model card recommends); documents
           are encoded as they are. Up to 8,192 tokens.
  colbert  GTE-ModernColBERT-v1 with the standard query-to-document MaxSim: for each query token, the most similar
           document token; averaged over the query tokens. Queries are encoded on the document side, because they
           exceed the default query length of the model (48 tokens). Up to 8,192 tokens.
  colbert_bidir  The same embeddings, with the MaxSim scores of both directions averaged. For comparison only
           (docs/supplement.md, section 10).
Rows and columns follow tasks/<task>/data/splits.json. Needs `locov1.py download` and `prepare` first.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import locov1


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def bm25(qs, ds, k1=1.2, b=0.75):
    from sklearn.feature_extraction.text import CountVectorizer
    cv = CountVectorizer(lowercase=True, stop_words="english", token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]+\b")
    tf = cv.fit_transform(ds).tocsr().astype(np.float32)
    N = tf.shape[0]
    dl = np.asarray(tf.sum(1)).ravel()
    df = np.asarray((tf > 0).sum(0)).ravel()
    idf = np.log(1 + (N - df + 0.5) / (df + 0.5))
    rows = np.repeat(np.arange(N), np.diff(tf.indptr))
    W = tf.copy()
    W.data = idf[W.indices] * tf.data * (k1 + 1) / (tf.data + k1 * (1 - b + b * dl[rows] / dl.mean()))
    B = (cv.transform(qs) > 0).astype(np.float32)
    return (B @ W.T).toarray()


def qwen3(qs, ds, instruct):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device=device(), tokenizer_kwargs={"padding_side": "left"})
    m.max_seq_length = 8192
    enc = lambda xs, prompt, bs: m.encode(xs, prompt=prompt, batch_size=bs, show_progress_bar=True,
                                          convert_to_numpy=True, normalize_embeddings=True)
    order = np.argsort([len(t) for t in ds])
    Ed = enc([ds[i] for i in order], None, 1)
    E = np.zeros_like(Ed)
    E[order] = Ed
    Eq = enc(qs, instruct, 8)
    return Eq @ E.T


def encode_colbert_docs(texts, max_len=8192, batch=4):
    """Document-side token embeddings of GTE-ModernColBERT-v1, written out directly (PyLate's processing):
    insert the [D] marker after [CLS] → ModernBERT → linear layer to 128 dims → L2 normalize.
    Punctuation tokens (the model's skiplist) and padding are dropped."""
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer
    dev = device()
    path = Path(snapshot_download("lightonai/GTE-ModernColBERT-v1"))
    cfg = json.load(open(path / "config_sentence_transformers.json"))
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path).to(dev).eval()
    W = load_file(path / "1_Dense" / "model.safetensors")["linear.weight"].to(dev)
    prefix = tok.convert_tokens_to_ids(cfg["document_prefix"])
    skip = torch.tensor([tok.convert_tokens_to_ids(w) for w in cfg["skiplist_words"]], device=dev)
    out = [None] * len(texts)
    order = np.argsort([len(t) for t in texts])
    with torch.no_grad():
        for k in range(0, len(texts), batch):
            idx = order[k:k + batch]
            enc = tok([texts[i] for i in idx], truncation=True, max_length=max_len - 1, padding=True, return_tensors="pt").to(dev)
            ids_ = torch.cat([enc["input_ids"][:, :1], torch.full_like(enc["input_ids"][:, :1], prefix), enc["input_ids"][:, 1:]], 1)
            att = torch.cat([enc["attention_mask"][:, :1], torch.ones_like(enc["attention_mask"][:, :1]), enc["attention_mask"][:, 1:]], 1)
            h = model(input_ids=ids_, attention_mask=att).last_hidden_state
            e = torch.nn.functional.normalize(h @ W.T, dim=-1)
            keep = att.bool() & ~torch.isin(ids_, skip)
            for r, i in enumerate(idx):
                out[i] = e[r][keep[r]].half().cpu()
            if k % 400 == 0:
                print(f"    {k}/{len(texts)}", flush=True)
    return out


def colbert(qs, ds, batch=16, bidir=False):
    import torch
    dev = device()
    Q = encode_colbert_docs(qs)
    D = encode_colbert_docs(ds, batch=1)
    lens = np.array([d.shape[0] for d in D])
    by_len = np.argsort(lens)
    S = np.zeros((len(Q), len(D)), dtype=np.float32)
    for qn, qa in enumerate(Q):
        Qa = qa.to(dev)
        for k in range(0, len(D), batch):
            idx = by_len[k:k + batch]
            L = lens[idx].max()
            pad = torch.zeros((len(idx), L, Qa.shape[1]), dtype=torch.float16)
            mask = torch.zeros((len(idx), L), dtype=torch.bool)
            for r, j in enumerate(idx):
                pad[r, :lens[j]] = D[j]
                mask[r, :lens[j]] = True
            pad, mask = pad.to(dev), mask.to(dev)
            sim = torch.einsum("qd,bld->bql", Qa, pad).float().masked_fill(~mask[:, None, :], -1e4)
            a2b = sim.max(2).values.mean(1)
            if bidir:
                b2a = sim.max(1).values.masked_fill(~mask, 0).sum(1) / mask.sum(1)
                a2b = (a2b + b2a) / 2
            S[qn, idx] = a2b.cpu().numpy()
        if (qn + 1) % 100 == 0:
            print(f"    queries {qn + 1}/{len(Q)}", flush=True)
    return S


def cmd_run(a):
    t = locov1.Task(a.task)
    sp = t.load_split(a.split)
    ids = t.ids(a.split)
    ds = [locov1.clip(sp["docs"][i]) for i in ids]
    qs = [locov1.norm(sp["queries"][i]) for i in ids]
    fn = {"bm25": bm25, "qwen3": lambda q, d: qwen3(q, d, t.cfg["qwen_instruct"]), "colbert": colbert,
          "colbert_bidir": lambda q, d: colbert(q, d, bidir=True)}[a.method]
    S = fn(qs, ds).astype(np.float32)
    out = t.data / f"sims_{a.split}_{a.method}.npy"
    np.save(out, S)
    r = locov1.metrics(S)
    print(f"{a.method} ({t.name}, {a.split}, {len(ids)} queries): MRR {r['MRR']:.3f}, R@1 {r['R@1']:.3f}, R@10 {r['R@10']:.3f} → {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(locov1.TASKS), required=True)
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("run")
    p.add_argument("--split", choices=["dev", "tune", "eval"], required=True)
    p.add_argument("--method", choices=["bm25", "qwen3", "colbert", "colbert_bidir"], required=True)
    p.set_defaults(fn=cmd_run)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
