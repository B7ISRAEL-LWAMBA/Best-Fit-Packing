"""Concatenation vs. Best-Fit Packing (Ding et al., ICML 2024).

Documents are lists of token ids (or just lengths). Every function here
works on plain Python lists so the demo runs without a GPU.
"""
from __future__ import annotations
from typing import List, Sequence

Doc = List[int]          # a document = list of token ids
Seq = List[tuple]        # a training sequence = list of (doc_id, chunk) pieces


# ---------------------------------------------------------------- baseline
def concatenate_then_split(docs: Sequence[Doc], L: int) -> List[Seq]:
    """Join all documents end to end, then cut every L tokens."""
    stream = [(i, t) for i, d in enumerate(docs) for t in d]
    seqs = []
    for start in range(0, len(stream), L):
        window = stream[start:start + L]
        pieces, cur_id, cur = [], None, []
        for doc_id, tok in window:
            if doc_id != cur_id and cur:
                pieces.append((cur_id, cur))
                cur = []
            cur_id = doc_id
            cur.append(tok)
        if cur:
            pieces.append((cur_id, cur))
        seqs.append(pieces)
    return seqs


# ---------------------------------------------------------- best-fit packing
def split_overlong(docs: Sequence[Doc], L: int) -> List[tuple]:
    """Cut only documents longer than L into chunks of at most L tokens."""
    chunks = []
    for i, d in enumerate(docs):
        for s in range(0, len(d), L):
            chunks.append((i, list(d[s:s + L])))
    return chunks


class _SegmentTree:
    """Max-tree over capacities 0..L. Leaf c is 1 if some open sequence has
    exactly c free tokens. Finding the smallest capacity >= size is O(log L)."""

    def __init__(self, L: int):
        self.n = 1
        while self.n < L + 1:
            self.n *= 2
        self.tree = [0] * (2 * self.n)

    def set(self, cap: int, present: bool):
        i = cap + self.n
        self.tree[i] = 1 if present else 0
        i //= 2
        while i:
            self.tree[i] = max(self.tree[2 * i], self.tree[2 * i + 1])
            i //= 2

    def smallest_at_least(self, size: int, node=1, lo=0, hi=None):
        if hi is None:
            hi = self.n - 1
        if hi < size or not self.tree[node]:
            return None
        if lo == hi:
            return lo
        mid = (lo + hi) // 2
        left = self.smallest_at_least(size, 2 * node, lo, mid)
        return left if left is not None else self.smallest_at_least(size, 2 * node + 1, mid + 1, hi)


def best_fit_packing(docs: Sequence[Doc], L: int) -> List[Seq]:
    """Best-Fit Decreasing: longest chunk first, into the fullest sequence
    that still has room. O(N log L) after sorting (counting sort works too,
    since every chunk length is between 1 and L)."""
    chunks = sorted(split_overlong(docs, L), key=lambda c: len(c[1]), reverse=True)
    tree = _SegmentTree(L)
    buckets = {c: [] for c in range(L + 1)}   # free space -> sequence indices
    seqs: List[Seq] = []
    for doc_id, chunk in chunks:
        cap = tree.smallest_at_least(len(chunk))
        if cap is None:
            idx, cap = len(seqs), L
            seqs.append([])
        else:
            idx = buckets[cap].pop()
            if not buckets[cap]:
                tree.set(cap, False)
        seqs[idx].append((doc_id, chunk))
        new_cap = cap - len(chunk)
        if new_cap > 0:
            buckets[new_cap].append(idx)
            tree.set(new_cap, True)
    return seqs


# ------------------------------------------------------------------- metrics
def stats(seqs: List[Seq], docs: Sequence[Doc], L: int) -> dict:
    pieces_per_doc = {}
    for s in seqs:
        for doc_id, _ in s:
            pieces_per_doc[doc_id] = pieces_per_doc.get(doc_id, 0) + 1
    min_pieces = {i: max(1, -(-len(d) // L)) for i, d in enumerate(docs)}
    needless = sum(pieces_per_doc[i] - min_pieces[i] for i in pieces_per_doc)
    used = sum(len(c) for s in seqs for _, c in s)
    return {
        "sequences": len(seqs),
        "splits": sum(p - 1 for p in pieces_per_doc.values()),
        "needless_splits": needless,
        "utilization": used / (len(seqs) * L),
    }


def document_attention_mask(seq: Seq, L: int):
    """Causal mask restricted to each document (slide 6).
    mask[q][k] is True when query q may attend to key k."""
    owner = [doc_id for doc_id, chunk in seq for _ in chunk]
    n = len(owner)
    return [[k <= q and owner[k] == owner[q] for k in range(n)] for q in range(n)]
