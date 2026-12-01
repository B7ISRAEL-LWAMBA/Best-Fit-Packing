import random
from src.packing import (best_fit_packing, concatenate_then_split, stats,
                         document_attention_mask)

def D(*lens): return [[0] * n for n in lens]

def test_slide4():
    s = best_fit_packing(D(700, 500, 300), 1000)
    assert sorted(sorted(len(c) for _, c in q) for q in s) == [[300, 700], [500]]
    assert stats(s, D(700, 500, 300), 1000)["utilization"] == 0.75

def test_slide9():
    docs = D(5, 5, 5)
    assert stats(concatenate_then_split(docs, 8), docs, 8) == {
        "sequences": 2, "splits": 1, "needless_splits": 1, "utilization": 0.9375}
    assert stats(best_fit_packing(docs, 8), docs, 8)["needless_splits"] == 0

def test_never_cuts_short_docs_and_never_overfills():
    random.seed(1)
    for _ in range(200):
        L = random.randint(4, 40)
        docs = D(*[random.randint(1, 2 * L) for _ in range(random.randint(1, 30))])
        seqs = best_fit_packing(docs, L)
        assert stats(seqs, docs, L)["needless_splits"] == 0
        assert all(sum(len(c) for _, c in s) <= L for s in seqs)
        assert sum(len(c) for s in seqs for _, c in s) == sum(map(len, docs))

def test_mask_blocks_other_documents():
    m = document_attention_mask([(0, [0, 0]), (1, [0, 0])], 4)
    assert m[3] == [False, False, True, True] and m[0] == [True, False, False, False]
