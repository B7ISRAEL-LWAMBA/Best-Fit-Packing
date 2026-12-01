"""Reproduces the worked examples on slides 2, 4 and 9."""
import random
from src.packing import (concatenate_then_split, best_fit_packing, stats,
                         document_attention_mask)

def docs_from_lengths(lengths):
    return [[0] * n for n in lengths]

def show(title, lengths, L):
    docs = docs_from_lengths(lengths)
    names = "ABCDEFGHIJ"
    print(f"\n=== {title}: L = {L}, documents = {dict(zip(names, lengths))}")
    for label, fn in [("Concatenation", concatenate_then_split),
                      ("Best-Fit", best_fit_packing)]:
        seqs = fn(docs, L)
        layout = [" + ".join(f"{names[i]}{len(c)}" for i, c in s) for s in seqs]
        st = stats(seqs, docs, L)
        print(f"{label:14s} {layout}")
        print(f"{'':14s} splits={st['splits']}  sequences={st['sequences']}  "
              f"used={st['utilization']:.2%}")

show("Slide 4", [700, 500, 300], 1000)
show("Slide 9", [5, 5, 5], 8)

print("\n=== Slide 6: document attention mask for A3 + B3")
seq = [(0, [0, 0, 0]), (1, [0, 0, 0])]
labels = ["A1", "A2", "A3", "B1", "B2", "B3"]
print("     " + " ".join(labels))
for lab, row in zip(labels, document_attention_mask(seq, 6)):
    print(f"{lab}   " + "  ".join("#" if x else "." for x in row))

print("\n=== Simulated dataset: 20,000 docs, L = 2048")
random.seed(0)
lengths = [max(1, int(random.lognormvariate(6.3, 1.2))) for _ in range(20000)]
docs = docs_from_lengths(lengths)
for label, fn in [("Concatenation", concatenate_then_split), ("Best-Fit", best_fit_packing)]:
    st = stats(fn(docs, 2048), docs, 2048)
    print(f"{label:14s} sequences={st['sequences']:,}  needless splits={st['needless_splits']:,}  "
          f"used={st['utilization']:.2%}")
