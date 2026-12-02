"""How much do two LLM runs on the SAME candidates agree? Reads promos.json only; calls no model.
Usage: python scripts/stability.py outputs/run_gemini_v1 outputs/run_gemini
Note: runs may differ in more than randomness (batch size, model, prompt). The script cannot tell; you must."""
import json, sys
from pathlib import Path
load = lambda d: {c["candidate_id"]: c for c in json.load(open(Path(d) / "promos.json", encoding="utf-8"))["all_candidates"]}
A, B = load(sys.argv[1]), load(sys.argv[2])
both = [i for i in A if i in B and A[i].get("llm") and B[i].get("llm")]
print(f"candidates judged by the LLM in both runs: {len(both)} (A has {len(A)}, B has {len(B)})")
dims = ("hook", "cliffhanger", "clarity", "emotion", "total")
def rank(xs):
    o = sorted(range(len(xs)), key=lambda i: xs[i]); r = [0.0] * len(xs); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and xs[o[j + 1]] == xs[o[i]]: j += 1
        for k in range(i, j + 1): r[o[k]] = (i + j) / 2 + 1
        i = j + 1
    return r
def spearman(x, y):
    rx, ry = rank(x), rank(y); n = len(x); mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry)); den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** .5
    return num / den if den else float("nan")
if both:
    for d in dims:
        x = [A[i]["scores"][d] for i in both]; y = [B[i]["scores"][d] for i in both]
        diffs = [abs(a - b) for a, b in zip(x, y)]; big = 20 if d == "total" else 2
        print(f"{d:12s} mean |diff|={sum(diffs)/len(diffs):.2f}  share with |diff|>={big}: {sum(v >= big for v in diffs)/len(diffs):.0%}  rank correlation={spearman(x, y):.2f}")
    print("verdict agreement:", f"{sum(A[i]['llm']['verdict'] == B[i]['llm']['verdict'] for i in both)/len(both):.0%}")
appA = {i for i, c in A.items() if c["status"] == "approved"}; appB = {i for i, c in B.items() if c["status"] == "approved"}
print(f"approved in both runs (same candidate id): {len(appA & appB)} of {len(appA)} / {len(appB)}")
def iou(a, b):
    inter = sum(max(0, min(x["end"], y["end"]) - max(x["start"], y["start"])) for x in a["segments"] for y in b["segments"] if x["episode"] == y["episode"])
    return inter / (a["duration"] + b["duration"] - inter)
print("approved in A that overlap an approved pick in B (IoU>=0.3):", sum(any(iou(A[i], B[j]) >= .3 for j in appB) for i in appA), "of", len(appA))
