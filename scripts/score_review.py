"""Score the filled-in blind review. Reads files only; calls no model.
Usage: python scripts/score_review.py outputs/review/blind_review_sheet.csv outputs/review/review_key.csv outputs/run_heuristic outputs/run_gemini"""
import csv, json, sys
from pathlib import Path
sheet, key, hdir, gdir = sys.argv[1:5]
rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8")))
S = {r["blind_id"]: r for r in rd(sheet)}; K = {r["blind_id"]: r for r in rd(key)}
load = lambda d: {c["candidate_id"]: c for c in json.load(open(Path(d) / "promos.json", encoding="utf-8"))["all_candidates"]}
H, G = load(hdir), load(gdir)
yn = lambda v: {"y": 1, "yes": 1, "n": 0, "no": 0}.get((v or "").strip().lower())
COLS = {"hook": "hook_ok(Y/N)", "cliffhanger": "cliffhanger_ok(Y/N)", "standalone": "standalone_ok(Y/N)", "would_post": "would_post(Y/N)"}
rows = []
for b, r in S.items():
    lab = {k: yn(r.get(c)) for k, c in COLS.items()}
    if lab["would_post"] is None: continue
    k = K[b]; rows.append({"id": b, "cid": k["candidate_id"], "h": int(k["heuristic_rank"]) if k["heuristic_rank"] else None,
                           "g": int(k["gemini_rank"]) if k["gemini_rank"] else None, **lab})
print(f"{len(rows)} of {len(S)} clips have a would_post label.")
if not rows: sys.exit("Fill in the would_post column first.")
def rate(rs, k):
    v = [r[k] for r in rs if r[k] is not None]; return f"{sum(v)}/{len(v)} = {sum(v)/len(v):.0%}" if v else "n/a"
print("\n== Share of reviewed clips you judged OK, by which method picked them")
for name, rs in (("heuristic top-20", [r for r in rows if r["h"]]), ("Gemini top-20", [r for r in rows if r["g"]]),
                 ("picked by both", [r for r in rows if r["h"] and r["g"]]), ("heuristic only", [r for r in rows if r["h"] and not r["g"]]),
                 ("Gemini only", [r for r in rows if r["g"] and not r["h"]])):
    print(f"{name:17s} n={len(rs):2d} | " + " | ".join(f"{k}: {rate(rs, k)}" for k in COLS))
print("\n== would_post among the top-N of each method's own ranking")
for n in (5, 10, 20):
    for name, key_ in (("heuristic", "h"), ("Gemini", "g")):
        rs = [r for r in rows if r[key_] and r[key_] <= n]; print(f"top {n:2d} {name:9s}: {rate(rs, 'would_post')}  (n={len(rs)})")
def auc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l == 1]; neg = [s for s, l in zip(scores, labels) if l == 0]
    if not pos or not neg: return None
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))
print("\n== Does each method's SCORE rank your 'would post' clips above the others? (AUC: 0.5 = no better than chance, 1.0 = perfect)")
print("   computed over all labelled clips, using the stored scores of that method; the clips are top picks, so scores are range-restricted")
for name, run, pick in (("heuristic total", H, lambda c: c["scores"]["total"]), ("Gemini total", G, lambda c: c["scores"]["total"])):
    sc = [pick(run[r["cid"]]) for r in rows]; a = auc(sc, [r["would_post"] for r in rows])
    print(f"{name:16s} AUC = {a:.2f}" if a is not None else f"{name:16s} needs both Y and N labels")
for dim, lab in (("hook", "hook"), ("cliffhanger", "cliffhanger"), ("clarity", "standalone")):
    ys = [r[lab] for r in rows]
    for name, run in (("heuristic", H), ("Gemini", G)):
        a = auc([run[r["cid"]]["scores"][dim] for r in rows], ys)
        if a is not None: print(f"   {dim:11s} score vs your {lab}_ok  [{name:9s}] AUC = {a:.2f}")
print("\nCAUTION: with ~30 clips, differences of a few clips or a few hundredths of AUC are not meaningful. Report counts, not just percentages.")
