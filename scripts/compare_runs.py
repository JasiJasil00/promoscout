"""Summarise a heuristic run and an LLM run so results can be checked from the exported files only.
Usage: python scripts/compare_runs.py outputs/run_heuristic outputs/run_gemini
Prints counts and short per-promo lines. It reads files; it does not call any model."""
import json, re, sys
from collections import Counter
from pathlib import Path

H, G = Path(sys.argv[1]), Path(sys.argv[2])
load = lambda d: json.load(open(d / "promos.json", encoding="utf-8"))
h, g = load(H), load(G)
hall, gall = h["all_candidates"], g["all_candidates"]
mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else None
fmt = lambda t: f"{int(t // 60):02d}:{t % 60:05.2f}"
seg = lambda c: " | ".join(f"Ep{s['episode']} {fmt(s['start'])}-{fmt(s['end'])}" for s in c["segments"])

print("RUN INFO:", g["run"].get("mode"), "| heuristic run:", h["run"].get("mode"))
print("\n== 1. COVERAGE")
for name, allc in (("heuristic", hall), ("llm run", gall)):
    app = [c for c in allc if c["status"] == "approved"]
    print(f"{name}: candidates={len(allc)} approved={len(app)} "
          f"score_source(all)={dict(Counter(c['scores']['source'] for c in allc))} "
          f"score_source(approved)={dict(Counter(c['scores']['source'] for c in app))}")
print("status counts (llm run):", dict(Counter(c["status"] for c in gall)))

print("\n== 2. OVERLAP OF TOP-20 LISTS")
ha = {c["candidate_id"]: c for c in hall if c["status"] == "approved"}
ga = {c["candidate_id"]: c for c in gall if c["status"] == "approved"}
same_id = set(ha) & set(ga)
def iou(a, b):
    inter = sum(max(0, min(x["end"], y["end"]) - max(x["start"], y["start"])) for x in a["segments"] for y in b["segments"] if x["episode"] == y["episode"])
    uni = a["duration"] + b["duration"] - inter
    return inter / uni if uni else 0
near = [gid for gid, gc in ga.items() if any(iou(gc, hc) >= 0.3 for hc in ha.values())]
print(f"identical candidate ids in both lists: {len(same_id)}  | llm picks overlapping a heuristic pick (IoU>=0.3): {len(near)}")
print("identical ids:", sorted(same_id))

print("\n== 3. SCORE DISTRIBUTIONS (llm run, approved)")
app = sorted(ga.values(), key=lambda c: c["rank"])
for d in ("hook", "cliffhanger", "clarity", "emotion"):
    xs = [c["scores"][d] for c in app]
    print(f"{d:12s} mean={mean(xs)} min={min(xs)} max={max(xs)}  count>=9: {sum(x >= 9 for x in xs)}")
print("total: mean", mean([c["scores"]["total"] for c in app]), "min", min(c["scores"]["total"] for c in app), "max", max(c["scores"]["total"] for c in app))
print("mean (llm - heuristic) over ALL llm-scored candidates:")
llm_c = [c for c in gall if c["scores"]["source"] == "llm"]
for d in ("hook", "cliffhanger", "clarity", "emotion"):
    print(f"  {d:12s} {mean([c['scores'][d] - c['det'][d] for c in llm_c])}  (n={len(llm_c)})")
print("joined (multi-segment) among approved:", sum(c["origin"] == "joined" for c in app), "of", len(app))

print("\n== 4. FLAGS")
fl = lambda cs: Counter(f["code"] for c in cs for f in c["flags"])
print("all candidates:", dict(fl(gall)))
print("approved only:", dict(fl(app)))

print("\n== 5. TIMING OF CITED EVIDENCE (checked from the clip text, not by the model)")
def block_times(c):
    out = {}
    for line in c["text"].split("\n"):
        m = re.match(r"\[(E\d+-S\d+-B\d+)\] ([\d.]+)-([\d.]+) ", line)
        if m: out[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    return out
late_hook, early_cliff = [], []
for c in app:
    l = c.get("llm");  bt = block_times(c)
    if not l: continue
    s0 = c["segments"][0]["start"]; hb = l["hook"]["block_id"]
    if hb in bt and bt[hb][0] - s0 > 3.0: late_hook.append((c["rank"], round(bt[hb][0] - s0, 1)))
    e1 = c["segments"][-1]["end"]; cb = l["cliffhanger"]["block_id"]
    if cb in bt and e1 - bt[cb][1] > 6.0: early_cliff.append((c["rank"], round(e1 - bt[cb][1], 1)))
print("approved whose cited HOOK starts >3s after the clip start (rank, seconds):", late_hook)
print("approved whose cited CLIFFHANGER ends >6s before the clip end (rank, seconds):", early_cliff)

print("\n== 6. APPROVED PROMOS (llm run)")
print("rank tier segments | dur | total | hook/cliff/clar/emo | conf | verdict | warn+error flags")
for c in app:
    s = c["scores"]; l = c.get("llm")
    wf = ",".join(f["code"] for f in c["flags"] if f["severity"] in ("warn", "error")) or "-"
    print(f"{c['rank']:>3} {c['tier']} {seg(c)} | {c['duration']:.0f}s | {s['total']:.0f} | {s['hook']:.0f}/{s['cliffhanger']:.0f}/{s['clarity']:.0f}/{s['emotion']:.0f} | {s['confidence']} | {l['verdict'] if l else 'heur'} | {wf}")

print("\n== 7. RAW LLM LOG")
rows = [json.loads(x) for x in open(G / "raw_llm_outputs.jsonl", encoding="utf-8") if x.strip()]
print("records:", len(rows), "| cached:", sum(bool(r.get("cached")) for r in rows), "| with errors:", sum("error" in r for r in rows))
errs = Counter(re.sub(r"\d{3,}", "N", re.findall(r"HTTP \d+|JSONDecodeError|timed out|Timeout|network error", r["error"])[0] if re.findall(r"HTTP \d+|JSONDecodeError|timed out|Timeout|network error", r["error"]) else r["error"][:40]) for r in rows if "error" in r)
print("error types:", dict(errs))
print("\nParse warnings:", json.load(open(G / "parse_report.json", encoding="utf-8"))["episode_warnings"])
