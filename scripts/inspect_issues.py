"""Deeper look at the problems visible in compare_runs.py. Reads promos.json only; calls no model.
Usage: python scripts/inspect_issues.py outputs/run_gemini > outputs/issues.txt"""
import json, re, sys
from collections import Counter
from pathlib import Path

d = json.load(open(Path(sys.argv[1]) / "promos.json", encoding="utf-8"))
allc = d["all_candidates"]; app = sorted([c for c in allc if c["status"] == "approved"], key=lambda c: c["rank"])
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[“”\"]", "", s or "")).strip().lower()
fmt = lambda t: f"{int(t // 60):02d}:{t % 60:05.2f}"
seg = lambda c: " | ".join(f"Ep{s['episode']} {fmt(s['start'])}-{fmt(s['end'])}" for s in c["segments"])

def blocks(c):
    out = {}
    for line in c["text"].split("\n"):
        m = re.match(r"\[(E\d+-S\d+-B\d+)\] [\d.]+-[\d.]+ [^:]+: (.*)$", line)
        if m: out[m.group(1)] = m.group(2)
    return out

llm = [c for c in allc if c.get("llm")]
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))      # use the PIPELINE's own matcher, not a simpler one
from promoscout.evidence import resolve_quote, clip_blocks, _NULLISH
from promoscout.models import Candidate
print("== A. EVIDENCE CHECK, using the pipeline's matcher (all LLM-judged candidates)")
print("categories: consistent = quote found and the stored block id holds it | id differs = quote found, stored id is not the block holding it")
print("            not found = quote is not in the clip | no quote = the model gave none ('' or 'None')")
for dim in ("hook", "cliffhanger", "emotion"):
    cnt = Counter()
    for c in llm:
        cand = Candidate.model_validate(c); j = c["llm"][dim]; q = (j.get("evidence_quote") or "").strip()
        if q.lower() in _NULLISH: cnt["no quote"] += 1; continue
        found, bid = resolve_quote(clip_blocks(cand), q, j.get("block_id", ""))
        cnt["not found" if not found else ("consistent" if (dim == "emotion" or bid in (None, j.get("block_id"))) else "id differs")] += 1
    print(f"{dim:12s}", dict(cnt))
print("repairs recorded by the pipeline (flag evidence_block_repaired):", sum(f["code"] == "evidence_block_repaired" for c in allc for f in c["flags"]), "flags")

print("\n== B. REJECTED CANDIDATES: what did we throw away?")
rej = [c for c in allc if c["status"] == "rejected"]
floor = min(c["scores"]["total"] for c in app)
print(f"rejected={len(rej)}; lowest approved total={floor}; rejected that scored >= that floor: {sum(c['scores']['total'] >= floor for c in rej)}")
print("rejection reasons:", dict(Counter(f['code'] for c in rej for f in c['flags'] if f['severity'] == 'error')))
for c in sorted(rej, key=lambda c: -c["scores"]["total"])[:10]:
    er = "; ".join(f"{f['code']}: {f['message'][:90]}" for f in c["flags"] if f["severity"] == "error")
    print(f" total={c['scores']['total']:.0f} {seg(c)} | {er or 'verdict/min-score/other'}")

print("\n== C. APPROVED PAIRS THAT SHARE FOOTAGE (>=3s)")
for i, a in enumerate(app):
    for b in app[i + 1:]:
        sh = sum(max(0, min(x["end"], y["end"]) - max(x["start"], y["start"])) for x in a["segments"] for y in b["segments"] if x["episode"] == y["episode"])
        if sh >= 3: print(f" rank {a['rank']} & rank {b['rank']}: {sh:.1f}s shared | {seg(a)}  <->  {seg(b)}")

print("\n== D. missing_context: how informative is it?")
n = Counter(len(c["llm"]["clarity"]["missing_context"]) for c in llm)
print("items per candidate (count of candidates):", dict(sorted(n.items())))
for c in app[:3]: print(f" rank {c['rank']} example:", c["llm"]["clarity"]["missing_context"][:3])

print("\n== E. VERDICTS AND WEAK APPROVALS")
print("verdict all:", dict(Counter(c["llm"]["verdict"] for c in llm)), "| approved:", dict(Counter(c["llm"]["verdict"] for c in app if c.get("llm"))))
for c in app:
    s = c["scores"]
    if s["hook"] <= 4 or s["clarity"] <= 4 or s["cliffhanger"] <= 5: print(f" weak dimension at rank {c['rank']}: hook={s['hook']} cliff={s['cliffhanger']} clarity={s['clarity']}")

print("\n== F. RANK vs TOTAL (diversity penalty effect)")
by_total = sorted(app, key=lambda c: -c["scores"]["total"])
print("rank order by selection :", [c["rank"] for c in app])
print("same list sorted by total:", [c["rank"] for c in by_total])
print("rank/total pairs:", [(c["rank"], round(c["scores"]["total"])) for c in app])
