"""Build a BLIND human-review pack from the heuristic top-20 and the Gemini top-20. Reads files only; calls no model.
Usage: python scripts/make_review_pack.py outputs/run_heuristic outputs/run_gemini [--out outputs/review] [--seed 7]
Writes: review_pack.md (clips to read, no scores, no source), blind_review_sheet.csv (to fill in), review_key.csv (DO NOT open until done)."""
import argparse, csv, json, random, re
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("heuristic_dir"); ap.add_argument("gemini_dir")
ap.add_argument("--out", default="outputs/review"); ap.add_argument("--seed", type=int, default=7); a = ap.parse_args()
load = lambda d: json.load(open(Path(d) / "promos.json", encoding="utf-8"))["all_candidates"]
H, G = load(a.heuristic_dir), load(a.gemini_dir)
items = {}
for tag, run in (("h", H), ("g", G)):
    for c in run:
        if c["status"] == "approved":
            it = items.setdefault(c["candidate_id"], {"c": c, "h": "", "g": ""}); it[tag] = c["rank"]
ids = sorted(items); random.Random(a.seed).shuffle(ids)
blind = {cid: f"R{n:02d}" for n, cid in enumerate(ids, 1)}

LINE = re.compile(r"^\[(E\d+)-S\d+-B\d+\] ([\d.]+)-([\d.]+) ([^:]+): (.*)$")
mmss = lambda t: f"{int(t // 60):02d}:{t % 60:04.1f}"
def seg_index(c, ep, t):
    return next((i for i, s in enumerate(c["segments"]) if s["episode"] == ep and s["start"] - 0.2 <= t < s["end"] + 0.2), None)
def render(c):
    out, last = [], None
    for line in c["text"].split("\n"):
        m = LINE.match(line)
        if not m: continue
        ep, t, who, txt = int(m.group(1)[1:]), float(m.group(2)), m.group(4), m.group(5)
        si = seg_index(c, ep, t)
        if si != last:
            out.append(f"\n=== segment {si + 1 if si is not None else '?'}: Episode {ep} ===" if len(c["segments"]) > 1 else f"=== Episode {ep} ===")
            last = si
        off = t - c["segments"][si]["start"] if si is not None else 0
        tag = f"[{mmss(t)} +{off:4.1f}s]"
        out.append(f'{tag} {who}: "{txt}"' if who not in ("CAMERA", "ACTION", "SFX") else f"{tag} ({who.lower()}) {txt}")
    return "\n".join(out)

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
md = ["# Blind review pack", "",
      "For EACH clip answer four questions (write the answers in blind_review_sheet.csv):",
      "1. **hook_ok**: do the first ~3 seconds (the `+0.0s` to `+3.0s` lines) make a scrolling stranger stop?",
      "2. **cliffhanger_ok**: does the clip end at an unresolved moment that makes you want the next episode?",
      "3. **standalone_ok**: could someone who has NEVER seen the show tell who is involved, what is happening and why it matters?",
      "   (You know the show, so judge as honestly as you can as a stranger.)",
      "4. **would_post**: would you actually post this as a promo?", "",
      "Camera and action lines show what the viewer would see. Times are episode-relative. Do not open review_key.csv until you have finished.", ""]
rows = []
for cid in sorted(items, key=lambda x: blind[x]):
    c = items[cid]["c"]; segs = " | ".join(f"Ep{s['episode']} {mmss(s['start'])}-{mmss(s['end'])}" for s in c["segments"])
    kind = "single continuous clip" if len(c["segments"]) == 1 else f"JOINED from {len(c['segments'])} separate moments"
    md += [f"## {blind[cid]}  ({c['duration']:.0f}s, {kind})", f"`{segs}`", "", "```", render(c), "```", ""]
    rows.append([blind[cid], f"{c['duration']:.0f}", segs, "", "", "", "", ""])
(out / "review_pack.md").write_text("\n".join(md), encoding="utf-8")
with open(out / "blind_review_sheet.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["blind_id", "duration_s", "segments", "hook_ok(Y/N)", "cliffhanger_ok(Y/N)", "standalone_ok(Y/N)", "would_post(Y/N)", "notes"]); w.writerows(rows)
with open(out / "review_key.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["blind_id", "candidate_id", "heuristic_rank", "gemini_rank"])
    for cid in sorted(items, key=lambda x: blind[x]): w.writerow([blind[cid], cid, items[cid]["h"], items[cid]["g"]])
both = sum(1 for v in items.values() if v["h"] and v["g"])
print(f"{len(items)} clips to review ({sum(1 for v in items.values() if v['h'])} heuristic picks, {sum(1 for v in items.values() if v['g'])} Gemini picks, {both} picked by both). Wrote {out}/")
