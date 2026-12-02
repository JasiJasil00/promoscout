"""Explain malformed-JSON failures from a raw_llm_outputs.jsonl. Reads files only; calls no model.
Usage: python scripts/json_errors.py outputs/run_gemini_unpatched/raw_llm_outputs.jsonl [more.jsonl ...]"""
import json, re, sys
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    errs = [r for r in rows if "error" in r]
    print(f"== {path}: {len(rows)} records, {len(errs)} error records")
    for r in errs:
        t = r.get("response") or ""; m = re.search(r"\(char (\d+)\)", r["error"]); pos = int(m.group(1)) if m else None
        print(f"- {r['tag']} attempt {r['attempts']} | {r['error'][:90]} | response length {len(t)} | meta {r.get('meta')}")
        if pos is not None and t:
            print("    around the error:", repr(t[max(0, pos - 90): pos + 40]))
        fixed = re.sub(r",\s*([}\]])", r"\1", t)
        try: json.loads(fixed); print("    parses after removing trailing commas: YES")
        except Exception as e: print("    parses after removing trailing commas: no |", str(e)[:70])
        print("    looks truncated (does not end with } or ]):", not t.rstrip().endswith(("}", "]", "```")))
