"""Grounds model-cited evidence in the parsed clip text. Python, not the model, decides what is verbatim and where it is."""
from __future__ import annotations
import re
from .models import AuditFlag, Candidate

_LINE = re.compile(r"^\[(E\d+-S\d+-B\d+)\] ([\d.]+)-([\d.]+) ([^:]+): (.*)$")
_NONDLG = {"CAMERA", "ACTION", "SFX"}
_SPLIT = re.compile(r"\.\.\.|…|\[\.\.\.\]|\s/\s")


def norm(s: str | None) -> str:
    """Lowercase, straighten apostrophes, drop punctuation. Evidence is judged on WORDS, not punctuation."""
    return re.sub(r"[^a-z0-9']+", " ", (s or "").lower().replace("’", "'")).strip()


def clip_blocks(c: Candidate) -> list[dict]:
    out = []
    for line in c.text.split("\n"):
        m = _LINE.match(line)
        if m:
            out.append({"id": m.group(1), "start": float(m.group(2)), "end": float(m.group(3)),
                        "who": m.group(4), "text": m.group(5), "n": norm(m.group(5))})
    return out


_NULLISH = {"", "none", "null", "n/a", "na", "nil", "-"}


def _label_prefixes(blocks: list[dict]) -> set[str]:
    """Models often copy the prompt's line format ('SFX: ...', 'CATHERINE (Trembling): ...') into the quote."""
    ps = {"sfx", "sound fx", "action", "camera"}
    for b in blocks:
        who = b["who"].strip().lower()
        ps.add(who); ps.add(re.sub(r"\s*\([^)]*\)", "", who).strip())
    return {p for p in ps if p}


def _strip_label(frag: str, prefixes: set[str]) -> str:
    f = re.sub(r"^\s*\[[^\]]*\]\s*", "", frag)                          # [block id]
    f = re.sub(r"^\s*\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?\s+", "", f)       # 12.3-15.0 timestamps
    for p in sorted(prefixes, key=len, reverse=True):
        m = re.match(rf"\s*{re.escape(p)}(?:\s*\([^)]*\))?\s*:\s*", f, re.I)
        if m:
            return f[m.end():]
    return f


def _has(hay: str, frag: str) -> bool:
    return bool(frag) and f" {frag} " in f" {hay} "


def resolve_quote(blocks: list[dict], quote: str, cited: str = "") -> tuple[bool, str | None]:
    """Is `quote` verbatim (modulo punctuation) in the clip, and which block holds it?
    A quote spanning consecutive lines is accepted; '...' splits it into fragments that must each be present."""
    raws = [r for r in _SPLIT.split(quote or "") if norm(r)]
    if not raws:
        return False, None
    prefixes = _label_prefixes(blocks)
    # Camera blocks sit BETWEEN spoken lines, so match spoken lines against spoken lines only.
    dlg = " ".join(b["n"] for b in blocks if b["who"] not in _NONDLG)
    desc = " ".join(b["n"] for b in blocks if b["who"] in _NONDLG)
    ok = lambda f: _has(dlg, f) or _has(desc, f) or any(_has(b["n"], f) for b in blocks)
    frags = []
    for r in raws:                                    # try as written, then with a copied label prefix removed
        a, b = norm(r), norm(_strip_label(r, prefixes))
        if ok(a): frags.append(a)
        elif b and b != a and ok(b): frags.append(b)
        else: return False, None
    first = frags[0]
    by_id = {b["id"]: b for b in blocks}
    if cited in by_id and _has(by_id[cited]["n"], first):       # the cited block is right: keep it
        return True, cited
    for b in blocks:                                            # (a) a block contains the whole first fragment
        if _has(b["n"], first): return True, b["id"]
    for b in blocks:                                            # (b) quote spans lines: first block fully inside it
        if len(b["n"].split()) >= 2 and _has(first, b["n"]): return True, b["id"]
    head = " ".join(first.split()[:3])
    for b in blocks:                                            # (c) quote begins mid-block
        if _has(b["n"], head): return True, b["id"]
    return True, None


def ground_evidence(c: Candidate, a: dict | None = None) -> list[AuditFlag]:
    """Verify and repair the model's evidence for one candidate (mutates c.llm block ids). Returns new flags.
    - quote not in clip: hook/cliffhanger -> error (candidate rejected); emotion -> warning only
    - wrong block id but quote present: id is repaired from the quote (info flag records it)
    - hook not in the first seconds / cliffhanger not at the end: warning"""
    a = a or {}
    hook_w, cliff_w = a.get("hook_window_s", 3.0), a.get("cliffhanger_window_s", 6.0)
    l = c.llm
    if l is None:
        return []
    blocks = clip_blocks(c); by_id = {b["id"]: b for b in blocks}; flags: list[AuditFlag] = []
    for dim, ev, sev in (("hook", l.hook, "error"), ("cliffhanger", l.cliffhanger, "error"), ("emotion", l.emotion, "warn")):
        if (ev.evidence_quote or "").strip().lower() in _NULLISH:
            flags.append(AuditFlag(code="missing_evidence", severity="warn", message=f"{dim}: model gave no evidence quote"))
            continue
        found, bid = resolve_quote(blocks, ev.evidence_quote, ev.block_id)
        if not found:
            flags.append(AuditFlag(code="unsupported_interpretation", severity=sev,
                                   message=f"{dim} evidence quote is not in the clip text (possible fabrication): '{ev.evidence_quote[:80]}'"))
            continue
        if dim != "emotion" and bid and ev.block_id != bid:
            flags.append(AuditFlag(code="evidence_block_repaired", severity="info",
                                   message=f"{dim}: model cited '{ev.block_id}', quote actually found in {bid}; repaired"))
            ev.block_id = bid
    segs = c.segments
    def seg_of(b):
        ep = int(b["id"][1:4])
        return next((i for i, s in enumerate(segs) if s.episode == ep and s.start - 0.15 <= b["start"] < s.end + 0.15), None)
    hb = by_id.get(l.hook.block_id)
    if hb:
        i = seg_of(hb)
        if i != 0:
            flags.append(AuditFlag(code="hook_late", severity="warn", message="cited hook is not in the first segment of the clip"))
        elif hb["start"] - segs[0].start > hook_w:
            flags.append(AuditFlag(code="hook_late", severity="warn",
                                   message=f"cited hook line starts {hb['start'] - segs[0].start:.1f}s into the clip (window {hook_w:g}s)"))
    cb = by_id.get(l.cliffhanger.block_id)
    if cb:
        i = seg_of(cb)
        if i != len(segs) - 1:
            flags.append(AuditFlag(code="cliffhanger_early", severity="warn", message="cited cliffhanger is not in the last segment of the clip"))
        elif segs[-1].end - cb["end"] > cliff_w:
            flags.append(AuditFlag(code="cliffhanger_early", severity="warn",
                                   message=f"cited cliffhanger ends {segs[-1].end - cb['end']:.1f}s before the cut (window {cliff_w:g}s)"))
    return flags
