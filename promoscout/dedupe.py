from __future__ import annotations
import math, re
from collections import Counter
from .models import AuditFlag, Candidate
from .features import STOP


def _shared(a: Candidate, b: Candidate) -> float:
    return sum(max(0.0, min(sa.end, sb.end) - max(sa.start, sb.start))
               for sa in a.segments for sb in b.segments if sa.episode == sb.episode)


def _iou(a: Candidate, b: Candidate) -> float:
    inter = _shared(a, b); union = a.duration + b.duration - inter
    return inter / union if union > 0 else 0.0


def _vec(text: str) -> Counter:
    body = " ".join(l.split(": ", 1)[1] for l in text.split("\n") if ": " in l)
    return Counter(w for w in re.findall(r"[a-z']+", body.lower()) if w not in STOP and len(w) > 2)


def _tfidf(vecs: list[Counter]) -> list[dict]:
    n = len(vecs); df = Counter(w for v in vecs for w in v)
    out = []
    for v in vecs:
        d = {w: tf * (math.log((1 + n) / (1 + df[w])) + 1.0) for w, tf in v.items()}
        norm = math.sqrt(sum(x * x for x in d.values())) or 1.0
        out.append({w: x / norm for w, x in d.items()})
    return out


def _cos(a: dict, b: dict) -> float:
    if len(a) > len(b): a, b = b, a
    return sum(x * b.get(w, 0.0) for w, x in a.items())


def mark_duplicates(cands: list[Candidate], iou_thr: float, cos_thr: float, shared_s: float | None = None) -> None:
    """Higher-scoring candidate wins. Duplicate = heavy time overlap, near-identical text, OR sharing
    `shared_s` or more seconds of the same footage (catches two promos with the same opening segment).
    Candidates that already carry an error flag are skipped: they will be rejected, so they must not
    suppress a valid candidate."""
    order = sorted(range(len(cands)), key=lambda i: -cands[i].scores.total)
    vecs = _tfidf([_vec(c.text) for c in cands])
    kept: list[int] = []
    for i in order:
        c = cands[i]
        if any(f.severity == "error" for f in c.flags):
            continue
        for j in kept:
            k = cands[j]
            sh = _shared(c, k); iou = _iou(c, k); cs = _cos(vecs[i], vecs[j])
            if iou >= iou_thr or cs >= cos_thr or (shared_s and sh >= shared_s):
                c.status, c.duplicate_of = "duplicate", k.candidate_id
                c.flags.append(AuditFlag(code="duplicate", severity="warn",
                                         message=f"overlaps {k.candidate_id} (shared {sh:.1f}s, time IoU {iou:.2f}, text cosine {cs:.2f})"))
                break
        else:
            kept.append(i)
