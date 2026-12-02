import json, hashlib
from helpers import *
from promoscout.candidates import generate_windows
from promoscout.evidence import ground_evidence, clip_blocks, resolve_quote
from promoscout.models import LLMJudgment, Evidence, Clarity, Segment
from promoscout.scoring import apply_scores, select_and_rank
from promoscout.dedupe import mark_duplicates
from promoscout.audit import audit_candidate
from promoscout.llm.base import LLMClient

def mk(n=1):
    eps = [episode_from(dialogue_rows(40, names=("JULIANA", "GERALD", "CLARISSA")), num=i + 1, scene_end=125) for i in range(n)]
    return eps, generate_windows(eps, CFG)

def ev(q, b="", s=7): return Evidence(score=s, block_id=b, evidence_quote=q, reason="r", open_question="q")
def judgment(c, hook=("", ""), cliff=("", ""), emo="", missing=(), clarity=7):
    return LLMJudgment(candidate_id=c.candidate_id, hook=ev(*hook), cliffhanger=ev(*cliff), clarity=Clarity(score=clarity, missing_context=list(missing)),
                       emotion=ev(emo, "", 6), one_line_why="w", confidence=.8, verdict="post")
def uniq(c): return [b for b in clip_blocks(c) if b["text"].startswith("Line number")]
def codes(fl, sev=None): return {f.code for f in fl if sev is None or f.severity == sev}

def test_wrong_block_id_repaired_from_quote():
    _, cs = mk(); c = cs[0]; u = uniq(c)
    c.llm = judgment(c, hook=(u[0]["text"], "E099-S01-B001"), cliff=(u[-1]["text"], u[0]["id"]))   # unknown id; real-but-wrong id
    fl = ground_evidence(c, CFG["audit"])
    assert c.llm.hook.block_id == u[0]["id"] and c.llm.cliffhanger.block_id == u[-1]["id"]
    assert not codes(fl, "error") and [f.code for f in fl].count("evidence_block_repaired") == 2

def test_correct_cited_block_is_kept_even_if_quote_repeats():
    _, cs = mk(); c = cs[0]; b = clip_blocks(c); q = [x for x in b if x["text"].startswith("Why did you lie")]
    if len(q) >= 2:
        c.llm = judgment(c, hook=(q[1]["text"], q[1]["id"])); ground_evidence(c, CFG["audit"])
        assert c.llm.hook.block_id == q[1]["id"]

def test_quote_spanning_two_spoken_lines_with_camera_between_is_accepted():
    _, cs = mk(); c = cs[0]; d = [b for b in clip_blocks(c) if b["who"] not in ("CAMERA", "ACTION", "SFX")]
    i = next(k for k in range(len(d) - 1) if d[k]["text"].startswith("Line") and d[k + 1]["text"].startswith("Line"))
    found, bid = resolve_quote(clip_blocks(c), d[i]["text"] + " " + d[i + 1]["text"])
    assert found and bid == d[i]["id"]

def test_punctuation_case_and_ellipsis_tolerated():
    _, cs = mk(); c = cs[0]; t = uniq(c)[0]["text"]
    assert resolve_quote(clip_blocks(c), t.upper().replace(".", "") + "!!")[0]
    assert resolve_quote(clip_blocks(c), "Line number ... the betrayal and the secret")[0]
    assert not resolve_quote(clip_blocks(c), "Line number ... a thing never said")[0]
    assert not resolve_quote(clip_blocks(c), "")[0]

def test_fabricated_hook_is_error_but_fabricated_emotion_is_only_a_warning_and_not_rejected():
    _, cs = mk(); c = cs[0]; u = uniq(c)
    c.llm = judgment(c, hook=("words nobody ever says", ""), cliff=(u[-1]["text"], u[-1]["id"]), emo="invented emotion quote")
    fl = ground_evidence(c, CFG["audit"])
    assert [f.severity for f in fl if f.code == "unsupported_interpretation"] == ["error", "warn"]
    d = cs[1]; u2 = uniq(d)
    d.llm = judgment(d, hook=(u2[0]["text"], u2[0]["id"]), cliff=(u2[-1]["text"], u2[-1]["id"]), emo="invented emotion quote")
    d.flags += ground_evidence(d, CFG["audit"]); apply_scores(d, CFG["weights"], 4); select_and_rank([d], CFG)
    assert not codes(d.flags, "error") and d.status == "approved"

def test_hook_late_and_cliffhanger_early_flags():
    _, cs = mk(); c = cs[0]; u = uniq(c); sg = c.segments[0]
    late = next(b for b in u if b["start"] - sg.start > 4); early = next(b for b in reversed(u) if sg.end - b["end"] > 7)
    c.llm = judgment(c, hook=(late["text"], late["id"]), cliff=(early["text"], early["id"]))
    fl = ground_evidence(c, CFG["audit"])
    assert {"hook_late", "cliffhanger_early"} <= codes(fl) and not codes(fl, "error")

def test_dedupe_catches_shared_opening_footage_and_ignores_errored_candidates():
    _, cs = mk(2); base = cs[0]
    def like(cid, segs, text, total):
        c = base.model_copy(deep=True); c.candidate_id = cid; c.status = "candidate"; c.flags = []
        c.segments = [Segment(episode=e, start=s, end=t, block_ids=[]) for e, s, t in segs]
        c.duration = sum(t - s for _, s, t in segs); c.text = text; c.scores.total = total; return c
    mk2 = lambda: (like("a", [(1, 0, 15), (2, 0, 20)], "[E001-S01-B001] 0-1 X: alpha beta gamma delta", 90),
                   like("b", [(1, 0, 15), (2, 60, 80)], "[E001-S01-B002] 0-1 X: epsilon zeta theta kappa", 80))
    a, b = mk2(); mark_duplicates([a, b], 0.3, 0.6, None); assert b.status == "candidate"          # old rules miss it
    a, b = mk2(); mark_duplicates([a, b], 0.3, 0.6, 5.0); assert b.status == "duplicate" and b.duplicate_of == "a"
    from promoscout.models import AuditFlag
    a, b = mk2(); a.flags.append(AuditFlag(code="x", severity="error", message="m"))
    mark_duplicates([a, b], 0.3, 0.6, 5.0); assert b.status == "candidate"                           # invalid a must not suppress b

def test_rank_note_explains_the_diversity_penalty():
    _, cs = mk(); two = sorted(cs, key=lambda c: -c.det.hook)[:2]
    for c in two: apply_scores(c, CFG["weights"], 4)
    select_and_rank(two, CFG); a = sorted(two, key=lambda c: c.rank)
    assert a[0].rank_note == "no diversity penalty" and a[0].adjusted_score == a[0].scores.total
    assert "same episode as #1" in a[1].rank_note and abs(a[1].adjusted_score - (a[1].scores.total - 8)) < 0.01

def test_missing_context_flag_is_selective():
    _, cs = mk()
    def run(items, clarity):
        c = cs[0].model_copy(deep=True); u = uniq(c)
        c.llm = judgment(c, hook=(u[0]["text"], u[0]["id"]), cliff=(u[-1]["text"], u[-1]["id"]), missing=items, clarity=clarity); c.flags = []
        apply_scores(c, CFG["weights"], 4); audit_candidate(c, CFG); return "missing_context" in codes(c.flags)
    assert not run(["a", "b"], 7) and run(["a", "b", "c"], 7) and run(["a"], 5) and not run([], 3)

class _C(LLMClient):
    name = "c"
    def __init__(self, d, **kw): super().__init__(cache_dir=str(d), **kw); self.n = 0
    def _call(self, s, u): self.n += 1; return '```json\n{"a": 1}\n```'

def test_cache_keeps_original_raw_text_and_replays_it(tmp_path):
    c1 = _C(tmp_path); assert c1.generate_json("s", "u") == {"a": 1} and c1.n == 1
    c2 = _C(tmp_path); assert c2.generate_json("s", "u") == {"a": 1} and c2.n == 0
    r = c2.raw_log[0]; assert r["cached"] and r["response"].startswith("```json") and r["original_saved_at"]
    assert "ts" in c1.raw_log[0]

def test_legacy_cache_entries_still_readable(tmp_path):
    c = _C(tmp_path); key = hashlib.sha256((c.model_id() + "\x00" + "s" + "\x00" + "u").encode()).hexdigest()
    (tmp_path / f"{key}.json").write_text(json.dumps({"a": 2}))
    assert c.generate_json("s", "u") == {"a": 2} and c.n == 0 and c.raw_log[0]["legacy_cache"]

# ---- Gemini metadata and retry-wait behaviour
import promoscout.llm.gemini as _g
from promoscout.llm.gemini import GeminiClient
from promoscout.llm.base import LLMError

class _R:
    def __init__(self, body): self.status_code, self._b, self.text = 200, body, json.dumps(body)
    def json(self): return self._b

def test_finish_reason_is_logged_when_json_is_truncated(monkeypatch):
    body = {"candidates": [{"content": {"parts": [{"text": '{"results": [{"a": '}]}, "finishReason": "MAX_TOKENS"}],
            "usageMetadata": {"candidatesTokenCount": 5}}
    monkeypatch.setattr(_g.requests, "post", lambda *a, **k: _R(body))
    monkeypatch.setattr("promoscout.llm.base.time.sleep", lambda s: None)
    c = GeminiClient(api_key="k", cache_dir=None, max_retries=1)
    try: c.generate_json("s", "u"); assert False
    except LLMError: pass
    assert c.raw_log[0]["meta"]["finish_reason"] == "MAX_TOKENS" and "results" in c.raw_log[0]["response"]

def test_no_sleep_after_the_final_failed_attempt(monkeypatch):
    sleeps = []
    monkeypatch.setattr("promoscout.llm.base.time.sleep", lambda s: sleeps.append(s))
    class Bad(LLMClient):
        name = "bad"
        def _call(self, s, u): return "not json"
    c = Bad(cache_dir=None, max_retries=3)
    try: c.generate_json("s", "u"); assert False
    except LLMError: pass
    assert len(sleeps) == 2          # waits between attempts 1->2 and 2->3, none after attempt 3

# ---- copied label prefixes and 'None' quotes (seen in real Gemini output)
def test_label_prefix_copied_into_quote_is_tolerated():
    from promoscout.evidence import norm
    m = lambda i, who, t: {"id": i, "start": 0, "end": 1, "who": who, "text": t, "n": norm(t)}
    blocks = [m("E001-S01-B001", "SFX", "Tense, low drone swells."), m("E001-S01-B002", "CATHERINE (Trembling)", "No, please, not him."),
              m("E001-S01-B003", "ACTION", "Prudence drops the tray.")]
    assert resolve_quote(blocks, "SFX: Tense, low drone swells") == (True, "E001-S01-B001")
    assert resolve_quote(blocks, "CATHERINE (Trembling): No, please") == (True, "E001-S01-B002")
    assert resolve_quote(blocks, "Catherine: No, please, not him.")[0]
    assert resolve_quote(blocks, "ACTION: Prudence drops the tray.") == (True, "E001-S01-B003")
    assert resolve_quote(blocks, "[E001-S01-B002] 0.0-1.0 CATHERINE (Trembling): No, please")[0]
    assert not resolve_quote(blocks, "SFX: a cannon fires")[0]          # still rejects invented content

def test_none_quote_is_missing_evidence_not_fabrication():
    _, cs = mk(); c = cs[0]; u = uniq(c)
    c.llm = judgment(c, hook=("None", ""), cliff=(u[-1]["text"], u[-1]["id"]))
    fl = ground_evidence(c, CFG["audit"])
    assert "missing_evidence" in codes(fl) and not codes(fl, "error")
