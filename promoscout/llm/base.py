
from __future__ import annotations
import datetime as _dt
import hashlib, json, time
from abc import ABC, abstractmethod
from pathlib import Path


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


class LLMError(RuntimeError):
    pass


class LLMClient(ABC):
    """Model-independent interface."""

    name = "base"

    def __init__(
        self,
        cache_dir: str | None = ".llm_cache",
        min_interval_s: float = 0.0,
        max_retries: int = 4
    ):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self.raw_log: list[dict] = []
        self.last_meta: dict = {}        # provider details of the latest call (e.g. finish reason, token usage)
        self._last = 0.0

    @abstractmethod
    def _call(self, system: str, user: str) -> str:
        """Return the model's raw text, expected to be JSON."""

    def model_id(self) -> str:
        return self.name

    def generate_json(
        self, system: str, user: str, tag: str = ""
    ) -> dict:

        key = hashlib.sha256(
            (self.model_id() + "\x00" + system + "\x00" + user).encode()
        ).hexdigest()

        # Reuse previously cached responses.
        if self.cache_dir:
            f = self.cache_dir / f"{key}.json"

            if f.exists():
                raw = f.read_text(encoding="utf-8")
                obj = json.loads(raw)

                if isinstance(obj, dict) and obj.get("_promoscout_cache") == 2:
                    # New format: the model's ORIGINAL text is replayed into the raw log.
                    self.raw_log.append({
                        "tag": tag,
                        "model": obj.get("model", self.model_id()),
                        "cached": True,
                        "original_saved_at": obj.get("saved_at"),
                        "meta": obj.get("meta"),
                        "response": obj["raw"],
                        "attempts": 0
                    })

                    return json.loads(_strip_fences(obj["raw"]))

                # Old format: only re-serialised JSON was stored; the original text is not recoverable.
                self.raw_log.append({
                    "tag": tag,
                    "model": self.model_id(),
                    "cached": True,
                    "legacy_cache": True,
                    "note": "cache entry predates raw-text storage; response is re-serialised JSON",
                    "response": raw,
                    "attempts": 0
                })

                return obj

        last_err = None

        for attempt in range(1, self.max_retries + 1):

            wait = self.min_interval_s - (time.time() - self._last)

            if wait > 0:
                time.sleep(wait)

            self._last = time.time()
            text = ""
            self.last_meta = {}

            try:
                text = self._call(system, user)
                data = json.loads(_strip_fences(text))

                self.raw_log.append({
                    "tag": tag,
                    "model": self.model_id(),
                    "cached": False,
                    "ts": _now(),
                    "prompt_chars": len(user),
                    "meta": self.last_meta,
                    "response": text,
                    "attempts": attempt
                })

                if self.cache_dir:
                    self.cache_dir.mkdir(
                        parents=True, exist_ok=True
                    )

                    (self.cache_dir / f"{key}.json").write_text(
                        json.dumps({
                            "_promoscout_cache": 2,
                            "model": self.model_id(),
                            "saved_at": _now(),
                            "meta": self.last_meta,
                            "raw": text
                        }),
                        encoding="utf-8"
                    )

                return data

            except (LLMError, json.JSONDecodeError) as e:

                print(
                    f"[LLM] {tag} | Attempt {attempt} | Error: {e}",
                    flush=True
                )

                last_err = e

                self.raw_log.append({
                    "tag": tag,
                    "model": self.model_id(),
                    "error": repr(e),
                    "ts": _now(),
                    "meta": self.last_meta,
                    "response": text,
                    "attempts": attempt
                })

                if not getattr(e, "retryable", True):
                    break

                if attempt < self.max_retries:       # no point waiting after the final attempt
                    time.sleep(min(2 ** attempt * 2, 30))

        raise LLMError(
            f"giving up after {self.max_retries} attempts: {last_err!r}"
        )


def _strip_fences(t: str) -> str:
    t = t.strip()

    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t

        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]

    return t.strip()

