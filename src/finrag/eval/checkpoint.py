"""Per-case checkpointing for evaluation runs.

Free tiers meter by the day as well as by the minute. A 20-case evaluation that
dies at case 14 when a daily quota runs out should cost 6 calls tomorrow, not
20 -- so each case's result is appended to a JSONL file the moment it
completes, and a resumed run skips the cases already on disk.

Failures are recorded too, but never treated as complete: a case that errored
-- which on a free tier usually means the quota itself -- must run again on the
next attempt. They are written down so the *count* survives across attempts.
Without that, `errors` reported only the current attempt while the successes
accumulated, so a backend retried until its quota cleared published `errors 0`
and a backend run once published `errors 6`. In practice you retry the flaky
free tiers and run the reliable ones once, which made the column read
backwards.

Each run that writes to the file first writes a ``{"run": n}`` marker, so
``attempts`` counts runs rather than guessing. A fresh (non-resume) run ignores
what the file holds and replaces it -- but only when it has a result of its
own to write, so a run that dies on a bad flag or a missing key loses nothing.

The file name carries a hash of every setting that changes an answer (see
``checkpoint_path``), so a resumed run can never mix answers from two
configurations or two corpora.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# Settings that pace a run without changing any answer, so a resumed run may
# differ in them -- loosening the rate limit after a 429 must not orphan the
# checkpoint.
_NOT_IN_KEY = frozenset({"requests_per_minute"})


def checkpoint_path(suite: str, params: dict[str, Any], results_dir: Path | None = None) -> Path:
    """The checkpoint for one suite under one complete configuration.

    ``params`` is the run's ``tracking.config_params``. Keying on backend,
    model and dataset alone let a --resume run take answers produced at a
    different k, retrieval mode, reranker, chunking or corpus, and made RAGAS
    gold and retrieved runs overwrite each other. The readable prefix names the
    run; the hash makes every other setting part of the key.
    """
    key = {k: v for k, v in params.items() if k not in _NOT_IN_KEY}
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]
    label = "-".join(
        str(params.get(k, "")) for k in ("llm_backend", "resolved_model", "dataset")
    ).lower()
    slug = re.sub(r"[^a-z0-9]+", "-", label).strip("-")
    return (results_dir or Path("results")) / f"{suite}-{slug}-{digest}-cases.jsonl"


class Checkpoint:
    """Append-only JSONL store of per-case results, keyed by case id."""

    def __init__(self, path: Path | None, fresh: bool = False):
        self.path = path
        self.fresh = fresh
        self._done: dict[str, dict[str, Any]] = {}
        self._failures: list[dict[str, Any]] = []
        self._prior_runs = 0
        self._started = False
        if path and path.exists() and not fresh:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    log.warning("skipping corrupt checkpoint line in %s", path)
                    continue
                if "run" in record:
                    self._prior_runs += 1
                    continue
                if "id" not in record:
                    continue
                if record.get("error"):
                    self._failures.append(record)
                else:
                    # Later lines win, so a re-recorded case supersedes itself,
                    # and a success after a failure clears it.
                    self._done[record["id"]] = record
            # Files written before markers existed hold at least one run.
            if not self._prior_runs and (self._done or self._failures):
                self._prior_runs = 1
            if self._done:
                log.info("resuming: %d case(s) already complete in %s", len(self._done), path)

    def completed(self, case_id: str) -> dict[str, Any] | None:
        """The stored result, or None if the case still needs to run.

        A recorded failure returns None so it is retried, while still counting
        toward historic_errors.
        """
        record = self._done.get(case_id)
        if record is None or record.get("error"):
            return None
        return record

    def record(self, case_id: str, payload: dict[str, Any]) -> None:
        record = {"id": case_id, **payload}
        self._done[case_id] = record
        self._append(record)

    def record_failure(self, case_id: str, error: str) -> None:
        """Note a failed attempt without marking the case done."""
        record = {"id": case_id, "error": error}
        # Kept out of _done so a later success can overwrite it cleanly.
        self._failures.append(record)
        self._append(record)

    @property
    def historic_errors(self) -> int:
        """Failed attempts across every run that wrote to this checkpoint."""
        return len(self._failures)

    @property
    def attempts(self) -> int:
        """Runs that wrote to this checkpoint, this one included if it has."""
        return max(1, self._prior_runs + self._started)

    def _append(self, record: dict[str, Any]) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = [record]
        mode = "a"
        if not self._started:
            self._started = True
            mode = "w" if self.fresh else "a"
            started = datetime.now(timezone.utc).isoformat(timespec="seconds")
            lines.insert(0, {"run": self._prior_runs + 1, "started": started})
        with self.path.open(mode, encoding="utf-8") as fh:
            fh.writelines(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)

    def __len__(self) -> int:
        return len(self._done)
