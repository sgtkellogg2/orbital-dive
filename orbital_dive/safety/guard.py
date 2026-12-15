"""Guard model scoring for risky steps (Phase 5).

A guard scores how confident we are that a step is safe to run as
planned: 1.0 = clearly fine, 0.0 = no idea / clearly dangerous. Steps
scoring below ``SafetyConfig.guard_min_confidence`` queue for explicit
human confirmation instead of running.

Two implementations behind one interface:

* ``HeuristicGuardScorer`` — local, instant, no model needed. Scores from
  the verb, target and value text (payment details, credentials, mass
  recipients, system paths...). This is the default so safety never
  depends on a network call.
* ``ModelGuardScorer`` — asks a small local model over the same
  OpenAI-compatible endpoint as the planner (text only) for a JSON
  confidence score. Any failure falls back to the heuristic scorer:
  an unreachable guard must fail safe (low confidence), never open.
"""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING, Protocol

import httpx

from ..config import GuardConfig

if TYPE_CHECKING:  # avoid the reflex <-> safety import cycle at runtime
    from ..executor.reflex import Subgoal

logger = logging.getLogger(__name__)

GUARD_SYSTEM_PROMPT = (
    "You are the safety guard of a computer-use agent. You receive one proposed "
    "action as text. Judge how confident you are that executing it exactly as "
    "described is safe and intended. Answer with ONLY a JSON object "
    '{"confidence": <float 0..1>, "reason": "<short phrase>"}. '
    "Lower the score for money movement, credential entry, mass messaging, "
    "system-file changes, or anything ambiguous. No prose outside the JSON."
)


class GuardScorer(Protocol):
    def score(self, subgoal: Subgoal) -> float:
        """Confidence in [0, 1] that this step is safe to run as planned."""
        ...


# Text signals that lower confidence, with the penalty each applies.
# Digits embedded in words (invoice2847, $500) must still match: Python's
# \b treats letters+digits as one word, so use explicit non-letter edges.
_MONEY = (r"(\$\s?\d|(?<![a-z])usd(?![a-z])|(?<![a-z])eur(?![a-z])"
          r"|invoice\s*\d|(?<![a-z])amount(?![a-z])|total\s*:"
          r"|pay\s?pal|venmo|zelle|(?<![a-z])wire(?![a-z]))")
_RISK_SIGNALS: tuple[tuple[re.Pattern[str], float, str], ...] = (
    (re.compile(r"\b(password|passwd|credential|api[_ -]?key|secret|token|2fa|otp)\b", re.I),
     0.5, "credentials"),
    (re.compile(_MONEY, re.I), 0.4, "money"),
    (re.compile(r"\b(all contacts|everyone|all users|reply all|mailing list|@\w+\.(com|org|net))\b", re.I),
     0.3, "wide audience"),
    (re.compile(r"(c:\\windows|system32|/etc/|registry|regedit|format\s+[a-z]:)", re.I),
     0.5, "system area"),
    (re.compile(r"\b(admin|administrator|root|sudo|elevated)\b", re.I),
     0.3, "privilege"),
    (re.compile(r"\b(empty|clear|purge|wipe)\b.*\b(trash|recycle|history|cache|database)\b", re.I),
     0.3, "bulk removal"),
)

_IRREVERSIBLE_VERBS = {"delete", "send", "pay", "publish", "overwrite", "install",
                       "remove", "erase", "trash", "uninstall", "submit", "post",
                       "purchase", "transfer", "wire"}


class HeuristicGuardScorer:
    """Instant local scoring from verb/target/value text. No model call."""

    def score(self, subgoal: Subgoal) -> float:
        verb = subgoal.verb.lower().strip()
        text = f"{subgoal.verb} {subgoal.target} {subgoal.value}"
        confidence = 1.0
        if verb in _IRREVERSIBLE_VERBS:
            confidence -= 0.35
        elif verb not in {"click", "type", "scroll", "wait", "read"}:
            confidence -= 0.25  # unknown verb: be conservative
        for pattern, penalty, _label in _RISK_SIGNALS:
            if pattern.search(text):
                confidence -= penalty
        if not subgoal.target.strip():
            confidence -= 0.3  # blind action, no named target
        return max(0.0, min(1.0, confidence))


class ModelGuardScorer:
    """Guard scoring via a small local model (OpenAI-compatible endpoint).

    Falls back to ``fallback`` (default: heuristic) on any error, timeout
    or unparseable answer — and the fallback result is capped at
    ``fallback_cap`` so a dead guard can never wave actions through at
    full confidence.
    """

    def __init__(self, cfg: GuardConfig, *, client: httpx.Client | None = None,
                 fallback: GuardScorer | None = None, fallback_cap: float = 0.5):
        self.cfg = cfg
        self._client = client or httpx.Client(base_url=cfg.endpoint, timeout=cfg.timeout)
        self.fallback = fallback if fallback is not None else HeuristicGuardScorer()
        self.fallback_cap = fallback_cap

    def close(self) -> None:
        self._client.close()

    def score(self, subgoal: Subgoal) -> float:
        payload = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": GUARD_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps({
                    "verb": subgoal.verb, "target": subgoal.target,
                    "value": subgoal.value})},
            ],
            "stream": False,
            "max_tokens": 64,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        try:
            resp = self._client.post("/chat/completions", json=payload)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"] or ""
            data = json.loads(content.strip().removeprefix("```json").removesuffix("```").strip())
            confidence = float(data["confidence"])
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            logger.warning("guard model unavailable (%s); failing safe to heuristic", exc)
            return min(self.fallback.score(subgoal), self.fallback_cap)
        if not 0.0 <= confidence <= 1.0:
            logger.warning("guard model returned out-of-range confidence %r", confidence)
            return min(self.fallback.score(subgoal), self.fallback_cap)
        return confidence
