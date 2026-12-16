"""Planner client for the two-PC split.

Everything on the perception side is local; only text crosses the
network. Screen state arrives as summaries plus screen-delta events;
control turns need near-instant responses, so planner calls run with
reasoning off by default (``PlannerConfig.reasoning``).

OpenAI-compatible chat/completions over httpx against a configurable
local endpoint (Strata). No hosted APIs: ``cfg.endpoint`` must point at
the lab's own model server. When ``cfg.api_key`` is set (config or the
ORBITAL_PLANNER_API_KEY env override), every request — including the
/models health check — carries ``Authorization: Bearer <key>``. The key
is a SecretStr: it never appears in payloads, logs or error messages.
Two ways to get a decision:

* ``decide(context)`` — plain-text plan/subgoals.
* ``plan_actions(context)`` — structured steps parsed with pydantic into
  ``Subgoal`` objects the reflex executor can consume. The model is asked
  for strict JSON first; if it answers with native tool/function calls
  instead, those are mapped onto the same schema.

Streaming: ``stream_decide`` yields content tokens as they arrive (SSE),
so the real-time loop can act on partial output without waiting for the
full completion. Timeouts and transient failures retry with backoff;
once tokens have been yielded a stream is never silently replayed.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import httpx
from pydantic import BaseModel, Field, ValidationError

from ..config import PlannerConfig
from ..executor.reflex import Subgoal

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are the planner of a local computer-use agent. You receive TEXT ONLY: "
    "screen summaries and screen-delta events from the perception stage. Never "
    "ask for images or pixels. Reply with the next plan or subgoals as concise "
    "text. Keep control turns short and fast."
)

ACTION_SYSTEM_PROMPT = SYSTEM_PROMPT + (
    " For this turn, answer with ONLY a JSON object of the form "
    '{"thought": "<one short sentence>", "steps": [{"verb": "...", '
    '"target": "...", "value": "..."}]}. verb is one of click, type, scroll, '
    "wait, read. target is an accessibility name, CSS selector, or screen "
    "region. value is optional (text to type, scroll amount, wait seconds). "
    "No markdown fences, no prose outside the JSON."
)

# Tool schema offered to servers that support OpenAI function calling.
# Servers that ignore `tools` still work: the JSON-in-content path covers them.
ACTION_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "plan_steps",
            "description": "Return the next micro-steps for the reflex executor.",
            "parameters": {
                "type": "object",
                "properties": {
                    "thought": {"type": "string"},
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "verb": {
                                    "type": "string",
                                    "enum": ["click", "type", "scroll", "wait", "read"],
                                },
                                "target": {"type": "string"},
                                "value": {"type": "string"},
                            },
                            "required": ["verb", "target"],
                        },
                    },
                },
                "required": ["steps"],
            },
        },
    }
]


class PlannerError(RuntimeError):
    """The planner call failed after retries (or returned unusable output)."""


class ActionStep(BaseModel):
    """One micro-step, mirroring executor.reflex.Subgoal."""

    verb: str = Field(pattern=r"^(click|type|scroll|wait|read)$")
    target: str
    value: str = ""

    def to_subgoal(self) -> Subgoal:
        return Subgoal(verb=self.verb, target=self.target, value=self.value)


class ActionPlan(BaseModel):
    """Strict-JSON action output the reflex executor can parse."""

    thought: str = ""
    steps: list[ActionStep] = Field(default_factory=list)

    def to_subgoals(self) -> list[Subgoal]:
        return [s.to_subgoal() for s in self.steps]


@dataclass
class StreamResult:
    """Accumulated outcome of a streamed completion."""

    text: str = ""
    reasoning: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None


def _strip_json_fences(text: str) -> str:
    """Tolerate models that wrap JSON in ```json ... ``` despite instructions."""
    t = text.strip()
    if t.startswith("```"):
        first_newline = t.find("\n")
        if first_newline != -1:
            t = t[first_newline + 1 :]
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


def _parse_action_plan(text: str) -> ActionPlan:
    try:
        return ActionPlan.model_validate_json(_strip_json_fences(text))
    except ValidationError as exc:
        raise PlannerError(f"planner returned invalid action JSON: {exc}") from exc


def _plan_from_tool_call(call: dict[str, Any]) -> ActionPlan:
    fn = call.get("function") or {}
    args = fn.get("arguments") or "{}"
    try:
        data = json.loads(args) if isinstance(args, str) else args
        return ActionPlan.model_validate(data)
    except (json.JSONDecodeError, ValidationError, TypeError) as exc:
        raise PlannerError(f"planner tool call had invalid arguments: {exc}") from exc


class StrataPlanner:
    """Text-only chat/completions client for the Strata planner LLM."""

    def __init__(self, cfg: PlannerConfig, client: httpx.Client | None = None):
        self.cfg = cfg
        self._client = client or httpx.Client(base_url=cfg.endpoint, timeout=cfg.timeout)

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "StrataPlanner":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # -- request building --------------------------------------------------

    def _auth_headers(self) -> dict[str, str]:
        """Bearer auth header when an API key is configured (else empty).

        Applied per request so it also covers caller-injected httpx
        clients. The key value is only ever read here, never logged.
        """
        if self.cfg.api_key is None:
            return {}
        return {"Authorization": f"Bearer {self.cfg.api_key.get_secret_value()}"}

    def _payload(
        self,
        messages: list[dict[str, Any]],
        *,
        stream: bool,
        reasoning: bool | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": stream,
            "max_tokens": self.cfg.max_tokens,
            "temperature": self.cfg.temperature,
        }
        use_reasoning = self.cfg.reasoning if reasoning is None else reasoning
        if not use_reasoning:
            # Control turns stay near-instant. Different local servers spell
            # "reasoning off" differently; send the common variants. Unknown
            # keys are ignored by OpenAI-compatible servers.
            payload["reasoning_effort"] = "none"
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if response_format:
            payload["response_format"] = response_format
        return payload

    @staticmethod
    def _messages(context: str, system: str) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": context},
        ]

    # -- retry core ----------------------------------------------------------

    def _retry_sleep(self, attempt: int) -> None:
        time.sleep(min(self.cfg.retry_backoff * (2**attempt), 8.0))

    def _request_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST a non-streaming completion, retrying transient failures."""
        last_exc: Exception | None = None
        for attempt in range(self.cfg.max_retries + 1):
            try:
                resp = self._client.post("/chat/completions", json=payload,
                                         headers=self._auth_headers())
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise httpx.HTTPStatusError(
                        f"server returned {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                return resp.json()
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status is not None and status < 500 and status != 429:
                    raise PlannerError(f"planner request rejected ({status}): {exc}") from exc
                last_exc = exc
                if attempt < self.cfg.max_retries:
                    logger.warning(
                        "planner request failed (%s), retry %d/%d",
                        exc, attempt + 1, self.cfg.max_retries,
                    )
                    self._retry_sleep(attempt)
        raise PlannerError(f"planner unreachable after {self.cfg.max_retries + 1} attempts: {last_exc}") from last_exc

    # -- public API ----------------------------------------------------------

    def decide(self, context: str, *, reasoning: bool | None = None) -> str:
        """Send text context, get the next plan/subgoals as text."""
        payload = self._payload(
            self._messages(context, SYSTEM_PROMPT), stream=False, reasoning=reasoning
        )
        data = self._request_json(payload)
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise PlannerError(f"unexpected completion shape: {data!r}") from exc

    def stream_decide(
        self,
        context: str,
        *,
        reasoning: bool | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> Iterator[str]:
        """Yield content tokens as they arrive (SSE ``data:`` lines).

        Retries cover connection setup and HTTP errors only: once a token
        has been yielded the stream is never replayed (no duplicated text
        in the real-time loop). Mid-stream failures raise PlannerError.
        """
        payload = self._payload(
            self._messages(context, SYSTEM_PROMPT), stream=True, reasoning=reasoning
        )
        started = False
        last_exc: Exception | None = None
        for attempt in range(self.cfg.max_retries + 1):
            try:
                with self._client.stream("POST", "/chat/completions", json=payload,
                                         headers=self._auth_headers()) as resp:
                    if resp.status_code >= 500 or resp.status_code == 429:
                        raise httpx.HTTPStatusError(
                            f"server returned {resp.status_code}",
                            request=resp.request,
                            response=resp,
                        )
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data = line[len("data:"):].strip()
                        if data == "[DONE]":
                            return
                        try:
                            chunk = json.loads(data)
                        except json.JSONDecodeError:
                            logger.debug("skipping malformed SSE chunk: %r", data)
                            continue
                        for choice in chunk.get("choices") or []:
                            delta = choice.get("delta") or {}
                            token = delta.get("content")
                            if token:
                                started = True
                                if on_token is not None:
                                    on_token(token)
                                yield token
                    return
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if started or (status is not None and status < 500 and status != 429):
                    raise PlannerError(f"planner stream failed: {exc}") from exc
                last_exc = exc
                if attempt < self.cfg.max_retries:
                    logger.warning(
                        "planner stream failed before first token (%s), retry %d/%d",
                        exc, attempt + 1, self.cfg.max_retries,
                    )
                    self._retry_sleep(attempt)
        raise PlannerError(f"planner unreachable after {self.cfg.max_retries + 1} attempts: {last_exc}") from last_exc

    def stream_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        reasoning: bool | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> StreamResult:
        """Stream a full completion, accumulating text/reasoning/tool calls.

        Content tokens are yielded via ``on_token`` semantics of the caller:
        this variant collects everything and returns a StreamResult, for
        callers that need the assembled message (e.g. structured actions).
        """
        payload = self._payload(messages, stream=True, reasoning=reasoning, tools=tools)
        result = StreamResult()
        fragments: list[str] = []
        reasoning_parts: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        started = False
        last_exc: Exception | None = None
        for attempt in range(self.cfg.max_retries + 1):
            try:
                with self._client.stream("POST", "/chat/completions", json=payload,
                                         headers=self._auth_headers()) as resp:
                    if resp.status_code >= 500 or resp.status_code == 429:
                        raise httpx.HTTPStatusError(
                            f"server returned {resp.status_code}",
                            request=resp.request,
                            response=resp,
                        )
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data = line[len("data:"):].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        for choice in chunk.get("choices") or []:
                            if choice.get("finish_reason"):
                                result.finish_reason = choice["finish_reason"]
                            delta = choice.get("delta") or {}
                            if delta.get("content"):
                                started = True
                                fragments.append(delta["content"])
                            if delta.get("reasoning_content"):
                                reasoning_parts.append(delta["reasoning_content"])
                            for tc in delta.get("tool_calls") or []:
                                idx = tc.get("index", 0)
                                slot = calls.setdefault(
                                    idx,
                                    {"id": "", "type": "function",
                                     "function": {"name": "", "arguments": ""}},
                                )
                                if tc.get("id"):
                                    slot["id"] = tc["id"]
                                fn = tc.get("function") or {}
                                if fn.get("name"):
                                    slot["function"]["name"] += fn["name"]
                                if fn.get("arguments"):
                                    slot["function"]["arguments"] += fn["arguments"]
                    break
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if started or (status is not None and status < 500 and status != 429):
                    raise PlannerError(f"planner stream failed: {exc}") from exc
                last_exc = exc
                if attempt < self.cfg.max_retries:
                    self._retry_sleep(attempt)
                    fragments.clear()
                    reasoning_parts.clear()
                    calls.clear()
                    result.finish_reason = None
                    continue
                raise PlannerError(
                    f"planner unreachable after {self.cfg.max_retries + 1} attempts: {last_exc}"
                ) from last_exc
        result.text = "".join(fragments)
        result.reasoning = "".join(reasoning_parts)
        result.tool_calls = [calls[i] for i in sorted(calls)]
        return result

    def plan_actions(self, context: str, *, reasoning: bool | None = None) -> ActionPlan:
        """Get structured next steps for the reflex executor.

        Asks for strict JSON (with the tool schema attached for servers
        that support function calling). Parses whichever form comes back
        with pydantic; raises PlannerError on unusable output.
        """
        messages = self._messages(context, ACTION_SYSTEM_PROMPT)
        # No response_format here: the real Strata endpoint rejects it when
        # combined with tools ("structured response_format with tools/MCP is
        # not supported", HTTP 400). The strict-JSON contract is carried by
        # ACTION_SYSTEM_PROMPT; servers with function calling may instead
        # answer with a plan_steps tool call — both forms are parsed below.
        payload = self._payload(
            messages,
            stream=False,
            reasoning=reasoning,
            tools=ACTION_TOOLS,
        )
        data = self._request_json(payload)
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise PlannerError(f"unexpected completion shape: {data!r}") from exc
        for call in message.get("tool_calls") or []:
            if (call.get("function") or {}).get("name") == "plan_steps":
                return _plan_from_tool_call(call)
        content = message.get("content") or ""
        if not content.strip():
            raise PlannerError("planner returned neither tool calls nor JSON content")
        return _parse_action_plan(content)

    def health(self) -> bool:
        """True when the configured endpoint answers /models (smoke check)."""
        try:
            resp = self._client.get("/models", headers=self._auth_headers())
            return resp.status_code == 200
        except httpx.HTTPError:
            return False