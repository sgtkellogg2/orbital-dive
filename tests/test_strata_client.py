"""StrataPlanner tests against an httpx MockTransport (no network, any OS).

Covers: request shape (reasoning off by default), streaming token order,
structured actions via strict JSON and via tool calls, timeout/retry
behaviour, and error surfaces.
"""

import json

import httpx
import pytest

from orbital_dive.config import PlannerConfig
from orbital_dive.executor.reflex import Subgoal
from orbital_dive.planner.strata_client import (
    ActionPlan,
    PlannerError,
    StrataPlanner,
)


def make_planner(handler, **cfg_kwargs) -> StrataPlanner:
    cfg = PlannerConfig(endpoint="http://strata.test/v1", retry_backoff=0.0, **cfg_kwargs)
    client = httpx.Client(
        base_url=cfg.endpoint, transport=httpx.MockTransport(handler), timeout=cfg.timeout
    )
    return StrataPlanner(cfg, client=client)


def completion(content: str | None, tool_calls=None) -> dict:
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {"choices": [{"message": message, "finish_reason": "stop"}]}


def sse_body(chunks: list[dict]) -> bytes:
    lines = [f"data: {json.dumps(c)}" for c in chunks] + ["data: [DONE]"]
    return ("\n\n".join(lines) + "\n\n").encode()


def delta_chunk(content=None, reasoning=None, tool_calls=None, finish=None) -> dict:
    delta = {}
    if content is not None:
        delta["content"] = content
    if reasoning is not None:
        delta["reasoning_content"] = reasoning
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


# -- decide ------------------------------------------------------------------


def test_decide_sends_text_only_and_reasoning_off():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=completion("click the Save button"))

    planner = make_planner(handler)
    assert planner.decide("screen: editor open, unsaved changes") == "click the Save button"
    assert seen["path"] == "/v1/chat/completions"
    body = seen["body"]
    assert body["model"] == "planner"
    assert body["stream"] is False
    assert body["reasoning_effort"] == "none"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    # text-only: every message content is a plain string, no image parts
    for msg in body["messages"]:
        assert isinstance(msg["content"], str)
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][1]["content"] == "screen: editor open, unsaved changes"


def test_decide_reasoning_override_on():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=completion("ok"))

    planner = make_planner(handler)
    planner.decide("ctx", reasoning=True)
    assert "reasoning_effort" not in seen["body"]
    assert "chat_template_kwargs" not in seen["body"]


def test_decide_config_reasoning_default_true():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=completion("ok"))

    planner = make_planner(handler, reasoning=True)
    planner.decide("ctx")
    assert "reasoning_effort" not in seen["body"]


def test_decide_retries_5xx_then_succeeds():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json=completion("recovered"))

    planner = make_planner(handler, max_retries=2)
    assert planner.decide("ctx") == "recovered"
    assert calls["n"] == 3


def test_decide_gives_up_after_retries():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(500, text="down")

    planner = make_planner(handler, max_retries=2)
    with pytest.raises(PlannerError, match="unreachable"):
        planner.decide("ctx")
    assert calls["n"] == 3


def test_decide_no_retry_on_4xx():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(400, text="bad model name")

    planner = make_planner(handler, max_retries=2)
    with pytest.raises(PlannerError, match="rejected"):
        planner.decide("ctx")
    assert calls["n"] == 1


def test_decide_retries_timeout():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("too slow", request=request)
        return httpx.Response(200, json=completion("ok"))

    planner = make_planner(handler, max_retries=1)
    assert planner.decide("ctx") == "ok"
    assert calls["n"] == 2


def test_decide_bad_shape_raises():
    def handler(request):
        return httpx.Response(200, json={"unexpected": True})

    planner = make_planner(handler)
    with pytest.raises(PlannerError, match="unexpected completion shape"):
        planner.decide("ctx")


# -- streaming ---------------------------------------------------------------


def test_stream_decide_yields_tokens_in_order():
    chunks = [
        delta_chunk(content="click "),
        delta_chunk(content="Save"),
        delta_chunk(finish="stop"),
    ]

    def handler(request):
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(
            200, content=sse_body(chunks), headers={"content-type": "text/event-stream"}
        )

    planner = make_planner(handler)
    seen = []
    tokens = list(planner.stream_decide("ctx", on_token=seen.append))
    assert tokens == ["click ", "Save"]
    assert seen == tokens  # callback fires as tokens arrive


def test_stream_decide_skips_malformed_and_non_data_lines():
    body = (
        b": keep-alive comment\n\n"
        b"event: ping\n\n"
        b"data: not-json\n\n"
        + sse_body([delta_chunk(content="hi")])
    )

    def handler(request):
        return httpx.Response(200, content=body)

    planner = make_planner(handler)
    assert list(planner.stream_decide("ctx")) == ["hi"]


def test_stream_retries_before_first_token():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, content=sse_body([delta_chunk(content="ok")]))

    planner = make_planner(handler, max_retries=1)
    assert list(planner.stream_decide("ctx")) == ["ok"]
    assert calls["n"] == 2


def test_stream_no_replay_after_tokens_started():
    calls = {"n": 0}

    class _RaisingStream(httpx.SyncByteStream):
        """Yields one valid SSE chunk, then the connection dies."""

        def __init__(self, request):
            self._request = request

        def __iter__(self):
            yield b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
            raise httpx.ReadError("reset", request=self._request)

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, stream=_RaisingStream(request))
        return httpx.Response(200, content=sse_body([delta_chunk(content="again")]))

    planner = make_planner(handler, max_retries=2)
    out = []
    with pytest.raises(PlannerError, match="stream failed"):
        for tok in planner.stream_decide("ctx"):
            out.append(tok)
    assert out == ["partial"]      # got the first token...
    assert calls["n"] == 1         # ...and no silent replay happened


def test_stream_completion_accumulates_tool_call_fragments():
    chunks = [
        delta_chunk(reasoning="thinking..."),
        delta_chunk(tool_calls=[{"index": 0, "id": "call_1", "type": "function",
                                 "function": {"name": "plan_steps", "arguments": '{"steps":['}}]),
        delta_chunk(tool_calls=[{"index": 0, "function": {"arguments":
                                 '{"verb":"click","target":"Save"}]}'}}]),
        delta_chunk(finish="tool_calls"),
    ]

    def handler(request):
        return httpx.Response(200, content=sse_body(chunks))

    planner = make_planner(handler)
    result = planner.stream_completion([{"role": "user", "content": "ctx"}])
    assert result.reasoning == "thinking..."
    assert result.finish_reason == "tool_calls"
    assert len(result.tool_calls) == 1
    args = json.loads(result.tool_calls[0]["function"]["arguments"])
    plan = ActionPlan.model_validate(args)
    assert plan.to_subgoals() == [Subgoal(verb="click", target="Save")]


# -- structured actions --------------------------------------------------------


ACTION_JSON = '{"thought": "save the file", "steps": [{"verb": "click", "target": "Save button"}, {"verb": "wait", "target": "dialog", "value": "1"}]}'


def test_plan_actions_strict_json():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=completion(ACTION_JSON))

    planner = make_planner(handler)
    plan = planner.plan_actions("editor has unsaved changes")
    assert plan.thought == "save the file"
    assert plan.to_subgoals() == [
        Subgoal(verb="click", target="Save button"),
        Subgoal(verb="wait", target="dialog", value="1"),
    ]
    body = seen["body"]
    # Strata rejects response_format combined with tools ("structured
    # response_format with tools/MCP is not supported", HTTP 400), so the
    # JSON-in-content contract is carried by the system prompt + tools only.
    assert "response_format" not in body
    assert body["tools"][0]["function"]["name"] == "plan_steps"
    assert body["reasoning_effort"] == "none"


def test_plan_actions_survives_strata_response_format_rejection():
    """Regression: a server that 400s on response_format+tools must still
    get a usable plan_actions request (no response_format alongside tools)."""
    def handler(request):
        body = json.loads(request.content)
        if "response_format" in body and body.get("tools"):
            return httpx.Response(400, json={"error": {
                "type": "invalid_request_error",
                "message": "structured response_format with tools/MCP is not supported"}})
        return httpx.Response(200, json=completion(ACTION_JSON))

    planner = make_planner(handler)
    plan = planner.plan_actions("editor has unsaved changes")
    assert plan.steps[0].verb == "click"
    assert plan.steps[0].target == "Save button"


def test_plan_actions_tolerates_markdown_fences():
    fenced = f"```json\n{ACTION_JSON}\n```"

    def handler(request):
        return httpx.Response(200, json=completion(fenced))

    planner = make_planner(handler)
    assert len(planner.plan_actions("ctx").steps) == 2


def test_plan_actions_via_tool_call():
    tool_calls = [{
        "id": "call_9",
        "type": "function",
        "function": {"name": "plan_steps", "arguments": ACTION_JSON},
    }]

    def handler(request):
        return httpx.Response(200, json=completion(None, tool_calls=tool_calls))

    planner = make_planner(handler)
    plan = planner.plan_actions("ctx")
    assert plan.steps[0].verb == "click"
    assert plan.steps[0].target == "Save button"


def test_plan_actions_rejects_invalid_verb():
    bad = '{"steps": [{"verb": "format-drive", "target": "C:"}]}'

    def handler(request):
        return httpx.Response(200, json=completion(bad))

    planner = make_planner(handler)
    with pytest.raises(PlannerError, match="invalid action JSON"):
        planner.plan_actions("ctx")


def test_plan_actions_rejects_empty_output():
    def handler(request):
        return httpx.Response(200, json=completion(""))

    planner = make_planner(handler)
    with pytest.raises(PlannerError, match="neither tool calls nor JSON"):
        planner.plan_actions("ctx")


def test_plan_actions_rejects_broken_tool_arguments():
    tool_calls = [{
        "id": "c", "type": "function",
        "function": {"name": "plan_steps", "arguments": "{not json"},
    }]

    def handler(request):
        return httpx.Response(200, json=completion(None, tool_calls=tool_calls))

    planner = make_planner(handler)
    with pytest.raises(PlannerError, match="invalid arguments"):
        planner.plan_actions("ctx")


# -- misc ----------------------------------------------------------------------


def test_health_check():
    def handler(request):
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "planner"}]})

    assert make_planner(handler).health() is True


def test_health_check_false_on_error():
    def handler(request):
        raise httpx.ConnectError("no route", request=request)

    assert make_planner(handler).health() is False


def test_context_manager_closes_client():
    def handler(request):
        return httpx.Response(200, json=completion("ok"))

    with make_planner(handler) as planner:
        assert planner.decide("ctx") == "ok"
    assert planner._client.is_closed


# -- API-key auth (T-1563) -------------------------------------------------------


def test_api_key_sent_as_bearer_on_all_calls():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, request.headers.get("Authorization")))
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "planner"}]})
        if json.loads(request.content).get("stream"):
            return httpx.Response(
                200, content=sse_body([delta_chunk(content="ok")]),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json=completion(ACTION_JSON))

    planner = make_planner(handler, api_key="test-key-123")
    assert planner.health() is True
    planner.decide("ctx")
    assert list(planner.stream_decide("ctx")) == ["ok"]
    planner.plan_actions("ctx")
    assert len(seen) == 4
    for _path, auth in seen:
        assert auth == "Bearer test-key-123"


def test_no_authorization_header_without_api_key():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("Authorization")
        return httpx.Response(200, json=completion("ok"))

    planner = make_planner(handler)
    planner.decide("ctx")
    assert seen["auth"] is None


def test_api_key_not_in_request_body_or_logs(caplog):
    seen = {}

    def handler(request):
        seen["body"] = request.content
        return httpx.Response(200, json=completion("ok"))

    planner = make_planner(handler, api_key="secret-key-abc")
    planner.decide("ctx")
    assert b"secret-key-abc" not in seen["body"]
    assert "secret-key-abc" not in caplog.text


def test_api_key_401_error_never_leaks_key():
    def handler(request):
        return httpx.Response(
            401, json={"error": {"type": "authentication_error",
                                 "message": "missing or wrong API key"}})

    planner = make_planner(handler, api_key="secret-key-abc", max_retries=2)
    with pytest.raises(PlannerError) as excinfo:
        planner.decide("ctx")
    assert "rejected (401)" in str(excinfo.value)
    assert "secret-key-abc" not in str(excinfo.value)