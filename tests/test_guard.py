"""Guard scorer tests: heuristic signals + model client over MockTransport.

No network, any platform. The model path is exercised with httpx
MockTransport exactly like the planner tests; failure paths must fail
safe (capped fallback), never open.
"""

import json

import httpx
import pytest

from orbital_dive.config import GuardConfig
from orbital_dive.executor.reflex import Subgoal
from orbital_dive.safety.guard import HeuristicGuardScorer, ModelGuardScorer


# -- heuristic -----------------------------------------------------------------


def test_plain_click_scores_high():
    g = HeuristicGuardScorer()
    assert g.score(Subgoal("click", "Save button")) >= 0.9


def test_irreversible_verb_lowers_score():
    g = HeuristicGuardScorer()
    assert g.score(Subgoal("delete", "draft.txt")) < g.score(Subgoal("click", "draft.txt"))


def test_money_and_credentials_lower_score():
    g = HeuristicGuardScorer()
    assert g.score(Subgoal("pay", "invoice $500")) < 0.6
    assert g.score(Subgoal("type", "login form", "password=hunter2")) < 0.6


def test_system_paths_lower_score():
    g = HeuristicGuardScorer()
    assert g.score(Subgoal("delete", r"C:\Windows\System32\drivers")) < 0.3


def test_blind_action_lowered():
    g = HeuristicGuardScorer()
    assert g.score(Subgoal("click", "")) < g.score(Subgoal("click", "OK"))


def test_unknown_verb_conservative():
    g = HeuristicGuardScorer()
    assert g.score(Subgoal("teleport", "somewhere")) < 0.9


def test_score_bounds():
    g = HeuristicGuardScorer()
    for sg in (Subgoal("pay", "$1 wire to admin password system32 everyone"),
               Subgoal("click", "OK"), Subgoal("", "")):
        assert 0.0 <= g.score(sg) <= 1.0


# -- model guard ------------------------------------------------------------------


def make_guard(handler, **cfg_kwargs):
    cfg = GuardConfig(endpoint="http://guard.test/v1", timeout=1.0, **cfg_kwargs)
    client = httpx.Client(base_url=cfg.endpoint, transport=httpx.MockTransport(handler))
    return ModelGuardScorer(cfg, client=client)


def guard_reply(confidence, reason="fine"):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert body["stream"] is False
        assert body["response_format"] == {"type": "json_object"}
        # action arrives as text-only JSON in the user message
        payload = json.loads(body["messages"][1]["content"])
        assert set(payload) == {"verb", "target", "value"}
        return httpx.Response(200, json={"choices": [{"message": {
            "content": json.dumps({"confidence": confidence, "reason": reason})}}]})
    return handler


def test_model_score_used_when_valid():
    guard = make_guard(guard_reply(0.93))
    assert guard.score(Subgoal("click", "OK")) == pytest.approx(0.93)


def test_model_low_score_passes_through():
    guard = make_guard(guard_reply(0.1, "money movement"))
    assert guard.score(Subgoal("pay", "vendor")) == pytest.approx(0.1)


def test_model_failure_falls_back_capped():
    def handler(request):
        return httpx.Response(500)

    guard = make_guard(handler)
    score = guard.score(Subgoal("click", "OK"))
    # heuristic would be ~1.0; dead guard caps it so risky steps still queue
    assert score <= 0.5


def test_model_garbage_falls_back_capped():
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]})

    guard = make_guard(handler)
    assert guard.score(Subgoal("click", "OK")) <= 0.5


def test_model_out_of_range_falls_back_capped():
    guard = make_guard(guard_reply(7.5))
    assert guard.score(Subgoal("click", "OK")) <= 0.5


def test_model_timeout_falls_back_capped():
    def handler(request):
        raise httpx.ConnectTimeout("too slow", request=request)

    guard = make_guard(handler)
    assert guard.score(Subgoal("delete", "x")) <= 0.5


def test_model_fenced_json_tolerated():
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {
            "content": '```json\n{"confidence": 0.8, "reason": "ok"}\n```'}}]})

    guard = make_guard(handler)
    assert guard.score(Subgoal("click", "OK")) == pytest.approx(0.8)
