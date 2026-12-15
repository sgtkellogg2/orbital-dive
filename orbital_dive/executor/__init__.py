"""Reflex executor: maps (screen state, subgoal) to input events.

Fast micro-patterns (find element by accessibility name, click, wait for
state change) run without an LLM round trip; the planner intervenes only
on surprises. Backend order: UIA first, DOM+CDP for browsers, pixels last.
"""
