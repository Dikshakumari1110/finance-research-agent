from __future__ import annotations

from typing import Any

import pytest

from finance_agent.agents.state import ResearchState, initial_state
from finance_agent.agents.supervisor import (
    Supervisor,
    allowed_next_steps,
    extract_candidate_tickers,
    heuristic_plan,
    route_from_supervisor,
)
from finance_agent.config import AgentSettings, RoutingStrategy
from finance_agent.exceptions import LLMResponseError
from finance_agent.schemas.common import AgentName
from finance_agent.schemas.research import ReportType, ResearchRequest, RoutingDecision
from tests.fakes import default_plan, scripted_llm

MAX_ITER = 8


def state_with(**values: Any) -> ResearchState:
    base = initial_state("rpt_test", ResearchRequest(query="Compare ACME and INIT"))
    base.update(values)  # type: ignore[typeddict-item]
    return base


class TestAllowedNextSteps:
    def test_both_workers_pending(self) -> None:
        steps = allowed_next_steps(state_with(plan=default_plan(), tickers=["ACME"]), MAX_ITER)
        assert steps == [AgentName.DATA_ANALYST, AgentName.RESEARCHER]

    def test_completed_workers_are_not_rerun(self) -> None:
        state = state_with(plan=default_plan(), tickers=["ACME"], completed_agents=["data_analyst"])
        assert allowed_next_steps(state, MAX_ITER) == [AgentName.RESEARCHER]

    def test_synthesis_once_evidence_is_complete(self) -> None:
        state = state_with(
            plan=default_plan(),
            tickers=["ACME"],
            completed_agents=["data_analyst", "researcher"],
        )
        assert allowed_next_steps(state, MAX_ITER) == [AgentName.SYNTHESIZER]

    def test_finish_once_report_exists(self) -> None:
        state = state_with(plan=default_plan(), report=object())
        assert allowed_next_steps(state, MAX_ITER) == [AgentName.FINISH]

    def test_iteration_limit_forces_synthesis(self) -> None:
        state = state_with(plan=default_plan(), tickers=["ACME"], iteration=MAX_ITER)
        assert allowed_next_steps(state, MAX_ITER) == [AgentName.SYNTHESIZER]

    def test_market_data_skipped_without_tickers(self) -> None:
        state = state_with(plan=default_plan(), tickers=[])
        assert allowed_next_steps(state, MAX_ITER) == [AgentName.RESEARCHER]

    def test_user_toggles_are_respected(self) -> None:
        state = state_with(
            plan=default_plan(),
            tickers=["ACME"],
            include_web_research=False,
            include_knowledge_base=False,
        )
        assert allowed_next_steps(state, MAX_ITER) == [AgentName.DATA_ANALYST]

    def test_route_reads_next_agent(self) -> None:
        assert route_from_supervisor(state_with(next_agent="researcher")) == "researcher"
        assert route_from_supervisor(state_with()) == "finish"


class TestHeuristics:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Compare $NVDA vs AMD for AI growth", ["NVDA", "AMD"]),
            ("What is the CEO of AAPL saying about EPS and GDP?", ["AAPL"]),
            ("Is BRK.B a buy?", ["BRK.B"]),
            ("how is the market doing", []),
        ],
    )
    def test_extract_candidate_tickers(self, text: str, expected: list[str]) -> None:
        assert extract_candidate_tickers(text) == expected

    def test_heuristic_plan(self) -> None:
        plan = heuristic_plan("Compare NVDA and AMD", [], max_tickers=5)
        assert plan.tickers == ["NVDA", "AMD"]
        assert plan.report_type is ReportType.COMPARISON
        assert plan.research_questions[0] == "Compare NVDA and AMD"
        assert heuristic_plan("macro outlook", [], 5).needs_market_data is False


class TestSupervisorNode:
    async def test_first_turn_plans_and_asks_llm_to_route(self) -> None:
        llm = scripted_llm()
        supervisor = Supervisor(llm, AgentSettings())
        update = await supervisor.run(state_with())

        assert update["plan"].tickers == ["ACME", "INIT"]
        assert update["tickers"] == ["ACME", "INIT"]
        assert update["next_agent"] == "researcher"
        assert update["iteration"] == 1
        assert [step.action for step in update["trace"]] == ["plan", "route -> researcher"]
        assert llm.calls == ["ResearchPlan", "RoutingDecision"]

    async def test_requested_tickers_override_the_plan(self) -> None:
        supervisor = Supervisor(scripted_llm(), AgentSettings())
        state = state_with(requested_tickers=["MSFT"])
        update = await supervisor.run(state)
        assert update["tickers"] == ["MSFT"]

    async def test_ticker_count_is_capped(self) -> None:
        supervisor = Supervisor(
            scripted_llm(plan=default_plan(["ACME", "INIT", "MSFT"])), AgentSettings(max_tickers=2)
        )
        update = await supervisor.run(state_with())
        assert update["tickers"] == ["ACME", "INIT"]

    async def test_single_option_skips_the_llm(self) -> None:
        llm = scripted_llm()
        supervisor = Supervisor(llm, AgentSettings())
        state = state_with(
            plan=default_plan(), tickers=["ACME"], completed_agents=["data_analyst", "researcher"]
        )
        update = await supervisor.run(state)
        assert update["next_agent"] == "synthesizer"
        assert llm.calls == []

    async def test_disallowed_llm_choice_is_overridden(self) -> None:
        llm = scripted_llm(routing=RoutingDecision(next_agent="finish", rationale="done!"))
        supervisor = Supervisor(llm, AgentSettings())
        update = await supervisor.run(state_with(plan=default_plan(), tickers=["ACME"]))
        assert update["next_agent"] == "data_analyst"
        assert "Guardrail override" in update["trace"][-1].detail

    async def test_deterministic_strategy_never_calls_router(self) -> None:
        llm = scripted_llm()
        supervisor = Supervisor(llm, AgentSettings(routing_strategy=RoutingStrategy.DETERMINISTIC))
        update = await supervisor.run(state_with(plan=default_plan(), tickers=["ACME"]))
        assert update["next_agent"] == "data_analyst"
        assert "RoutingDecision" not in llm.calls

    async def test_llm_failures_fall_back_gracefully(self) -> None:
        llm = scripted_llm(
            plan=LLMResponseError("planner down"), routing=LLMResponseError("router down")
        )
        supervisor = Supervisor(llm, AgentSettings())
        update = await supervisor.run(state_with(query="Compare NVDA and AMD"))

        assert update["plan"].tickers == ["NVDA", "AMD"]
        assert update["warnings"] == ["Planner unavailable; a heuristic research plan was used."]
        assert update["next_agent"] == "data_analyst"
        assert update["trace"][-1].detail == "Fallback priority order."
