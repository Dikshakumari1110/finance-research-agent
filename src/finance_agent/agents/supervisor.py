"""The supervisor: plans the research and routes work between agents.

Routing is a two-layer design:

1. **Guardrails (deterministic).** :func:`allowed_next_steps` derives the set
   of *valid* next steps from the state: a worker that already ran is not run
   again, synthesis waits for pending evidence, the loop is bounded by
   ``max_iterations`` and the run ends once a report exists.
2. **Policy (LLM or deterministic).** When more than one step is valid, the
   LLM chooses among them (``AGENT_ROUTING_STRATEGY=llm``) or a fixed priority
   order is used (``deterministic``). An invalid LLM answer falls back to the
   deterministic choice, so the graph can never be steered into a bad state.

The LangGraph conditional edge simply reads ``state["next_agent"]``.
"""

from __future__ import annotations

import re
import time
from datetime import date

from langchain_core.language_models import BaseChatModel

from finance_agent.agents.state import NodeUpdate, ResearchState
from finance_agent.config import AgentSettings, RoutingStrategy
from finance_agent.exceptions import LLMResponseError
from finance_agent.llm.structured import invoke_structured
from finance_agent.logging_config import get_logger
from finance_agent.prompts import (
    SUPERVISOR_PLANNING_SYSTEM,
    SUPERVISOR_PLANNING_USER,
    SUPERVISOR_ROUTING_SYSTEM,
    SUPERVISOR_ROUTING_USER,
)
from finance_agent.schemas.common import AgentName
from finance_agent.schemas.research import AgentStep, ReportType, ResearchPlan, RoutingDecision

logger = get_logger(__name__)

#: Order used by the deterministic policy and as the LLM fallback.
_PRIORITY: tuple[AgentName, ...] = (
    AgentName.DATA_ANALYST,
    AgentName.RESEARCHER,
    AgentName.SYNTHESIZER,
    AgentName.FINISH,
)

_TICKER_CANDIDATE = re.compile(r"(?<![A-Za-z0-9])\$?([A-Z]{1,5}(?:\.[A-Z]{1,2})?)(?![A-Za-z0-9])")
_NOT_TICKERS = frozenset(
    {
        "A", "I", "AI", "AN", "AND", "ARE", "AS", "AT", "BE", "BY", "CEO", "CFO", "CPI", "DO",
        "EPS", "ESG", "ETF", "EU", "EV", "FAQ", "FED", "FOR", "FY", "GDP", "HOW", "IN", "IPO",
        "IS", "IT", "ITS", "M", "ML", "OF", "ON", "OR", "PE", "PEG", "Q", "Q1", "Q2", "Q3",
        "Q4", "ROE", "ROI", "SEC", "THE", "TO", "UK", "US", "USA", "USD", "VS", "WHAT", "WHY",
        "YOY", "YTD",
    }
)  # fmt: skip


# --------------------------------------------------------------------------- #
# Guardrails (pure functions - easy to unit test)
# --------------------------------------------------------------------------- #
def research_required(state: ResearchState) -> bool:
    plan = state.get("plan")
    if plan is None:
        return False
    wants_web = plan.needs_web_research and state.get("include_web_research", True)
    wants_kb = plan.needs_knowledge_base and state.get("include_knowledge_base", True)
    return bool(wants_web or wants_kb)


def market_data_required(state: ResearchState) -> bool:
    plan = state.get("plan")
    if plan is None:
        return False
    return bool(
        plan.needs_market_data and state.get("include_market_data", True) and state.get("tickers")
    )


def allowed_next_steps(state: ResearchState, max_iterations: int) -> list[AgentName]:
    """Every step the workflow may legally take next, in priority order."""
    if state.get("report") is not None:
        return [AgentName.FINISH]
    if state.get("iteration", 0) >= max_iterations:
        return [AgentName.SYNTHESIZER]

    completed = set(state.get("completed_agents", []))
    pending: list[AgentName] = []
    if market_data_required(state) and AgentName.DATA_ANALYST not in completed:
        pending.append(AgentName.DATA_ANALYST)
    if research_required(state) and AgentName.RESEARCHER not in completed:
        pending.append(AgentName.RESEARCHER)
    return pending or [AgentName.SYNTHESIZER]


def route_from_supervisor(state: ResearchState) -> str:
    """Conditional-edge function used by the graph."""
    return state.get("next_agent", AgentName.FINISH.value)


def extract_candidate_tickers(text: str) -> list[str]:
    """Heuristic ticker extraction used when the planning LLM is unavailable."""
    found: dict[str, None] = {}
    for match in _TICKER_CANDIDATE.finditer(text):
        symbol = match.group(1)
        if symbol not in _NOT_TICKERS:
            found.setdefault(symbol, None)
    return list(found)


def heuristic_plan(query: str, requested_tickers: list[str], max_tickers: int) -> ResearchPlan:
    """A reasonable plan without an LLM (fallback path)."""
    tickers = (requested_tickers or extract_candidate_tickers(query))[:max_tickers]
    if len(tickers) > 1:
        report_type = ReportType.COMPARISON
    elif tickers:
        report_type = ReportType.SINGLE_COMPANY
    else:
        report_type = ReportType.GENERAL
    questions = [query] + [f"{ticker} stock latest news and analysis" for ticker in tickers]
    return ResearchPlan(
        objective=query,
        tickers=tickers,
        companies=list(tickers),
        report_type=report_type,
        research_questions=questions[:4],
        needs_market_data=bool(tickers),
        needs_web_research=True,
        needs_knowledge_base=True,
    )


# --------------------------------------------------------------------------- #
# Supervisor node
# --------------------------------------------------------------------------- #
class Supervisor:
    """LangGraph node that plans on its first turn and routes on every turn."""

    def __init__(self, llm: BaseChatModel, settings: AgentSettings) -> None:
        self._llm = llm
        self._settings = settings

    async def run(self, state: ResearchState) -> NodeUpdate:
        started = time.perf_counter()
        update: NodeUpdate = {"iteration": state.get("iteration", 0) + 1}
        trace: list[AgentStep] = []
        warnings: list[str] = []

        if state.get("plan") is None:
            plan, warning = await self._create_plan(state)
            if warning:
                warnings.append(warning)
            update["plan"] = plan
            update["tickers"] = plan.tickers
            trace.append(
                AgentStep(
                    agent=AgentName.SUPERVISOR,
                    action="plan",
                    detail=(
                        f"{plan.report_type.value} report; tickers={plan.tickers or 'none'}; "
                        f"{len(plan.research_questions)} research questions"
                    ),
                    duration_ms=_elapsed_ms(started),
                )
            )

        view: ResearchState = {**state, **update}  # type: ignore[typeddict-item]
        allowed = allowed_next_steps(view, self._settings.max_iterations)
        decision = await self._decide(view, allowed)
        update["next_agent"] = decision.next_agent
        trace.append(
            AgentStep(
                agent=AgentName.SUPERVISOR,
                action=f"route -> {decision.next_agent}",
                detail=decision.rationale,
                duration_ms=_elapsed_ms(started),
            )
        )
        logger.info(
            "Supervisor routed",
            extra={"next": decision.next_agent, "iteration": update["iteration"]},
        )
        update["trace"] = trace
        update["warnings"] = warnings
        return update

    # ------------------------------------------------------------------ #
    async def _create_plan(self, state: ResearchState) -> tuple[ResearchPlan, str | None]:
        requested = state.get("requested_tickers", [])
        try:
            plan = await invoke_structured(
                self._llm,
                ResearchPlan,
                system_prompt=SUPERVISOR_PLANNING_SYSTEM.format(
                    max_tickers=self._settings.max_tickers
                ),
                user_prompt=SUPERVISOR_PLANNING_USER.format(
                    today=date.today().isoformat(),
                    query=state["query"],
                    tickers=", ".join(requested) or "none",
                ),
                operation="supervisor.plan",
            )
            warning = None
        except LLMResponseError as exc:
            logger.warning("Planning LLM failed; using heuristic plan", extra={"error": str(exc)})
            plan = heuristic_plan(state["query"], requested, self._settings.max_tickers)
            warning = "Planner unavailable; a heuristic research plan was used."

        tickers = list(dict.fromkeys(requested or plan.tickers))[: self._settings.max_tickers]
        questions = [q.strip() for q in plan.research_questions if q.strip()] or [state["query"]]
        plan = plan.model_copy(
            update={
                "tickers": tickers,
                "research_questions": list(dict.fromkeys(questions)),
                "needs_market_data": plan.needs_market_data and bool(tickers),
            }
        )
        return plan, warning

    async def _decide(self, state: ResearchState, allowed: list[AgentName]) -> RoutingDecision:
        default = next(step for step in _PRIORITY if step in allowed)
        if len(allowed) == 1:
            return RoutingDecision(
                next_agent=default.value,
                rationale=_explain_forced(state, default, self._settings.max_iterations),
            )
        if self._settings.routing_strategy is RoutingStrategy.DETERMINISTIC:
            return RoutingDecision(
                next_agent=default.value, rationale="Deterministic priority order."
            )

        plan = state["plan"]
        try:
            decision = await invoke_structured(
                self._llm,
                RoutingDecision,
                system_prompt=SUPERVISOR_ROUTING_SYSTEM,
                user_prompt=SUPERVISOR_ROUTING_USER.format(
                    objective=plan.objective,
                    tickers=", ".join(state.get("tickers", [])) or "none",
                    progress=_describe_progress(state),
                    allowed=", ".join(step.value for step in allowed),
                ),
                operation="supervisor.route",
            )
        except LLMResponseError as exc:
            logger.warning("Routing LLM failed; using priority order", extra={"error": str(exc)})
            return RoutingDecision(next_agent=default.value, rationale="Fallback priority order.")

        if decision.next_agent not in {step.value for step in allowed}:
            logger.warning(
                "LLM proposed a disallowed route", extra={"proposed": decision.next_agent}
            )
            return RoutingDecision(
                next_agent=default.value,
                rationale=f"Guardrail override (LLM proposed '{decision.next_agent}').",
            )
        return decision


def _describe_progress(state: ResearchState) -> str:
    completed = set(state.get("completed_agents", []))
    research = "done" if AgentName.RESEARCHER in completed else "pending"
    if AgentName.RESEARCHER in completed:
        research += (
            f" ({len(state.get('web_results', []))} web sources, "
            f"{len(state.get('kb_results', []))} knowledge-base passages)"
        )
    market = "done" if AgentName.DATA_ANALYST in completed else "pending"
    if not market_data_required(state):
        market = "not needed"
    return (
        f"- researcher: {research}\n"
        f"- data_analyst: {market}\n"
        f"- report: {'written' if state.get('report') else 'not written'}"
    )


def _explain_forced(state: ResearchState, step: AgentName, max_iterations: int) -> str:
    if step is AgentName.FINISH:
        return "Report complete."
    if step is AgentName.SYNTHESIZER:
        if state.get("iteration", 0) >= max_iterations:
            return "Iteration limit reached; synthesising with the evidence available."
        if state.get("completed_agents"):
            return "All required evidence gathered; synthesising the report."
        return "No evidence-gathering steps required; synthesising directly."
    return f"Only remaining required step: {step.value}."


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
