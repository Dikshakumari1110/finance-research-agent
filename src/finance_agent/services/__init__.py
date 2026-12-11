"""Application services sitting between the API/CLI and the agents.

Modules are imported explicitly (``from finance_agent.services.market_data
import MarketDataService``) rather than re-exported here: the agents depend on
``market_data`` while ``research_service`` depends on the agents, so eager
re-exports would create an import cycle.
"""
