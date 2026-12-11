"""Finance Research Agent.

A multi-agent financial research system: a LangGraph supervisor coordinates
Researcher, Data and Synthesizer agents over a Pinecone RAG knowledge base,
Tavily web research and Alpha Vantage market data, exposed through FastAPI
and a CLI.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("finance-research-agent")
except PackageNotFoundError:  # pragma: no cover - running from a source checkout
    __version__ = "0.0.0+local"

__all__ = ["__version__"]
