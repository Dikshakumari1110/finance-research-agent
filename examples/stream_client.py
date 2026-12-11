"""Minimal client for the streaming research endpoint (Server-Sent Events).

Usage (server running on localhost:8000):

    python examples/stream_client.py "Compare Microsoft and Alphabet on cloud growth"

Requires only ``httpx`` (installed with the project).
"""

from __future__ import annotations

import json
import os
import sys

import httpx

BASE_URL = os.getenv("FINANCE_AGENT_URL", "http://localhost:8000")
API_KEY = os.getenv("APP_API_KEY")


def main(query: str) -> None:
    headers = {"Accept": "text/event-stream"}
    if API_KEY:
        headers["X-API-Key"] = API_KEY

    event = None
    with (
        httpx.Client(timeout=None) as client,
        client.stream(
            "POST", f"{BASE_URL}/api/v1/research/stream", json={"query": query}, headers=headers
        ) as response,
    ):
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data = json.loads(line.split(":", 1)[1])
                if event == "agent_step":
                    print(f"[{data['agent']:<12}] {data['action']:<24} {data.get('detail', '')}")
                elif event == "report":
                    print("\n" + data["markdown"])
                elif event == "completed":
                    print(f"\nDone in {data['duration_ms'] / 1000:.1f}s")
                    for warning in data.get("warnings", []):
                        print(f"warning: {warning}")
                elif event == "error":
                    print(f"error: {data['message']}", file=sys.stderr)
                    sys.exit(1)


if __name__ == "__main__":
    main(" ".join(sys.argv[1:]) or "Compare NVIDIA and AMD on AI data-center growth and valuation")
