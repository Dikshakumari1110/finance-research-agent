"""An in-process HTTP server that imitates the OpenAI and Anthropic APIs.

It lets the test suite drive the *real* LangChain clients (``ChatOpenAI``,
``ChatAnthropic``) through the whole workflow without network access, which
verifies request shapes (JSON-schema structured outputs) and response parsing.
The structured answer is chosen from the JSON schema the client sends.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

CANNED: dict[str, dict[str, Any]] = {
    "plan": {
        "objective": "Compare Acme and Initech",
        "tickers": ["ACME", "INIT"],
        "companies": ["Acme Corporation", "Initech Inc."],
        "report_type": "comparison",
        "research_questions": ["Acme guidance 2027", "Initech margin pressure"],
        "needs_market_data": True,
        "needs_web_research": True,
        "needs_knowledge_base": True,
    },
    "routing": {"next_agent": "researcher", "rationale": "Qualitative context first."},
    "findings": {
        "summary": "Acme demand is strong [W1].",
        "key_findings": [{"statement": "Acme raised guidance.", "source_ids": ["W1"]}],
        "sentiment": "bullish",
        "catalysts": ["New product cycle"],
        "risks": ["Supplier concentration"],
        "information_gaps": [],
    },
    "narrative": {
        "title": "Acme vs Initech: provider contract test",
        "executive_summary": "Acme leads on growth [W1][M1].",
        "key_takeaways": ["Acme momentum is stronger [M1]"],
        "company_analyses": [
            {"ticker": "ACME", "headline": "Leader", "analysis": "Strong [M1].",
             "strengths": ["Growth"], "concerns": ["Valuation"]},
            {"ticker": "INIT", "headline": "Laggard", "analysis": "Weak [M1].",
             "strengths": ["Cheap"], "concerns": ["Margins"]},
        ],
        "market_context": "Healthy demand [W1].",
        "risks": ["Supplier concentration [K1]"],
        "outlook": "Balanced.",
        "cited_source_ids": ["W1", "M1", "K1"],
    },
}  # fmt: skip
PLAIN_TEXT = "Situates the chunk within the company's research note."


def _schema_of(body: dict[str, Any]) -> dict[str, Any] | None:
    if "response_format" in body:
        return body["response_format"]["json_schema"]["schema"]  # type: ignore[no-any-return]
    if "output_config" in body:
        return body["output_config"]["format"]["schema"]  # type: ignore[no-any-return]
    return None


def _answer_for(schema: dict[str, Any] | None) -> str:
    properties = set((schema or {}).get("properties", {}))
    for marker, key in (
        ("next_agent", "routing"),
        ("executive_summary", "narrative"),
        ("key_findings", "findings"),
        ("objective", "plan"),
    ):
        if marker in properties:
            return json.dumps(CANNED[key])
    return PLAIN_TEXT


class _Handler(BaseHTTPRequestHandler):
    requests: list[dict[str, Any]]

    def log_message(self, *args: Any) -> None:  # silence the default stderr logging
        pass

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.requests.append({"path": self.path, "body": body})  # type: ignore[attr-defined]
        text = _answer_for(_schema_of(body))
        if self.path.endswith("/chat/completions"):
            payload: dict[str, Any] = {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        elif self.path.endswith("/messages"):
            payload = {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
        else:
            self.send_response(404)
            self.end_headers()
            return
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@contextmanager
def stub_llm_server() -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Run the stub on a free port; yields ``(base_url, recorded_requests)``."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.requests = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", server.requests  # type: ignore[attr-defined]
    finally:
        server.shutdown()
        server.server_close()
