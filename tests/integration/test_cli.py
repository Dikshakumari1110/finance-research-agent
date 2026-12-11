"""CLI tests using Typer's runner with an injected fake container."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from finance_agent import cli
from finance_agent.container import AppContainer
from tests.fakes import ACME_NOTE

pytestmark = pytest.mark.integration

runner = CliRunner()


@pytest.fixture(autouse=True)
def _use_fake_container(monkeypatch: pytest.MonkeyPatch, container: AppContainer) -> None:
    monkeypatch.setattr(cli.AppContainer, "from_settings", classmethod(lambda cls, _: container))


def test_version() -> None:
    result = runner.invoke(cli.app, ["--version"])
    assert result.exit_code == 0
    assert "finance-research-agent" in result.stdout


def test_doctor() -> None:
    result = runner.invoke(cli.app, ["doctor"])
    assert result.exit_code == 0
    assert "Integrations" in result.stdout
    assert "gpt-6.1-terra" in result.stdout


def test_research_writes_report(tmp_path: Path) -> None:
    output = tmp_path / "reports" / "acme.md"
    result = runner.invoke(
        cli.app,
        ["research", "Compare Acme and Initech", "-t", "ACME", "-t", "INIT", "-o", str(output)],
    )
    assert result.exit_code == 0, result.stdout
    assert "supervisor" in result.stdout
    assert output.read_text().startswith("# ")


def test_ingest_and_search(tmp_path: Path) -> None:
    note = tmp_path / "acme_note.md"
    note.write_text(ACME_NOTE)
    (tmp_path / "ignored.csv").write_text("a,b")

    result = runner.invoke(cli.app, ["ingest", str(tmp_path), "--ticker", "ACME"])
    assert result.exit_code == 0, result.stdout
    assert "acme_note.md" in result.stdout
    assert "ignored.csv" not in result.stdout

    result = runner.invoke(cli.app, ["search", "contract manufacturer risk", "-k", "1"])
    assert result.exit_code == 0, result.stdout
    assert "Risk Factors" in result.stdout


def test_market() -> None:
    result = runner.invoke(cli.app, ["market", "ACME", "--news"])
    assert result.exit_code == 0, result.stdout
    assert "Acme Corporation" in result.stdout


def test_errors_exit_non_zero() -> None:
    result = runner.invoke(cli.app, ["market", "ZZZZ"])
    assert result.exit_code == 1
    assert "Error" in result.stdout
