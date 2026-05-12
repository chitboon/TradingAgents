"""End-to-end test of the `consult` CLI command with run_analysis mocked.

The point is to verify the orchestration logic: provider plumbing, second-opinion
gating, and summary emission — NOT to exercise any LLM."""

from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from cli.main import app


runner = CliRunner()


def _write_decision(tmp_path: Path, ticker: str, suffix: str, rating: str) -> Path:
    target = tmp_path / f"{ticker}_{suffix}" / "5_portfolio"
    target.mkdir(parents=True, exist_ok=True)
    (target / "decision.md").write_text(f"**Rating: {rating}**\n")
    return target.parent


@patch("cli.main.run_analysis")
@patch("cli.main._latest_headless_report_dir")
def test_consult_hold_skips_secondary(mock_latest, mock_run, tmp_path):
    primary_dir = _write_decision(tmp_path, "AAPL", "20260512_a", "Hold")
    mock_latest.return_value = primary_dir

    result = runner.invoke(app, ["consult", "AAPL", "--date", "2026-05-12", "--second-opinion", "auto"])

    assert result.exit_code == 0, result.stdout
    assert mock_run.call_count == 1  # only primary
    assert "HOLD" in result.stdout
    assert "second opinion skipped" in result.stdout.lower()


@patch("cli.main.run_analysis")
@patch("cli.main._latest_headless_report_dir")
def test_consult_overweight_runs_secondary_and_flags_inversion(mock_latest, mock_run, tmp_path):
    primary_dir = _write_decision(tmp_path, "1398.HK", "20260512_a", "Overweight")
    secondary_dir = _write_decision(tmp_path, "1398.HK", "20260512_b", "Underweight")
    mock_latest.side_effect = [primary_dir, secondary_dir]

    result = runner.invoke(app, [
        "consult", "1398.HK",
        "--date", "2026-05-12",
        "--second-opinion", "yes",
        "--secondary-provider", "deepseek",
    ])

    assert result.exit_code == 0, result.stdout
    assert mock_run.call_count == 2
    primary_selections = mock_run.call_args_list[0].kwargs["selections"]
    secondary_selections = mock_run.call_args_list[1].kwargs["selections"]
    assert primary_selections["llm_provider"] == "mimo"
    assert secondary_selections["llm_provider"] == "deepseek"
    assert "INVERTED" in result.stdout
    assert "Claude meta-synthesis recommended" in result.stdout


@patch("cli.main.run_analysis")
@patch("cli.main._latest_headless_report_dir")
def test_consult_second_opinion_no_never_runs_secondary(mock_latest, mock_run, tmp_path):
    primary_dir = _write_decision(tmp_path, "AAPL", "20260512_a", "Sell")
    mock_latest.return_value = primary_dir

    result = runner.invoke(app, ["consult", "AAPL", "--second-opinion", "no"])

    assert result.exit_code == 0, result.stdout
    assert mock_run.call_count == 1
    assert "SELL" in result.stdout
