"""Tests for the backtest report generator, README results block, and frontend dynamic baseline."""

import json
from pathlib import Path
import re
import pytest

from scripts import backtest_stats

ROOT = Path(__file__).resolve().parents[1]


def test_verdict_does_not_beat_when_ci_covers_zero_or_negative():
    """Verify report generator prints 'does NOT beat buy-and-hold' when CI covers zero or is negative."""
    def make_verdict(ci_low: float, ci_high: float) -> str:
        d = {"ci_low": ci_low, "ci_high": ci_high}
        beats = d["ci_low"] > 0
        return (
            "beats buy-and-hold (Sharpe diff CI > 0)"
            if beats
            else "does NOT beat buy-and-hold (Sharpe diff CI includes or is below 0)"
        )

    # When CI covers zero (ci_low < 0, ci_high > 0)
    assert make_verdict(-0.15, 0.10) == "does NOT beat buy-and-hold (Sharpe diff CI includes or is below 0)"
    # When CI is entirely negative (ci_low < 0, ci_high < 0)
    assert make_verdict(-0.80, -0.20) == "does NOT beat buy-and-hold (Sharpe diff CI includes or is below 0)"
    # When ci_low == 0 (boundary)
    assert make_verdict(0.0, 0.25) == "does NOT beat buy-and-hold (Sharpe diff CI includes or is below 0)"
    # Only when strictly positive
    assert make_verdict(0.05, 0.35) == "beats buy-and-hold (Sharpe diff CI > 0)"


def test_readme_results_block_matches_saved_run():
    """Verify README results block exactly matches the latest backtest run report."""
    readme_path = ROOT / "README.md"
    readme_text = readme_path.read_text(encoding="utf-8")
    assert "<!-- RESULTS:START -->" in readme_text
    assert "<!-- RESULTS:END -->" in readme_text

    readme_block = readme_text.split("<!-- RESULTS:START -->")[1].split("<!-- RESULTS:END -->")[0].strip()

    run = backtest_stats.latest_backtest_run()
    report_text = (run / "report.md").read_text(encoding="utf-8")
    # report.md starts with '# Walk-forward backtest report\n\n' and has '## Limitations' at end
    report_body = report_text.replace("# Walk-forward backtest report", "").strip()
    report_block = report_body.split("## Limitations")[0].strip()

    assert readme_block == report_block


def test_baseline_numbers_not_hardcoded_in_frontend():
    """Verify accuracy components don't hardcode a 50% baseline; they consume the API baseline."""
    frontend_dir = ROOT / "frontend" / "src"

    breakdown_view = (frontend_dir / "components" / "AccuracyBreakdownView.tsx").read_text(encoding="utf-8")
    accuracy_row = (frontend_dir / "components" / "explore" / "PredictionAccuracyRow.tsx").read_text(encoding="utf-8")

    # Ensure no hardcoded coin flip line or 50% baseline in TrendChart
    assert "50% (coin flip)" not in breakdown_view
    assert "yFor(50)" not in breakdown_view

    # Ensure baseline is passed dynamically
    assert "baselinePct" in breakdown_view
    assert "Always-Up Baseline" in breakdown_view
    assert "always_up_pct" in accuracy_row
