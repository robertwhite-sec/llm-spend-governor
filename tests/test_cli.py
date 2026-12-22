from __future__ import annotations

import json
from datetime import date, timedelta

import pytest

from llm_spend_governor import SpendGovernor
from llm_spend_governor.cli import build_parser, main

TODAY = date(2026, 1, 10)


def populated_state(tmp_path):
    path = tmp_path / "state.json"
    governor = SpendGovernor(path)
    governor.configure_vendor(
        "openai", "100", TODAY + timedelta(days=10), today=TODAY
    )
    governor.record_spend("openai", "8", today=TODAY)
    governor.configure_vendor(
        "anthropic", "30", TODAY + timedelta(days=3), today=TODAY
    )
    governor.record_spend("anthropic", "1", today=TODAY)
    return path


def test_status_table(tmp_path, capsys):
    path = populated_state(tmp_path)
    rc = main(["status", "--state", str(path), "--today", TODAY.isoformat()])
    assert rc == 0
    out = capsys.readouterr().out
    assert "VENDOR" in out
    assert "anthropic" in out
    assert "openai" in out
    assert "WARN" in out
    assert "OK" in out
    assert "8.00" in out
    assert "10.00" in out
    assert "80.0%" in out
    assert "2026-01-20" in out
    assert "10" in out


def test_status_json(tmp_path, capsys):
    path = populated_state(tmp_path)
    rc = main(
        ["status", "--state", str(path), "--today", TODAY.isoformat(), "--json"]
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert [item["vendor"] for item in data] == ["anthropic", "openai"]
    openai = data[1]
    assert openai["state"] == "warn"
    assert openai["spent_today"] == "8"
    assert openai["daily_budget"] == "10"
    assert openai["soft_limit_reached"] is True
    assert openai["hard_limit_reached"] is False
    assert openai["renewal_date"] == "2026-01-20"


def test_status_missing_state_shows_no_vendors(tmp_path, capsys):
    path = tmp_path / "missing.json"
    rc = main(["status", "--state", str(path)])
    assert rc == 0
    assert capsys.readouterr().out.strip() == "No vendors configured."
    assert not path.exists()


def test_status_corrupt_state_returns_one(tmp_path, capsys):
    path = tmp_path / "state.json"
    path.write_text("{broken")
    rc = main(["status", "--state", str(path)])
    assert rc == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "spend-governor: error:" in captured.err
    assert "not valid JSON" in captured.err


def test_status_rejects_bad_timezone(tmp_path, capsys):
    path = tmp_path / "state.json"
    rc = main(["status", "--state", str(path), "--tz", "Not/AZone"])
    assert rc == 1
    assert "tz must be a known IANA timezone name" in capsys.readouterr().err


def test_status_rejects_bad_today(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["status", "--today", "not-a-date"])
    assert excinfo.value.code == 2
    assert "YYYY-MM-DD" in capsys.readouterr().err


def test_parser_has_status_subcommand():
    parser = build_parser()
    args = parser.parse_args(["status"])
    assert args.command == "status"
    assert args.json_output is False
