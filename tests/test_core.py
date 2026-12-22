from __future__ import annotations

import json
import logging
import multiprocessing
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from llm_spend_governor import (
    Alert,
    ConfigError,
    SpendGovernor,
    SpendLimitExceeded,
    StateError,
    UnknownVendorError,
)
from llm_spend_governor.state import default_state_path

TODAY = date(2026, 1, 10)


def _record_many(state_path, vendor, count, amount, today_iso):
    governor = SpendGovernor(state_path)
    day = date.fromisoformat(today_iso)
    for _ in range(count):
        governor.record_spend(vendor, amount, today=day)


def make_governor(tmp_path):
    return SpendGovernor(tmp_path / "state.json")


def configured_governor(tmp_path, **overrides):
    governor = make_governor(tmp_path)
    options = {
        "remaining_balance": "100",
        "renewal_date": TODAY + timedelta(days=10),
        "today": TODAY,
    }
    options.update(overrides)
    governor.configure_vendor("openai", **options)
    return governor


def test_configure_and_daily_budget(tmp_path):
    governor = configured_governor(tmp_path)
    status = governor.status("openai", today=TODAY)
    assert status.vendor == "openai"
    assert status.days_to_renewal == 10
    assert status.daily_budget == Decimal("10")
    assert status.soft_limit_pct == Decimal("80")
    assert status.hard_limit_pct == Decimal("100")
    assert status.soft_limit_amount == Decimal("8")
    assert status.hard_limit_amount == Decimal("10")
    assert status.spent_today == Decimal("0")
    assert status.remaining_today == Decimal("10")
    assert status.percent_of_budget == Decimal("0")
    assert status.label == "ok"
    assert not status.soft_limit_reached
    assert not status.hard_limit_reached


def test_soft_limit_warns_once_and_hard_limit_stops_once(tmp_path):
    governor = configured_governor(tmp_path)
    alerts: list[Alert] = []
    governor.add_alert_hook(alerts.append)

    soft = governor.record_spend("openai", "8", today=TODAY)
    assert soft.status.label == "warn"
    assert soft.status.soft_limit_reached
    assert not soft.blocked
    assert [alert.kind for alert in soft.alerts] == ["soft"]
    assert soft.alerts[0].vendor == "openai"
    assert soft.alerts[0].limit_amount == Decimal("8")
    assert "soft daily spend limit" in soft.alerts[0].message

    again = governor.record_spend("openai", "1", today=TODAY)
    assert again.alerts == ()
    assert again.status.label == "warn"
    assert not again.blocked

    hard = governor.record_spend("openai", "1", today=TODAY)
    assert hard.status.label == "stop"
    assert hard.blocked
    assert [alert.kind for alert in hard.alerts] == ["hard"]
    assert hard.alerts[0].limit_amount == Decimal("10")
    assert "hard daily spend limit" in hard.alerts[0].message
    assert [alert.kind for alert in alerts] == ["soft", "hard"]

    after = governor.record_spend("openai", "0", today=TODAY)
    assert after.alerts == ()
    assert after.blocked

    with pytest.raises(SpendLimitExceeded) as excinfo:
        governor.assert_within_limit("openai", today=TODAY)
    assert excinfo.value.vendor == "openai"
    assert excinfo.value.status.spent_today == Decimal("10")


def test_one_spend_can_cross_both_limits(tmp_path):
    governor = configured_governor(tmp_path)
    alerts: list[Alert] = []
    governor.add_alert_hook(alerts.append)
    result = governor.record_spend("openai", "12", today=TODAY)
    assert result.blocked
    assert result.status.label == "stop"
    assert [alert.kind for alert in result.alerts] == ["soft", "hard"]
    assert [alert.kind for alert in alerts] == ["soft", "hard"]


def test_day_rollover_resets_spend_and_alert_flags(tmp_path):
    governor = configured_governor(tmp_path)
    alerts: list[Alert] = []
    governor.add_alert_hook(alerts.append)
    governor.record_spend("openai", "8", today=TODAY)
    tomorrow = TODAY + timedelta(days=1)

    # status on the new day is effective and does not rewrite the state file
    before = json.loads((tmp_path / "state.json").read_text())
    status = governor.status("openai", today=tomorrow)
    assert status.spent_today == Decimal("0")
    assert status.label == "ok"
    assert status.days_to_renewal == 9
    after = json.loads((tmp_path / "state.json").read_text())
    assert after == before

    governor.record_spend("openai", "1", today=tomorrow)
    status = governor.status("openai", today=tomorrow)
    assert status.spent_today == Decimal("1")
    assert status.label == "ok"
    assert alerts
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["vendors"]["openai"]["day"] == tomorrow.isoformat()
    assert state["vendors"]["openai"]["spent_today"] == "1"
    assert state["vendors"]["openai"]["soft_alerted"] is False


def test_configure_preserves_today_spend_and_resets_on_a_new_day(tmp_path):
    governor = configured_governor(tmp_path)
    governor.record_spend("openai", "4", today=TODAY)
    governor.configure_vendor(
        "openai",
        remaining_balance="200",
        renewal_date=TODAY + timedelta(days=5),
        today=TODAY,
    )
    status = governor.status("openai", today=TODAY)
    assert status.spent_today == Decimal("4")
    assert status.daily_budget == Decimal("40")

    governor.configure_vendor(
        "openai",
        remaining_balance="200",
        renewal_date=TODAY + timedelta(days=5),
        today=TODAY + timedelta(days=1),
    )
    status = governor.status("openai", today=TODAY + timedelta(days=1))
    assert status.spent_today == Decimal("0")
    assert status.days_to_renewal == 4


def test_status_all_is_sorted_and_independent(tmp_path):
    governor = make_governor(tmp_path)
    assert governor.status_all(today=TODAY) == []
    governor.configure_vendor(
        "openai", "100", TODAY + timedelta(days=10), today=TODAY
    )
    governor.configure_vendor(
        "anthropic", "30", TODAY + timedelta(days=3), today=TODAY
    )
    governor.record_spend("anthropic", "8", today=TODAY)
    statuses = governor.status_all(today=TODAY)
    assert [status.vendor for status in statuses] == ["anthropic", "openai"]
    assert statuses[0].daily_budget == Decimal("10")
    assert statuses[0].spent_today == Decimal("8")
    assert statuses[0].label == "warn"
    assert statuses[1].spent_today == Decimal("0")
    assert statuses[1].label == "ok"


def test_unknown_vendor_is_rejected(tmp_path):
    governor = configured_governor(tmp_path)
    with pytest.raises(UnknownVendorError):
        governor.status("missing", today=TODAY)
    with pytest.raises(UnknownVendorError):
        governor.record_spend("missing", "1", today=TODAY)
    with pytest.raises(UnknownVendorError):
        governor.assert_within_limit("missing", today=TODAY)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"vendor": ""}, "vendor"),
        ({"vendor": "   "}, "vendor"),
        ({"vendor": 123}, "vendor"),
        ({"remaining_balance": "-1"}, "negative"),
        ({"remaining_balance": "nan"}, "finite"),
        ({"remaining_balance": "inf"}, "finite"),
        ({"remaining_balance": True}, "number"),
        ({"renewal_date": "not-a-date"}, "ISO date"),
        ({"soft_limit_pct": "-1"}, "soft_limit_pct"),
        ({"soft_limit_pct": "101"}, "soft_limit_pct"),
        ({"hard_limit_pct": "-1"}, "hard_limit_pct"),
        ({"hard_limit_pct": "101"}, "hard_limit_pct"),
        ({"soft_limit_pct": "90", "hard_limit_pct": "80"}, "must not exceed"),
        ({"soft_limit_pct": "bad"}, "number"),
        ({"today": "not-a-date"}, "today"),
    ],
)
def test_configure_validation(tmp_path, kwargs, message):
    governor = make_governor(tmp_path)
    options = {
        "vendor": "openai",
        "remaining_balance": "100",
        "renewal_date": TODAY + timedelta(days=10),
        "today": TODAY,
    }
    options.update(kwargs)
    vendor = options.pop("vendor")
    with pytest.raises(ConfigError, match=message):
        governor.configure_vendor(vendor, **options)


@pytest.mark.parametrize("amount", ["-0.01", "nan", "inf", "bad", True])
def test_record_spend_rejects_invalid_amounts(tmp_path, amount):
    governor = configured_governor(tmp_path)
    with pytest.raises(ConfigError):
        governor.record_spend("openai", amount, today=TODAY)


def test_zero_balance_stops_immediately(tmp_path):
    governor = configured_governor(tmp_path, remaining_balance="0")
    status = governor.status("openai", today=TODAY)
    assert status.daily_budget == Decimal("0")
    assert status.soft_limit_reached
    assert status.hard_limit_reached
    assert status.label == "stop"
    with pytest.raises(SpendLimitExceeded):
        governor.assert_within_limit("openai", today=TODAY)


def test_renewal_today_or_past_uses_one_day_budget(tmp_path):
    governor = make_governor(tmp_path)
    governor.configure_vendor(
        "openai", "50", TODAY, today=TODAY
    )
    assert governor.status("openai", today=TODAY).days_to_renewal == 1
    assert governor.status("openai", today=TODAY).daily_budget == Decimal("50")
    governor.configure_vendor(
        "openai", "50", TODAY - timedelta(days=3), today=TODAY
    )
    assert governor.status("openai", today=TODAY).days_to_renewal == 1
    assert governor.status("openai", today=TODAY).daily_budget == Decimal("50")


def test_alert_hook_failure_does_not_lose_spend_or_other_hooks(tmp_path, caplog):
    governor = configured_governor(tmp_path)
    seen: list[Alert] = []
    called: list[str] = []

    def broken(alert):
        called.append("broken")
        raise RuntimeError("hook failed")

    def healthy(alert):
        called.append("healthy")
        seen.append(alert)

    governor.add_alert_hook(broken)
    governor.add_alert_hook(healthy)
    with caplog.at_level(logging.WARNING, logger="llm_spend_governor.core"):
        result = governor.record_spend("openai", "8", today=TODAY)
    assert result.status.soft_limit_reached
    assert called == ["broken", "healthy"]
    assert [alert.kind for alert in seen] == ["soft"]
    assert governor.status("openai", today=TODAY).spent_today == Decimal("8")
    assert "alert hook failed" in caplog.text


def test_add_alert_hook_requires_callable(tmp_path):
    governor = configured_governor(tmp_path)
    with pytest.raises(ConfigError):
        governor.add_alert_hook("not callable")


def test_state_file_exact_round_trip_and_as_dict(tmp_path):
    governor = configured_governor(tmp_path, soft_limit_pct="75", hard_limit_pct="90")
    governor.record_spend("openai", "1.25", today=TODAY)
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["version"] == 1
    record = state["vendors"]["openai"]
    assert record["remaining_balance"] == "100"
    assert record["renewal_date"] == (TODAY + timedelta(days=10)).isoformat()
    assert record["soft_limit_pct"] == "75"
    assert record["hard_limit_pct"] == "90"
    assert record["spent_today"] == "1.25"
    assert record["day"] == TODAY.isoformat()
    assert record["soft_alerted"] is False
    assert record["hard_alerted"] is False
    data = governor.status("openai", today=TODAY).as_dict()
    assert data["vendor"] == "openai"
    assert data["day"] == TODAY.isoformat()
    assert data["state"] == "ok"
    assert data["daily_budget"] == "10"
    assert data["spent_today"] == "1.25"
    assert data["soft_limit_amount"] == "7.5"
    assert data["hard_limit_amount"] == "9"


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        json.dumps({"version": 2, "vendors": {}}),
        json.dumps({"version": 1, "vendors": []}),
        json.dumps({"version": 1, "vendors": {"openai": []}}),
        json.dumps({"version": 1, "vendors": {"openai": {"remaining_balance": "1"}}}),
        json.dumps(
            {
                "version": 1,
                "vendors": {
                    "openai": {
                        "remaining_balance": "-1",
                        "renewal_date": TODAY.isoformat(),
                        "soft_limit_pct": "80",
                        "hard_limit_pct": "100",
                        "day": TODAY.isoformat(),
                        "spent_today": "0",
                        "soft_alerted": False,
                        "hard_alerted": False,
                    }
                },
            }
        ),
        json.dumps(
            {
                "version": 1,
                "vendors": {
                    "openai": {
                        "remaining_balance": "1",
                        "renewal_date": TODAY.isoformat(),
                        "soft_limit_pct": "90",
                        "hard_limit_pct": "80",
                        "day": TODAY.isoformat(),
                        "spent_today": "0",
                        "soft_alerted": False,
                        "hard_alerted": False,
                    }
                },
            }
        ),
        json.dumps(
            {
                "version": 1,
                "vendors": {
                    "openai": {
                        "remaining_balance": "1",
                        "renewal_date": TODAY.isoformat(),
                        "soft_limit_pct": "80",
                        "hard_limit_pct": "100",
                        "day": TODAY.isoformat(),
                        "spent_today": "-1",
                        "soft_alerted": False,
                        "hard_alerted": False,
                    }
                },
            }
        ),
        json.dumps(
            {
                "version": 1,
                "vendors": {
                    "openai": {
                        "remaining_balance": "1",
                        "renewal_date": TODAY.isoformat(),
                        "soft_limit_pct": "80",
                        "hard_limit_pct": "100",
                        "day": TODAY.isoformat(),
                        "spent_today": "0",
                        "soft_alerted": "no",
                        "hard_alerted": False,
                    }
                },
            }
        ),
    ],
)
def test_state_file_validation_errors(tmp_path, content):
    state_path = tmp_path / "state.json"
    state_path.write_text(content)
    governor = SpendGovernor(state_path)
    with pytest.raises(StateError):
        governor.status("openai", today=TODAY)
    with pytest.raises(StateError):
        governor.status_all(today=TODAY)


def test_state_path_that_is_a_directory_is_an_error(tmp_path):
    governor = SpendGovernor(tmp_path)
    with pytest.raises(StateError):
        governor.status_all(today=TODAY)


def test_failed_atomic_replace_leaves_the_old_state_intact(tmp_path, monkeypatch):
    governor = configured_governor(tmp_path)
    governor.record_spend("openai", "2", today=TODAY)
    state_path = tmp_path / "state.json"
    before = state_path.read_text()

    def fail_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr("llm_spend_governor.state.os.replace", fail_replace)
    with pytest.raises(StateError, match="cannot write state file"):
        governor.record_spend("openai", "3", today=TODAY)

    assert state_path.read_text() == before
    assert not [path for path in tmp_path.iterdir() if path.name.startswith(".state.json.")]
    monkeypatch.undo()
    assert governor.status("openai", today=TODAY).spent_today == Decimal("2")


def test_new_state_file_and_directory_are_private(tmp_path):
    state_path = tmp_path / "nested" / "state.json"
    governor = SpendGovernor(state_path)
    governor.configure_vendor(
        "openai", "10", TODAY + timedelta(days=2), today=TODAY
    )
    assert state_path.exists()
    assert (state_path.stat().st_mode & 0o777) == 0o600
    assert (state_path.parent.stat().st_mode & 0o777) == 0o700
    lock_path = state_path.with_name("state.json.lock")
    assert lock_path.exists()
    assert (lock_path.stat().st_mode & 0o777) == 0o600


def test_cross_process_record_spend_is_exact(tmp_path):
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("cross-process test needs fork start method")
    state_path = tmp_path / "state.json"
    governor = SpendGovernor(state_path)
    governor.configure_vendor(
        "vendor-a", "1000", TODAY + timedelta(days=1), today=TODAY
    )
    context = multiprocessing.get_context("fork")
    processes = [
        context.Process(
            target=_record_many,
            args=(str(state_path), "vendor-a", 25, "0.01", TODAY.isoformat()),
        )
        for _ in range(4)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=30)
    for process in processes:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        assert process.exitcode == 0
    status = governor.status("vendor-a", today=TODAY)
    assert status.spent_today == Decimal("1.00")


def test_timezone_controls_default_day(tmp_path, monkeypatch):
    from llm_spend_governor import core

    class FakeDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            assert tz is not None
            return cls(2026, 1, 11, 0, 30, tzinfo=tz)

    monkeypatch.setattr(core, "datetime", FakeDatetime)
    governor = SpendGovernor(tmp_path / "state.json", tz="UTC")
    assert str(governor.tz) == "UTC"
    governor.configure_vendor("vendor-a", "10", date(2026, 1, 12))
    status = governor.status("vendor-a")
    assert status.day == date(2026, 1, 11)


def test_timezone_accepts_tzinfo_and_rejects_bad_values(tmp_path):
    governor = SpendGovernor(tmp_path / "state.json", tz=timezone.utc)
    assert governor.tz is timezone.utc
    with pytest.raises(ConfigError, match="tz"):
        SpendGovernor(tmp_path / "other.json", tz="Not/AZone")
    with pytest.raises(ConfigError, match="tz"):
        SpendGovernor(tmp_path / "other.json", tz="  ")
    with pytest.raises(ConfigError, match="tz"):
        SpendGovernor(tmp_path / "other.json", tz=123)


def test_default_state_path_prefers_env(tmp_path, monkeypatch):
    target = tmp_path / "custom.json"
    monkeypatch.setenv("SPEND_GOVERNOR_STATE", str(target))
    assert default_state_path() == target

    monkeypatch.delenv("SPEND_GOVERNOR_STATE")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    assert default_state_path() == tmp_path / "xdg" / "llm-spend-governor" / "state.json"


def test_stale_day_write_cannot_reset_newer_state(tmp_path):
    governor = configured_governor(tmp_path)
    next_day = TODAY + timedelta(days=1)
    governor.record_spend("openai", "7", today=TODAY)
    governor.record_spend("openai", "1", today=next_day)

    with pytest.raises(ConfigError, match="before the recorded day"):
        governor.record_spend("openai", "2", today=TODAY)
    status = governor.status("openai", today=next_day)
    assert status.spent_today == Decimal("1")
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["vendors"]["openai"]["day"] == next_day.isoformat()
    assert state["vendors"]["openai"]["spent_today"] == "1"

    with pytest.raises(ConfigError, match="before the recorded day"):
        governor.configure_vendor(
            "openai", "500", next_day + timedelta(days=10), today=TODAY
        )
    assert governor.status("openai", today=next_day).spent_today == Decimal("1")
    assert governor.status("openai", today=TODAY).day == next_day


def test_record_spend_resolves_today_after_taking_the_lock(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from llm_spend_governor import core

    governor = configured_governor(tmp_path)
    next_day = TODAY + timedelta(days=1)
    governor.record_spend("openai", "7", today=TODAY)
    governor.record_spend("openai", "1", today=next_day)

    clock = {"day": TODAY}
    monkeypatch.setattr(
        core,
        "_resolve_today",
        lambda today, tz=None: clock["day"] if today is None else today,
    )
    original_locked = governor.store.locked

    @contextmanager
    def locked_after_rollover():
        clock["day"] = next_day
        with original_locked():
            yield

    monkeypatch.setattr(governor.store, "locked", locked_after_rollover)
    result = governor.record_spend("openai", "2")
    assert result.status.day == next_day
    assert result.status.spent_today == Decimal("3")
    assert governor.status("openai", today=next_day).spent_today == Decimal("3")
