from __future__ import annotations

import asyncio
import multiprocessing
from datetime import date, timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest

from llm_spend_governor import (
    ConfigError,
    SpendAccountingError,
    SpendGovernor,
    SpendLatchError,
    SpendLimitExceeded,
    StateError,
    UnknownVendorError,
)
from llm_spend_governor.litellm import (
    SpendGovernorLogger,
    extract_response_cost,
    resolve_vendor,
)

TODAY = date.today()


def _pre_call_result(state_path, model, queue):
    governor = SpendGovernor(state_path)
    callback = SpendGovernorLogger(governor, fail_closed=True)
    try:
        asyncio.run(
            callback.async_pre_call_hook(
                None, None, {"model": model}, "completion"
            )
        )
    except BaseException as exc:
        queue.put((type(exc).__name__, str(exc)))
    else:
        queue.put(("admitted", ""))


def test_resolve_vendor_from_model_provider_and_map():
    assert resolve_vendor({"model": "openai/gpt-4o-mini"}) == "openai"
    assert resolve_vendor({"model": "anthropic/claude-3-5-sonnet"}) == "anthropic"
    assert resolve_vendor({"model": "gpt-4o-mini"}) == "default"
    assert (
        resolve_vendor(
            {"model": "deployment-name", "custom_llm_provider": "OpenAI"}
        )
        == "openai"
    )
    assert (
        resolve_vendor(
            {"model": "deployment-name", "litellm_params": {"custom_llm_provider": "Anthropic"}}
        )
        == "anthropic"
    )
    assert resolve_vendor({"model": "gpt-4o-mini"}, {"gpt-4o-mini": "OpenAI"}) == "openai"
    routed = {
        "model": "venice-model",
        "custom_llm_provider": "openai",
        "litellm_params": {"metadata": {"model_group": "fast"}},
    }
    assert resolve_vendor(routed, {"fast": "venice"}) == "venice"
    logged = {
        "model": "venice-model",
        "custom_llm_provider": "openai",
        "standard_logging_object": {"model_group": "fast"},
    }
    assert resolve_vendor(logged, {"fast": "venice"}) == "venice"


def test_vendor_map_and_provider_override_order():
    data = {
        "model": "gpt-4o-mini",
        "custom_llm_provider": "openai",
    }
    assert resolve_vendor(data, {"gpt-4o-mini": "anthropic"}) == "anthropic"
    assert resolve_vendor(data) == "openai"
    prefixed = {
        "model": "openai/gpt-4o-mini",
        "custom_llm_provider": "anthropic",
    }
    assert resolve_vendor(prefixed) == "anthropic"
    params_provider = {
        "model": "openai/gpt-4o-mini",
        "litellm_params": {"custom_llm_provider": "anthropic"},
    }
    assert resolve_vendor(params_provider) == "anthropic"


def test_extract_response_cost_prefers_and_falls_back():
    assert extract_response_cost({"response_cost": "0.25"}, None) == Decimal("0.25")
    assert (
        extract_response_cost({"litellm_params": {"response_cost": "0.3"}}, None)
        == Decimal("0.3")
    )
    hidden = SimpleNamespace(_hidden_params={"response_cost": "0.4"})
    assert extract_response_cost({}, hidden) == Decimal("0.4")
    attributed = SimpleNamespace(response_cost="0.5")
    assert extract_response_cost({}, attributed) == Decimal("0.5")
    usage_object = SimpleNamespace(usage=SimpleNamespace(total_cost="0.6"))
    assert extract_response_cost({}, usage_object) == Decimal("0.6")
    usage_mapping = SimpleNamespace(usage={"total_cost": "0.7"})
    assert extract_response_cost({}, usage_mapping) == Decimal("0.7")
    assert extract_response_cost({}, None) == Decimal("0")
    assert extract_response_cost({"response_cost": None}, None) == Decimal("0")
    assert extract_response_cost({"response_cost": "bad"}, None) == Decimal("0")
    assert extract_response_cost({"response_cost": "-1"}, None) == Decimal("0")
    fallback = SimpleNamespace(_hidden_params={"response_cost": "0.2"})
    assert extract_response_cost({"response_cost": "-1"}, fallback) == Decimal("0.2")


def test_pre_call_hook_blocks_only_configured_hard_limit(tmp_path):
    governor = SpendGovernor(tmp_path / "state.json")
    governor.configure_vendor(
        "openai", "10", TODAY + timedelta(days=1), today=TODAY
    )
    callback = SpendGovernorLogger(governor)
    data = {"model": "openai/gpt-4o-mini"}
    assert asyncio.run(callback.async_pre_call_hook(None, None, data, "completion")) is data

    unknown = {"model": "unknown/no-such-model"}
    assert asyncio.run(callback.async_pre_call_hook(None, None, unknown, "completion")) is unknown

    governor.record_spend("openai", "10", today=TODAY)
    with pytest.raises(SpendLimitExceeded) as excinfo:
        asyncio.run(callback.async_pre_call_hook(None, None, data, "completion"))
    assert excinfo.value.vendor == "openai"
    assert excinfo.value.status.label == "stop"


def test_async_success_hook_records_spend_warns_and_alerts_at_hard(tmp_path):
    governor = SpendGovernor(tmp_path / "state.json")
    alerts = []
    governor.add_alert_hook(alerts.append)
    governor.configure_vendor(
        "openai",
        "10",
        TODAY + timedelta(days=1),
        soft_limit_pct=50,
        hard_limit_pct=100,
        today=TODAY,
    )
    callback = SpendGovernorLogger(governor)
    kwargs = {"model": "openai/gpt-4o-mini", "response_cost": "5"}
    asyncio.run(callback.async_log_success_event(kwargs, None, None, None))
    assert governor.status("openai", today=TODAY).spent_today == Decimal("5")
    assert [alert.kind for alert in alerts] == ["soft"]

    kwargs = {"model": "openai/gpt-4o-mini", "response_cost": "5"}
    assert asyncio.run(callback.async_log_success_event(kwargs, None, None, None)) is None
    assert governor.status("openai", today=TODAY).spent_today == Decimal("10")
    assert [alert.kind for alert in alerts] == ["soft", "hard"]
    with pytest.raises(SpendLimitExceeded) as excinfo:
        asyncio.run(
            callback.async_pre_call_hook(
                None, None, {"model": "openai/gpt-4o-mini"}, "completion"
            )
        )
    assert excinfo.value.vendor == "openai"


def test_sync_success_hook_records_hidden_cost_and_alerts(tmp_path):
    governor = SpendGovernor(tmp_path / "state.json")
    governor.configure_vendor(
        "anthropic", "10", TODAY + timedelta(days=1), today=TODAY
    )
    callback = SpendGovernorLogger(governor, vendor_map={"my-model": "anthropic"})
    response = SimpleNamespace(_hidden_params={"response_cost": "4"})
    callback.log_success_event({"model": "my-model"}, response, None, None)
    assert governor.status("anthropic", today=TODAY).spent_today == Decimal("4")

    response = SimpleNamespace(_hidden_params={"response_cost": "6"})
    assert callback.log_success_event({"model": "my-model"}, response, None, None) is None
    assert governor.status("anthropic", today=TODAY).spent_today == Decimal("10")
    with pytest.raises(SpendLimitExceeded):
        asyncio.run(
            callback.async_pre_call_hook(
                None, None, {"model": "my-model"}, "completion"
            )
        )


def test_unknown_vendor_is_skipped_by_success_and_pre_call(tmp_path):
    governor = SpendGovernor(tmp_path / "state.json")
    callback = SpendGovernorLogger(governor)
    data = {"model": "openai/gpt-4o-mini"}
    assert asyncio.run(callback.async_pre_call_hook(None, None, data, "completion")) is data
    asyncio.run(
        callback.async_log_success_event(
            {"model": "openai/gpt-4o-mini", "response_cost": "5"}, None, None, None
        )
    )
    assert governor.status_all(today=TODAY) == []


def test_pre_call_fail_closed_blocks_unknown_vendor(tmp_path):
    governor = SpendGovernor(tmp_path / "state.json")
    callback = SpendGovernorLogger(governor, fail_closed=True)
    data = {"model": "openai/gpt-4o-mini"}
    with pytest.raises(UnknownVendorError):
        asyncio.run(callback.async_pre_call_hook(None, None, data, "completion"))
    with pytest.raises(ConfigError):
        SpendGovernorLogger(governor, fail_closed="yes")


def test_default_callback_uses_env_state_path(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    monkeypatch.setenv("SPEND_GOVERNOR_STATE", str(path))
    governor = SpendGovernor(path)
    governor.configure_vendor(
        "openai", "10", TODAY + timedelta(days=1), today=TODAY
    )
    callback = SpendGovernorLogger()
    assert callback.governor.state_path == path
    assert callback.governor.status("openai", today=TODAY).daily_budget == Decimal("10")


def test_pre_call_hook_passes_non_mapping_data_through(tmp_path):
    governor = SpendGovernor(tmp_path / "state.json")
    callback = SpendGovernorLogger(governor)
    sentinel = object()
    assert asyncio.run(callback.async_pre_call_hook(None, None, sentinel, "completion")) is sentinel


def test_public_alias_vendor_map_is_consistent_across_pre_call_and_success(tmp_path):
    governor = SpendGovernor(tmp_path / "state.json")
    governor.configure_vendor(
        "openai", "10", TODAY + timedelta(days=1), today=TODAY
    )
    callback = SpendGovernorLogger(governor, vendor_map={"gpt-4o-mini": "openai"})

    first = {"model": "gpt-4o-mini", "response_cost": "5"}
    callback.log_success_event(first, None, None, None)
    assert governor.status("openai", today=TODAY).spent_today == Decimal("5")
    asyncio.run(callback.async_pre_call_hook(None, None, first, "completion"))

    resolved = {"model": "openai/gpt-4o-mini", "response_cost": "5"}
    asyncio.run(callback.async_log_success_event(resolved, None, None, None))
    assert governor.status("openai", today=TODAY).spent_today == Decimal("10")

    with pytest.raises(SpendLimitExceeded) as excinfo:
        asyncio.run(
            callback.async_pre_call_hook(
                None, None, {"model": "gpt-4o-mini"}, "completion"
            )
        )
    assert excinfo.value.vendor == "openai"
    with pytest.raises(SpendLimitExceeded) as excinfo:
        asyncio.run(
            callback.async_pre_call_hook(
                None, None, {"model": "openai/gpt-4o-mini"}, "completion"
            )
        )
    assert excinfo.value.vendor == "openai"


def test_unmapped_public_alias_requires_vendor_map(tmp_path):
    governor = SpendGovernor(tmp_path / "state.json")
    governor.configure_vendor(
        "openai", "10", TODAY + timedelta(days=1), today=TODAY
    )
    callback = SpendGovernorLogger(governor)
    data = {"model": "gpt-4o-mini"}
    with pytest.raises(ConfigError, match="vendor_map"):
        asyncio.run(callback.async_pre_call_hook(None, None, data, "completion"))
    with pytest.raises(ConfigError, match="vendor_map"):
        callback.log_success_event({**data, "response_cost": "1"}, None, None, None)
    assert governor.status_all(today=TODAY)[0].spent_today == Decimal("0")


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"response_cost": None},
        {"response_cost": "bad"},
        {"response_cost": "nan"},
        {"response_cost": "inf"},
        {"response_cost": "-1"},
        {"response_cost": True},
    ],
)
def test_fail_closed_missing_or_invalid_cost_is_explicit_accounting_failure(
    tmp_path, extra
):
    governor = SpendGovernor(tmp_path / "state.json")
    governor.configure_vendor(
        "openai", "10", TODAY + timedelta(days=1), today=TODAY
    )
    callback = SpendGovernorLogger(governor, fail_closed=True)
    event = {"model": "openai/gpt-4o-mini", **extra}
    with pytest.raises(SpendAccountingError):
        callback.log_success_event(event, None, None, None)
    assert governor.status("openai", today=TODAY).spent_today == Decimal("0")
    with pytest.raises(SpendAccountingError):
        asyncio.run(
            callback.async_pre_call_hook(
                None, None, {"model": "openai/gpt-4o-mini"}, "completion"
            )
        )


def test_fail_closed_zero_cost_is_valid_spend(tmp_path):
    governor = SpendGovernor(tmp_path / "state.json")
    governor.configure_vendor(
        "openai", "10", TODAY + timedelta(days=1), today=TODAY
    )
    callback = SpendGovernorLogger(governor, fail_closed=True)
    callback.log_success_event(
        {"model": "openai/gpt-4o-mini", "response_cost": "0"}, None, None, None
    )
    assert governor.status("openai", today=TODAY).spent_today == Decimal("0")
    asyncio.run(
        callback.async_pre_call_hook(
            None, None, {"model": "openai/gpt-4o-mini"}, "completion"
        )
    )


def test_fail_closed_unknown_vendor_and_malformed_data_raise(tmp_path):
    governor = SpendGovernor(tmp_path / "state.json")
    callback = SpendGovernorLogger(governor, fail_closed=True)
    with pytest.raises(UnknownVendorError):
        callback.log_success_event(
            {"model": "openai/gpt-4o-mini", "response_cost": "1"}, None, None, None
        )
    with pytest.raises(SpendAccountingError):
        asyncio.run(
            callback.async_pre_call_hook(
                None, None, {"model": "openai/gpt-4o-mini"}, "completion"
            )
        )
    with pytest.raises(ConfigError):
        asyncio.run(
            callback.async_pre_call_hook(None, None, object(), "completion")
        )


def test_proxy_config_loader_registers_module_level_logger_instance(tmp_path):
    pytest.importorskip("litellm")
    from litellm.proxy.proxy_server import ProxyConfig
    from llm_spend_governor.litellm import proxy_handler_instance

    assert isinstance(proxy_handler_instance, SpendGovernorLogger)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """model_list:
  - model_name: gpt-4o-mini
    litellm_params:
      model: openai/gpt-4o-mini
litellm_settings:
  callbacks:
    - llm_spend_governor.litellm.proxy_handler_instance
""",
        encoding="utf-8",
    )
    import litellm

    previous = litellm.callbacks
    litellm.callbacks = []
    try:
        asyncio.run(ProxyConfig().load_config(None, str(config_path)))
        assert any(callback is proxy_handler_instance for callback in litellm.callbacks)
    finally:
        litellm.callbacks = previous


@pytest.mark.parametrize("mode", ["save", "load", "lock"])
def test_fail_closed_state_exception_latches_shared_state(tmp_path, monkeypatch, mode):
    path = tmp_path / "state.json"
    governor = SpendGovernor(path)
    governor.configure_vendor(
        "openai", "10", TODAY + timedelta(days=1), today=TODAY
    )
    callback = SpendGovernorLogger(governor, fail_closed=True)
    other = SpendGovernorLogger(SpendGovernor(path), fail_closed=True)

    if mode == "lock":
        original_locked = governor.store.locked
        calls = {"count": 0}

        def fail_once(*args, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                raise StateError("transient lock failure")
            return original_locked(*args, **kwargs)

        monkeypatch.setattr(governor.store, "locked", fail_once)
    else:

        def fail(*args, **kwargs):
            raise StateError(f"transient {mode} failure")

        monkeypatch.setattr(governor.store, mode, fail)
    with pytest.raises(StateError, match=f"transient {mode} failure") as excinfo:
        callback.log_success_event(
            {"model": "openai/gpt-4o-mini", "response_cost": "5"},
            None,
            None,
            None,
        )
    monkeypatch.undo()

    assert governor.status("openai", today=TODAY).spent_today == Decimal("0")
    failure = governor.accounting_failure()
    assert failure is not None
    assert failure["id"]
    assert failure["type"] == "StateError"
    assert failure["message"] == f"transient {mode} failure"
    marker = tmp_path / "state.json.accounting_failure"
    assert (marker.stat().st_mode & 0o777) == 0o600

    with pytest.raises(SpendAccountingError) as blocked:
        asyncio.run(
            callback.async_pre_call_hook(
                None, None, {"model": "openai/gpt-4o-mini"}, "completion"
            )
        )
    assert blocked.value.__cause__ is excinfo.value

    with pytest.raises(SpendAccountingError):
        asyncio.run(
            other.async_pre_call_hook(
                None, None, {"model": "openai/gpt-4o-mini"}, "completion"
            )
        )

    assert other.clear_accounting_failure(failure["id"]) is True
    assert governor.accounting_failure() is None
    assert not marker.exists()
    assert governor.clear_accounting_failure(failure["id"]) is False
    for instance in (callback, other):
        admitted = asyncio.run(
            instance.async_pre_call_hook(
                None, None, {"model": "openai/gpt-4o-mini"}, "completion"
            )
        )
        assert admitted == {"model": "openai/gpt-4o-mini"}


def test_fail_closed_shared_latch_is_seen_by_second_process(tmp_path):
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("cross-process test needs fork start method")
    path = tmp_path / "state.json"
    governor = SpendGovernor(path)
    governor.configure_vendor(
        "openai", "10", TODAY + timedelta(days=1), today=TODAY
    )
    callback = SpendGovernorLogger(governor, fail_closed=True)
    with pytest.raises(SpendAccountingError):
        callback.log_success_event(
            {"model": "openai/gpt-4o-mini", "response_cost": "bad"},
            None,
            None,
            None,
        )
    failure = governor.accounting_failure()
    assert failure is not None

    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    process = context.Process(
        target=_pre_call_result,
        args=(str(path), "openai/gpt-4o-mini", queue),
    )
    process.start()
    process.join(timeout=30)
    if process.is_alive():
        process.terminate()
        process.join(timeout=5)
    assert process.exitcode == 0
    kind, message = queue.get(timeout=5)
    assert kind == "SpendAccountingError"
    assert "previous accounting failure" in message

    assert governor.clear_accounting_failure(failure["id"]) is True
    process = context.Process(
        target=_pre_call_result,
        args=(str(path), "openai/gpt-4o-mini", queue),
    )
    process.start()
    process.join(timeout=30)
    if process.is_alive():
        process.terminate()
        process.join(timeout=5)
    assert process.exitcode == 0
    assert queue.get(timeout=5) == ("admitted", "")


def test_fail_closed_marker_persistence_failure_blocks_local_worker(
    tmp_path, monkeypatch
):
    path = tmp_path / "state.json"
    governor = SpendGovernor(path)
    governor.configure_vendor(
        "openai", "10", TODAY + timedelta(days=1), today=TODAY
    )
    callback = SpendGovernorLogger(governor, fail_closed=True)
    other = SpendGovernorLogger(SpendGovernor(path), fail_closed=True)

    def fail(error, *, failure_id=None):
        raise StateError("marker unwritable")

    monkeypatch.setattr(governor, "record_accounting_failure", fail)
    with pytest.raises(SpendLatchError) as excinfo:
        callback.log_success_event(
            {"model": "openai/gpt-4o-mini", "response_cost": "bad"},
            None,
            None,
            None,
        )
    incident_id = excinfo.value.incident_id
    assert incident_id
    assert callback.local_accounting_failure_id == incident_id
    assert isinstance(excinfo.value.__cause__, StateError)
    assert "marker unwritable" in str(excinfo.value.__cause__)
    assert not (tmp_path / "state.json.accounting_failure").exists()

    with pytest.raises(SpendLatchError) as pending:
        asyncio.run(
            callback.async_pre_call_hook(
                None, None, {"model": "openai/gpt-4o-mini"}, "completion"
            )
        )
    assert pending.value.incident_id == incident_id

    monkeypatch.undo()
    assert governor.status("openai", today=TODAY).spent_today == Decimal("0")
    assert governor.accounting_failure() is None
    with pytest.raises(SpendLatchError) as retried:
        asyncio.run(
            callback.async_pre_call_hook(
                None, None, {"model": "openai/gpt-4o-mini"}, "completion"
            )
        )
    assert retried.value.incident_id == incident_id
    persisted = governor.accounting_failure()
    assert persisted is not None
    assert persisted["id"] == incident_id
    assert callback.local_accounting_failure_id == incident_id
    with pytest.raises(SpendAccountingError):
        asyncio.run(
            other.async_pre_call_hook(
                None, None, {"model": "openai/gpt-4o-mini"}, "completion"
            )
        )
    with pytest.raises(SpendLatchError):
        asyncio.run(
            callback.async_pre_call_hook(
                None, None, {"model": "openai/gpt-4o-mini"}, "completion"
            )
        )
    assert callback.clear_accounting_failure(incident_id) is True
    assert callback.local_accounting_failure_id is None
    assert governor.accounting_failure() is None
    assert asyncio.run(
        callback.async_pre_call_hook(
            None, None, {"model": "openai/gpt-4o-mini"}, "completion"
        )
    ) == {"model": "openai/gpt-4o-mini"}


@pytest.mark.parametrize("target", ["replace", "mkstemp"])
def test_fail_closed_unusable_latch_storage_blocks_every_worker(
    tmp_path, monkeypatch, target
):
    from llm_spend_governor import state as state_module

    path = tmp_path / "state.json"
    governor = SpendGovernor(path)
    governor.configure_vendor(
        "openai", "10", TODAY + timedelta(days=1), today=TODAY
    )
    first = SpendGovernorLogger(governor, fail_closed=True)
    second = SpendGovernorLogger(SpendGovernor(path), fail_closed=True)

    def fail(*args, **kwargs):
        raise OSError(f"marker {target} failed")

    if target == "replace":
        monkeypatch.setattr(state_module.os, "replace", fail)
    else:
        monkeypatch.setattr(state_module.tempfile, "mkstemp", fail)
    with pytest.raises(SpendLatchError) as first_exc:
        first.log_success_event(
            {"model": "openai/gpt-4o-mini", "response_cost": "bad"},
            None,
            None,
            None,
        )
    first_id = first_exc.value.incident_id
    assert first_id
    assert governor.status("openai", today=TODAY).spent_today == Decimal("0")
    assert not (tmp_path / "state.json.accounting_failure").exists()

    with pytest.raises(SpendLatchError) as first_pending:
        asyncio.run(
            first.async_pre_call_hook(
                None, None, {"model": "openai/gpt-4o-mini"}, "completion"
            )
        )
    assert first_pending.value.incident_id == first_id
    with pytest.raises(SpendLatchError) as second_pending:
        asyncio.run(
            second.async_pre_call_hook(
                None, None, {"model": "openai/gpt-4o-mini"}, "completion"
            )
        )
    second_id = second_pending.value.incident_id
    assert second_id and second_id != first_id
    monkeypatch.undo()
    assert second.local_accounting_failure_id == second_id
    assert first.local_accounting_failure_id == first_id
    assert second.clear_accounting_failure("wrong-id") is False
    assert second.local_accounting_failure_id == second_id
    assert second.clear_accounting_failure(second_id) is True
    assert first.clear_accounting_failure(first_id) is True
    for instance in (first, second):
        assert asyncio.run(
            instance.async_pre_call_hook(
                None, None, {"model": "openai/gpt-4o-mini"}, "completion"
            )
        ) == {"model": "openai/gpt-4o-mini"}


def test_fail_closed_unusable_latch_storage_blocks_second_process(
    tmp_path, monkeypatch
):
    from llm_spend_governor import state as state_module

    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("cross-process test needs fork start method")
    path = tmp_path / "state.json"
    governor = SpendGovernor(path)
    governor.configure_vendor(
        "openai", "10", TODAY + timedelta(days=1), today=TODAY
    )
    callback = SpendGovernorLogger(governor, fail_closed=True)

    def fail(*args, **kwargs):
        raise OSError("marker replace failed")

    monkeypatch.setattr(state_module.os, "replace", fail)
    with pytest.raises(SpendLatchError):
        callback.log_success_event(
            {"model": "openai/gpt-4o-mini", "response_cost": "bad"},
            None,
            None,
            None,
        )
    assert governor.status("openai", today=TODAY).spent_today == Decimal("0")

    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    process = context.Process(
        target=_pre_call_result,
        args=(str(path), "openai/gpt-4o-mini", queue),
    )
    process.start()
    process.join(timeout=30)
    if process.is_alive():
        process.terminate()
        process.join(timeout=5)
    assert process.exitcode == 0
    kind, message = queue.get(timeout=5)
    assert kind == "SpendLatchError"
    assert "latch" in message


def test_old_clear_cannot_remove_newer_failure(tmp_path):
    path = tmp_path / "state.json"
    governor = SpendGovernor(path)
    governor.configure_vendor(
        "openai", "10", TODAY + timedelta(days=1), today=TODAY
    )
    callback = SpendGovernorLogger(governor, fail_closed=True)
    with pytest.raises(SpendAccountingError):
        callback.log_success_event(
            {"model": "openai/gpt-4o-mini", "response_cost": "bad"},
            None,
            None,
            None,
        )
    old = governor.accounting_failure()
    assert old is not None
    old_id = old["id"]

    operator = SpendGovernor(path)
    worker = SpendGovernor(path)
    newer = worker.record_accounting_failure(RuntimeError("NEW incident"))
    assert newer["id"] != old_id
    assert operator.accounting_failure() == newer

    assert operator.clear_accounting_failure(old_id) is False
    assert callback.clear_accounting_failure(old_id) is False
    assert governor.accounting_failure() == newer
    with pytest.raises(SpendAccountingError, match="NEW incident"):
        asyncio.run(
            callback.async_pre_call_hook(
                None, None, {"model": "openai/gpt-4o-mini"}, "completion"
            )
        )

    assert operator.clear_accounting_failure(newer["id"]) is True
    assert governor.accounting_failure() is None
    assert asyncio.run(
        callback.async_pre_call_hook(
            None, None, {"model": "openai/gpt-4o-mini"}, "completion"
        )
    ) == {"model": "openai/gpt-4o-mini"}


def test_clear_requires_incident_id(tmp_path):
    path = tmp_path / "state.json"
    governor = SpendGovernor(path)
    governor.configure_vendor(
        "openai", "10", TODAY + timedelta(days=1), today=TODAY
    )
    callback = SpendGovernorLogger(governor, fail_closed=True)
    with pytest.raises(SpendAccountingError):
        callback.log_success_event(
            {"model": "openai/gpt-4o-mini", "response_cost": "bad"},
            None,
            None,
            None,
        )
    failure = governor.accounting_failure()
    assert failure is not None
    with pytest.raises(TypeError):
        governor.clear_accounting_failure()
    with pytest.raises(TypeError):
        callback.clear_accounting_failure()
    with pytest.raises(ConfigError):
        governor.clear_accounting_failure(None)
    with pytest.raises(ConfigError):
        callback.clear_accounting_failure("")
    assert governor.accounting_failure() == failure
    with pytest.raises(SpendAccountingError):
        asyncio.run(
            callback.async_pre_call_hook(
                None, None, {"model": "openai/gpt-4o-mini"}, "completion"
            )
        )


def test_wrong_id_clear_changes_nothing_shared_or_local(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    governor = SpendGovernor(path)
    governor.configure_vendor(
        "openai", "10", TODAY + timedelta(days=1), today=TODAY
    )
    callback = SpendGovernorLogger(governor, fail_closed=True)

    def fail(error, *, failure_id=None):
        raise StateError("marker unwritable")

    monkeypatch.setattr(governor, "record_accounting_failure", fail)
    with pytest.raises(SpendLatchError) as excinfo:
        callback.log_success_event(
            {"model": "openai/gpt-4o-mini", "response_cost": "bad"},
            None,
            None,
            None,
        )
    incident_id = excinfo.value.incident_id
    assert incident_id
    monkeypatch.undo()

    assert callback.clear_accounting_failure("wrong-id") is False
    assert callback.local_accounting_failure_id == incident_id
    assert governor.accounting_failure() is None
    with pytest.raises(SpendAccountingError):
        asyncio.run(
            callback.async_pre_call_hook(
                None, None, {"model": "openai/gpt-4o-mini"}, "completion"
            )
        )
    persisted = governor.accounting_failure()
    assert persisted is not None
    assert persisted["id"] == incident_id

    assert callback.clear_accounting_failure("another-wrong-id") is False
    assert callback.local_accounting_failure_id == incident_id
    assert governor.accounting_failure() == persisted
    with pytest.raises(SpendLatchError):
        asyncio.run(
            callback.async_pre_call_hook(
                None, None, {"model": "openai/gpt-4o-mini"}, "completion"
            )
        )


def test_fail_closed_retries_pending_marker_write_immediately(
    tmp_path, monkeypatch
):
    path = tmp_path / "state.json"
    governor = SpendGovernor(path)
    governor.configure_vendor(
        "openai", "10", TODAY + timedelta(days=1), today=TODAY
    )
    callback = SpendGovernorLogger(governor, fail_closed=True)
    other = SpendGovernorLogger(SpendGovernor(path), fail_closed=True)
    original = governor.record_accounting_failure
    calls = {"count": 0}

    def flaky(error, *, failure_id=None):
        calls["count"] += 1
        if calls["count"] == 1:
            raise StateError("transient marker failure")
        return original(error, failure_id=failure_id)

    slept: list[float] = []
    monkeypatch.setattr(governor, "record_accounting_failure", flaky)
    monkeypatch.setattr("llm_spend_governor.litellm.time.sleep", slept.append)
    with pytest.raises(SpendLatchError) as excinfo:
        callback.log_success_event(
            {"model": "openai/gpt-4o-mini", "response_cost": "bad"},
            None,
            None,
            None,
        )
    incident_id = excinfo.value.incident_id
    assert incident_id
    assert calls["count"] >= 2
    assert slept and slept[0] > 0
    persisted = governor.accounting_failure()
    assert persisted is not None
    assert persisted["id"] == incident_id
    assert callback.local_accounting_failure_id == incident_id

    with pytest.raises(SpendAccountingError):
        asyncio.run(
            other.async_pre_call_hook(
                None, None, {"model": "openai/gpt-4o-mini"}, "completion"
            )
        )
    with pytest.raises(SpendLatchError):
        asyncio.run(
            callback.async_pre_call_hook(
                None, None, {"model": "openai/gpt-4o-mini"}, "completion"
            )
        )
    assert callback.clear_accounting_failure(incident_id) is True
    assert asyncio.run(
        callback.async_pre_call_hook(
            None, None, {"model": "openai/gpt-4o-mini"}, "completion"
        )
    ) == {"model": "openai/gpt-4o-mini"}


def test_router_model_group_alias_accounts_to_mapped_vendor(tmp_path):
    pytest.importorskip("litellm")
    import litellm
    from litellm import Router

    path = tmp_path / "state.json"
    governor = SpendGovernor(path)
    governor.configure_vendor(
        "openai", "100", TODAY + timedelta(days=1), today=TODAY
    )
    governor.configure_vendor(
        "venice", "10", TODAY + timedelta(days=1), today=TODAY
    )
    callback = SpendGovernorLogger(
        governor, vendor_map={"fast": "venice"}, fail_closed=True
    )
    previous = litellm.callbacks
    litellm.callbacks = [callback]
    try:
        router = Router(
            model_list=[
                {
                    "model_name": "fast",
                    "litellm_params": {
                        "model": "openai/venice-model",
                        "api_key": "fake",
                        "mock_response": "hi",
                        "input_cost_per_token": 1.5,
                        "output_cost_per_token": 0.0,
                    },
                }
            ],
            disable_cooldowns=True,
        )

        async def exercise() -> None:
            await router.acompletion(
                model="fast", messages=[{"role": "user", "content": "hi"}]
            )
            for _ in range(100):
                if (
                    governor.status("venice", today=TODAY).spent_today
                    != Decimal("0")
                ):
                    break
                await asyncio.sleep(0.01)

        asyncio.run(exercise())
    finally:
        litellm.callbacks = previous

    assert governor.status("venice", today=TODAY).spent_today == Decimal("15.0")
    assert governor.status("openai", today=TODAY).spent_today == Decimal("0")
    with pytest.raises(SpendLimitExceeded) as excinfo:
        asyncio.run(
            callback.async_pre_call_hook(
                None, None, {"model": "fast"}, "completion"
            )
        )
    assert excinfo.value.vendor == "venice"


def test_fail_closed_unmapped_model_group_latches(tmp_path):
    path = tmp_path / "state.json"
    governor = SpendGovernor(path)
    governor.configure_vendor(
        "openai", "100", TODAY + timedelta(days=1), today=TODAY
    )
    governor.configure_vendor(
        "venice", "10", TODAY + timedelta(days=1), today=TODAY
    )
    callback = SpendGovernorLogger(
        governor, vendor_map={"fast": "venice"}, fail_closed=True
    )
    routed = {
        "model": "venice-model",
        "custom_llm_provider": "openai",
        "response_cost": "15",
        "litellm_params": {"metadata": {"model_group": "unmapped"}},
    }
    with pytest.raises(ConfigError, match="model group"):
        callback.log_success_event(routed, None, None, None)
    assert governor.status("openai", today=TODAY).spent_today == Decimal("0")
    assert governor.status("venice", today=TODAY).spent_today == Decimal("0")
    failure = governor.accounting_failure()
    assert failure is not None
    assert failure["type"] == "ConfigError"
    assert "unmapped" in failure["message"]
    with pytest.raises(SpendAccountingError, match="previous accounting failure"):
        asyncio.run(
            callback.async_pre_call_hook(
                None, None, {"model": "fast"}, "completion"
            )
        )
