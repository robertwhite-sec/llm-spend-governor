"""LiteLLM CustomLogger integration for llm-spend-governor.

The callback follows LiteLLM's public ``CustomLogger`` hooks:

* ``async_pre_call_hook`` is a **proxy-only** hook. It refuses the next request
  when the vendor is already at its hard limit. LiteLLM's SDK does not call it;
  SDK users call :meth:`SpendGovernor.assert_within_limit` before each request.
* ``async_log_success_event`` / ``log_success_event`` record the response cost
  and emit alerts, including the hard-limit alert. They never block the finished
  call; under ``fail_closed=True`` they may raise an accounting error and
  LiteLLM logs it. The next proxy pre-call is what blocks.

LiteLLM supplies the response cost in ``kwargs["response_cost"]`` (with a few common
fallbacks handled here). The package itself does not depend on LiteLLM unless the
``litellm`` extra is installed; without it this module still imports and can be
tested with ordinary fakes.

Public model names in a LiteLLM proxy are bare aliases known before routing, while
success payloads may carry the resolved provider. Map every public proxy model name
to a vendor with ``vendor_map`` (for example ``{"gpt-4o-mini": "openai"}``) so the
pre-call and success hooks resolve the same vendor identity. The module-level
``proxy_handler_instance`` reads ``SPEND_GOVERNOR_VENDOR_MAP`` (JSON object) and
``SPEND_GOVERNOR_FAIL_CLOSED`` (boolean string) at import time.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping

from .core import (
    ConfigError,
    SpendAccountingError,
    SpendGovernor,
    SpendLatchError,
    SpendLimitExceeded,
    SpendResult,
    UnknownVendorError,
)

try:  # pragma: no cover - exercised when the optional dependency is installed
    from litellm.integrations.custom_logger import CustomLogger as _CustomLogger
except ImportError:  # pragma: no cover - exercised in the default test environment

    class _CustomLogger:  # type: ignore[no-redef]
        """Minimal stand-in so the integration imports without the optional extra."""

LOGGER = logging.getLogger(__name__)

_LATCH_RETRY_DELAYS = (0.01, 0.02, 0.04)


def _field(obj: Any, name: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _finite_non_negative(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        amount = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    if not amount.is_finite() or amount < 0:
        return None
    return amount


def _normalise_vendor_map(vendor_map: Mapping[str, str] | None) -> dict[str, str]:
    if vendor_map is None:
        return {}
    if not isinstance(vendor_map, Mapping):
        raise ConfigError("vendor_map must be a mapping of model names to vendors")
    result: dict[str, str] = {}
    for model, vendor in vendor_map.items():
        if not isinstance(model, str) or not model.strip():
            raise ConfigError("vendor_map model names must be non-empty strings")
        if not isinstance(vendor, str) or not vendor.strip():
            raise ConfigError("vendor_map vendors must be non-empty strings")
        result[model.strip()] = vendor.strip().lower()
    return result


def _env_vendor_map() -> dict[str, str]:
    raw = os.environ.get("SPEND_GOVERNOR_VENDOR_MAP")
    if raw is None or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigError("SPEND_GOVERNOR_VENDOR_MAP must be valid JSON") from exc
    if not isinstance(parsed, Mapping):
        raise ConfigError("SPEND_GOVERNOR_VENDOR_MAP must be a JSON object")
    return _normalise_vendor_map(parsed)


def _env_fail_closed() -> bool:
    raw = os.environ.get("SPEND_GOVERNOR_FAIL_CLOSED")
    if raw is None or not raw.strip():
        return False
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ConfigError("SPEND_GOVERNOR_FAIL_CLOSED must be a boolean")


def _explicit_provider(data: Mapping[str, Any]) -> Any:
    provider = data.get("custom_llm_provider")
    params = data.get("litellm_params")
    if not provider and isinstance(params, Mapping):
        provider = params.get("custom_llm_provider")
    return provider


def _bare_model_alias(data: Mapping[str, Any]) -> str | None:
    if _explicit_provider(data):
        return None
    model = data.get("model")
    if not isinstance(model, str):
        return None
    text = model.strip()
    if not text or "/" in text:
        return None
    return text


def _model_group(data: Mapping[str, Any]) -> str | None:
    params = data.get("litellm_params")
    if isinstance(params, Mapping):
        metadata = params.get("metadata")
        if isinstance(metadata, Mapping):
            group = metadata.get("model_group")
            if isinstance(group, str) and group.strip():
                return group.strip()
    group = data.get("model_group")
    if isinstance(group, str) and group.strip():
        return group.strip()
    logging_object = data.get("standard_logging_object")
    group = _field(logging_object, "model_group")
    if isinstance(group, str) and group.strip():
        return group.strip()
    return None


def resolve_vendor(data: Mapping[str, Any], vendor_map: Mapping[str, str] | None = None) -> str:
    """Resolve a LiteLLM model/request to a vendor name.

    A ``vendor_map`` entry for the LiteLLM ``metadata.model_group`` (or
    ``model_group`` / ``standard_logging_object.model_group``) wins first, then
    an exact ``vendor_map`` entry for the model, then ``custom_llm_provider``
    (top-level or under ``litellm_params``), then the model prefix from
    ``provider/model``. A bare model name becomes ``default``. The callback
    requires bare public model aliases to appear in ``vendor_map`` so pre-call
    and success agree.
    """

    model = data.get("model")
    group = _model_group(data)
    if vendor_map and group is not None and group in vendor_map:
        return vendor_map[group].strip().lower()
    if vendor_map and isinstance(model, str) and model in vendor_map:
        return vendor_map[model].strip().lower()
    provider = data.get("custom_llm_provider")
    params = data.get("litellm_params")
    if not provider and isinstance(params, Mapping):
        provider = params.get("custom_llm_provider")
    if provider:
        return str(provider).strip().lower()
    if isinstance(model, str) and model.strip():
        text = model.strip()
        if "/" in text:
            prefix = text.split("/", 1)[0].strip().lower()
            if prefix:
                return prefix
        return "default"
    return "default"


def _find_response_cost(kwargs: Mapping[str, Any], response_obj: Any) -> Decimal | None:
    """Return the first usable response cost, or None when none is usable."""

    candidates: list[Any] = [kwargs.get("response_cost")]
    params = kwargs.get("litellm_params")
    if isinstance(params, Mapping):
        candidates.append(params.get("response_cost"))
    hidden = _field(response_obj, "_hidden_params")
    if isinstance(hidden, Mapping):
        candidates.append(hidden.get("response_cost"))
    candidates.append(_field(response_obj, "response_cost"))
    usage = _field(response_obj, "usage")
    if usage is not None:
        candidates.append(_field(usage, "total_cost"))
    for candidate in candidates:
        amount = _finite_non_negative(candidate)
        if amount is not None:
            return amount
    return None


def extract_response_cost(kwargs: Mapping[str, Any], response_obj: Any) -> Decimal:
    """Extract the response cost from a LiteLLM success event.

    Uses ``kwargs["response_cost"]`` first, then common hidden-params and usage
    fallbacks. Missing or unusable values are returned as zero here for
    compatibility; the callback treats them as an accounting failure when
    ``fail_closed=True``.
    """

    amount = _find_response_cost(kwargs, response_obj)
    return amount if amount is not None else Decimal("0")


class SpendGovernorLogger(_CustomLogger):
    """LiteLLM callback that records spend and blocks the next proxy call.

    Success hooks record cost and emit alerts only. The proxy-only pre-call hook
    refuses the next request when the vendor is already at its hard limit.
    Unknown vendors are skipped by default; pass ``fail_closed=True`` to refuse
    them and to raise :class:`SpendAccountingError` for missing or invalid cost
    and malformed hook data instead of treating the event as zero spend. Under
    ``fail_closed=True``, any accounting exception sets a persistent shared
    latch in a sibling marker file, so every proxy worker refuses later
    pre-calls until an operator explicitly clears it with
    :meth:`clear_accounting_failure` or
    :meth:`SpendGovernor.clear_accounting_failure`.
    """

    def __init__(
        self,
        governor: SpendGovernor | None = None,
        *,
        state_path: str | None = None,
        vendor_map: Mapping[str, str] | None = None,
        fail_closed: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(fail_closed, bool):
            raise ConfigError("fail_closed must be a boolean")
        self.governor = governor if governor is not None else SpendGovernor(state_path)
        self.vendor_map = _normalise_vendor_map(vendor_map)
        self.fail_closed = fail_closed
        self._last_accounting_failure: Exception | None = None
        self._local_latch: dict[str, Any] | None = None

    @property
    def local_accounting_failure_id(self) -> str | None:
        """Return the pending local incident id, if the marker is not written."""

        if self._local_latch is None:
            return None
        return str(self._local_latch["id"])

    def clear_accounting_failure(self, expected_id: str) -> bool:
        """Clear only the incident matching the required expected id.

        A wrong id changes neither the shared marker nor the local latch and
        returns False. A matching local id clears the local latch; a matching
        shared id clears the marker under the store lock.
        """

        if not isinstance(expected_id, str) or not expected_id.strip():
            raise ConfigError("expected_id must be a non-empty incident id")
        local_cleared = False
        local = self._local_latch
        if local is not None and local["id"] == expected_id:
            self._local_latch = None
            self._last_accounting_failure = None
            local_cleared = True
        shared_cleared = self.governor.clear_accounting_failure(expected_id)
        return local_cleared or shared_cleared

    def _vendor_for(self, data: Mapping[str, Any]) -> str:
        group = _model_group(data)
        if (
            group is not None
            and group not in self.vendor_map
            and self.fail_closed
        ):
            raise ConfigError(
                f"LiteLLM model group {group!r} is not mapped in vendor_map"
            )
        vendor = resolve_vendor(data, self.vendor_map)
        alias = _bare_model_alias(data)
        if alias is not None and alias not in self.vendor_map and vendor == "default":
            raise ConfigError(
                f"LiteLLM model {alias!r} is a public alias; map it to a vendor in vendor_map"
            )
        return vendor

    def _set_local_latch(
        self, error: Exception, *, persist_error: Exception
    ) -> dict[str, Any]:
        local = {
            "id": uuid.uuid4().hex,
            "type": type(error).__name__,
            "message": str(error),
            "cause": error,
            "persist_error": persist_error,
        }
        self._local_latch = local
        return local

    def _latch_error(
        self, local: Mapping[str, Any], persist_error: Exception
    ) -> SpendLatchError:
        return SpendLatchError(
            f"cannot persist accounting failure latch for incident "
            f"{local['id']}: {persist_error}",
            incident_id=str(local["id"]),
        )

    def _latch_failure(self, error: Exception) -> None:
        self._last_accounting_failure = error
        LOGGER.error("spend accounting failed: %s", error)
        try:
            self.governor.record_accounting_failure(error)
        except Exception as persist_error:  # noqa: BLE001 - fail closed on any latch failure
            local = self._set_local_latch(error, persist_error=persist_error)
            LOGGER.error("could not persist spend accounting failure latch", exc_info=True)
            for delay in _LATCH_RETRY_DELAYS:
                time.sleep(delay)
                if self._persist_local_latch():
                    break
            raise self._latch_error(local, persist_error) from persist_error

    async def _latch_failure_async(self, error: Exception) -> None:
        self._last_accounting_failure = error
        LOGGER.error("spend accounting failed: %s", error)
        try:
            self.governor.record_accounting_failure(error)
        except Exception as persist_error:  # noqa: BLE001 - fail closed on any latch failure
            local = self._set_local_latch(error, persist_error=persist_error)
            LOGGER.error("could not persist spend accounting failure latch", exc_info=True)
            for delay in _LATCH_RETRY_DELAYS:
                await asyncio.sleep(delay)
                if self._persist_local_latch():
                    break
            raise self._latch_error(local, persist_error) from persist_error

    def _persist_local_latch(self) -> bool:
        local = self._local_latch
        if local is None:
            return True
        try:
            self.governor.record_accounting_failure(
                local["cause"], failure_id=local["id"]
            )
        except Exception:  # noqa: BLE001 - keep the local latch and retry later
            LOGGER.error("could not persist spend accounting failure latch", exc_info=True)
            return False
        return True

    def _account_record(
        self, kwargs: Mapping[str, Any], response_obj: Any
    ) -> SpendResult:
        if not isinstance(kwargs, Mapping):
            raise ConfigError("LiteLLM success event data must be a mapping")
        vendor = self._vendor_for(kwargs)
        amount = _find_response_cost(kwargs, response_obj)
        if amount is None:
            if self.fail_closed:
                raise SpendAccountingError(
                    f"missing or invalid response cost for vendor {vendor!r}"
                )
            amount = Decimal("0")
        return self.governor.record_spend(vendor, amount)

    def _record(self, kwargs: Mapping[str, Any], response_obj: Any) -> SpendResult | None:
        if self.fail_closed and self._local_latch is not None:
            self._persist_local_latch()
        try:
            return self._account_record(kwargs, response_obj)
        except UnknownVendorError as exc:
            if self.fail_closed:
                self._latch_failure(exc)
                raise
            return None
        except Exception as exc:
            if self.fail_closed:
                self._latch_failure(exc)
            raise

    async def _record_async(
        self, kwargs: Mapping[str, Any], response_obj: Any
    ) -> SpendResult | None:
        if self.fail_closed and self._local_latch is not None:
            self._persist_local_latch()
        try:
            return self._account_record(kwargs, response_obj)
        except UnknownVendorError as exc:
            if self.fail_closed:
                await self._latch_failure_async(exc)
                raise
            return None
        except Exception as exc:
            if self.fail_closed:
                await self._latch_failure_async(exc)
            raise

    def _persisted_failure(self) -> dict[str, str] | None:
        try:
            return self.governor.check_accounting_failure()
        except Exception as exc:
            error = SpendLatchError(
                f"cannot verify accounting failure latch: {exc}"
            )
            raise error from exc

    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any,
        cache: Any,
        data: dict[str, Any],
        call_type: str,
    ) -> Any:
        """Refuse a proxy call whose vendor is already at its hard limit.

        This hook is proxy-only. Unknown vendors pass through unless
        ``fail_closed=True``, in which case ``UnknownVendorError`` is raised.
        With ``fail_closed=True``, non-mapping data raises ``ConfigError`` and
        a persisted accounting failure blocks all later pre-calls in every
        worker until explicitly cleared.
        """

        if not isinstance(data, Mapping):
            if self.fail_closed:
                raise ConfigError("LiteLLM pre-call data must be a mapping")
            return data
        if self.fail_closed:
            local = self._local_latch
            if local is not None:
                self._persist_local_latch()
                error = SpendLatchError(
                    f"accounting failure latch pending for incident "
                    f"{local['id']}: {local['message']}",
                    incident_id=local["id"],
                )
                raise error from local["cause"]
            try:
                failure = self._persisted_failure()
            except Exception as exc:
                cause = exc.__cause__ if isinstance(exc.__cause__, Exception) else exc
                local = self._set_local_latch(cause, persist_error=exc)
                error = SpendLatchError(
                    f"accounting failure latch unavailable for incident "
                    f"{local['id']}: {exc}",
                    incident_id=local["id"],
                )
                raise error from exc
            if failure is not None:
                message = failure["message"]
                error_type = failure["type"]
                error = SpendAccountingError(
                    f"previous accounting failure: {message}"
                )
                cause: Exception = RuntimeError(f"{error_type}: {message}")
                last = self._last_accounting_failure
                if (
                    last is not None
                    and type(last).__name__ == error_type
                    and str(last) == message
                ):
                    cause = last
                raise error from cause
        vendor = self._vendor_for(data)
        try:
            self.governor.assert_within_limit(vendor)
        except UnknownVendorError:
            if self.fail_closed:
                raise
            return data
        except SpendLimitExceeded:
            raise
        except Exception as exc:
            if self.fail_closed:
                await self._latch_failure_async(exc)
            raise
        return data

    def log_success_event(
        self,
        kwargs: Mapping[str, Any],
        response_obj: Any,
        start_time: Any,
        end_time: Any,
    ) -> None:
        """Record cost and emit alerts for synchronous LiteLLM calls.

        The call has already finished, so this hook never blocks it; under
        ``fail_closed=True`` it may raise and LiteLLM logs the error.
        """

        self._record(kwargs, response_obj)

    async def async_log_success_event(
        self,
        kwargs: Mapping[str, Any],
        response_obj: Any,
        start_time: Any,
        end_time: Any,
    ) -> None:
        """Record cost and emit alerts for asynchronous LiteLLM calls.

        The call has already finished, so this hook never blocks it; under
        ``fail_closed=True`` it may raise and LiteLLM logs the error.
        """

        await self._record_async(kwargs, response_obj)


proxy_handler_instance = SpendGovernorLogger(
    vendor_map=_env_vendor_map(),
    fail_closed=_env_fail_closed(),
)
