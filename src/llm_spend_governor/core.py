"""Per-vendor daily spend pacing and hard stops."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from dataclasses import dataclass, replace
from datetime import date, datetime, tzinfo
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Iterable, Literal, Mapping
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .state import JsonStateStore, StateError, default_state_path

LOGGER = logging.getLogger(__name__)

DEFAULT_SOFT_LIMIT_PCT = Decimal("80")
DEFAULT_HARD_LIMIT_PCT = Decimal("100")
_HUNDRED = Decimal("100")

AlertKind = Literal["soft", "hard"]
AlertHook = Callable[["Alert"], Any]


class ConfigError(ValueError):
    """Raised for invalid vendor configuration or spend values."""


class UnknownVendorError(LookupError):
    """Raised when an operation names a vendor that is not configured."""


class SpendLimitExceeded(RuntimeError):
    """Raised by callers that stop work at a vendor's hard limit."""

    def __init__(self, vendor: str, status: "VendorStatus") -> None:
        self.vendor = vendor
        self.status = status
        super().__init__(
            f"{vendor} daily spend hard limit reached: "
            f"{status.spent_today:.2f} of {status.hard_limit_amount:.2f} "
            f"({status.percent_of_budget:.1f}% of today's {status.daily_budget:.2f} budget)"
        )


class SpendAccountingError(RuntimeError):
    """Raised when a spend event cannot be accounted for under fail-closed mode."""


class SpendLatchError(SpendAccountingError):
    """Raised when the shared fail-closed accounting latch cannot be trusted."""

    def __init__(self, message: str, *, incident_id: str | None = None) -> None:
        self.incident_id = incident_id
        super().__init__(message)


@dataclass(frozen=True)
class Alert:
    """An alert passed to a pluggable alert hook."""

    kind: AlertKind
    vendor: str
    day: date
    spent_today: Decimal
    daily_budget: Decimal
    limit_pct: Decimal
    limit_amount: Decimal
    percent_of_budget: Decimal
    message: str


@dataclass(frozen=True)
class VendorStatus:
    """A point-in-time status for one vendor."""

    vendor: str
    day: date
    remaining_balance: Decimal
    renewal_date: date
    days_to_renewal: int
    daily_budget: Decimal
    spent_today: Decimal
    remaining_today: Decimal
    soft_limit_pct: Decimal
    hard_limit_pct: Decimal
    soft_limit_amount: Decimal
    hard_limit_amount: Decimal
    percent_of_budget: Decimal
    soft_limit_reached: bool
    hard_limit_reached: bool

    @property
    def label(self) -> Literal["ok", "warn", "stop"]:
        if self.hard_limit_reached:
            return "stop"
        if self.soft_limit_reached:
            return "warn"
        return "ok"

    def as_dict(self) -> dict[str, object]:
        return {
            "vendor": self.vendor,
            "day": self.day.isoformat(),
            "state": self.label,
            "remaining_balance": str(self.remaining_balance),
            "renewal_date": self.renewal_date.isoformat(),
            "days_to_renewal": self.days_to_renewal,
            "daily_budget": str(self.daily_budget),
            "spent_today": str(self.spent_today),
            "remaining_today": str(self.remaining_today),
            "soft_limit_pct": str(self.soft_limit_pct),
            "hard_limit_pct": str(self.hard_limit_pct),
            "soft_limit_amount": str(self.soft_limit_amount),
            "hard_limit_amount": str(self.hard_limit_amount),
            "percent_of_budget": str(self.percent_of_budget),
            "soft_limit_reached": self.soft_limit_reached,
            "hard_limit_reached": self.hard_limit_reached,
        }


@dataclass(frozen=True)
class SpendResult:
    """The outcome of recording one spend event."""

    status: VendorStatus
    alerts: tuple[Alert, ...]
    blocked: bool


@dataclass
class _VendorRecord:
    vendor: str
    remaining_balance: Decimal
    renewal_date: date
    soft_limit_pct: Decimal
    hard_limit_pct: Decimal
    day: date
    spent_today: Decimal
    soft_alerted: bool
    hard_alerted: bool


def _parse_decimal(value: Any, field: str, error_type: type[Exception] = ConfigError) -> Decimal:
    if isinstance(value, bool):
        raise error_type(f"{field} must be a number")
    try:
        result = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise error_type(f"{field} must be a number") from exc
    if not result.is_finite():
        raise error_type(f"{field} must be finite")
    return result


def _parse_date(value: Any, field: str, error_type: type[Exception] = ConfigError) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise error_type(f"{field} must be an ISO date (YYYY-MM-DD)") from exc
    raise error_type(f"{field} must be a date or ISO date string")


def _normalise_timezone(tz: str | tzinfo | None) -> tzinfo | None:
    if tz is None:
        return None
    if isinstance(tz, tzinfo):
        return tz
    if isinstance(tz, str):
        name = tz.strip()
        if not name:
            raise ConfigError("tz must be a non-empty IANA timezone name")
        try:
            return ZoneInfo(name)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ConfigError(f"tz must be a known IANA timezone name: {name!r}") from exc
    raise ConfigError("tz must be an IANA timezone name or tzinfo")


def _resolve_today(
    today: date | datetime | str | None, tz: tzinfo | None = None
) -> date:
    if today is not None:
        return _parse_date(today, "today")
    if tz is not None:
        return datetime.now(tz).date()
    return date.today()


def _normalise_vendor(vendor: Any) -> str:
    if not isinstance(vendor, str):
        raise ConfigError("vendor must be a non-empty string")
    name = vendor.strip()
    if not name:
        raise ConfigError("vendor must be a non-empty string")
    return name


def _validate_limits(soft: Decimal, hard: Decimal) -> None:
    if soft < 0 or soft > _HUNDRED:
        raise ConfigError("soft_limit_pct must be between 0 and 100")
    if hard < 0 or hard > _HUNDRED:
        raise ConfigError("hard_limit_pct must be between 0 and 100")
    if soft > hard:
        raise ConfigError("soft_limit_pct must not exceed hard_limit_pct")


class SpendGovernor:
    """Pace daily spend per vendor against a remaining balance and renewal date.

    The stored balance is not changed by :meth:`record_spend`; update it with
    :meth:`configure_vendor` when you refresh it from the provider.

    Day boundaries use local time by default. Pass ``tz="UTC"`` (an IANA name)
    or a ``tzinfo`` to use that zone when ``today`` is not given explicitly.
    """

    def __init__(
        self,
        state_path: str | os.PathLike[str] | None = None,
        *,
        alert_hooks: Iterable[AlertHook] | None = None,
        tz: str | tzinfo | None = None,
    ) -> None:
        self.store = JsonStateStore(state_path if state_path is not None else default_state_path())
        self.tz = _normalise_timezone(tz)
        self._alert_hooks: list[AlertHook] = []
        self._lock = threading.RLock()
        for hook in alert_hooks or ():
            self.add_alert_hook(hook)

    @property
    def state_path(self) -> Path:
        return self.store.path

    def accounting_failure(self) -> dict[str, str] | None:
        """Return the shared accounting-failure latch, if one is set."""

        with self._lock:
            return self.store.read_failure()

    def check_accounting_failure(self) -> dict[str, str] | None:
        """Read the latch, or verify latch storage when no latch is set."""

        with self._lock:
            return self.store.check_failure()

    def record_accounting_failure(
        self, error: BaseException, *, failure_id: str | None = None
    ) -> dict[str, str]:
        """Persist a shared accounting-failure latch visible to all workers."""

        with self._lock:
            return self.store.write_failure(
                type(error).__name__, str(error), failure_id
            )

    def clear_accounting_failure(self, expected_id: str) -> bool:
        """Clear the latch only by acknowledging its required incident id."""

        if not isinstance(expected_id, str) or not expected_id.strip():
            raise ConfigError("expected_id must be a non-empty incident id")
        with self._lock:
            return self.store.clear_failure(expected_id)

    def add_alert_hook(self, hook: AlertHook) -> None:
        if not callable(hook):
            raise ConfigError("alert hook must be callable")
        with self._lock:
            self._alert_hooks.append(hook)

    def configure_vendor(
        self,
        vendor: str,
        remaining_balance: Any,
        renewal_date: Any,
        *,
        soft_limit_pct: Any = DEFAULT_SOFT_LIMIT_PCT,
        hard_limit_pct: Any = DEFAULT_HARD_LIMIT_PCT,
        today: date | datetime | str | None = None,
    ) -> VendorStatus:
        name = _normalise_vendor(vendor)
        balance = _parse_decimal(remaining_balance, "remaining_balance")
        if balance < 0:
            raise ConfigError("remaining_balance must not be negative")
        renewal = _parse_date(renewal_date, "renewal_date")
        soft = _parse_decimal(soft_limit_pct, "soft_limit_pct")
        hard = _parse_decimal(hard_limit_pct, "hard_limit_pct")
        _validate_limits(soft, hard)

        with self._lock, self.store.locked():
            current_day = _resolve_today(today, self.tz)
            data = self.store.load()
            existing: _VendorRecord | None = None
            raw_vendors = data["vendors"]
            if name in raw_vendors:
                existing = self._parse_record(name, raw_vendors[name])
            if existing is not None and current_day < existing.day:
                raise ConfigError(
                    f"today must not be before the recorded day {existing.day.isoformat()} "
                    f"for vendor {name!r}"
                )
            if existing is not None:
                carried = self._roll_day(existing, current_day)
                spent = carried.spent_today
                soft_alerted = carried.soft_alerted
                hard_alerted = carried.hard_alerted
            else:
                spent = Decimal("0")
                soft_alerted = False
                hard_alerted = False
            record = _VendorRecord(
                vendor=name,
                remaining_balance=balance,
                renewal_date=renewal,
                soft_limit_pct=soft,
                hard_limit_pct=hard,
                day=current_day,
                spent_today=spent,
                soft_alerted=soft_alerted,
                hard_alerted=hard_alerted,
            )
            raw_vendors[name] = self._serialise_record(record)
            self.store.save(data)
            return self._status_from_record(record, current_day)

    def status(self, vendor: str, *, today: date | datetime | str | None = None) -> VendorStatus:
        name = _normalise_vendor(vendor)
        with self._lock:
            current_day = _resolve_today(today, self.tz)
            data = self.store.load()
            record = self._get_record(data, name)
            effective = self._roll_day(record, current_day)
            status_day = effective.day if current_day < effective.day else current_day
            return self._status_from_record(effective, status_day)

    def status_all(
        self, *, today: date | datetime | str | None = None
    ) -> list[VendorStatus]:
        with self._lock:
            current_day = _resolve_today(today, self.tz)
            data = self.store.load()
            result: list[VendorStatus] = []
            for name in sorted(data["vendors"]):
                record = self._parse_record(name, data["vendors"][name])
                effective = self._roll_day(record, current_day)
                status_day = effective.day if current_day < effective.day else current_day
                result.append(self._status_from_record(effective, status_day))
            return result

    def check(self, vendor: str, *, today: date | datetime | str | None = None) -> VendorStatus:
        return self.status(vendor, today=today)

    def assert_within_limit(
        self, vendor: str, *, today: date | datetime | str | None = None
    ) -> VendorStatus:
        status = self.status(vendor, today=today)
        if status.hard_limit_reached:
            raise SpendLimitExceeded(status.vendor, status)
        return status

    def record_spend(
        self,
        vendor: str,
        amount: Any,
        *,
        today: date | datetime | str | None = None,
    ) -> SpendResult:
        name = _normalise_vendor(vendor)
        spend = _parse_decimal(amount, "amount")
        if spend < 0:
            raise ConfigError("amount must not be negative")

        with self._lock, self.store.locked():
            current_day = _resolve_today(today, self.tz)
            data = self.store.load()
            record = self._get_record(data, name)
            if current_day < record.day:
                raise ConfigError(
                    f"today must not be before the recorded day {record.day.isoformat()} "
                    f"for vendor {name!r}"
                )
            effective = self._roll_day(record, current_day)
            updated = replace(effective, spent_today=effective.spent_today + spend)
            status = self._status_from_record(updated, current_day)

            alerts: list[Alert] = []
            if status.soft_limit_reached and not effective.soft_alerted:
                alerts.append(self._make_alert("soft", updated, status))
                updated = replace(updated, soft_alerted=True)
            if status.hard_limit_reached and not effective.hard_alerted:
                alerts.append(self._make_alert("hard", updated, status))
                updated = replace(updated, hard_alerted=True)

            data["vendors"][name] = self._serialise_record(updated)
            self.store.save(data)
            hooks = tuple(self._alert_hooks)

        for alert in alerts:
            self._emit_alert(alert, hooks)
        return SpendResult(status=status, alerts=tuple(alerts), blocked=status.hard_limit_reached)

    def _emit_alert(self, alert: Alert, hooks: tuple[AlertHook, ...]) -> None:
        for hook in hooks:
            try:
                hook(alert)
            except Exception:  # noqa: BLE001 - an alert hook must not break spend accounting
                LOGGER.warning("alert hook failed for %s %s alert", alert.vendor, alert.kind, exc_info=True)

    def _get_record(self, data: Mapping[str, Any], name: str) -> _VendorRecord:
        raw_vendors = data["vendors"]
        if name not in raw_vendors:
            raise UnknownVendorError(f"unknown vendor: {name}")
        return self._parse_record(name, raw_vendors[name])

    def _parse_record(self, name: str, raw: Any) -> _VendorRecord:
        if not isinstance(raw, Mapping):
            raise StateError(f"vendor {name!r} state must be an object")
        required = (
            "remaining_balance",
            "renewal_date",
            "soft_limit_pct",
            "hard_limit_pct",
            "day",
            "spent_today",
            "soft_alerted",
            "hard_alerted",
        )
        for key in required:
            if key not in raw:
                raise StateError(f"vendor {name!r} state is missing {key!r}")
        balance = _parse_decimal(raw["remaining_balance"], f"{name}.remaining_balance", StateError)
        if balance < 0:
            raise StateError(f"vendor {name!r} remaining_balance must not be negative")
        renewal = _parse_date(raw["renewal_date"], f"{name}.renewal_date", StateError)
        soft = _parse_decimal(raw["soft_limit_pct"], f"{name}.soft_limit_pct", StateError)
        hard = _parse_decimal(raw["hard_limit_pct"], f"{name}.hard_limit_pct", StateError)
        try:
            _validate_limits(soft, hard)
        except ConfigError as exc:
            raise StateError(f"vendor {name!r}: {exc}") from exc
        day = _parse_date(raw["day"], f"{name}.day", StateError)
        spent = _parse_decimal(raw["spent_today"], f"{name}.spent_today", StateError)
        if spent < 0:
            raise StateError(f"vendor {name!r} spent_today must not be negative")
        soft_alerted = raw["soft_alerted"]
        hard_alerted = raw["hard_alerted"]
        if not isinstance(soft_alerted, bool) or not isinstance(hard_alerted, bool):
            raise StateError(f"vendor {name!r} alert flags must be booleans")
        return _VendorRecord(
            vendor=name,
            remaining_balance=balance,
            renewal_date=renewal,
            soft_limit_pct=soft,
            hard_limit_pct=hard,
            day=day,
            spent_today=spent,
            soft_alerted=soft_alerted,
            hard_alerted=hard_alerted,
        )

    def _serialise_record(self, record: _VendorRecord) -> dict[str, Any]:
        return {
            "remaining_balance": str(record.remaining_balance),
            "renewal_date": record.renewal_date.isoformat(),
            "soft_limit_pct": str(record.soft_limit_pct),
            "hard_limit_pct": str(record.hard_limit_pct),
            "day": record.day.isoformat(),
            "spent_today": str(record.spent_today),
            "soft_alerted": record.soft_alerted,
            "hard_alerted": record.hard_alerted,
        }

    def _roll_day(self, record: _VendorRecord, day: date) -> _VendorRecord:
        if day <= record.day:
            return record
        return replace(
            record,
            day=day,
            spent_today=Decimal("0"),
            soft_alerted=False,
            hard_alerted=False,
        )

    def _status_from_record(self, record: _VendorRecord, day: date) -> VendorStatus:
        days = max(1, (record.renewal_date - day).days)
        daily_budget = record.remaining_balance / Decimal(days)
        soft_amount = daily_budget * record.soft_limit_pct / _HUNDRED
        hard_amount = daily_budget * record.hard_limit_pct / _HUNDRED
        spent = record.spent_today
        if daily_budget > 0:
            percent = spent / daily_budget * _HUNDRED
        else:
            percent = Decimal("0")
        return VendorStatus(
            vendor=record.vendor,
            day=day,
            remaining_balance=record.remaining_balance,
            renewal_date=record.renewal_date,
            days_to_renewal=days,
            daily_budget=daily_budget,
            spent_today=spent,
            remaining_today=daily_budget - spent,
            soft_limit_pct=record.soft_limit_pct,
            hard_limit_pct=record.hard_limit_pct,
            soft_limit_amount=soft_amount,
            hard_limit_amount=hard_amount,
            percent_of_budget=percent,
            soft_limit_reached=spent >= soft_amount,
            hard_limit_reached=spent >= hard_amount,
        )

    def _make_alert(self, kind: AlertKind, record: _VendorRecord, status: VendorStatus) -> Alert:
        if kind == "soft":
            limit_pct = status.soft_limit_pct
            limit_amount = status.soft_limit_amount
        else:
            limit_pct = status.hard_limit_pct
            limit_amount = status.hard_limit_amount
        message = (
            f"{status.vendor} {kind} daily spend limit reached: "
            f"{status.spent_today:.2f} of {status.daily_budget:.2f} today's budget "
            f"({status.percent_of_budget:.1f}%)"
        )
        return Alert(
            kind=kind,
            vendor=status.vendor,
            day=status.day,
            spent_today=status.spent_today,
            daily_budget=status.daily_budget,
            limit_pct=limit_pct,
            limit_amount=limit_amount,
            percent_of_budget=status.percent_of_budget,
            message=message,
        )
