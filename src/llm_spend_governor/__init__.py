"""llm-spend-governor: daily spend pacing and hard stops per LLM vendor."""

from .core import (
    DEFAULT_HARD_LIMIT_PCT,
    DEFAULT_SOFT_LIMIT_PCT,
    Alert,
    AlertHook,
    AlertKind,
    ConfigError,
    SpendAccountingError,
    SpendGovernor,
    SpendLatchError,
    SpendLimitExceeded,
    SpendResult,
    UnknownVendorError,
    VendorStatus,
)
from .state import StateError, default_state_path

__all__ = [
    "Alert",
    "AlertHook",
    "AlertKind",
    "ConfigError",
    "DEFAULT_HARD_LIMIT_PCT",
    "DEFAULT_SOFT_LIMIT_PCT",
    "SpendAccountingError",
    "SpendGovernor",
    "SpendLatchError",
    "SpendLimitExceeded",
    "SpendResult",
    "StateError",
    "UnknownVendorError",
    "VendorStatus",
    "default_state_path",
]

__version__ = "0.1.0"
