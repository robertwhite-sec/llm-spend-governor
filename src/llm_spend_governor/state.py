"""Small JSON state store with atomic writes."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

try:  # POSIX advisory locking; unavailable on Windows.
    import fcntl
except ImportError:  # pragma: no cover - exercised on non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

STATE_VERSION = 1


class StateError(RuntimeError):
    """Raised when the state file cannot be read, validated, or written."""


def default_state_path() -> Path:
    """Return the default state file path.

    ``SPEND_GOVERNOR_STATE`` wins when set; otherwise the file lives under
    ``$XDG_STATE_HOME`` (or ``~/.local/state``).
    """

    configured = os.environ.get("SPEND_GOVERNOR_STATE")
    if configured:
        return Path(configured).expanduser()
    xdg_state = os.environ.get("XDG_STATE_HOME")
    base = Path(xdg_state).expanduser() if xdg_state else Path.home() / ".local" / "state"
    return base / "llm-spend-governor" / "state.json"


class JsonStateStore:
    """Read and replace one tiny JSON document atomically."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)

    @property
    def lock_path(self) -> Path:
        """Sibling lock file used for cross-process load-modify-save."""

        return self.path.with_name(f"{self.path.name}.lock")

    @property
    def failure_path(self) -> Path:
        """Sibling marker file holding a shared accounting-failure latch."""

        return self.path.with_name(f"{self.path.name}.accounting_failure")

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Hold an exclusive advisory lock across a load-modify-save cycle.

        The lock file is a sibling of the state file and is kept at mode 0600.
        POSIX only: systems without ``fcntl`` fail closed with :class:`StateError`.
        """

        if fcntl is None:  # pragma: no cover - exercised on non-POSIX platforms
            raise StateError("cross-process state locking requires POSIX fcntl")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            lock_fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as exc:
            raise StateError(f"cannot lock state file {self.path}: {exc}") from exc
        try:
            os.fchmod(lock_fd, 0o600)
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            yield
        except StateError:
            raise
        except OSError as exc:
            raise StateError(f"cannot lock state file {self.path}: {exc}") from exc
        finally:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(lock_fd)
            except OSError:
                pass

    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"version": STATE_VERSION, "vendors": {}}
        try:
            text = self.path.read_text(encoding="utf-8")
        except OSError as exc:
            raise StateError(f"cannot read state file {self.path}: {exc}") from exc
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise StateError(f"state file {self.path} is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise StateError(f"state file {self.path} must contain a JSON object")
        if data.get("version") != STATE_VERSION:
            raise StateError(
                f"state file {self.path} has unsupported version {data.get('version')!r}"
            )
        vendors = data.get("vendors")
        if not isinstance(vendors, dict):
            raise StateError(f"state file {self.path} must have a 'vendors' object")
        return data

    def _read_failure_unlocked(self) -> dict[str, str] | None:
        path = self.failure_path
        if not path.exists():
            return None
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise StateError(f"cannot read accounting failure file {path}: {exc}") from exc
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise StateError(
                f"accounting failure file {path} is not valid JSON: {exc}"
            ) from exc
        if not isinstance(data, dict):
            raise StateError(
                f"accounting failure file {path} must contain a JSON object"
            )
        failure_id = data.get("id")
        error_type = data.get("type")
        message = data.get("message")
        if (
            not isinstance(failure_id, str)
            or not failure_id
            or not isinstance(error_type, str)
            or not isinstance(message, str)
        ):
            raise StateError(
                f"accounting failure file {path} must have string "
                "'id', 'type' and 'message'"
            )
        return {"id": failure_id, "type": error_type, "message": message}

    def read_failure(self) -> dict[str, str] | None:
        with self.locked():
            return self._read_failure_unlocked()

    def _write_failure_unlocked(self, record: Mapping[str, str]) -> None:
        path = self.failure_path
        payload = json.dumps(record, indent=2, sort_keys=True) + "\n"
        parent = path.parent
        temporary: str | None = None
        try:
            parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd, temporary = tempfile.mkstemp(
                prefix=f".{path.name}.", suffix=".tmp", dir=parent
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.chmod(temporary, 0o600)
                os.replace(temporary, path)
                temporary = None
            finally:
                if temporary is not None:
                    try:
                        os.unlink(temporary)
                    except OSError:
                        pass
        except OSError as exc:
            raise StateError(
                f"cannot write accounting failure file {path}: {exc}"
            ) from exc

    def write_failure(
        self, error_type: str, message: str, failure_id: str | None = None
    ) -> dict[str, str]:
        record = {
            "id": failure_id or uuid.uuid4().hex,
            "type": error_type,
            "message": message,
        }
        with self.locked():
            self._write_failure_unlocked(record)
        return record

    def clear_failure(self, expected_id: str) -> bool:
        if not isinstance(expected_id, str) or not expected_id.strip():
            raise StateError("expected_id must be a non-empty incident id")
        with self.locked():
            current = self._read_failure_unlocked()
            if current is None:
                return False
            if current["id"] != expected_id:
                return False
            path = self.failure_path
            try:
                path.unlink()
            except FileNotFoundError:
                return False
            except OSError as exc:
                raise StateError(
                    f"cannot remove accounting failure file {path}: {exc}"
                ) from exc
            return True

    def _verify_failure_storage_unlocked(self) -> None:
        path = self.failure_path
        parent = path.parent
        token = f"{os.getpid()}.{uuid.uuid4().hex}"
        probe = parent / f".{path.name}.probe.{token}"
        temporary: str | None = None
        try:
            parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd, temporary = tempfile.mkstemp(
                prefix=f".{probe.name}.", suffix=".tmp", dir=parent
            )
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write("{}\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, probe)
            temporary = None
            probe.unlink()
        except OSError as exc:
            raise StateError(
                f"accounting failure latch storage is unusable: {exc}"
            ) from exc
        finally:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass
            try:
                probe.unlink()
            except OSError:
                pass

    def check_failure(self) -> dict[str, str] | None:
        """Read the latch, or prove its storage is usable when no latch is set."""

        with self.locked():
            current = self._read_failure_unlocked()
            if current is not None:
                return current
            self._verify_failure_storage_unlocked()
            return None

    def save(self, data: Mapping[str, Any]) -> None:
        payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
        parent = self.path.parent
        temporary: str | None = None
        try:
            parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd, temporary = tempfile.mkstemp(
                prefix=f".{self.path.name}.", suffix=".tmp", dir=parent
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.chmod(temporary, 0o600)
                os.replace(temporary, self.path)
                temporary = None
            finally:
                if temporary is not None:
                    try:
                        os.unlink(temporary)
                    except OSError:
                        pass
        except OSError as exc:
            raise StateError(f"cannot write state file {self.path}: {exc}") from exc
