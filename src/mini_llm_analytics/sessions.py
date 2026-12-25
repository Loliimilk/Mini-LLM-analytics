"""Short-lived table snapshots for the single-process local API."""

from dataclasses import dataclass
from secrets import token_urlsafe
from threading import Lock
from time import monotonic

from mini_llm_analytics.profiler import TableProfile

MAX_SESSIONS = 4
IDLE_SECONDS = 30 * 60


class SessionUnavailable(Exception):
    """The token is unknown, closed or expired."""


class SessionCapacity(Exception):
    """No slot is free. Do not silently evict another open table."""


class StaleRevision(Exception):
    """An edit was based on an outdated profile."""


@dataclass
class _Session:
    table: TableProfile
    expires: float
    sales: bool = False


class TableSessions:
    def __init__(self):
        self._tables: dict[str, _Session] = {}
        self._lock = Lock()

    def _expire(self, now: float) -> None:
        for token, session in list(self._tables.items()):
            if session.expires <= now:
                del self._tables[token]

    def open(self, table: TableProfile, *, sales: bool = False) -> str:
        with self._lock:
            now = monotonic()
            self._expire(now)
            if len(self._tables) >= MAX_SESSIONS:
                raise SessionCapacity
            token = token_urlsafe(32)
            self._tables[token] = _Session(table, now + IDLE_SECONDS, sales)
            return token

    def _active(self, token: str) -> _Session:
        now = monotonic()
        self._expire(now)
        session = self._tables.get(token)
        if session is None:
            raise SessionUnavailable
        session.expires = now + IDLE_SECONDS
        return session

    def get(self, token: str) -> TableProfile:
        with self._lock:
            return self._active(token).table

    def is_sales(self, token: str) -> bool:
        """Only sessions opened through sales validation can use the fixed planner."""
        with self._lock:
            return self._active(token).sales

    def replace(self, token: str, revision: str, updated: TableProfile) -> None:
        # Conversions run outside the lock. Only one edit of the same version can win.
        with self._lock:
            session = self._active(token)
            if session.table.revision != revision:
                raise StaleRevision
            session.table = updated
            session.sales = False

    def close(self, token: str) -> None:
        with self._lock:
            self._active(token)
            del self._tables[token]
