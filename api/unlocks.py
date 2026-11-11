"""Unlock store: who unlocked which prediction, until when.

Postgres when DATABASE_URL is set (Neon or Supabase, free tier), else a local
SQLite file (development and tests). Same SQL for both, via SQLAlchemy Core.

Tables (user_id-keyed so later phases can add their own tables, such as
paper-trading orders(user_id, ...) and positions(user_id, ...), without
changing these):
  users    id, clerk_id (unique), plan, created_at
  unlocks  id, user_id -> users.id, ticker, horizon, model_version, data_date,
           expires_at, source (free|paid), created_at
           unique (user_id, ticker, horizon, data_date): unlocking the same
           prediction twice never costs a second free unlock.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import threading
from pathlib import Path
from zoneinfo import ZoneInfo

import sqlalchemy as sa

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config" / "unlock.json").read_text())
TZ = ZoneInfo(CONFIG.get("day_timezone", "Asia/Kolkata"))

meta = sa.MetaData()
users = sa.Table(
    "users", meta,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("clerk_id", sa.String(128), nullable=False, unique=True),
    sa.Column("plan", sa.String(32), nullable=False, server_default="free"),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
)
unlocks = sa.Table(
    "unlocks", meta,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("user_id", sa.Integer, sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    sa.Column("ticker", sa.String(32), nullable=False),
    sa.Column("horizon", sa.String(16), nullable=False),
    sa.Column("model_version", sa.String(128)),
    sa.Column("data_date", sa.String(10), nullable=False),
    sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("source", sa.String(16), nullable=False),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.UniqueConstraint("user_id", "ticker", "horizon", "data_date", name="uq_unlock_once"),
    sa.Index("ix_unlocks_user_created", "user_id", "created_at"),
)

_engine: sa.Engine | None = None
_lock = threading.Lock()


def _url() -> str:
    url = os.environ.get("DATABASE_URL", "").strip()
    if url:
        # Neon/Supabase give postgres:// or postgresql://; use the psycopg 3 driver.
        for p in ("postgres://", "postgresql://"):
            if url.startswith(p):
                return "postgresql+psycopg://" + url[len(p):]
        return url
    from src.utils import paths  # local file outside the repo (SENSEI_HOME/data)

    path = os.environ.get("SENSEI_UNLOCK_DB", str(paths.home() / "data" / "unlocks.db"))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{path}"


def engine() -> sa.Engine:
    global _engine
    with _lock:
        if _engine is None:
            _engine = sa.create_engine(_url(), pool_pre_ping=True, future=True)
            meta.create_all(_engine)
        return _engine


def reset_engine() -> None:
    """Tests: drop the cached engine so a new DATABASE_URL/SENSEI_UNLOCK_DB is used."""
    global _engine
    with _lock:
        if _engine is not None:
            _engine.dispose()
        _engine = None


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _aware(t: dt.datetime) -> dt.datetime:
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)  # SQLite returns naive UTC


def user_id(clerk_id: str) -> int:
    with engine().begin() as c:
        row = c.execute(sa.select(users.c.id).where(users.c.clerk_id == clerk_id)).first()
        if row:
            return row[0]
        try:
            return c.execute(sa.insert(users).values(clerk_id=clerk_id, created_at=now())).inserted_primary_key[0]
        except sa.exc.IntegrityError:  # created concurrently
            pass
    with engine().begin() as c:
        return c.execute(sa.select(users.c.id).where(users.c.clerk_id == clerk_id)).scalar_one()


def _day_start_utc(t: dt.datetime) -> dt.datetime:
    local = t.astimezone(TZ)
    return local.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(dt.timezone.utc)


def free_used_today(uid: int, at: dt.datetime | None = None) -> int:
    at = at or now()
    with engine().begin() as c:
        return c.execute(sa.select(sa.func.count()).select_from(unlocks).where(
            unlocks.c.user_id == uid, unlocks.c.source == "free",
            unlocks.c.created_at >= _day_start_utc(at))).scalar_one()


def remaining(uid: int, at: dt.datetime | None = None) -> int:
    return max(0, int(CONFIG["free_unlocks_per_day"]) - free_used_today(uid, at))


def active(uid: int, at: dt.datetime | None = None) -> list[dict]:
    at = at or now()
    with engine().begin() as c:
        rows = c.execute(sa.select(unlocks).where(unlocks.c.user_id == uid, unlocks.c.expires_at > at)).mappings().all()
    return [{**dict(r), "expires_at": _aware(r["expires_at"]).isoformat(), "created_at": _aware(r["created_at"]).isoformat()}
            for r in rows]


def find_active(uid: int, ticker: str, horizon: str, data_date: str, at: dt.datetime | None = None) -> dict | None:
    for r in active(uid, at):
        if r["ticker"] == ticker and r["horizon"] == horizon and r["data_date"] == data_date:
            return r
    return None


class QuotaExceeded(Exception):
    pass


def record(uid: int, ticker: str, horizon: str, data_date: str, model_version: str | None,
           expires_at: dt.datetime, source: str = "free", at: dt.datetime | None = None) -> dict:
    """Record an unlock (idempotent per prediction). Raises QuotaExceeded."""
    if source not in CONFIG["sources"]:
        raise ValueError(source)
    at = at or now()
    existing = find_active(uid, ticker, horizon, data_date, at)
    if existing:
        return existing
    with engine().begin() as c:
        if source == "free":
            used = c.execute(sa.select(sa.func.count()).select_from(unlocks).where(
                unlocks.c.user_id == uid, unlocks.c.source == "free",
                unlocks.c.created_at >= _day_start_utc(at))).scalar_one()
            if used >= int(CONFIG["free_unlocks_per_day"]):
                raise QuotaExceeded()
        try:
            c.execute(sa.insert(unlocks).values(user_id=uid, ticker=ticker, horizon=horizon, model_version=model_version,
                                                data_date=data_date, expires_at=expires_at, source=source, created_at=at))
        except sa.exc.IntegrityError:
            pass  # same prediction unlocked twice at once: one row
    return find_active(uid, ticker, horizon, data_date, at) or {}
