import os
import psycopg2
from psycopg2 import pool

from utils.logger import get_logger

logger = get_logger("db.connection")

_pool = None


def init_pool() -> None:
    """
    Initialises a psycopg2 SimpleConnectionPool (1–5 connections).
    Reads credentials from environment variables.
    If the DB is unreachable the pool stays None and all repo calls
    become silent no-ops — the app keeps working without persistence.
    """
    global _pool
    if _pool is not None:
        return
    try:
        _pool = psycopg2.pool.SimpleConnectionPool(
            minconn=1,
            maxconn=5,
            host=os.getenv("POSTGRES_HOST", "localhost"),
            port=int(os.getenv("POSTGRES_PORT", "5432")),
            dbname=os.getenv("POSTGRES_DB", "resume_analyser"),
            user=os.getenv("POSTGRES_USER", "postgres"),
            password=os.getenv("POSTGRES_PASSWORD", ""),
        )
        logger.info("PostgreSQL connection pool ready.")
    except Exception as e:
        logger.warning("PostgreSQL unavailable — running without persistence. (%s)", str(e))
        _pool = None


def get_conn():
    """Returns a connection from the pool, or None if DB is unavailable."""
    if _pool is None:
        return None
    try:
        return _pool.getconn()
    except Exception as e:
        logger.error("Could not get DB connection: %s", str(e))
        return None


def release_conn(conn) -> None:
    """Returns a connection back to the pool."""
    if _pool and conn:
        try:
            _pool.putconn(conn)
        except Exception:
            pass


def is_available() -> bool:
    return _pool is not None
