from db.connection import get_conn, release_conn
from utils.logger import get_logger

logger = get_logger("db.schema")

# ── DDL statements ────────────────────────────────────────────────────────────

_CREATE_RESUMES = """
CREATE TABLE IF NOT EXISTS resumes (
    id               SERIAL PRIMARY KEY,
    file_hash        VARCHAR(64)  UNIQUE NOT NULL,
    file_name        VARCHAR(255) NOT NULL,
    name             VARCHAR(255),
    role             VARCHAR(255),
    experience_years INTEGER,
    skills           JSONB,
    domain           VARCHAR(255),
    created_at       TIMESTAMP DEFAULT NOW()
);
"""

# One score row per (resume, JD) pair — UNIQUE prevents duplicate inserts
_CREATE_SCORES = """
CREATE TABLE IF NOT EXISTS scores (
    id               SERIAL PRIMARY KEY,
    resume_id        INTEGER REFERENCES resumes(id) ON DELETE CASCADE,
    jd_hash          VARCHAR(64)  NOT NULL,
    jd_role          VARCHAR(255) NOT NULL,
    total_score      FLOAT,
    skills_score     FLOAT,
    experience_score FLOAT,
    domain_score     FLOAT,
    role_similarity  FLOAT,
    match_method     VARCHAR(100),
    gate_failed      BOOLEAN DEFAULT FALSE,
    gate_reason      TEXT,
    created_at       TIMESTAMP DEFAULT NOW(),
    UNIQUE (resume_id, jd_hash)
);
"""


def create_tables() -> None:
    """
    Creates the resumes and scores tables if they do not already exist.
    Safe to call on every app start — idempotent.
    """
    conn = get_conn()
    if conn is None:
        return
    try:
        with conn.cursor() as cur:
            cur.execute(_CREATE_RESUMES)
            cur.execute(_CREATE_SCORES)
        conn.commit()
        logger.info("Database tables verified.")
    except Exception as e:
        conn.rollback()
        logger.error("Failed to create tables: %s", str(e))
    finally:
        release_conn(conn)
