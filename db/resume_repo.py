import json
from typing import Optional

from services.llm_extractor import ResumeData
from db.connection import get_conn, release_conn
from utils.logger import get_logger

logger = get_logger("db.resume_repo")


def get_by_hash(file_hash: str) -> tuple[Optional[int], Optional[ResumeData]]:
    """
    Looks up a resume by its file SHA-256 hash.

    Returns (resume_id, ResumeData) if found — the LLM extraction step
    can be skipped entirely.
    Returns (None, None) if not in DB or DB is unavailable.
    """
    conn = get_conn()
    if conn is None:
        return None, None
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, name, role, experience_years, skills, domain
                FROM   resumes
                WHERE  file_hash = %s
                """,
                (file_hash,),
            )
            row = cur.fetchone()
        if row:
            resume_id, name, role, experience_years, skills, domain = row
            logger.info("Cache hit — resume '%s' loaded from DB (skipping LLM extraction)", name or file_hash[:8])
            return resume_id, ResumeData(
                name=name,
                role=role,
                experience_years=experience_years,
                skills=skills,
                domain=domain,
            )
        return None, None
    except Exception as e:
        logger.error("resume_repo.get_by_hash failed: %s", str(e))
        return None, None
    finally:
        release_conn(conn)


def upsert(file_hash: str, file_name: str, resume: ResumeData) -> Optional[int]:
    """
    Inserts a new resume row, or updates it if the hash already exists.
    Returns the row id, or None if the write failed.

    ON CONFLICT DO UPDATE ensures a re-upload of the same file (same hash)
    refreshes the extracted data rather than silently skipping.
    """
    conn = get_conn()
    if conn is None:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO resumes
                    (file_hash, file_name, name, role, experience_years, skills, domain)
                VALUES
                    (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (file_hash) DO UPDATE SET
                    name             = EXCLUDED.name,
                    role             = EXCLUDED.role,
                    experience_years = EXCLUDED.experience_years,
                    skills           = EXCLUDED.skills,
                    domain           = EXCLUDED.domain
                RETURNING id
                """,
                (
                    file_hash,
                    file_name,
                    resume.name,
                    resume.role,
                    resume.experience_years,
                    json.dumps(resume.skills),
                    resume.domain,
                ),
            )
            row = cur.fetchone()
        conn.commit()
        resume_id = row[0] if row else None
        logger.debug("Saved resume '%s' → DB id=%s", resume.name, resume_id)
        return resume_id
    except Exception as e:
        conn.rollback()
        logger.error("resume_repo.upsert failed: %s", str(e))
        return None
    finally:
        release_conn(conn)
