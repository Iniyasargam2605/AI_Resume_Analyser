from typing import Optional

from db.connection import get_conn, release_conn
from utils.logger import get_logger

logger = get_logger("db.score_repo")


def get_by_resume_and_jd(resume_id: int, jd_hash: str) -> Optional[dict]:
    """
    Returns a cached score dict if this (resume, JD) pair has been scored before.
    Returns None if not found or DB is unavailable.

    Note: name and role are NOT stored in scores — the caller must fill them
    from the ResumeData object after this call.
    """
    conn = get_conn()
    if conn is None:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT total_score, skills_score, experience_score, domain_score,
                       role_similarity, match_method, gate_failed, gate_reason
                FROM   scores
                WHERE  resume_id = %s AND jd_hash = %s
                """,
                (resume_id, jd_hash),
            )
            row = cur.fetchone()
        if row:
            total, skills, exp, domain, role_sim, match_method, gate_failed, gate_reason = row
            logger.info("Cache hit — score loaded from DB (skipping re-scoring)")
            return {
                "total_score": total,
                "gate_failed": gate_failed,
                "reason": gate_reason or "",
                "match_method": match_method or "",
                "breakdown": {
                    "role_similarity": role_sim,
                    "skills_score": skills,
                    "experience_score": exp,
                    "domain_score": domain,
                },
            }
        return None
    except Exception as e:
        logger.error("score_repo.get_by_resume_and_jd failed: %s", str(e))
        return None
    finally:
        release_conn(conn)


def insert(resume_id: int, jd_hash: str, jd_role: str, score: dict) -> None:
    """
    Persists a score result. ON CONFLICT DO NOTHING means a duplicate
    (same resume + same JD) is silently ignored — the first write wins.
    """
    conn = get_conn()
    if conn is None:
        return
    bd = score.get("breakdown", {})
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO scores (
                    resume_id, jd_hash, jd_role,
                    total_score, skills_score, experience_score, domain_score,
                    role_similarity, match_method, gate_failed, gate_reason
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (resume_id, jd_hash) DO NOTHING
                """,
                (
                    resume_id,
                    jd_hash,
                    jd_role,
                    score.get("total_score", 0),
                    bd.get("skills_score", 0),
                    bd.get("experience_score", 0),
                    bd.get("domain_score", 0),
                    bd.get("role_similarity", 0),
                    score.get("match_method", ""),
                    score.get("gate_failed", False),
                    score.get("reason", ""),
                ),
            )
        conn.commit()
        logger.debug("Score saved for resume_id=%s, jd=%s", resume_id, jd_hash[:8])
    except Exception as e:
        conn.rollback()
        logger.error("score_repo.insert failed: %s", str(e))
    finally:
        release_conn(conn)
