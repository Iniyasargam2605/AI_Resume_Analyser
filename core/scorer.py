from services.embeddings import get_similarity, get_skills_match_score
from services.llm_extractor import ResumeData, JDRequirements
from utils.logger import get_logger

logger = get_logger("scorer")

# ── Scoring Weights ───────────────────────────────────────────────────────────
WEIGHTS = {
    "skills": 60,
    "experience": 30,
    "domain": 10
}

# ── Thresholds ────────────────────────────────────────────────────────────────
ROLE_TITLE_THRESHOLD = 0.80    # Pass 1: title-to-title direct comparison
ROLE_CONTEXT_THRESHOLD = 0.55  # Pass 2: resume role vs JD about_role description
OVERQUALIFIED_MULTIPLIER = 1.5  # candidate_exp > jd_exp * 1.5 → overqualified


def _role_matches(resume_role: str, jd_role: str, jd_about_role: str) -> tuple[bool, float, str]:
    """
    Dynamic two-pass role matching — no hardcoded synonyms needed.

    Pass 1 — title similarity (strict):
        Compare resume role directly against JD role title.
        Threshold: 0.80  (catches obvious matches like 'Senior ML Engineer' ≈ 'ML Engineer')

    Pass 2 — context similarity (lenient):
        Compare resume role against the JD's full about_role description.
        This is the key dynamic step: the JD itself tells us what the role involves.
        If 'AI Engineer' has high similarity with a description that says
        'work on LLMs, RAG, ML models', it passes — no synonym list needed.
        Threshold: 0.55

    Returns: (passes_gate, title_similarity_score, match_method)
    """
    title_sim = get_similarity(resume_role, jd_role)

    # Pass 1: direct title match
    if title_sim >= ROLE_TITLE_THRESHOLD:
        return True, title_sim, "title_match"

    # Pass 2: role vs JD context description
    context_sim = get_similarity(resume_role, jd_about_role)
    if context_sim >= ROLE_CONTEXT_THRESHOLD:
        logger.debug(
            "Pass 2 context match: '%s' vs JD about_role (context_sim=%.4f, title_sim=%.4f)",
            resume_role, context_sim, title_sim
        )
        return True, title_sim, f"context_match (context_sim={context_sim:.4f})"

    return False, title_sim, "no_match"


# ── Experience Scoring Rubric ─────────────────────────────────────────────────

def score_experience(candidate_exp: int | None, required_exp: int | None) -> float:
    """
    Returns a ratio (0.0 to 1.0) based on experience match.

    Rules (your design from planning):
    - Overqualified (> 1.5x required) → 0.0  (may demand high package)
    - Perfect match (>= required)     → 1.0
    - Close match (within 2 years)    → 0.5  (skills can compensate)
    - Too junior (> 2 years short)    → 0.0
    - JD doesn't specify experience   → 0.5  (benefit of the doubt)
    - Resume doesn't state experience → 0.3  (slight penalty, unknown)
    """
    if required_exp is None:
        return 0.5  # JD didn't specify — give neutral score
    if candidate_exp is None:
        return 0.3  # Resume didn't state — slight penalty
    if candidate_exp > required_exp * OVERQUALIFIED_MULTIPLIER:
        return 0.0
    elif candidate_exp >= required_exp:
        return 1.0
    elif candidate_exp >= required_exp - 2:
        return 0.5
    else:
        return 0.0


# ── Main Scoring Function ─────────────────────────────────────────────────────

def score_resume(resume: ResumeData, jd: JDRequirements) -> dict:
    """
    Scores a single resume against a JD.
    Returns a score dict with breakdown for transparency.
    """

    # HARD GATE: If role couldn't be extracted, reject cleanly
    if not resume.role:
        reason = "Could not extract role from resume — PDF may be image-only, corrupted, or unreadable."
        logger.warning("[GATE FAIL] %s — %s", resume.name or "Unknown", reason)
        return {
            "name": resume.name or "Unknown",
            "role": "Unknown",
            "total_score": 0,
            "gate_failed": True,
            "reason": reason,
            "breakdown": {}
        }

    # HARD GATE: Role must match semantically (two-pass dynamic check)
    passes, role_similarity, match_method = _role_matches(
        resume.role, jd.role, jd.about_role
    )

    if not passes:
        reason = (
            f"Role mismatch: '{resume.role}' vs JD role '{jd.role}' "
            f"(title_similarity: {role_similarity:.4f})"
        )
        logger.warning("[GATE FAIL] %s — %s", resume.name or "Unknown", reason)
        return {
            "name": resume.name or "Unknown",
            "role": resume.role,
            "total_score": 0,
            "gate_failed": True,
            "reason": reason,
            "breakdown": {}
        }

    logger.debug("Role gate passed for '%s' via %s", resume.role, match_method)

    # SKILLS SCORE (60 points)
    required_skills = jd.desirable_skills or []
    skills_ratio = get_skills_match_score(required_skills, resume.skills) if required_skills else 0.5
    skills_score = round(skills_ratio * WEIGHTS["skills"], 2)

    # EXPERIENCE SCORE (30 points)
    exp_ratio = score_experience(resume.experience_years, jd.experience_years)
    exp_score = round(exp_ratio * WEIGHTS["experience"], 2)

    # DOMAIN SCORE (10 points)
    domain_similarity = get_similarity(resume.domain, jd.about_role) if resume.domain else 0.0
    domain_score = round(domain_similarity * WEIGHTS["domain"], 2)

    total = round(skills_score + exp_score + domain_score, 2)

    candidate_name = resume.name or "Unknown"
    logger.info(
        "Scored '%s' (%s): total=%.2f | skills=%.2f | exp=%.2f | domain=%.2f | role_sim=%.4f | match=%s",
        candidate_name, resume.role, total,
        skills_score, exp_score, domain_score, role_similarity, match_method
    )

    return {
        "name": candidate_name,
        "role": resume.role,
        "total_score": total,
        "gate_failed": False,
        "breakdown": {
            "role_similarity": role_similarity,
            "skills_score": skills_score,
            "experience_score": exp_score,
            "domain_score": domain_score
        }
    }
