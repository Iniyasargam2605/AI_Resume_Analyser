import re

from services.llm_extractor import ResumeData, JDRequirements
from utils.logger import get_logger

logger = get_logger("validators")

# ── Pre-LLM Resume Content Check ──────────────────────────────────────────────

RESUME_SECTION_KEYWORDS = [
    "experience", "education", "skills", "projects",
    "certifications", "summary", "objective", "employment",
    "qualifications", "achievements", "work history"
]

def is_likely_resume(text: str) -> tuple[bool, str]:
    """
    Heuristic check BEFORE sending text to LLM.
    Saves API cost by rejecting non-resume documents early.

    Uses a signal-based approach — needs at least 2 of 4 signals:
      1. Has email address (contact info)
      2. Has phone number (contact info)
      3. Has 2+ resume section keywords
      4. Has enough text to be a real resume (>200 chars)

    Returns: (is_resume: bool, reason: str)
    """
    signals = 0
    reasons = []

    text_lower = text.lower()

    # Signal 1: Email address
    if re.search(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", text):
        signals += 1
        reasons.append("has email")

    # Signal 2: Phone number (handles +91, (123), plain 10-digit, etc.)
    if re.search(r"(\+?\d[\d\s\-().]{7,}\d)", text):
        signals += 1
        reasons.append("has phone")

    # Signal 3: At least 2 resume section keywords present
    matched_keywords = [kw for kw in RESUME_SECTION_KEYWORDS if kw in text_lower]
    if len(matched_keywords) >= 2:
        signals += 1
        reasons.append(f"has sections: {', '.join(matched_keywords[:3])}")

    # Signal 4: Minimum text length (200 chars = ~40 words)
    if len(text.strip()) >= 200:
        signals += 1
        reasons.append("sufficient length")

    if signals >= 2:
        return True, f"Looks like a resume ({'; '.join(reasons)})"
    else:
        return False, (
            f"Does not appear to be a resume (only {signals}/4 signals matched). "
            f"Missing: contact info, resume section keywords, or sufficient content."
        )



# ── JD Validation ─────────────────────────────────────────────────────────────

def validate_jd(jd: JDRequirements) -> dict:
    """
    Validates extracted JD content before scoring begins.
    JD is the source of truth — if it's incomplete, scoring is meaningless.

    Returns: {"valid": bool, "warnings": list, "errors": list}
    Errors block scoring. Warnings are shown to the user but don't block.
    """
    errors = []
    warnings = []

    # Hard blocks — scoring cannot proceed without these
    if not jd.role or len(jd.role.strip()) < 2:
        errors.append("JD must specify a job role.")

    if not jd.experience_years or jd.experience_years <= 0:
        errors.append("JD must specify required years of experience.")

    if not jd.about_role or len(jd.about_role.strip()) < 20:
        errors.append("JD role description is too vague or missing.")

    # Soft warnings — scoring proceeds but user is informed
    if not jd.desirable_skills:
        warnings.append(
            "No skills found in JD. Skills scoring will use 50% benefit of the doubt."
        )
    elif len(jd.desirable_skills) < 2:
        warnings.append("Only one skill found in JD. Skills scoring may be inaccurate.")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings
    }


# ── Resume Validation ─────────────────────────────────────────────────────────

def validate_resume(resume: ResumeData) -> dict:
    """
    Validates extracted resume content.
    Soft validation only — a resume with missing domain still gets scored.
    """
    warnings = []

    if not resume.skills:
        warnings.append(f"No skills found in resume for {resume.name}.")

    if not resume.domain:
        warnings.append(f"Could not determine domain for {resume.name}. Domain score will be 0.")

    if resume.experience_years is None or resume.experience_years <= 0:
        warnings.append(f"Could not determine experience for {resume.name}. Experience score will be 0.")

    return {
        "valid": True,  # resumes never hard-block, just score lower
        "warnings": warnings
    }
