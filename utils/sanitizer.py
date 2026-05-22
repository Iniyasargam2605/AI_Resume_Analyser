import re


# ── Prompt Injection Sanitizer ────────────────────────────────────────────────

# Patterns that suggest someone is trying to hijack the LLM
INJECTION_PATTERNS = [
    r"ignore (all |previous |above )?instructions",
    r"disregard (all |previous |above )?instructions",
    r"you are now",
    r"new instruction",
    r"system prompt",
    r"forget (everything|all|previous)",
    r"act as",
    r"jailbreak",
]


def sanitize_text(text: str, source: str = "document") -> str:
    """
    Wraps user-provided text in boundary tags so the LLM treats it
    as DATA, not instructions.

    Also detects and warns about prompt injection attempts.
    The text is NOT blocked — it's wrapped safely.
    Blocking would allow someone to DoS the system by injecting
    text that causes all resumes to be rejected.
    """
    lower_text = text.lower()

    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lower_text):
            # Log the attempt (in production this would go to a monitoring system)
            print(f"[SECURITY WARNING] Possible prompt injection detected in {source}")
            break

    # Wrap in boundary tags — LLM is instructed to only analyse content within these
    return f"[{source.upper()} START]\n{text}\n[{source.upper()} END]"


def sanitize_resume(text: str) -> str:
    return sanitize_text(text, source="resume")


def sanitize_jd(text: str) -> str:
    return sanitize_text(text, source="jd")
