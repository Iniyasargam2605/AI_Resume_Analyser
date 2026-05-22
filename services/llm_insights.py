from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import List


# ── Output Schema ─────────────────────────────────────────────────────────────

class ResumeInsights(BaseModel):
    strengths: List[str] = Field(description="3 key strengths of this candidate for the role")
    gaps: List[str] = Field(description="2-3 gaps or missing requirements for the role")
    summary: str = Field(description="2 sentence human-readable verdict on this candidate")


# ── Prompt ────────────────────────────────────────────────────────────────────

INSIGHTS_PROMPT = PromptTemplate(
    input_variables=["candidate_name", "candidate_role", "candidate_skills",
                     "candidate_experience", "candidate_domain",
                     "jd_role", "jd_experience", "jd_skills", "jd_about",
                     "skills_score", "exp_score", "domain_score", "total_score"],
    template="""
You are an expert technical recruiter writing a candidate evaluation report.

CANDIDATE PROFILE:
- Name: {candidate_name}
- Role: {candidate_role}
- Experience: {candidate_experience} years
- Skills: {candidate_skills}
- Domain: {candidate_domain}

JOB REQUIREMENTS:
- Role: {jd_role}
- Required Experience: {jd_experience} years
- About the Role: {jd_about}
- Required Skills: {jd_skills}

MATCH SCORES (already computed — use these as context, do not recalculate):
- Skills match: {skills_score}/60
- Experience match: {exp_score}/30
- Domain match: {domain_score}/10
- Total: {total_score}/100

Based on the above, provide:
1. 3 specific strengths of this candidate for THIS role
2. 2-3 specific gaps or missing requirements
3. A 2-sentence verdict summarising fit

Be specific. Reference actual skills and experience. Do not be generic.

{format_instructions}
"""
)


# ── Chain ─────────────────────────────────────────────────────────────────────

def generate_insights(score_result: dict, jd) -> ResumeInsights:
    """
    RAG-style: pre-computed scores + structured candidate/JD data
    are INJECTED into the prompt as context.

    The LLM doesn't re-analyse the resume — it reasons over
    already-extracted, already-scored structured data.
    This is faster, cheaper, and more accurate than sending raw text.
    """
    parser = PydanticOutputParser(pydantic_object=ResumeInsights)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

    chain = (
        INSIGHTS_PROMPT.partial(format_instructions=parser.get_format_instructions())
        | llm
        | parser
    )

    breakdown = score_result.get("breakdown", {})

    return chain.invoke({
        "candidate_name": score_result["name"],
        "candidate_role": score_result["role"],
        "candidate_skills": score_result.get("skills", "N/A"),
        "candidate_experience": score_result.get("experience_years", "N/A"),
        "candidate_domain": score_result.get("domain", "N/A"),
        "jd_role": jd.role,
        "jd_experience": jd.experience_years,
        "jd_about": jd.about_role,
        "jd_skills": ", ".join(jd.desirable_skills or []),
        "skills_score": breakdown.get("skills_score", 0),
        "exp_score": breakdown.get("experience_score", 0),
        "domain_score": breakdown.get("domain_score", 0),
        "total_score": score_result["total_score"]
    })


def generate_insights_for_top_n(top_n: list, jd) -> list:
    """
    Generates insights for top N resumes only.
    Failed extractions are skipped gracefully.
    """
    results = []
    for resume in top_n:
        try:
            insights = generate_insights(resume, jd)
            results.append({**resume, "insights": insights})
        except Exception as e:
            results.append({**resume, "insights": None, "insights_error": str(e)})
    return results
