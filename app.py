import streamlit as st
import os
import hashlib
import tempfile

from core.ingestion import load_multiple_documents
from core.scorer import score_resume
from core.ranker import rank_resumes
from services.llm_extractor import extract_resume, extract_jd
from services.llm_insights import generate_insights_for_top_n
from utils.validators import validate_jd, validate_resume, is_likely_resume
from utils.sanitizer import sanitize_resume, sanitize_jd
from utils.logger import get_logger
from db.connection import init_pool, is_available
from db.schema import create_tables
import db.resume_repo as resume_repo
import db.score_repo as score_repo

logger = get_logger("app")

# Initialise DB once at startup — if unavailable the app runs without persistence
init_pool()
create_tables()

# -- Page Config ---------------------------------------------------------------

st.set_page_config(page_title="AI Resume Analyser", page_icon="", layout="wide")

# -- Custom CSS ----------------------------------------------------------------

st.markdown("""
<style>
    [data-testid="stSidebar"] { background-color: #1a1a2e; }
    [data-testid="stSidebar"] * { color: #ffffff !important; }
    .rank-badge {
        background: #667eea; color: white; border-radius: 50%;
        width: 32px; height: 32px; display: inline-flex;
        align-items: center; justify-content: center;
        font-weight: bold; font-size: 14px; margin-right: 8px;
    }
    .strength-pill {
        background: #e8f5e9; color: #2e7d32; border-radius: 20px;
        padding: 4px 12px; display: inline-block; margin: 3px; font-size: 13px;
    }
    .gap-pill {
        background: #fff3e0; color: #e65100; border-radius: 20px;
        padding: 4px 12px; display: inline-block; margin: 3px; font-size: 13px;
    }
    .score-row {
        display: flex; justify-content: space-between;
        font-size: 13px; margin-bottom: 2px;
    }
</style>
""", unsafe_allow_html=True)

# -- Sidebar -------------------------------------------------------------------

with st.sidebar:
    st.markdown("## AI Analyser")
    st.markdown("---")
    st.markdown("### Navigation")
    st.markdown("**Dashboard**")
    st.markdown("Candidate Pool")
    st.markdown("Job Templates")
    st.markdown("AI Insights")
    st.markdown("---")
    st.caption("Upload resumes + a job description to get AI-powered candidate ranking.")
    st.markdown("---")
    st.caption("v1.0 - Powered by LangChain + OpenAI")

# -- Header --------------------------------------------------------------------

st.markdown("""
<div style="background:linear-gradient(135deg,#667eea,#764ba2);padding:24px 32px;
border-radius:12px;color:white;margin-bottom:24px;">
<h2 style="margin:0;color:white;">Analysis Dashboard</h2>
<p style="margin:4px 0 0 0;opacity:0.85;">
Upload candidate resumes to match against your job requirements using AI analysis.</p>
</div>
""", unsafe_allow_html=True)

# -- Input Section -------------------------------------------------------------

input_col, jd_col = st.columns([1.2, 1])

with input_col:
    st.markdown("#### Resume Upload")
    uploaded_files = st.file_uploader(
        "Supports PDF, DOCX (Max 50 files, 5MB each)",
        type=["pdf", "docx"],
        accept_multiple_files=True
    )
    if uploaded_files:
        st.caption(f"{len(uploaded_files)} file(s) ready for analysis")

with jd_col:
    st.markdown("#### Job Description")
    jd_text_input = st.text_area(
        "Paste the job description here...",
        height=180,
        placeholder="We are looking for a Senior Data Engineer with 5+ years experience..."
    )
    st.markdown("<center>OR</center>", unsafe_allow_html=True)
    jd_file = st.file_uploader("Upload JD Document", type=["pdf", "docx"], key="jd")

st.markdown("")
run_button = st.button("Run Match Analysis", type="primary", use_container_width=True)

# -- Pipeline ------------------------------------------------------------------

if run_button:

    if not uploaded_files:
        st.error("Please upload at least one resume.")
        st.stop()

    if not jd_text_input.strip() and not jd_file:
        st.error("Please provide a job description (text or file).")
        st.stop()

    progress_bar = st.progress(0, text="Starting analysis...")

    with st.spinner(""):

        # Step 1: JD text
        progress_bar.progress(10, text="Reading job description...")
        if jd_text_input.strip():
            raw_jd_text = jd_text_input.strip()
        else:
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(jd_file.name)[-1]) as f:
                f.write(jd_file.read())
                jd_path = f.name
            from core.ingestion import load_document
            raw_jd_text = load_document(jd_path)["content"]
            os.unlink(jd_path)

        # Step 2: Extract + validate JD
        progress_bar.progress(20, text="Extracting job requirements...")
        try:
            jd_data = extract_jd(sanitize_jd(raw_jd_text))
        except Exception as e:
            logger.error("Failed to parse job description: %s", str(e))
            st.error(f"Failed to parse job description: {e}")
            st.stop()

        jd_validation = validate_jd(jd_data)
        if not jd_validation["valid"]:
            for err in jd_validation["errors"]:
                st.error(f"JD Error: {err}")
            st.stop()
        for warning in jd_validation["warnings"]:
            st.warning(f"JD Warning: {warning}")

        # Step 3: Save temp files
        progress_bar.progress(35, text="Loading resume files...")
        temp_paths = []
        for file in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.name)[-1]) as f:
                f.write(file.read())
                temp_paths.append(f.name)

        # Step 4: Ingest
        ingestion_result = load_multiple_documents(temp_paths)
        for path in temp_paths:
            os.unlink(path)

        if ingestion_result["failed"]:
            for fail in ingestion_result["failed"]:
                logger.warning("Could not read '%s': %s", fail['file_name'], fail['error'])
                st.warning(f"Could not read '{fail['file_name']}': {fail['error']}")

        if not ingestion_result["successful"]:
            st.error("No resumes could be loaded.")
            st.stop()

        # Step 5: Extract + score (with DB caching)
        progress_bar.progress(55, text=f"Analysing {len(ingestion_result['successful'])} resumes...")

        # Hash the raw JD text — same JD = same hash = reuse cached scores
        jd_hash = hashlib.sha256(raw_jd_text.encode()).hexdigest()

        score_results = []
        for doc in ingestion_result["successful"]:
            try:
                file_hash = doc["file_hash"]

                # ── Pre-LLM content guard ─────────────────────────────────
                is_resume, content_reason = is_likely_resume(doc["content"])
                if not is_resume:
                    logger.warning("Skipping '%s': %s", doc["file_name"], content_reason)
                    st.warning(f"⚠️ **{doc['file_name']}** skipped — {content_reason}")
                    continue

                # ── Resume cache check ────────────────────────────────────
                resume_id, resume_data = resume_repo.get_by_hash(file_hash)

                if resume_data:
                    logger.info("Resume cache hit: '%s' — LLM extraction skipped", doc["file_name"])
                else:
                    resume_data = extract_resume(sanitize_resume(doc["content"]))
                    resume_id = resume_repo.upsert(file_hash, doc["file_name"], resume_data)

                validation = validate_resume(resume_data)
                for w in validation["warnings"]:
                    st.warning(w)

                # ── Score cache check ─────────────────────────────────────
                score = None
                if resume_id is not None:
                    score = score_repo.get_by_resume_and_jd(resume_id, jd_hash)

                if score:
                    # Rehydrate fields not stored in scores table
                    score["name"] = resume_data.name or "Unknown"
                    score["role"] = resume_data.role
                    logger.info("Score cache hit: '%s' — re-scoring skipped", doc["file_name"])
                else:
                    score = score_resume(resume_data, jd_data)
                    if resume_id is not None:
                        score_repo.insert(resume_id, jd_hash, jd_data.role, score)

                score["skills"] = resume_data.skills
                score["experience_years"] = resume_data.experience_years
                score["domain"] = resume_data.domain
                score_results.append(score)

            except Exception as e:
                logger.error("Could not process '%s': %s", doc['file_name'], str(e))
                st.warning(f"Could not process '{doc['file_name']}': {e}")

        if not score_results:
            st.error("No resumes could be analysed.")
            st.stop()

        # Step 6: Rank
        progress_bar.progress(75, text="Ranking candidates...")
        ranked_output = rank_resumes(score_results)

        # Step 7: Insights (lazy - top N only)
        progress_bar.progress(88, text="Generating AI insights for top candidates...")
        top_n_with_insights = generate_insights_for_top_n(ranked_output["top_n"], jd_data)

        progress_bar.progress(100, text="Analysis complete!")

        # Log summary
        logger.info(
            "Analysis complete — %d analysed, %d passed role gate, %d rejected",
            len(score_results), len(ranked_output["ranked"]), len(ranked_output["rejected"])
        )
        for rejected in ranked_output["rejected"]:
            logger.warning(
                "[REJECTED] %s (%s) — %s",
                rejected.get("name", "Unknown"), rejected.get("role", "?"), rejected.get("reason", "")
            )

    # -- Results ---------------------------------------------------------------

    st.markdown("---")

    # Summary metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Resumes Analysed", len(score_results))
    m2.metric("Passed Role Gate", len(ranked_output["ranked"]))
    m3.metric("Role Mismatch", len(ranked_output["rejected"]))
    m4.metric("Top Fit Score", f"{top_n_with_insights[0]['total_score']}/100" if top_n_with_insights else "N/A")

    st.markdown("---")

    # JD Summary
    with st.expander("View Parsed Job Description", expanded=False):
        jc1, jc2 = st.columns(2)
        with jc1:
            st.markdown(f"**Role:** {jd_data.role}")
            st.markdown(f"**Required Experience:** {jd_data.experience_years} years")
        with jc2:
            st.markdown("**Skills Required:**")
            if jd_data.desirable_skills:
                st.markdown(" ".join([f"`{s}`" for s in jd_data.desirable_skills]))
        st.markdown(f"**About the Role:** {jd_data.about_role}")

    # Top Candidates
    st.markdown(f"### Top {len(top_n_with_insights)} Candidates")
    st.caption(f"Detailed breakdown for **{jd_data.role}**")

    for i, candidate in enumerate(top_n_with_insights):
        breakdown = candidate.get("breakdown", {})
        skills_score = breakdown.get("skills_score", 0)
        exp_score = breakdown.get("experience_score", 0)
        domain_score = breakdown.get("domain_score", 0)
        total_score = candidate["total_score"]
        verdict = "Strong Match" if total_score >= 75 else "Partial Match" if total_score >= 50 else "Weak Match"
        verdict_color = "#2e7d32" if total_score >= 75 else "#1565c0" if total_score >= 50 else "#e65100"

        with st.container(border=True):
            left, right = st.columns([3, 1])

            with left:
                st.markdown(
                    f'<span class="rank-badge">{i+1}</span>'
                    f'<strong style="font-size:18px">{candidate["name"]}</strong>'
                    f' &nbsp; <span style="color:#666">{candidate["role"]}</span>',
                    unsafe_allow_html=True
                )
                st.markdown(
                    f"Domain: `{candidate.get('domain', 'N/A')}` "
                    f"| Experience: `{candidate.get('experience_years', 'N/A')} years`"
                )
                st.markdown("")
                st.markdown("**Requirement Matching**")

                sc1, sc2, sc3 = st.columns(3)
                with sc1:
                    st.markdown(f'<div class="score-row"><span>Skills</span><span>{skills_score:.0f}/60</span></div>', unsafe_allow_html=True)
                    st.progress(int((skills_score / 60) * 100))
                with sc2:
                    st.markdown(f'<div class="score-row"><span>Experience</span><span>{exp_score:.0f}/30</span></div>', unsafe_allow_html=True)
                    st.progress(int((exp_score / 30) * 100))
                with sc3:
                    st.markdown(f'<div class="score-row"><span>Domain</span><span>{domain_score:.0f}/10</span></div>', unsafe_allow_html=True)
                    st.progress(int((domain_score / 10) * 100))

                if candidate.get("insights"):
                    st.markdown("")
                    str_col, gap_col = st.columns(2)
                    with str_col:
                        st.markdown("**Key Strengths**")
                        for s in candidate["insights"].strengths:
                            st.markdown(f'<span class="strength-pill">+ {s}</span>', unsafe_allow_html=True)
                    with gap_col:
                        st.markdown("**Identified Gaps**")
                        for g in candidate["insights"].gaps:
                            st.markdown(f'<span class="gap-pill">- {g}</span>', unsafe_allow_html=True)
                    st.markdown("")
                    st.info(candidate["insights"].summary)

            with right:
                st.markdown(f"""
                <div style="text-align:center;padding-top:10px;">
                    <div style="background:linear-gradient(135deg,#667eea,#764ba2);
                    color:white;border-radius:50%;width:100px;height:100px;
                    display:flex;flex-direction:column;align-items:center;
                    justify-content:center;margin:auto;font-size:28px;font-weight:bold;
                    box-shadow:0 4px 15px rgba(102,126,234,0.4);">
                        {total_score}
                        <span style="font-size:10px;font-weight:normal;letter-spacing:1px;">FIT SCORE</span>
                    </div>
                    <div style="margin-top:8px;font-size:13px;color:{verdict_color};font-weight:600;text-align:center;">
                        {verdict}
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # Rejected
    if ranked_output["rejected"]:
        st.markdown("---")
        with st.expander(f"{len(ranked_output['rejected'])} Candidates - Role Mismatch"):
            for r in ranked_output["rejected"]:
                st.markdown(f"- **{r['name']}** ({r['role']}) - {r['reason']}")
