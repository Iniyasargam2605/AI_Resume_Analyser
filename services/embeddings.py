from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import streamlit as st

# ── Model Loading ─────────────────────────────────────────────────────────────

@st.cache_resource
def load_embedding_model():
    """
    Loads the embedding model ONCE and caches it for the app lifetime.
    Without @st.cache_resource, this would reload on every user interaction.
    """
    return SentenceTransformer("all-MiniLM-L6-v2")


# ── Core Similarity Functions ─────────────────────────────────────────────────

def get_similarity(text1: str, text2: str) -> float:
    """
    Returns cosine similarity between two text strings.
    Used for: role matching, domain matching.
    Returns a float between 0.0 (no match) and 1.0 (identical meaning).
    """
    model = load_embedding_model()
    embeddings = model.encode([text1, text2])
    score = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    return round(float(score), 4)


def get_skills_match_score(required_skills: list, candidate_skills: list) -> float:
    """
    Compares two lists of skills using batch embedding similarity.
    For each required skill, finds the best matching candidate skill.
    Returns a ratio: matched_skills / total_required_skills

    Example:
        required  = ["Machine Learning", "AWS", "Spark"]
        candidate = ["ML", "Amazon Web Services", "Kafka"]
        → all 3 match semantically → returns 1.0
    """
    if not required_skills or not candidate_skills:
        return 0.0

    model = load_embedding_model()

    # Encode both lists in one batch call (efficient)
    req_embeddings = model.encode(required_skills)
    cand_embeddings = model.encode(candidate_skills)

    # similarity_matrix[i][j] = similarity between required[i] and candidate[j]
    similarity_matrix = cosine_similarity(req_embeddings, cand_embeddings)

    SKILL_MATCH_THRESHOLD = 0.75  # "ML" and "Machine Learning" score ~0.85

    matched = 0
    for i, req_skill in enumerate(required_skills):
        best_match_score = np.max(similarity_matrix[i])
        if best_match_score >= SKILL_MATCH_THRESHOLD:
            matched += 1

    return round(matched / len(required_skills), 4)
