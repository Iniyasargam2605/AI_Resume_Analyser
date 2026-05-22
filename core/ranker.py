TOP_N = 5  # hardcoded for now — configurable per company in future


def rank_resumes(score_results: list) -> dict:
    """
    Sorts scored resumes and separates them into:
    - ranked: top N resumes that passed the role gate
    - rejected: resumes that failed the role gate
    - top_n: top 5 only (these go to LLM insights — lazy evaluation)

    Input:  list of score dicts from scorer.py
    Output: dict with ranked, rejected, top_n
    """

    # Separate gate failures from valid candidates
    passed = [r for r in score_results if not r["gate_failed"]]
    rejected = [r for r in score_results if r["gate_failed"]]

    # Sort passed candidates by total_score descending
    ranked = sorted(passed, key=lambda x: x["total_score"], reverse=True)

    # Lazy evaluation — only top N go to LLM insights
    top_n = ranked[:TOP_N]

    return {
        "ranked": ranked,       # all passed candidates, sorted
        "rejected": rejected,   # role gate failures
        "top_n": top_n          # only these get LLM insights
    }
