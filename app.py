"""
Streamlit UI for the job-match agent.
Run with: streamlit run app.py
"""

import re
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from src.agent import evaluate_job
from src.rag import build_retriever

st.set_page_config(page_title="Job Fit Evaluator", page_icon="🎯", layout="wide")

st.markdown("""
<style>
/* General */
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 2rem; padding-bottom: 2rem; }

/* Profile card */
.profile-card {
    background: #0f172a;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    color: #e2e8f0;
    margin-bottom: 1rem;
}
.profile-card h3 { margin: 0 0 4px; font-size: 1.1rem; color: #f8fafc; }
.profile-card .role { font-size: 0.82rem; color: #94a3b8; margin-bottom: 12px; }
.tag {
    display: inline-block;
    background: #1e293b;
    color: #7dd3fc;
    border-radius: 6px;
    padding: 2px 9px;
    font-size: 0.75rem;
    margin: 2px 3px 2px 0;
}

/* Score badge */
.score-badge {
    font-size: 3rem;
    font-weight: 800;
    text-align: center;
    padding: 1rem;
    border-radius: 12px;
    margin-bottom: 1rem;
}
.score-high { background: #dcfce7; color: #15803d; }
.score-mid  { background: #fef9c3; color: #92400e; }
.score-low  { background: #fee2e2; color: #991b1b; }

/* Verdict pill */
.verdict {
    display: inline-block;
    border-radius: 999px;
    padding: 4px 16px;
    font-weight: 600;
    font-size: 0.9rem;
    margin-bottom: 1rem;
}
.verdict-apply   { background: #dcfce7; color: #166534; }
.verdict-caveats { background: #fef9c3; color: #854d0e; }
.verdict-skip    { background: #fee2e2; color: #991b1b; }

/* Section headers */
.section-label {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: .08em;
    text-transform: uppercase;
    color: #64748b;
    margin: 1rem 0 4px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# RAG warm-up
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Indexing CV...")
def get_retriever():
    return build_retriever()

get_retriever()

# ---------------------------------------------------------------------------
# Layout: left column = profile + input / right column = results
# ---------------------------------------------------------------------------

left, right = st.columns([1, 1], gap="large")

with left:
    # Profile card
    st.markdown("""
    <div class="profile-card">
        <h3>Floryne Pierson</h3>
        <div class="role">AI Product Builder · Product Owner · South-East France · Remote</div>
        <span class="tag">LangGraph</span>
        <span class="tag">Anthropic Claude</span>
        <span class="tag">MCP servers</span>
        <span class="tag">RAG / Chroma</span>
        <span class="tag">Python</span>
        <span class="tag">Node.js</span>
        <span class="tag">SQL / PostgreSQL</span>
        <span class="tag">Power BI</span>
        <span class="tag">Product direction</span>
        <span class="tag">AI product integration</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### Paste a job description")
    job_description = st.text_area(
        label="job_description",
        label_visibility="collapsed",
        height=320,
        placeholder="Paste the full job posting here...",
    )
    run = st.button("Evaluate fit →", type="primary", disabled=not job_description.strip(), use_container_width=True)

# ---------------------------------------------------------------------------
# Parse agent output into sections
# ---------------------------------------------------------------------------

def parse_result(text: str) -> dict:
    """Extract SCORE, STRENGTHS, GAPS, VERDICT from agent output."""
    out = {}

    m = re.search(r"SCORE[:\s]+(\d+(?:\.\d+)?)\s*/?\s*10?", text, re.I)
    out["score"] = float(m.group(1)) if m else None

    m = re.search(r"VERDICT[:\s]+(.+?)(?:\n|$)", text, re.I)
    out["verdict"] = m.group(1).strip() if m else None

    m = re.search(r"STRENGTHS[:\s]+(.*?)(?=GAPS|VERDICT|$)", text, re.I | re.S)
    out["strengths"] = m.group(1).strip() if m else None

    m = re.search(r"GAPS[:\s]+(.*?)(?=VERDICT|SCORE|$)", text, re.I | re.S)
    out["gaps"] = m.group(1).strip() if m else None

    out["raw"] = text
    return out


def verdict_class(verdict: str | None) -> str:
    if not verdict:
        return "verdict-apply"
    v = verdict.lower()
    if "skip" in v:
        return "verdict-skip"
    if "caveat" in v:
        return "verdict-caveats"
    return "verdict-apply"


def score_class(score: float | None) -> str:
    if score is None:
        return "score-mid"
    if score >= 7:
        return "score-high"
    if score >= 4:
        return "score-mid"
    return "score-low"


# ---------------------------------------------------------------------------
# Results panel
# ---------------------------------------------------------------------------

with right:
    st.markdown("#### Assessment")

    if run and job_description.strip():
        with st.spinner("Agent running — analyzing job, retrieving CV context, scoring fit..."):
            try:
                raw = evaluate_job(job_description)
            except Exception as e:
                st.error(f"Error: {e}")
                st.stop()

        parsed = parse_result(raw)

        # Score
        sc = parsed["score"]
        score_label = f"{sc:.0f} / 10" if sc is not None else "—"
        st.markdown(
            f'<div class="score-badge {score_class(sc)}">{score_label}</div>',
            unsafe_allow_html=True,
        )

        # Verdict
        if parsed["verdict"]:
            st.markdown(
                f'<span class="verdict {verdict_class(parsed["verdict"])}">{parsed["verdict"]}</span>',
                unsafe_allow_html=True,
            )

        # Strengths
        if parsed["strengths"]:
            st.markdown('<div class="section-label">Strengths</div>', unsafe_allow_html=True)
            st.markdown(parsed["strengths"])

        # Gaps
        if parsed["gaps"]:
            st.markdown('<div class="section-label">Gaps</div>', unsafe_allow_html=True)
            st.markdown(parsed["gaps"])

        # Full output (collapsed)
        with st.expander("Full agent output"):
            st.markdown(parsed["raw"])

    else:
        st.markdown(
            "<p style='color:#94a3b8; margin-top:2rem;'>Results will appear here after you paste a job description and click Evaluate.</p>",
            unsafe_allow_html=True,
        )
