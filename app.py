"""
Streamlit UI for the job-match agent.
Run with: streamlit run app.py
"""

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from src.agent import evaluate_job
from src.rag import build_retriever

st.set_page_config(page_title="Job Fit Evaluator", page_icon="🎯", layout="centered")

st.title("Job Fit Evaluator")
st.caption("Paste a job description — the agent retrieves CV context and scores the fit.")

# Warm up RAG on first load
@st.cache_resource(show_spinner="Indexing CV...")
def get_retriever():
    return build_retriever()

get_retriever()

# Input
job_description = st.text_area(
    "Job description",
    height=280,
    placeholder="Paste the full job posting here...",
)

col1, col2 = st.columns([1, 3])
with col1:
    run = st.button("Evaluate", type="primary", disabled=not job_description.strip())

if run and job_description.strip():
    with st.spinner("Agent running (3 tool calls)..."):
        try:
            result = evaluate_job(job_description)
        except Exception as e:
            st.error(f"Error: {e}")
            st.stop()

    st.divider()
    st.subheader("Assessment")
    st.markdown(result)
