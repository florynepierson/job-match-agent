"""
LangGraph tools: CV retrieval, job analysis, fit scoring.
"""

from langchain_core.tools import tool
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

from .rag import build_retriever


_retriever = None


def set_retriever(retriever):
    """Override the module-level retriever (called from app.py after PDF upload)."""
    global _retriever
    _retriever = retriever


def _get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = build_retriever()
    return _retriever


@tool
def retrieve_cv_context(query: str) -> str:
    """Search the candidate's CV for sections relevant to a given query.
    Use this to find specific experience, skills, or education that relates to a job requirement.
    """
    retriever = _get_retriever()
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant CV sections found."
    return "\n\n---\n\n".join(d.page_content for d in docs)


@tool
def analyze_job_requirements(job_description: str) -> str:
    """Extract the key requirements from a job description.
    Returns a structured list of: required skills, nice-to-have skills, experience level, and role type.
    """
    llm = ChatAnthropic(model="claude-haiku-4-5-20251001", max_tokens=512)
    prompt = f"""Extract the key requirements from this job description. Be concise.

Format your response as:
REQUIRED SKILLS: (comma-separated list)
NICE TO HAVE: (comma-separated list)
EXPERIENCE LEVEL: (Junior / Mid / Senior)
ROLE TYPE: (e.g. AI Engineer, Data Scientist, FDE, etc.)
REMOTE: (Yes / No / Partial)

Job description:
{job_description[:3000]}"""
    response = llm.invoke([HumanMessage(content=prompt)])
    return response.content


@tool
def score_fit(job_requirements: str, cv_context: str) -> str:
    """Score how well the candidate's CV matches the job requirements.
    Returns a fit score (0-10) with a brief justification and the top 2-3 gaps.
    """
    llm = ChatAnthropic(model="claude-haiku-4-5-20251001", max_tokens=512)
    prompt = f"""Score the fit between this candidate and job requirements. Be direct and honest.

Format your response as:
SCORE: (0-10)
STRENGTHS: (2-3 bullet points of strong matches)
GAPS: (2-3 bullet points of missing or weak areas)
VERDICT: (1 sentence: apply / apply with caveats / skip)

Job requirements:
{job_requirements}

Relevant CV sections:
{cv_context}"""
    response = llm.invoke([HumanMessage(content=prompt)])
    return response.content
