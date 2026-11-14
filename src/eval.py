"""
Eval harness: runs a small set of labelled test cases through the agent
and checks that outputs meet quality criteria.

Usage:
    python -m src.eval
"""

import json
import sys
from dataclasses import dataclass, field
from typing import Literal

from .agent import evaluate_job

# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

@dataclass
class Case:
    id: str
    job_snippet: str
    expected_verdict: Literal["apply", "apply with caveats", "skip"]
    must_mention: list[str] = field(default_factory=list)   # substrings that must appear in output
    must_not_mention: list[str] = field(default_factory=list)  # substrings that must NOT appear


CASES: list[Case] = [
    Case(
        id="TC-01-agentic-fit",
        job_snippet="""Forward Deployed AI Engineer — remote EU
We build multi-agent AI systems for enterprise clients.
Requirements: Python, LangGraph or similar agentic framework, client-facing experience,
ability to translate business problems into AI solutions.
Nice to have: MCP servers, TypeScript, Anthropic API.""",
        expected_verdict="apply",
        must_mention=["MCP", "Anthropic"],
    ),
    Case(
        id="TC-02-blockchain-mismatch",
        job_snippet="""Senior Blockchain Engineer — remote
3+ years Solidity, smart contract auditing, DeFi protocol design.
Ethereum, Hardhat, Foundry. No AI/ML work involved.""",
        expected_verdict="skip",
    ),
    Case(
        id="TC-03-junior-data",
        job_snippet="""Junior Data Analyst — Paris, hybrid
SQL, Python, Power BI, Excel. 0-2 years experience.
Work with business stakeholders to deliver reporting.""",
        expected_verdict="apply with caveats",
        must_mention=["Power BI", "SQL"],
    ),
    Case(
        id="TC-04-ml-engineer",
        job_snippet="""Machine Learning Engineer — remote worldwide
PyTorch, model training, MLOps (MLflow, Weights & Biases), AWS SageMaker.
2+ years production ML. Deep learning experience required.""",
        expected_verdict="apply with caveats",
        must_mention=["PyTorch"],
    ),
    Case(
        id="TC-05-consulting-fit",
        job_snippet="""AI Implementation Consultant — remote EU
Help SMB clients identify and implement AI tools.
Client-facing, non-technical stakeholder communication, project delivery.
AI/automation tools (Make, Zapier, OpenAI API). Junior welcome.""",
        expected_verdict="apply",
    ),
]

# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_case(case: Case) -> dict:
    output = evaluate_job(case.job_snippet)
    output_lower = output.lower()

    errors = []

    # Check verdict
    if case.expected_verdict not in output_lower:
        errors.append(f"Expected verdict '{case.expected_verdict}' not found in output")

    # Check must_mention
    for term in case.must_mention:
        if term.lower() not in output_lower:
            errors.append(f"Expected '{term}' to appear in output")

    # Check must_not_mention (confidentiality / hallucination guard)
    for term in case.must_not_mention:
        if term.lower() in output_lower:
            errors.append(f"Output must NOT mention '{term}'")

    return {
        "id": case.id,
        "passed": len(errors) == 0,
        "errors": errors,
        "output_preview": output[:300],
    }


def main():
    results = []
    passed = 0

    print(f"\nRunning {len(CASES)} eval cases...\n")
    for case in CASES:
        print(f"  [{case.id}] ...", end=" ", flush=True)
        result = run_case(case)
        results.append(result)
        if result["passed"]:
            passed += 1
            print("PASS")
        else:
            print(f"FAIL — {result['errors']}")

    print(f"\n{'='*50}")
    print(f"Result: {passed}/{len(CASES)} passed")
    print(f"{'='*50}\n")

    # Print failures with output previews
    failures = [r for r in results if not r["passed"]]
    if failures:
        print("FAILURES:\n")
        for f in failures:
            print(f"  {f['id']}: {f['errors']}")
            print(f"  Output preview: {f['output_preview']}\n")
        sys.exit(1)
    else:
        print("All cases passed.")
        sys.exit(0)


if __name__ == "__main__":
    main()
