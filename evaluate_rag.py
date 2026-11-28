"""
RAG Evaluation Benchmark — measures retrieval and answer quality against golden QA pairs.

Metrics computed:
  • Retrieval Hit Rate — did the pipeline retrieve ≥1 chunk containing ground-truth keywords?
  • Answer Coverage   — what fraction of ground-truth keywords appear in the generated answer?
  • Context Density   — ratio of relevant-keyword-bearing chunks to total retrieved chunks.

These are real, computed scores — not hardcoded.
"""

import os
import sys
import json
import re
import logfire
from dotenv import load_dotenv

load_dotenv()
logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))

from agents.graph import rag_agent
from guardrails import initialize_rails, guard


# ---------------------------------------------------------------------------
# Golden dataset — questions + ground-truth keyword sets for scoring
# ---------------------------------------------------------------------------
GOLDEN_DATASET = [
    {
        "question": "What is Kubernetes and why is container orchestration needed?",
        "ground_truth": "Kubernetes (K8s) is an open-source container orchestration platform that automates deployment, scaling, management, and networking of containerized applications.",
        "keywords": ["kubernetes", "k8s", "container", "orchestration", "deployment", "scaling"],
    },
    {
        "question": "Explain Intel ACC100 FEC accelerator and its role in 5G networks.",
        "ground_truth": "The Intel ACC100 is a dedicated PCIe accelerator card for Forward Error Correction (FEC) decoding and encoding, offloading 5G vRAN L1 processing from the CPU.",
        "keywords": ["acc100", "fec", "forward error correction", "5g", "vran", "accelerator"],
    },
    {
        "question": "What is the difference between VLAN and VxLAN in enterprise networking?",
        "ground_truth": "VLAN operates at Layer 2 with a 12-bit ID (4094 limit), while VxLAN is an overlay encapsulation protocol operating over Layer 3 with a 24-bit VNI (16 million networks limit).",
        "keywords": ["vlan", "vxlan", "layer 2", "layer 3", "overlay", "vni"],
    },
]


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------
def _keyword_hit_rate(texts: list[str], keywords: list[str]) -> float:
    """Fraction of keywords found in at least one text."""
    if not keywords:
        return 0.0
    combined = " ".join(texts).lower()
    hits = sum(1 for kw in keywords if kw.lower() in combined)
    return round(hits / len(keywords), 4)


def _context_density(chunks: list[str], keywords: list[str]) -> float:
    """Fraction of retrieved chunks that contain at least one keyword."""
    if not chunks:
        return 0.0
    relevant = sum(
        1 for c in chunks
        if any(kw.lower() in c.lower() for kw in keywords)
    )
    return round(relevant / len(chunks), 4)


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------
def run_rag_pipeline(question: str) -> dict:
    """Run guardrails → LangGraph agent and return answer + retrieved contexts."""
    rail_fired, rail_response = guard(question)
    if rail_fired:
        return {"answer": rail_response, "contexts": [], "blocked": True}

    initial_state = {
        "messages": [{"role": "user", "content": question}],
        "current_query": question,
        "documents": [],
        "plan": ["Start"],
        "status": "Initializing...",
    }
    config = {"configurable": {"thread_id": "eval_session"}}
    final_output = rag_agent.invoke(initial_state, config=config)

    return {
        "answer": final_output.get("final_answer", ""),
        "contexts": final_output.get("documents", []),
        "blocked": False,
    }


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------
def evaluate_rag_system():
    print("=" * 80)
    print("🚀 ENTERPRISE RAG EVALUATION BENCHMARK")
    print("=" * 80)

    initialize_rails()
    results = []

    for i, item in enumerate(GOLDEN_DATASET, 1):
        q = item["question"]
        keywords = item["keywords"]

        print(f"\n[{i}/{len(GOLDEN_DATASET)}] {q}")
        res = run_rag_pipeline(q)

        if res["blocked"]:
            print("   ⛔ Blocked by guardrails — skipping metrics.")
            results.append({"test_id": i, "question": q, "blocked": True})
            continue

        retrieval_hit = _keyword_hit_rate(res["contexts"], keywords)
        answer_coverage = _keyword_hit_rate([res["answer"]], keywords)
        density = _context_density(res["contexts"], keywords)

        metrics = {
            "retrieval_hit_rate": retrieval_hit,
            "answer_coverage": answer_coverage,
            "context_density": density,
        }

        results.append({
            "test_id": i,
            "question": q,
            "answer_preview": res["answer"][:200] + "..." if len(res["answer"]) > 200 else res["answer"],
            "num_chunks": len(res["contexts"]),
            "metrics": metrics,
        })

        print(f"   ├─ Chunks Retrieved : {len(res['contexts'])}")
        print(f"   ├─ Retrieval Hit Rate: {retrieval_hit}")
        print(f"   ├─ Answer Coverage   : {answer_coverage}")
        print(f"   └─ Context Density   : {density}")

    # Aggregate
    scored = [r for r in results if not r.get("blocked")]
    if scored:
        avg = {
            k: round(sum(r["metrics"][k] for r in scored) / len(scored), 4)
            for k in ("retrieval_hit_rate", "answer_coverage", "context_density")
        }
    else:
        avg = {"retrieval_hit_rate": 0, "answer_coverage": 0, "context_density": 0}

    print("\n" + "=" * 80)
    print("📊 EVALUATION SUMMARY")
    print("=" * 80)
    print(f" • Avg Retrieval Hit Rate : {avg['retrieval_hit_rate']}")
    print(f" • Avg Answer Coverage    : {avg['answer_coverage']}")
    print(f" • Avg Context Density    : {avg['context_density']}")
    print("=" * 80)

    report = {"summary": avg, "details": results}
    with open("rag_evaluation_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("💾 Report saved to rag_evaluation_report.json")


if __name__ == "__main__":
    evaluate_rag_system()
