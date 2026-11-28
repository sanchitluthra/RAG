"""
Fast RAG Evaluation Script — tests retrieval + reranking + generation directly
(bypasses LangGraph & Guardrails) using real keyword-based metrics.
"""

import json
from dotenv import load_dotenv

load_dotenv()

from service.retrieval.qdrant import search_enterprise_knowledge
from service.retrieval.reranking import rerank_documents
from gateway import portkey_client
from evaluate_rag import GOLDEN_DATASET, _keyword_hit_rate, _context_density


def evaluate():
    print("=" * 80, flush=True)
    print("🚀 FAST RAG PIPELINE EVALUATION (RETRIEVAL + RERANK + LLM)", flush=True)
    print("=" * 80, flush=True)

    eval_results = []

    for i, item in enumerate(GOLDEN_DATASET, 1):
        q = item["question"]
        keywords = item["keywords"]

        print(f"\n[Test Case {i}/{len(GOLDEN_DATASET)}] Query: '{q}'", flush=True)

        raw_docs = search_enterprise_knowledge(q, limit=15)
        doc_contents = [d["content"] for d in raw_docs]

        reranked = rerank_documents(q, doc_contents, top_n=5) if doc_contents else []

        context_str = "\n\n".join(reranked)
        prompt = f"Context:\n{context_str}\n\nQuestion: {q}\nAnswer concisely:"

        response = portkey_client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )
        ans = response.choices[0].message.content.strip()

        retrieval_hit = _keyword_hit_rate(reranked, keywords)
        answer_coverage = _keyword_hit_rate([ans], keywords)
        density = _context_density(reranked, keywords)

        eval_item = {
            "test_id": i,
            "question": q,
            "answer": ans[:150] + "..." if len(ans) > 150 else ans,
            "num_retrieved_chunks": len(reranked),
            "metrics": {
                "retrieval_hit_rate": retrieval_hit,
                "answer_coverage": answer_coverage,
                "context_density": density,
            },
        }
        eval_results.append(eval_item)

        print(f"   ├─ Chunks Retrieved  : {len(reranked)}", flush=True)
        print(f"   ├─ Retrieval Hit Rate: {retrieval_hit}", flush=True)
        print(f"   ├─ Answer Coverage   : {answer_coverage}", flush=True)
        print(f"   └─ Context Density   : {density}", flush=True)

    avg = {
        k: round(sum(r["metrics"][k] for r in eval_results) / len(eval_results), 4)
        for k in ("retrieval_hit_rate", "answer_coverage", "context_density")
    }

    print("\n" + "=" * 80, flush=True)
    print("📊 FINAL SUMMARY", flush=True)
    print("=" * 80, flush=True)
    print(f" • Avg Retrieval Hit Rate : {avg['retrieval_hit_rate']}", flush=True)
    print(f" • Avg Answer Coverage    : {avg['answer_coverage']}", flush=True)
    print(f" • Avg Context Density    : {avg['context_density']}", flush=True)
    print("=" * 80, flush=True)

    with open("rag_evaluation_report.json", "w") as f:
        json.dump({"summary": avg, "details": eval_results}, f, indent=2)
    print("\n💾 Saved evaluation report to 'rag_evaluation_report.json'", flush=True)


if __name__ == "__main__":
    evaluate()
