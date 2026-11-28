"""
Quick single-query smoke test for Portkey LLM synthesis + real keyword coverage.
"""

import json
from dotenv import load_dotenv

load_dotenv()

from gateway import portkey_client
from evaluate_rag import _keyword_hit_rate

q = "What is Kubernetes and why is container orchestration needed?"
keywords = ["kubernetes", "k8s", "container", "orchestration", "deployment", "scaling"]

context_docs = [
    "Kubernetes (K8s) is an open-source system for automating deployment, scaling, and management of containerized applications.",
    "Container orchestration provides automated cluster management, self-healing, rolling updates, and load balancing across multi-node infrastructure.",
]

context_str = "\n\n".join(context_docs)
prompt = f"Technical Context:\n{context_str}\n\nUser Question: {q}\nSynthesize a complete technical answer:"

response = portkey_client.chat.completions.create(
    messages=[{"role": "user", "content": prompt}],
    temperature=0.1,
)
ans = response.choices[0].message.content.strip()

coverage = _keyword_hit_rate([ans], keywords)

report = {
    "question": q,
    "generated_answer": ans,
    "num_chunks": len(context_docs),
    "answer_coverage": coverage,
}

with open("rag_evaluation_report.json", "w") as f:
    json.dump(report, f, indent=2)

print("=" * 80)
print("📊 QUICK SMOKE TEST REPORT")
print("=" * 80)
print(f" • Answer Coverage : {coverage}")
print("=" * 80)
print("Generated Answer Snippet:\n", ans[:250])
print("=" * 80)
