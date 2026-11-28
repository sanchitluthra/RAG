import sys
import time

print("1. Starting test script...", flush=True)

import os
from dotenv import load_dotenv
load_dotenv()
print("2. Dotenv loaded.", flush=True)

from guardrails import initialize_rails, guard
print("3. Guardrails imported. Initializing rails...", flush=True)
initialize_rails()
print("4. Guardrails initialized successfully!", flush=True)

from agents.graph import rag_agent
print("5. LangGraph RAG agent imported. Testing query...", flush=True)

initial_state = {
    "messages": [{"role": "user", "content": "What is Kubernetes?"}],
    "current_query": "What is Kubernetes?",
    "documents": [],
    "plan": ["Start"],
    "status": "Initializing..."
}
config = {"configurable": {"thread_id": "test_session"}}

print("6. Invoking RAG Agent...", flush=True)
start = time.time()
res = rag_agent.invoke(initial_state, config=config)
print(f"7. RAG Agent completed in {time.time() - start:.2f} seconds!", flush=True)
print("Answer snippet:", res.get("final_answer", "")[:100], flush=True)
print("Chunks retrieved:", len(res.get("documents", [])), flush=True)
