import os
from dotenv import load_dotenv
load_dotenv()

from service.retrieval.embedding import embed_query

print("Testing embed_query('test')...", flush=True)
try:
    vec = embed_query("test")
    print(f"Success! Embedded query vector length: {len(vec)}", flush=True)
except Exception as e:
    print(f"Error embedding query: {e}", flush=True)
