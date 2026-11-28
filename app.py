import os

# Disable Gradio 5 SSR (Node.js proxy) — must be set BEFORE importing gradio
os.environ["GRADIO_SSR_MODE"] = "false"
# Suppress noisy Gradio internal FastAPI HTTP spans (/gradio_api/*, /assets/*) in Logfire
os.environ.setdefault("OTEL_PYTHON_DISABLED_INSTRUMENTATIONS", "fastapi")

import uuid
import gradio as gr
import logfire
from dotenv import load_dotenv

try:
    import spaces
    @spaces.GPU
    def _zerogpu_init():
        return "ready"
except ImportError:
    pass

# Load environment variables
load_dotenv()

# Initialize Logfire — whitelist ONLY RAG pipeline traces (drop all Gradio/FastAPI HTTP noise)
def _keep_only_rag_traces(span_info) -> float:
    for s, _ in span_info.buffer.started:
        if s.name.startswith(("💬", "🛡️", "🧠", "🔍", "✍️")):
            return 1.0
    return 0.0

token = os.getenv("LOGFIRE_TOKEN")
if token:
    try:
        logfire.configure(
            token=token,
            sampling=logfire.SamplingOptions(tail=_keep_only_rag_traces),
        )
    except Exception as e:
        print(f"Logfire Init Error: {e}")

# Initialize Guardrails ONCE at startup
from guardrails import initialize_rails, guard
print("Initializing Guardrails...")
initialize_rails()
print("Guardrails Initialized!")

from agents.graph import rag_agent

def _extract_text(content) -> str:
    """Extract plain text from Gradio message content (string or content-block list)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ).strip()
    return str(content)


def chat_function(message, history):
    """
    Gradio chat function (generator for live streaming).
    message: current user message (string)
    history: list of previous messages
    """
    q = message

    # Generate a consistent thread_id across Turn 1 and all follow-up turns
    if not history:
        thread_id = "gradio_session_" + str(hash(q))
    else:
        first_raw = history[0]["content"] if isinstance(history[0], dict) else history[0][0]
        thread_id = "gradio_session_" + str(hash(_extract_text(first_raw)))

    initial_state = {
        "messages": [{"role": "user", "content": q}],
        "current_query": q,
        "documents": [],
        "plan": ["Start"],
        "status": "Initializing Graph..."
    }

    config = {"configurable": {"thread_id": thread_id}}

    has_history = bool(history)
    last_user_question = ""
    history_text = ""

    try:
        checkpoint = rag_agent.checkpointer.get(config)
        msgs = checkpoint.get("channel_values", {}).get("messages", []) if checkpoint else []
        if msgs:
            has_history = True
            for m in msgs:
                history_text += f"{m.get('role', '')}: {m.get('content', '')}\n"
                if m.get("role") == "user":
                    last_user_question = m.get("content", "")
    except Exception:
        pass

    # Fallback: populate history from Gradio's history list if checkpointer was empty
    if history and not history_text:
        for item in history:
            if isinstance(item, dict):
                role = item.get("role", "")
                text = _extract_text(item.get("content", ""))
                history_text += f"{role}: {text}\n"
                if role == "user":
                    last_user_question = text
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                u_txt, a_txt = _extract_text(item[0]), _extract_text(item[1])
                history_text += f"user: {u_txt}\nassistant: {a_txt}\n"
                last_user_question = u_txt
        
    # Run Guardrails + Agent inside a single parent Logfire span
    with logfire.span("💬 User Query", query=q, thread_id=thread_id):
        # Run Guardrails
        rail_fired, rail_response = guard(
            q,
            has_history=has_history,
            last_user_question=last_user_question,
            history_text=history_text
        )
        
        if rail_fired:
            yield rail_response
            return
            
        # Run Agent with live node progress + streamed output
        try:
            import time
            answer = ""
            sources = []

            yield "🧠 *Planning...*"
            for event in rag_agent.stream(initial_state, config=config, stream_mode="updates"):
                if "planner" in event:
                    plan_info = event["planner"]
                    if plan_info.get("current_query") == "CONVERSATIONAL":
                        yield "💬 *Answering from conversation memory...*"
                    else:
                        yield "🔍 *Searching knowledge base & reranking...*"
                elif "retriever" in event:
                    sources = event["retriever"].get("documents", [])
                    yield f"✍️ *Synthesizing answer from {len(sources)} sources...*"
                elif "responder" in event:
                    answer = event["responder"].get("final_answer", "No answer found.")

            # Stream the answer word-by-word so it appears smoothly
            words = answer.split(" ")
            streamed = ""
            for i, word in enumerate(words):
                streamed += word + (" " if i < len(words) - 1 else "")
                if i % 3 == 0 or i == len(words) - 1:
                    yield streamed
                    time.sleep(0.02)

            # Append sources at the end
            if sources:
                streamed += "\n\n**Sources:**\n"
                for source in sources:
                    preview = source[:150].replace("\n", " ") + "..."
                    streamed += f"* {preview}\n"
                yield streamed

        except Exception as e:
            logfire.error(f"❌ Backend Execution Failed: {e}")
            yield "I apologize, but I encountered an internal error while processing your request. Please try again later."

# Create the Gradio Interface
with gr.Blocks(title="Enterprise Agentic RAG") as demo:
    gr.Markdown("# 🤖 Enterprise Agentic Assistant")
    gr.Markdown("Ask about your documentation...")
    
    chatbot = gr.ChatInterface(
        fn=chat_function,
        chatbot=gr.Chatbot(height=500),
    )

if __name__ == "__main__":
    demo.launch()
