import re
from agents.state import AgentState
from gateway import get_langchain_llm
import logfire

# Portkey-backed LLM: fallback + cache + retry — same .invoke() interface as ChatGroq
llm = get_langchain_llm(feature="planner")

# Patterns that strongly indicate a follow-up / reformatting request (not a new topic)
_FOLLOWUP_RE = re.compile(
    r"\b("
    r"explain|summarize|summarise|simplify|elaborate|rephrase|rewrite|reformat"
    r"|shorter|simpler|brief|briefly|concise|concisely|detail|details|detailed"
    r"|simple|easy|easier|plain|layman|beginner|bullet|points|words|lines"
    r"|example|examples|analogy|analogies|ELI5|tldr|tl;dr"
    r"|that|this|it|above|previous|earlier|same|again|more|less"
    r"|repeat|recap|overview|highlight|highlights"
    r")\b",
    re.IGNORECASE,
)

# A follow-up must NOT contain an obvious new technical noun to be auto-classified
_NEW_TOPIC_RE = re.compile(
    r"\b("
    r"kubernetes|k8s|pod|pods|deployment|service|ingress|helm|operator|etcd"
    r"|intel|xeon|fpga|sriov|smartnic|acc100|qat"
    r"|vlan|vxlan|bgp|ospf|sdn|routing|switching|subnet|firewall|tcp|udp|dns"
    r"|docker|container|namespace|node|cluster|statefulset|daemonset|cronjob"
    r")\b",
    re.IGNORECASE,
)


def _is_obvious_followup(message: str, has_history: bool) -> bool:
    """
    Quick local check: if the user's message is short, contains follow-up /
    formatting cues, and does NOT introduce a brand-new technical noun,
    treat it as CONVERSATIONAL without calling the LLM.
    """
    if not has_history:
        return False
    # Only trigger for reasonably short messages (typical reformatting asks)
    if len(message.split()) > 25:
        return False
    if _FOLLOWUP_RE.search(message) and not _NEW_TOPIC_RE.search(message):
        return True
    return False


def planner_node(state: AgentState):
    """
    The Planner determines if a search is needed based on the ENTIRE conversation.
    Step 1: Fast local pattern match for obvious follow-ups.
    Step 2: LLM classification for everything else.
    """
    # Get the conversation history (excluding the latest message)
    history = ""
    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history += f"{role}: {msg['content']}\n"

    has_history = bool(history.strip())
    user_message = state["messages"][-1]["content"] if state["messages"] else ""

    # --- Fast path: obvious follow-up / reformatting ---
    if _is_obvious_followup(user_message, has_history):
        with logfire.span("🧠 Planner Decision"):
            logfire.info(
                f"Intent identified: CONVERSATIONAL (fast-path follow-up)",
                method="pattern",
            )
        return {
            "current_query": "CONVERSATIONAL",
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory (follow-up detected)", "Retrieval: Skipped"],
        }

    # --- Standard path: ask the LLM ---
    prompt = f"""
    You are an intelligent Assistant Planner.
    Analyze the conversation history and the latest user message.

    CONVERSATION HISTORY:
    {history if history else "(none)"}

    LATEST MESSAGE:
    "{user_message}"

    RULES (follow strictly):
    1. Output CONVERSATIONAL if any of these are true:
       - The message is a greeting or farewell (hi, hello, bye …).
       - The message asks to rephrase, simplify, shorten, lengthen, summarize,
         give examples, or otherwise reformat information already provided in
         the conversation history (e.g. "explain in 100 words", "make it simpler",
         "give me bullet points", "explain in easy language", "explain it in 200 words and easy").
       - The message is a follow-up that can be fully answered from the
         conversation history alone (e.g. "what about the last point?", "and scaling?").
    2. Otherwise, if it is a technical question about Kubernetes, Intel hardware,
       or enterprise networking that requires fresh documentation, output a refined
       search query.

    Output ONLY the single word CONVERSATIONAL or the search query. Nothing else.
    """

    with logfire.span("🧠 Planner Decision"):
        decision = llm.invoke(prompt).content.strip()
        logfire.info(f"Intent identified: {decision}", method="llm")

    if decision.upper() == "CONVERSATIONAL":
        return {
            "current_query": "CONVERSATIONAL",
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"],
        }

    return {
        "current_query": decision,
        "status": f"Technical research needed. Searching for: {decision}",
        "plan": ["Intent: Technical", f"Search Term: {decision}"],
    }