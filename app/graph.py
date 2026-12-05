"""LangGraph RAG workflow with conversation memory and conditional HITL.

rewrite -> retrieve -> generate -> risk_check -+-> human_review -+-> finalize
                                              +-----------------+
HITL runs ONLY when risk_check finds a reason (low confidence, sensitive topic,
or the model says the documents don't contain the answer).
"""
import re
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from .config import settings
from .ingestion import vectorstore

llm = ChatGoogleGenerativeAI(
    model=settings.llm_model, temperature=0.2, google_api_key=settings.google_api_key
)

NO_CONTEXT = "[NO_CONTEXT]"


class RAGState(TypedDict, total=False):
    question: str
    messages: Annotated[list, add_messages]  # conversation memory (persisted per thread)
    standalone_question: str
    docs: list[dict]
    confidence: float
    draft: str
    hitl_reason: str | None
    review: dict | None
    answer: str
    status: str  # auto | approved | edited | rejected


def _text(msg) -> str:
    c = msg.content
    if isinstance(c, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return str(c)


def public_sources(docs: list[dict]) -> list[dict]:
    return [
        {"source": d["source"], "page": d["page"], "score": round(d["score"], 3),
         "snippet": d["content"][:200]}
        for d in docs
    ]


# ---------- nodes ----------

def rewrite_node(state: RAGState):
    # reset per-turn fields (state is persisted across turns by the checkpointer)
    reset = {"hitl_reason": None, "review": None, "draft": "", "answer": "", "status": ""}
    question = state["question"]
    history = state.get("messages", [])[-settings.history_window:]
    if not history:
        return {**reset, "standalone_question": question}

    transcript = "\n".join(
        f"{'User' if m.type == 'human' else 'Assistant'}: {_text(m)}" for m in history
    )
    prompt = (
        "Rewrite the user's latest question as a standalone question that can be understood "
        "without the conversation. Keep the same language. If it is already standalone, "
        "return it unchanged. Output only the question.\n\n"
        f"Conversation:\n{transcript}\n\nLatest question: {question}"
    )
    rewritten = _text(llm.invoke(prompt)).strip()
    return {**reset, "standalone_question": rewritten or question}


def retrieve_node(state: RAGState):
    results = vectorstore.similarity_search_with_relevance_scores(
        state["standalone_question"], k=settings.top_k
    )
    docs = []
    for doc, score in results:
        page = doc.metadata.get("page")
        docs.append({
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "page": page + 1 if isinstance(page, int) else None,
            "score": float(score),
        })
    confidence = max((d["score"] for d in docs), default=0.0)
    return {"docs": docs, "confidence": confidence}


def generate_node(state: RAGState):
    docs = state.get("docs", [])
    context = "\n\n".join(
        f"[{i + 1}] (source: {d['source']}" + (f", page {d['page']}" if d["page"] else "") + f")\n{d['content']}"
        for i, d in enumerate(docs)
    ) or "(no documents found)"
    history = "\n".join(
        f"{'User' if m.type == 'human' else 'Assistant'}: {_text(m)}"
        for m in state.get("messages", [])[-settings.history_window:]
    )
    prompt = (
        "You are a careful assistant that answers ONLY from the context below.\n"
        "- Cite sources like [1], [2].\n"
        "- Reply in the same language as the user's question.\n"
        f"- If the context does not contain the answer, begin your reply with {NO_CONTEXT} "
        "and briefly say what is missing.\n\n"
        f"Conversation so far:\n{history or '(none)'}\n\n"
        f"Context:\n{context}\n\nQuestion: {state['standalone_question']}"
    )
    return {"draft": _text(llm.invoke(prompt)).strip()}


def risk_check_node(state: RAGState):
    """Decides whether a human must review this answer."""
    reasons = []
    draft = state["draft"]
    if draft.startswith(NO_CONTEXT):
        draft = draft[len(NO_CONTEXT):].strip()
        reasons.append("insufficient_context")
    if state.get("confidence", 0.0) < settings.low_confidence_threshold:
        reasons.append("low_confidence")
    q = state["question"].lower()
    if any(re.search(rf"\b{re.escape(k)}\b", q) for k in settings.sensitive_list):
        reasons.append("sensitive_topic")
    return {"draft": draft, "hitl_reason": ",".join(reasons) or None}


def route_after_risk(state: RAGState):
    return "human_review" if state.get("hitl_reason") else "finalize"


def human_review_node(state: RAGState):
    # Graph pauses here until the API resumes it with Command(resume=...)
    decision = interrupt({
        "reason": state["hitl_reason"],
        "question": state["question"],
        "draft": state["draft"],
        "confidence": state.get("confidence", 0.0),
        "sources": public_sources(state.get("docs", [])),
    })
    action = decision.get("action", "approve")
    note = (decision.get("note") or "").strip()
    edited = (decision.get("edited_answer") or "").strip()

    if action == "edit" and edited:
        answer, status = edited, "edited"
    elif action == "reject":
        answer = "A reviewer decided this question can't be answered reliably from the documents."
        if note:
            answer += f" Reviewer note: {note}"
        status = "rejected"
    else:
        answer, status = state["draft"], "approved"
    return {"answer": answer, "status": status, "review": {"action": action, "note": note}}


def finalize_node(state: RAGState):
    answer = state["answer"] if state.get("hitl_reason") else state["draft"]
    return {
        "answer": answer,
        "status": state.get("status") or "auto",
        "messages": [HumanMessage(content=state["question"]), AIMessage(content=answer)],
    }


def build_graph(checkpointer):
    g = StateGraph(RAGState)
    g.add_node("rewrite", rewrite_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("generate", generate_node)
    g.add_node("risk_check", risk_check_node)
    g.add_node("human_review", human_review_node)
    g.add_node("finalize", finalize_node)

    g.add_edge(START, "rewrite")
    g.add_edge("rewrite", "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", "risk_check")
    g.add_conditional_edges("risk_check", route_after_risk, ["human_review", "finalize"])
    g.add_edge("human_review", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)
