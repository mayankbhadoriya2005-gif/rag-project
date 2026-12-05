import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile
from langgraph.types import Command
from pydantic import BaseModel
from sqlalchemy.orm import Session

from .db import get_db
from .graph import public_sources
from .ingestion import delete_document_chunks, ingest_file
from .models import ChatSession, Document, HitlReview, Message

router = APIRouter(prefix="/api")


# ---------- documents ----------

def _discard_partial_index(doc_id: int, name: str) -> None:
    try:
        delete_document_chunks(doc_id, name)
    except Exception:
        pass  # best effort



@router.post("/documents")
def upload_document(file: UploadFile, db: Session = Depends(get_db)):
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in {".pdf", ".txt", ".md"}:
        raise HTTPException(400, "Only PDF, TXT and MD files are supported.")
    # create the row first so its id can be stored inside every chunk's metadata
    doc = Document(filename=name, chunks=0)
    db.add(doc)
    db.flush()
    doc_id = doc.id
    tmp_dir = Path(tempfile.mkdtemp())
    tmp = tmp_dir / name
    try:
        with open(tmp, "wb") as f:
            shutil.copyfileobj(file.file, f)
        doc.chunks = ingest_file(tmp, name, document_id=doc_id)
    except ValueError as e:
        db.rollback()
        _discard_partial_index(doc_id, name)
        raise HTTPException(400, str(e))
    except Exception:
        db.rollback()
        _discard_partial_index(doc_id, name)  # don't leave orphan chunks behind
        raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    db.commit()
    return {"id": doc.id, "filename": name, "chunks": doc.chunks}


@router.get("/documents")
def list_documents(db: Session = Depends(get_db)):
    rows = db.query(Document).order_by(Document.created_at.desc()).all()
    return [{"id": d.id, "filename": d.filename, "chunks": d.chunks} for d in rows]


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: int, db: Session = Depends(get_db)):
    doc = db.get(Document, doc_id)
    if not doc:
        raise HTTPException(404, "Document not found.")
    try:
        removed = delete_document_chunks(doc.id, doc.filename)
    except Exception as e:
        raise HTTPException(500, f"Could not remove the document from the index: {e}")
    db.delete(doc)
    db.commit()
    return {"id": doc_id, "filename": doc.filename, "chunks_removed": removed}


# ---------- sessions ----------

@router.get("/sessions")
def list_sessions(db: Session = Depends(get_db)):
    rows = db.query(ChatSession).order_by(ChatSession.created_at.desc()).limit(50).all()
    return [{"id": s.id, "title": s.title} for s in rows]


@router.get("/sessions/{session_id}/messages")
def session_messages(session_id: str, db: Session = Depends(get_db)):
    rows = db.query(Message).filter_by(session_id=session_id).order_by(Message.id).all()
    return [{"role": m.role, "content": m.content, "sources": m.sources, "reviewed": m.reviewed}
            for m in rows]


# ---------- chat ----------

class ChatIn(BaseModel):
    message: str
    session_id: str | None = None


@router.post("/chat")
def chat(body: ChatIn, request: Request, db: Session = Depends(get_db)):
    graph = request.app.state.graph
    text = body.message.strip()
    if not text:
        raise HTTPException(400, "Message is empty.")

    session = db.get(ChatSession, body.session_id) if body.session_id else None
    if body.session_id and not session:
        raise HTTPException(404, "Session not found.")
    if not session:
        session = ChatSession(title=text[:60])
        db.add(session)
        db.commit()

    if db.query(HitlReview).filter_by(session_id=session.id, status="pending").first():
        raise HTTPException(409, "The previous answer is still waiting for a reviewer.")

    db.add(Message(session_id=session.id, role="user", content=text))
    db.commit()

    config = {"configurable": {"thread_id": session.id}}
    try:
        graph.invoke({"question": text}, config)
    except Exception as e:  # Gemini / network errors
        raise HTTPException(502, f"The model request failed: {e}")

    state = graph.get_state(config)
    if state.next:  # graph paused at interrupt() -> needs human review
        payload = state.tasks[0].interrupts[0].value
        review = HitlReview(
            session_id=session.id, question=payload["question"], draft=payload["draft"],
            reason=payload["reason"], confidence=payload["confidence"], sources=payload["sources"],
        )
        db.add(review)
        db.commit()
        return {"session_id": session.id, "status": "pending_review",
                "review_id": review.id, "reason": review.reason}

    values = state.values
    db.add(Message(session_id=session.id, role="assistant", content=values["answer"],
                   sources=public_sources(values.get("docs", []))))
    db.commit()
    return {"session_id": session.id, "status": "completed", "answer": values["answer"]}


@router.get("/chat/{session_id}/status")
def chat_status(session_id: str, db: Session = Depends(get_db)):
    pending = db.query(HitlReview).filter_by(session_id=session_id, status="pending").first()
    if pending:
        return {"status": "pending_review", "reason": pending.reason}
    return {"status": "completed"}


# ---------- human-in-the-loop ----------

@router.get("/hitl/reviews")
def list_reviews(status: str = "pending", db: Session = Depends(get_db)):
    q = db.query(HitlReview)
    q = q.filter(HitlReview.status == "pending") if status == "pending" else q.filter(HitlReview.status != "pending")
    rows = q.order_by(HitlReview.created_at.desc()).limit(50).all()
    return [{
        "id": r.id, "session_id": r.session_id, "question": r.question, "draft": r.draft,
        "reason": r.reason, "confidence": r.confidence, "sources": r.sources,
        "status": r.status, "final_answer": r.final_answer, "reviewer_note": r.reviewer_note,
    } for r in rows]


class DecisionIn(BaseModel):
    action: Literal["approve", "edit", "reject"]
    edited_answer: str | None = None
    note: str | None = None


@router.post("/hitl/{review_id}/decide")
def decide(review_id: int, body: DecisionIn, request: Request, db: Session = Depends(get_db)):
    graph = request.app.state.graph
    review = db.get(HitlReview, review_id)
    if not review:
        raise HTTPException(404, "Review not found.")
    if review.status != "pending":
        raise HTTPException(409, "This review was already decided.")
    if body.action == "edit" and not (body.edited_answer or "").strip():
        raise HTTPException(400, "Edited answer is empty.")

    config = {"configurable": {"thread_id": review.session_id}}
    try:
        graph.invoke(Command(resume=body.model_dump()), config)
    except Exception as e:
        raise HTTPException(502, f"Could not resume the workflow: {e}")

    values = graph.get_state(config).values
    review.status = {"approve": "approved", "edit": "edited", "reject": "rejected"}[body.action]
    review.final_answer = values["answer"]
    review.reviewer_note = body.note
    review.decided_at = datetime.now(timezone.utc)
    db.add(Message(session_id=review.session_id, role="assistant", content=values["answer"],
                   sources=public_sources(values.get("docs", [])), reviewed=True))
    db.commit()
    return {"status": review.status, "answer": values["answer"]}