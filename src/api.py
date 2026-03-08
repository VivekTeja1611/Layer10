from contextlib import asynccontextmanager
from typing import Optional
from datetime import datetime
from fastapi import FastAPI, Depends, Query
from sqlalchemy.orm import Session
from src.db import get_db, create_all
from src.models import Entity, EntityAlias, Claim, Evidence, Predicate
from src.retrieval import search_claims
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


# FIX #10: Use lifespan instead of deprecated @app.on_event("startup")
@asynccontextmanager
async def lifespan(app: FastAPI):
    create_all()
    yield

app = FastAPI(title="Layer10 Memory Graph API", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")


# -------------------------
# ENTITIES
# -------------------------

@app.get("/entities")
def get_entities(db: Session = Depends(get_db)):
    entities = db.query(Entity).limit(100).all()

    return {
        "entities": [
            {
                "id": e.id,
                "name": e.name,
                "type": e.type,
                "canonical_id": e.canonical_id,
                "created_at": e.created_at.isoformat() if e.created_at else None
            }
            for e in entities
        ]
    }


# -------------------------
# CLAIMS
# -------------------------

@app.get("/claims")
def get_claims(db: Session = Depends(get_db)):
    claims = db.query(Claim).limit(500).all()

    # Batch-load evidence for all claims to avoid N+1
    claim_ids = [c.id for c in claims]
    all_evs = db.query(Evidence).filter(Evidence.claim_id.in_(claim_ids)).all()
    ev_map = {}
    for ev in all_evs:
        ev_map.setdefault(ev.claim_id, []).append(ev)

    return {
        "claims": [
            {
                "id": c.id,
                "subject_id": c.subject_id,
                "predicate": c.predicate_obj.name if c.predicate_obj else "unknown",
                "object_id": c.object_id,
                "valid_from": c.valid_from.isoformat() if c.valid_from else None,
                "valid_to": c.valid_to.isoformat() if c.valid_to else None,
                "status": c.status,
                "confidence": c.confidence,
                "evidence": [
                    {
                        "evidence_id": ev.id,
                        "artifact_id": ev.artifact_id,
                        "text_excerpt": ev.text_excerpt,
                        "author": ev.author,
                        "timestamp": ev.timestamp.isoformat() if ev.timestamp else None,
                    }
                    for ev in ev_map.get(c.id, [])
                ]
            }
            for c in claims
        ]
    }


# -------------------------
# RETRIEVAL
# -------------------------

@app.get("/retrieve")
def retrieve(
    q: str = Query(..., description="Keyword search query"),
    db: Session = Depends(get_db)
):
    results = search_claims(db, q)
    return {"results": results}

@app.get("/graph")
def get_graph(
    at_time: Optional[str] = Query(None, description="ISO timestamp for point-in-time graph filtering"),
    db: Session = Depends(get_db)
):

    entities = db.query(Entity).all()
    
    if at_time:
        try:
            dt = datetime.fromisoformat(at_time.replace("Z", "+00:00"))
            claims = db.query(Claim).filter(
                Claim.valid_from <= dt,
                (Claim.valid_to == None) | (Claim.valid_to > dt)
            ).all()
        except ValueError:
            return {"error": "Invalid at_time format. Use ISO8601 (e.g., 2026-03-04T12:00:00Z)."}
    else:
        claims = db.query(Claim).filter(Claim.status == "active").all()

    nodes = [
        {
            "id": e.id,
            "label": e.name,
            "type": e.type
        }
        for e in entities
    ]

    node_ids = {e.id for e in entities}
    edges = [
        {
            "source": c.subject_id,
            "target": c.object_id,
            "type": c.predicate_obj.name if c.predicate_obj else "unknown"
        }
        for c in claims
        if c.subject_id in node_ids and c.object_id in node_ids
    ]

    return {
        "nodes": nodes,
        "edges": edges
    }

# -------------------------
# GRAPH REASONING (Feature 7)
# -------------------------

@app.get("/graph/neighborhood/{entity_id}")
def get_neighborhood(entity_id: str, depth: int = Query(1, ge=1, le=3), db: Session = Depends(get_db)):
    """Feature 7: BFS Graph traversal API to fetch k-hop neighborhood."""
    visited_nodes = {entity_id}
    visited_edges = set()
    
    current_frontier = {entity_id}
    all_claims = []
    
    for _ in range(depth):
        if not current_frontier:
            break
            
        next_frontier = set()
        
        subject_claims = db.query(Claim).filter(Claim.subject_id.in_(current_frontier), Claim.status == "active").all()
        object_claims = db.query(Claim).filter(Claim.object_id.in_(current_frontier), Claim.status == "active").all()
        
        for c in subject_claims + object_claims:
            if c.id not in visited_edges:
                visited_edges.add(c.id)
                all_claims.append(c)
                
                if c.subject_id not in visited_nodes:
                    visited_nodes.add(c.subject_id)
                    next_frontier.add(c.subject_id)
                if c.object_id not in visited_nodes:
                    visited_nodes.add(c.object_id)
                    next_frontier.add(c.object_id)
                    
        current_frontier = next_frontier
        
    entities = db.query(Entity).filter(Entity.id.in_(visited_nodes)).all()
    
    nodes = [{"id": e.id, "label": e.name, "type": e.type} for e in entities]
    edges = [{"source": c.subject_id, "target": c.object_id, "type": c.predicate_obj.name if c.predicate_obj else "unknown"} for c in all_claims]
    
    return {"nodes": nodes, "edges": edges}


# -------------------------
# QUERY DSL (Feature 12)
# -------------------------
class DSLQuery(BaseModel):
    query: str

@app.post("/query/dsl")
def execute_dsl(req: DSLQuery, db: Session = Depends(get_db)):
    """Simple DSL query execution, e.g., 'Issue-5936 -> fixes -> ?'"""
    parts = [p.strip() for p in req.query.split("->")]
    if len(parts) == 3:
        subj, pred, obj = parts[0], parts[1], parts[2]
        
        q = db.query(Claim).filter(Claim.status == "active")
        if subj != "?":
            q = q.filter(Claim.subject_id == subj)
        if obj != "?":
            q = q.filter(Claim.object_id == obj)
            
        if pred != "?":
            pred_obj = db.query(Predicate).filter(Predicate.name == pred).first()
            if pred_obj:
                q = q.filter(Claim.predicate_id == pred_obj.id)
                
        results = q.limit(50).all()
        return {"results": [{"id": c.id, "subject": c.subject_id, "predicate": c.predicate_obj.name if c.predicate_obj else "unknown", "object": c.object_id} for c in results]}
    
    return {"error": "Invalid DSL syntax. Use 'Subject -> predicate -> Object' where anything can be '?'"}


# -------------------------
# SINGLE CLAIM DETAIL (for sidebar navigation)
# -------------------------

@app.get("/claim/{claim_id}")
def get_claim(claim_id: str, db: Session = Depends(get_db)):
    """Fetch a single claim with full evidence, subject/object entity names."""
    c = db.query(Claim).filter(Claim.id == claim_id).first()
    if not c:
        return {"error": "Claim not found"}

    subj = db.query(Entity).filter(Entity.id == c.subject_id).first()
    obj  = db.query(Entity).filter(Entity.id == c.object_id).first()
    evs  = db.query(Evidence).filter(Evidence.claim_id == c.id).all()

    return {
        "claim_id": c.id,
        "subject":  subj.name if subj else c.subject_id,
        "subject_id": c.subject_id,
        "predicate": c.predicate_obj.name if c.predicate_obj else "unknown",
        "object":   obj.name if obj  else c.object_id,
        "object_id": c.object_id,
        "status":   c.status,
        "confidence": c.confidence,
        "valid_from": c.valid_from.isoformat() if c.valid_from else None,
        "valid_to":   c.valid_to.isoformat()   if c.valid_to   else None,
        "evidence": [
            {
                "evidence_id":  ev.id,
                "artifact_id":  ev.artifact_id,
                "text_excerpt": ev.text_excerpt,
                "author":       ev.author,
                "timestamp":    ev.timestamp.isoformat() if ev.timestamp else None
            }
            for ev in evs
        ]
    }


# -------------------------
# EXTRACTION FEEDBACK LOOP (Feature 13)
# -------------------------
class FeedbackRequest(BaseModel):
    status: str
    correct_predicate: Optional[str] = None

@app.post("/claims/{claim_id}/feedback")
def submit_feedback(claim_id: str, feedback: FeedbackRequest, db: Session = Depends(get_db)):
    """Human-in-the-loop endpoint to correct or reject LLM extractions."""
    claim = db.query(Claim).filter(Claim.id == claim_id).first()
    if not claim:
        return {"error": "Claim not found"}
        
    claim.status = feedback.status
    if feedback.correct_predicate:
        pred_obj = db.query(Predicate).filter(Predicate.name == feedback.correct_predicate).first()
        if pred_obj:
            claim.predicate_id = pred_obj.id
            
    db.commit()
    return {"status": "success", "claim_id": claim.id}