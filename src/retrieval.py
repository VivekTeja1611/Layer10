"""
retrieval.py — Keyword-based search over the knowledge graph.

Search strategy:
  hop1: find claims directly involving matching entities or predicates
  hop2: optionally expand to connected claims, but capped and scored separately

Superseded claims are included when include_historical=True so callers
can answer questions about past state (e.g. "who was assigned before?").
"""

from typing import List, Dict, Any
from sqlalchemy.orm import Session
from sqlalchemy import or_
from src.models import Entity, EntityAlias, Claim, Evidence, Predicate


def search_claims(
    db: Session,
    query: str,
    include_historical: bool = False,
    hop2_enabled: bool = True,         # FIX 4: default True, BFS through Users only
) -> List[Dict[str, Any]]:

    """
    Keyword-based search over entities and predicates.

    Parameters
    ----------
    query:
        Search term — matched against entity names, canonical_ids, aliases,
        and predicate names.
    include_historical:
        If True, includes superseded claims alongside active ones.
        Needed for questions about past state.
        Default False — current state only.
    hop2_enabled:
        If True, expands results to include claims connected to hop1 results.
        WARNING: for small corpora this returns almost the entire graph.
        Only enable for large corpora with targeted queries.
        Default False.
    """
    if not query or not query.strip():
        return []

    # ------------------------------------------------------------------
    # 1. Find matching entities
    #    Search: entity name, canonical_id, and aliases table
    # ------------------------------------------------------------------

    # Search entity name and canonical_id
    name_matches = db.query(Entity).filter(
        or_(
            Entity.name.ilike(f"%{query}%"),
            Entity.canonical_id.ilike(f"%{query}%"),
        )
    ).all()

    # Search aliases table — catches normalized forms and alternate names
    alias_matches = db.query(EntityAlias).filter(
        EntityAlias.alias.ilike(f"%{query}%")
    ).all()

    # Combine, deduplicate by entity ID
    entity_map_by_id: Dict[str, Entity] = {}
    for e in name_matches:
        entity_map_by_id[e.id] = e
    for a in alias_matches:
        entity_map_by_id[a.entity_id] = a.entity

    entity_ids = list(entity_map_by_id.keys())

    # ------------------------------------------------------------------
    # 2. Determine which statuses to include
    # ------------------------------------------------------------------
    if include_historical:
        status_filter = Claim.status.in_(["active", "superseded"])
    else:
        status_filter = (Claim.status == "active")

    # ------------------------------------------------------------------
    # 3. hop1: claims directly involving matching entities or predicates
    # ------------------------------------------------------------------
    hop1_query = (
        db.query(Claim)
        .join(Predicate, Claim.predicate_id == Predicate.id)
        .filter(
            status_filter,
            or_(
                Claim.subject_id.in_(entity_ids),
                Claim.object_id.in_(entity_ids),
                Predicate.name.ilike(f"%{query}%"),
            ),
        )
    )
    hop1_claims = hop1_query.all()

    # ------------------------------------------------------------------
    # 4. hop2 (FIX 4): BFS expansion through User entities in hop1 results.
    #    When a User appears in a hop1 claim, find ALL other claims that
    #    same User is involved in. This links related topics via shared
    #    participants (e.g., "davidism discusses teardown" → all of davidism's claims).
    #
    #    This is intentionally narrower than a full 2-hop: we only expand
    #    through User-typed entities to avoid the full-graph explosion that
    #    happens when you pivot through Issue or Concept nodes.
    # ------------------------------------------------------------------
    hop2_claims = []
    if hop2_enabled and hop1_claims:
        # Collect all entity IDs that appear in hop1 claims
        hop1_entity_ids: set = set()
        for c in hop1_claims:
            hop1_entity_ids.add(c.subject_id)
            hop1_entity_ids.add(c.object_id)

        # Find which of those entities are User-typed
        user_entities = db.query(Entity).filter(
            Entity.id.in_(hop1_entity_ids),
            Entity.type == "User",
        ).all()

        user_ids = {u.id for u in user_entities}

        # Expand: fetch all claims where a User from hop1 is subject OR object
        if user_ids:
            hop2_claims = (
                db.query(Claim)
                .filter(
                    status_filter,
                    or_(
                        Claim.subject_id.in_(user_ids),
                        Claim.object_id.in_(user_ids),
                    ),
                )
                .limit(100)   # hard cap — never return unbounded results
                .all()
            )

    # ------------------------------------------------------------------
    # 5. Deduplicate claims, track which hop each came from
    # ------------------------------------------------------------------

    hop1_ids = {c.id for c in hop1_claims}
    all_claims_map: Dict[str, Claim] = {c.id: c for c in hop1_claims}

    hop2_only_ids = set()
    for c in hop2_claims:
        if c.id not in all_claims_map:
            all_claims_map[c.id] = c
            hop2_only_ids.add(c.id)

    all_claims = list(all_claims_map.values())

    if not all_claims:
        return []

    claim_ids = [c.id for c in all_claims]

    # ------------------------------------------------------------------
    # 6. Prefetch evidence (batch query — avoids N+1)
    # ------------------------------------------------------------------
    evidences = db.query(Evidence).filter(
        Evidence.claim_id.in_(claim_ids)
    ).all()

    evidence_map: Dict[str, List[Evidence]] = {}
    for ev in evidences:
        evidence_map.setdefault(ev.claim_id, []).append(ev)

    # ------------------------------------------------------------------
    # 7. Prefetch entities (batch query — avoids N+1)
    # ------------------------------------------------------------------
    all_entity_ids = set()
    for c in all_claims:
        all_entity_ids.add(c.subject_id)
        all_entity_ids.add(c.object_id)

    entities = db.query(Entity).filter(Entity.id.in_(all_entity_ids)).all()
    entity_name_map: Dict[str, str] = {e.id: e.name for e in entities}

    # ------------------------------------------------------------------
    # 8. Prefetch predicates (batch query — avoids N+1 lazy loads)
    # ------------------------------------------------------------------
    predicate_ids = {c.predicate_id for c in all_claims}
    predicates = db.query(Predicate).filter(Predicate.id.in_(predicate_ids)).all()
    predicate_name_map: Dict[str, str] = {p.id: p.name for p in predicates}

    # ------------------------------------------------------------------
    # 9. Construct response
    # ------------------------------------------------------------------
    results = []

    for claim in all_claims:
        evidence_list = evidence_map.get(claim.id, [])

        results.append({
            "claim_id":   claim.id,
            "subject":    entity_name_map.get(claim.subject_id, claim.subject_id),
            "predicate":  predicate_name_map.get(claim.predicate_id, "unknown"),
            "object":     entity_name_map.get(claim.object_id, claim.object_id),
            "status":     claim.status,
            "confidence": claim.confidence,
            "valid_from": claim.valid_from.isoformat() if claim.valid_from else None,
            "valid_to":   claim.valid_to.isoformat()   if claim.valid_to   else None,
            # hop1 = direct match, hop2 = connected via graph expansion
            "relevance":  "hop1" if claim.id in hop1_ids else "hop2",
            "evidence": [
                {
                    "evidence_id":  ev.id,
                    "artifact_id":  ev.artifact_id,
                    "text_excerpt": ev.text_excerpt,
                    "author":       ev.author,
                    "timestamp":    ev.timestamp.isoformat() if ev.timestamp else None,
                }
                for ev in evidence_list
            ],
        })

    return results