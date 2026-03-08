import uuid
import re
import difflib
from datetime import datetime
from typing import Optional
from sqlalchemy.orm import Session
from models import Entity, EntityAlias, Claim, Evidence, Predicate


# Predicates where multiple objects can be simultaneously true.
# For these, we NEVER supersede existing claims when adding a new one.
# e.g. an issue can have both "docs" and "bug" labels at the same time.
MULTI_VALUE_PREDICATES = {
    "has_label", "mentions", "relates_to", "depends_on",
    "describes", "discusses", "proposes", "questions", 
    "suggests", "critiques", "warns", "states"
}

# Hard whitelist — if resolver receives a predicate outside this set,
# it raises rather than silently creating an "unknown" predicate.
# This is the last line of defense after the extractor's own whitelist.
ALLOWED_PREDICATES = {
    "mentions", "relates_to", "depends_on", "fixes", "introduces",
    "describes", "created_by", "belongs_to", "discusses", "proposes",
    "questions", "suggests", "critiques", "warns", "states",   # FIX 6
    # Structural predicates set by main.py directly (not from LLM)
    "is_closed", "status", "assigned_to", "has_label", "closed_by",
}


class Resolver:

    def __init__(self, db: Session):
        self.db = db

    # -------------------------
    # ENTITY CANONICALIZATION
    # -------------------------

    def canonicalize_entity(
        self,
        name: str,
        entity_type: str,
        canonical_id: Optional[str] = None,
    ) -> Entity:
        """
        Find or create an entity by name and type.

        Resolution order:
          1. Exact alias match (fastest, most reliable)
          2. canonical_id match (e.g. GitHub numeric ID — globally unique)
          3. Similarity match — only for types where fuzzy matching is safe
          4. Create new entity

        Similarity matching is intentionally restricted to "Concept" only.
        For Users, Issues, Repositories the name IS the identity — a typo
        or suffix should never silently merge two different real entities.
        """
        norm_name = self._normalize(name)

        if not norm_name:
            raise ValueError(f"Cannot canonicalize entity with empty name: {name!r}")

        # 1. Exact alias match
        alias = self.db.query(EntityAlias).filter(
            EntityAlias.alias == norm_name
        ).first()
        if alias:
            return alias.entity

        # 2. canonical_id match — if caller provides a stable external ID
        if canonical_id:
            entity = self.db.query(Entity).filter(
                Entity.canonical_id == canonical_id
            ).first()
            if entity:
                self._ensure_alias(norm_name, entity, confidence=1.0)
                return entity

        # 3. Similarity match — ONLY for Concept entities
        # For all other types (User, Issue, Repository, Label, etc.)
        # we treat the normalized name as a unique identifier.
        # This prevents "davidism" merging with "davidism2",
        # or "pallets/flask" merging with "pallets/click".
        best_entity = None
        best_score = 0.0

        if entity_type == "Concept":
            existing = self.db.query(Entity).filter(
                Entity.type == entity_type
            ).all()
            for e in existing:
                e_norm = self._normalize(e.name)
                score = difflib.SequenceMatcher(None, norm_name, e_norm).ratio()
                if score > 0.85 and score > best_score:
                    best_score = score
                    best_entity = e

        # 4. Create new entity if not found
        if best_entity:
            entity = best_entity
        else:
            entity = Entity(
                id=str(uuid.uuid4()),
                name=name,
                type=entity_type,
                canonical_id=canonical_id,
            )
            self.db.add(entity)
            self.db.flush()

        self._ensure_alias(
            norm_name, entity,
            confidence=best_score if best_entity else 1.0
        )
        return entity

    def _normalize(self, name: str) -> str:
        return re.sub(r'[^a-z0-9]', '', name.lower().strip())

    def _ensure_alias(self, norm_name: str, entity: Entity, confidence: float):
        """Create alias record if it doesn't already exist."""
        existing = self.db.query(EntityAlias).filter(
            EntityAlias.alias == norm_name
        ).first()
        if not existing:
            self.db.add(EntityAlias(
                alias=norm_name,
                entity_id=entity.id,
                source="resolver",
                confidence=confidence,
            ))
            self.db.commit()
            self.db.refresh(entity)

    # -------------------------
    # PREDICATE LOOKUP
    # -------------------------

    def get_or_create_predicate(
        self,
        name: str,
        category: str = "general",
        inverse_id: Optional[str] = None,
        is_transitive: bool = False,
        is_temporal: bool = False,
    ) -> Predicate:
        pred = self.db.query(Predicate).filter(Predicate.name == name).first()
        if not pred:
            pred = Predicate(
                id=str(uuid.uuid4()),
                name=name,
                category=category,
                inverse_id=inverse_id,
                is_transitive=is_transitive,
                is_temporal=is_temporal,
            )
            self.db.add(pred)
            self.db.flush()
            self.db.commit()
            self.db.refresh(pred)
        return pred

    def get_predicate_by_name(self, name: str) -> Predicate:
        """
        Look up a predicate by name.
        Raises ValueError for any predicate not in the whitelist —
        this is the last line of defense against invalid LLM predicates
        that slipped past the extractor's own validation.
        """
        if name not in ALLOWED_PREDICATES:
            raise ValueError(
                f"Predicate '{name}' is not in the allowed ontology. "
                f"Allowed: {sorted(ALLOWED_PREDICATES)}"
            )
        pred = self.db.query(Predicate).filter(Predicate.name == name).first()
        if not pred:
            raise ValueError(
                f"Predicate '{name}' is in the whitelist but was never seeded. "
                f"Call seed_ontology() before ingesting data."
            )
        return pred

    # -------------------------
    # CLAIM DEDUP
    # -------------------------

    def check_claim_dedup(
        self,
        subject_id: str,
        predicate: str,
        object_id: str,
    ) -> Optional[Claim]:
        """
        Check if an identical active claim already exists.
        Matches on subject + predicate + object (all three).
        """
        pred_obj = self.get_predicate_by_name(predicate)
        return self.db.query(Claim).filter(
            Claim.subject_id == subject_id,
            Claim.predicate_id == pred_obj.id,
            Claim.object_id == object_id,
            Claim.status == "active",
        ).first()

    # -------------------------
    # SUPERSEDE
    # -------------------------

    def supersede_active_claim(
        self,
        subject_id: str,
        predicate: str,
        new_valid_from: datetime,
        object_id: Optional[str] = None,
    ):
        """
        Mark an existing active claim as superseded.

        For single-value predicates (e.g. assigned_to, is_closed):
            supersedes ANY active claim with matching subject+predicate,
            regardless of object. Only one value is valid at a time.

        For multi-value predicates (e.g. has_label, mentions):
            object_id MUST be provided. Only supersedes the specific
            subject+predicate+object combination, because multiple labels
            can be active simultaneously.
        """
        pred_obj = self.get_predicate_by_name(predicate)

        query = self.db.query(Claim).filter(
            Claim.subject_id == subject_id,
            Claim.predicate_id == pred_obj.id,
            Claim.status == "active",
        )

        if predicate in MULTI_VALUE_PREDICATES:
            if object_id is None:
                raise ValueError(
                    f"object_id is required when superseding multi-value predicate '{predicate}'"
                )
            query = query.filter(Claim.object_id == object_id)

        existing = query.first()
        if existing:
            existing.valid_to = new_valid_from
            existing.status = "superseded"
            self.db.commit()

    def supersede_claim(
        self,
        subject_id: str,
        predicate: str,
        object_id: str,
        valid_to: datetime,
    ):
        """
        Public method called by main.py for explicit unassigned/unlabeled events.
        Always requires object_id — we're superseding a specific (subject, pred, object) triple.
        """
        pred_obj = self.get_predicate_by_name(predicate)
        existing = self.db.query(Claim).filter(
            Claim.subject_id == subject_id,
            Claim.predicate_id == pred_obj.id,
            Claim.object_id == object_id,
            Claim.status == "active",
        ).first()

        if existing:
            existing.valid_to = valid_to
            existing.status = "superseded"
            self.db.commit()

    # -------------------------
    # CREATE CLAIM + EVIDENCE
    # -------------------------

    def create_or_update_claim(
        self,
        subject_id: str,
        predicate: str,
        object_id: str,
        valid_from: datetime,
        asserted_at: datetime,
        artifact,
        # Evidence fields — from ClaimCandidate, not from artifact
        text_excerpt: Optional[str] = None,
        start_offset: Optional[int] = None,
        end_offset: Optional[int] = None,
        # Confidence from extractor (modality-adjusted * NLI score)
        confidence: float = 0.8,
    ) -> Claim:
        """
        Find or create a claim, then always attach evidence.

        If the exact same active claim already exists, we boost its confidence
        (corroboration from a second source) and attach another evidence record.

        If a different active claim exists for the same subject+predicate
        (single-value predicates only), we supersede it first.

        text_excerpt/start_offset/end_offset should come from ClaimCandidate.
        If not provided (structural claims from main.py), we fall back to
        the first 200 chars of the artifact — not ideal but acceptable for
        structural claims which don't need precise grounding.
        """

        # Resolve text_excerpt fallback for structural claims
        if text_excerpt is None:
            text_excerpt = artifact.content[:200]
            start_offset = 0
            end_offset = min(200, len(artifact.content))

        # FIX 3 — Self-loop guard: never store a claim where subject == object
        if subject_id == object_id:
            return None

        # Dedup: if identical active claim exists, boost confidence + add evidence
        existing = self.check_claim_dedup(subject_id, predicate, object_id)
        if existing:
            claim = existing
            # Corroboration: each new piece of evidence increases confidence
            # using a diminishing-returns formula
            claim.confidence = min(0.99, claim.confidence + (1 - claim.confidence) * 0.3)
            self.db.commit()
        else:
            # For single-value predicates: supersede any other active claim
            # for this subject+predicate before creating the new one
            if predicate not in MULTI_VALUE_PREDICATES:
                self.supersede_active_claim(subject_id, predicate, valid_from)

            pred_obj = self.get_predicate_by_name(predicate)

            claim = Claim(
                id=str(uuid.uuid4()),
                subject_id=subject_id,
                predicate_id=pred_obj.id,
                object_id=object_id,
                asserted_at=asserted_at,
                valid_from=valid_from,
                status="active",
                confidence=confidence,      # from extractor, not hardcoded
                extraction_version="v0.2",
            )
            self.db.add(claim)
            self.db.flush()  # flush so claim.id is available for FK in Evidence

        # Always attach evidence — even for existing claims,
        # a new artifact is a new piece of proof
        evidence = Evidence(
            id=str(uuid.uuid4()),
            claim_id=claim.id,
            artifact_id=artifact.id,
            text_excerpt=text_excerpt,      # actual grounded excerpt, not artifact[:200]
            start_offset=start_offset,
            end_offset=end_offset,
            author=artifact.author,
            timestamp=artifact.timestamp,
        )
        self.db.add(evidence)
        self.db.commit()
        self.db.refresh(claim)

        return claim