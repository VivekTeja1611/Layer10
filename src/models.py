from sqlalchemy import (
    Column,
    String,
    Float,
    Integer,
    ForeignKey,
    DateTime,
    Index,
    Boolean
)
from sqlalchemy.orm import declarative_base, relationship
from datetime import datetime

Base = declarative_base()


# -------------------------
# ENTITY
# -------------------------

class Entity(Base):
    __tablename__ = "entities"

    id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    type = Column(String, nullable=False)  # e.g., Issue, User, Boolean
    canonical_id = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    subject_claims = relationship(
        "Claim",
        foreign_keys="Claim.subject_id",
        back_populates="subject"
    )

    object_claims = relationship(
        "Claim",
        foreign_keys="Claim.object_id",
        back_populates="object"
    )
    aliases = relationship("EntityAlias", back_populates="entity")


# -------------------------
# ENTITY ALIAS
# -------------------------

class EntityAlias(Base):
    __tablename__ = "entity_aliases"

    alias = Column(String, primary_key=True)
    entity_id = Column(String, ForeignKey("entities.id"), nullable=False)
    source = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)

    entity = relationship("Entity", back_populates="aliases")


# -------------------------
# PREDICATE
# -------------------------

class Predicate(Base):
    __tablename__ = "predicates"

    id = Column(String, primary_key=True)
    name = Column(String, nullable=False, unique=True)
    category = Column(String, nullable=False, default="general")
    description = Column(String, nullable=True)

    inverse_id = Column(String, ForeignKey("predicates.id"), nullable=True)
    is_transitive = Column(Boolean, default=False)
    is_temporal = Column(Boolean, default=False)

    inverse = relationship("Predicate", remote_side=[id])

    claims = relationship("Claim", back_populates="predicate_obj")


# -------------------------
# CLAIM
# -------------------------

class Claim(Base):
    __tablename__ = "claims"

    id = Column(String, primary_key=True)

    subject_id = Column(String, ForeignKey("entities.id"), nullable=False)
    predicate_id = Column(String, ForeignKey("predicates.id"), nullable=False)
    object_id = Column(String, ForeignKey("entities.id"), nullable=False)

    # When the statement was asserted in source
    asserted_at = Column(DateTime, nullable=False)

    # When it became valid in real-world time
    valid_from = Column(DateTime, nullable=False)

    # When it stopped being valid
    valid_to = Column(DateTime, nullable=True)

    status = Column(String, nullable=False)  
    # active / superseded / deprecated

    confidence = Column(Float, nullable=False)
    extraction_version = Column(String, nullable=False)

    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    subject = relationship(
        "Entity",
        foreign_keys=[subject_id],
        back_populates="subject_claims"
    )

    object = relationship(
        "Entity",
        foreign_keys=[object_id],
        back_populates="object_claims"
    )

    evidences = relationship(
        "Evidence",
        back_populates="claim",
        cascade="all, delete-orphan"
    )

    predicate_obj = relationship("Predicate", back_populates="claims")

    __table_args__ = (
        Index("idx_subject_predicate_status", "subject_id", "predicate_id", "status"),
        Index("idx_object_predicate_status", "object_id", "predicate_id", "status"),
        Index("idx_validity", "valid_from", "valid_to"),
    )


# -------------------------
# EVIDENCE
# -------------------------

class Evidence(Base):
    __tablename__ = "evidence"

    id = Column(String, primary_key=True)

    claim_id = Column(String, ForeignKey("claims.id"), nullable=False)
    artifact_id = Column(String, ForeignKey("artifacts.id"), nullable=False)

    text_excerpt = Column(String, nullable=False)
    start_offset = Column(Integer, nullable=False)
    end_offset = Column(Integer, nullable=False)

    author = Column(String, nullable=False)

    # Timestamp of source artifact (NOT ingestion time)
    timestamp = Column(DateTime, nullable=False)

    created_at = Column(DateTime, default=datetime.utcnow)

    claim = relationship("Claim", back_populates="evidences")
    artifact = relationship("Artifact", back_populates="evidences")


# -------------------------
# ARTIFACT
# -------------------------

class Artifact(Base):
    __tablename__ = "artifacts"

    id = Column(String, primary_key=True)

    content = Column(String, nullable=False)
    author = Column(String, nullable=False)

    # Real event time from GitHub
    timestamp = Column(DateTime, nullable=False)

    content_hash = Column(String, nullable=False, unique=True)

    created_at = Column(DateTime, default=datetime.utcnow)

    evidences = relationship(
        "Evidence",
        back_populates="artifact",
        cascade="all, delete-orphan"
    )