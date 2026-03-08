import sys
print("[ingest] Python started. Loading imports...", flush=True)
print(f"[ingest] Python {sys.version}", flush=True)
print(f"[ingest] sys.path: {sys.path[:3]}", flush=True)

import json
import uuid
from datetime import datetime
from urllib.parse import urlparse

from db import create_all, SessionLocal
print("[ingest] ✓ db", flush=True)
from models import Artifact
print("[ingest] ✓ models", flush=True)
from resolver import Resolver
print("[ingest] ✓ resolver", flush=True)
from extractor import Extractor
print("[ingest] ✓ extractor module (NLI not loaded yet)", flush=True)
from utils import generate_hash
print("[ingest] ✓ utils  — all imports done\n", flush=True)


def parse_time(ts):
    if not ts:
        return None
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def extract_repo_from_url(url: str) -> str:
    """Derive 'owner/repo' from a GitHub issue URL.
    e.g. 'https://github.com/pallets/flask/issues/42' -> 'pallets/flask'
    """
    parts = urlparse(url).path.strip("/").split("/")
    # parts = ['pallets', 'flask', 'issues', '42']
    return f"{parts[0]}/{parts[1]}"


def get_or_create_artifact(db, content, author, timestamp, content_hash):
    """Return existing artifact if already ingested, otherwise create new one.
    Uses flush (not commit) so caller controls transaction boundaries.
    Returns (artifact, is_new) so caller knows whether to run extraction.
    """
    artifact = db.query(Artifact).filter_by(content_hash=content_hash).first()
    if artifact:
        return artifact, False

    artifact = Artifact(
        id=str(uuid.uuid4()),
        content=content,
        author=author,
        timestamp=timestamp,
        content_hash=content_hash,
    )
    db.add(artifact)
    db.flush()  # get artifact.id without committing
    return artifact, True


def seed_ontology(resolver):
    """Pre-populate the allowed predicates with metadata for logic reasoning."""
    print("[ontology] Seeding predicate ontology...", flush=True)

    # Structural
    resolver.get_or_create_predicate("created_by", category="structural", is_temporal=True)
    resolver.get_or_create_predicate("belongs_to", category="structural")

    # State
    resolver.get_or_create_predicate("is_closed", category="state", is_temporal=True)
    resolver.get_or_create_predicate("closed_by", category="structural", is_temporal=True)
    resolver.get_or_create_predicate("status", category="state", is_temporal=True)
    resolver.get_or_create_predicate("assigned_to", category="state", is_temporal=True)
    resolver.get_or_create_predicate("has_label", category="state", is_temporal=True)

    # Semantic Extractions
    resolver.get_or_create_predicate("mentions", category="semantic")
    resolver.get_or_create_predicate("relates_to", category="semantic", is_transitive=True)
    resolver.get_or_create_predicate("introduces", category="semantic")
    resolver.get_or_create_predicate("describes", category="semantic")
    resolver.get_or_create_predicate("fixes", category="semantic", is_transitive=True)

    # Inverse definitions (depends_on / blocks)
    dep = resolver.get_or_create_predicate("depends_on", category="semantic", is_transitive=True)
    resolver.get_or_create_predicate(
        "blocks", category="semantic", inverse_id=dep.id, is_transitive=True
    )

    # Discourse / Conversational Relations
    resolver.get_or_create_predicate("discusses", category="discourse", is_temporal=True)
    resolver.get_or_create_predicate("proposes", category="discourse", is_temporal=True)
    resolver.get_or_create_predicate("questions", category="discourse", is_temporal=True)
    resolver.get_or_create_predicate("suggests", category="discourse", is_temporal=True)
    resolver.get_or_create_predicate("critiques", category="discourse", is_temporal=True)
    resolver.get_or_create_predicate("warns", category="discourse", is_temporal=True)
    resolver.get_or_create_predicate("states", category="discourse", is_temporal=True)

    print("[ontology] ✓ Predicates seeded.", flush=True)


def main():
    print("=" * 60, flush=True)
    print("[ingest] Starting ingestion pipeline...", flush=True)
    print("=" * 60, flush=True)

    create_all()
    print("[ingest] ✓ Database tables created/verified.", flush=True)

    db = SessionLocal()
    print("[ingest] ✓ DB session opened.", flush=True)

    resolver = Resolver(db)

    print("[ingest] Loading extractor (NLI model may take 1-2 min on first run)...", flush=True)
    extractor = Extractor(nli_enabled=False)  # NLI disabled — model download blocked
    print("[ingest] ✓ Extractor ready.", flush=True)

    seed_ontology(resolver)

    with open("data/corpus.json", "r") as f:
        corpus = json.load(f)
    print(f"[ingest] ✓ Corpus loaded: {len(corpus)} issues to process.\n", flush=True)

    total_claims = 0
    total_evidence = 0
    total_skipped_artifacts = 0

    for i, bundle in enumerate(corpus, 1):
        issue = bundle["issue"]
        events = bundle["events"]
        comments = bundle.get("comments", [])

        print(f"[ingest] {'─'*50}", flush=True)
        print(f"[ingest] Issue {i}/{len(corpus)}: #{issue['number']} by {issue['author']}", flush=True)
        print(f"[ingest]   title    : {issue['title'][:80]}", flush=True)
        print(f"[ingest]   comments : {len(comments)}  |  events: {len(events)}", flush=True)
        print(f"[ingest]   created  : {issue.get('created_at','?')}  |  closed: {issue.get('closed_at') or 'open'}", flush=True)

        created_at = parse_time(issue["created_at"])
        closed_at = parse_time(issue.get("closed_at"))

        # -------------------------------------------------------------------
        # ENTITY CREATION
        # -------------------------------------------------------------------
        repo_canonical = extract_repo_from_url(issue["url"])
        repo_entity = resolver.canonicalize_entity(repo_canonical, "Repository")
        print(f"[entities]  repo     : {repo_canonical}", flush=True)

        issue_entity = resolver.canonicalize_entity(
            f"Issue-{issue['number']}-{repo_canonical}",
            "Issue",
            canonical_id=str(issue["id"]),
        )
        print(f"[entities]  issue    : Issue-{issue['number']}-{repo_canonical}  (id={issue_entity.id[:8]}…)", flush=True)

        author_entity = resolver.canonicalize_entity(issue["author"], "User")
        print(f"[entities]  author   : {issue['author']}  (id={author_entity.id[:8]}…)", flush=True)

        # -------------------------------------------------------------------
        # ARTIFACT FOR ISSUE BODY
        # -------------------------------------------------------------------
        body_text = issue.get("body") or ""
        artifact_content = f"[{issue['author']} says]:\n{issue['title']}\n\n{body_text}"
        artifact_hash = generate_hash(artifact_content)
        artifact, is_new_artifact = get_or_create_artifact(
            db,
            content=artifact_content,
            author=issue["author"],
            timestamp=created_at,
            content_hash=artifact_hash,
        )
        db.commit()
        db.refresh(artifact)

        if is_new_artifact:
            print(f"[artifact]  issue body artifact created  ({len(artifact_content)} chars)", flush=True)
        else:
            print(f"[artifact]  issue body artifact already exists — skipping re-extraction", flush=True)
            total_skipped_artifacts += 1

        # -------------------------------------------------------------------
        # STRUCTURAL CLAIMS from issue body
        # -------------------------------------------------------------------
        print(f"[structural] Writing structural claims (belongs_to, created_by, is_closed…)", flush=True)

        resolver.create_or_update_claim(
            subject_id=issue_entity.id,
            predicate="belongs_to",
            object_id=repo_entity.id,
            valid_from=created_at,
            asserted_at=created_at,
            artifact=artifact,
        )

        resolver.create_or_update_claim(
            subject_id=issue_entity.id,
            predicate="created_by",
            object_id=author_entity.id,
            valid_from=created_at,
            asserted_at=created_at,
            artifact=artifact,
        )

        false_entity = resolver.canonicalize_entity("False", "Boolean")
        resolver.create_or_update_claim(
            subject_id=issue_entity.id,
            predicate="is_closed",
            object_id=false_entity.id,
            valid_from=created_at,
            asserted_at=created_at,
            artifact=artifact,
        )

        if closed_at:
            true_entity = resolver.canonicalize_entity("True", "Boolean")
            resolver.create_or_update_claim(
                subject_id=issue_entity.id,
                predicate="is_closed",
                object_id=true_entity.id,
                valid_from=closed_at,
                asserted_at=closed_at,
                artifact=artifact,
            )
            print(f"[structural]   is_closed=True at {closed_at}", flush=True)

        if issue.get("assignee"):
            assignee_entity = resolver.canonicalize_entity(issue["assignee"], "User")
            resolver.create_or_update_claim(
                subject_id=issue_entity.id,
                predicate="assigned_to",
                object_id=assignee_entity.id,
                valid_from=created_at,
                asserted_at=created_at,
                artifact=artifact,
            )
            print(f"[structural]   assigned_to={issue['assignee']}", flush=True)

        for label in issue.get("labels", []):
            label_entity = resolver.canonicalize_entity(label, "Label")
            resolver.create_or_update_claim(
                subject_id=issue_entity.id,
                predicate="has_label",
                object_id=label_entity.id,
                valid_from=created_at,
                asserted_at=created_at,
                artifact=artifact,
            )
            print(f"[structural]   has_label={label}", flush=True)

        # -------------------------------------------------------------------
        # SEMANTIC EXTRACTION FROM ISSUE BODY
        # -------------------------------------------------------------------
        print(f"[extract]  Issue body ({len(artifact.content)} chars) → running LLM+NLI…", flush=True)
        candidates = extractor.extract(artifact.content)
        print(f"[extract]  ✓ {len(candidates)} claims extracted from issue body", flush=True)

        issue_claims_saved = 0
        for candidate in candidates:
            subj = resolver.canonicalize_entity(candidate.subject_name, candidate.subject_type)
            obj = resolver.canonicalize_entity(candidate.object_name, candidate.object_type)
            claim = resolver.create_or_update_claim(
                subject_id=subj.id,
                predicate=candidate.predicate,
                object_id=obj.id,
                valid_from=created_at,
                asserted_at=created_at,
                artifact=artifact,
                text_excerpt=candidate.text_excerpt,
                start_offset=candidate.start_offset,
                end_offset=candidate.end_offset,
                confidence=candidate.confidence,
            )
            if claim:
                issue_claims_saved += 1
                total_claims += 1
                total_evidence += 1
                print(
                    f"  [saved]  {candidate.subject_name} –{candidate.predicate}→ "
                    f"{candidate.object_name[:60]}  (conf={candidate.confidence:.2f}  "
                    f"excerpt={len(candidate.text_excerpt)}ch)",
                    flush=True,
                )

        print(f"[extract]  {issue_claims_saved} semantic claims saved for issue body", flush=True)

        # -------------------------------------------------------------------
        # PROCESS COMMENTS
        # -------------------------------------------------------------------
        if comments:
            print(f"[comments] Processing {len(comments)} comments…", flush=True)

        comment_claims_total = 0
        for ci, comment in enumerate(comments, 1):
            comment_time = parse_time(comment["created_at"])
            comment_body = comment.get("body") or ""
            comment_author = comment["author"]

            resolver.canonicalize_entity(comment_author, "User")

            paragraphs = [p.strip() for p in comment_body.split("\n\n") if p.strip()]

            comment_dt = parse_time(comment["created_at"])
            is_closing = any(
                e["event"] == "closed" and
                e.get("actor") == comment_author and
                abs((parse_time(e["created_at"]) - comment_dt).total_seconds()) < 15
                for e in events
            )
            closing_ctx = " (Action: Closed the issue)" if is_closing else ""

            print(
                f"[comments]   #{ci} by {comment_author}  "
                f"({len(comment_body)} chars, {len(paragraphs)} paragraphs"
                f"{', CLOSING' if is_closing else ''})",
                flush=True,
            )

            for pi, raw_chunk in enumerate(paragraphs, 1):
                chunk_text = f"Issue Title: {issue['title']}{closing_ctx}\nIssue Author: {issue['author']}\n[{comment_author} says]:\n{raw_chunk}"
                chunk_hash = generate_hash(chunk_text)

                comment_artifact, is_new = get_or_create_artifact(
                    db,
                    content=chunk_text,
                    author=comment_author,
                    timestamp=comment_time,
                    content_hash=chunk_hash,
                )

                if not is_new:
                    print(f"[comments]     para {pi}/{len(paragraphs)}: artifact exists — skipping", flush=True)
                    total_skipped_artifacts += 1
                    continue

                db.commit()
                db.refresh(comment_artifact)
                print(
                    f"[comments]     para {pi}/{len(paragraphs)}: extracting ({len(chunk_text)} chars)…",
                    flush=True,
                )
                candidates = extractor.extract(comment_artifact.content)
                print(f"[comments]     → {len(candidates)} claims", flush=True)

                para_saved = 0
                for candidate in candidates:
                    subj = resolver.canonicalize_entity(candidate.subject_name, candidate.subject_type)
                    obj = resolver.canonicalize_entity(candidate.object_name, candidate.object_type)
                    claim = resolver.create_or_update_claim(
                        subject_id=subj.id,
                        predicate=candidate.predicate,
                        object_id=obj.id,
                        valid_from=comment_time,
                        asserted_at=comment_time,
                        artifact=comment_artifact,
                        text_excerpt=candidate.text_excerpt,
                        start_offset=candidate.start_offset,
                        end_offset=candidate.end_offset,
                        confidence=candidate.confidence,
                    )
                    if claim:
                        para_saved += 1
                        comment_claims_total += 1
                        total_claims += 1
                        total_evidence += 1
                        print(
                            f"    [saved]  {candidate.subject_name} –{candidate.predicate}→ "
                            f"{candidate.object_name[:60]}  (conf={candidate.confidence:.2f})",
                            flush=True,
                        )

                print(f"[comments]     para {pi}: {para_saved} claims saved", flush=True)

        if comments:
            print(f"[comments] ✓ {comment_claims_total} total claims from comments", flush=True)

        # -------------------------------------------------------------------
        # PROCESS EVENTS
        # -------------------------------------------------------------------
        print(f"[events]   Processing {len(events)} events…", flush=True)
        event_claims = 0

        for event in events:
            event_time = parse_time(event["created_at"])
            event_type = event["event"]
            event_actor = event.get("actor") or "system"

            resolver.canonicalize_entity(event_actor, "User")

            event_hash = generate_hash(str(event))
            event_artifact, _ = get_or_create_artifact(
                db,
                content=str(event),
                author=event_actor,
                timestamp=event_time,
                content_hash=event_hash,
            )
            db.commit()
            db.refresh(event_artifact)

            if event_type == "closed":
                true_entity = resolver.canonicalize_entity("True", "Boolean")
                resolver.create_or_update_claim(
                    subject_id=issue_entity.id,
                    predicate="is_closed",
                    object_id=true_entity.id,
                    valid_from=event_time,
                    asserted_at=event_time,
                    artifact=event_artifact,
                )
                # Link actor to the issue via closed_by so they're discoverable via hop2
                actor_entity = resolver.canonicalize_entity(event_actor, "User")
                resolver.create_or_update_claim(
                    subject_id=issue_entity.id,
                    predicate="closed_by",
                    object_id=actor_entity.id,
                    valid_from=event_time,
                    asserted_at=event_time,
                    artifact=event_artifact,
                )
                print(f"[events]     closed   by {event_actor} at {event_time}", flush=True)
                event_claims += 2

            elif event_type == "reopened":
                false_entity = resolver.canonicalize_entity("False", "Boolean")
                resolver.create_or_update_claim(
                    subject_id=issue_entity.id,
                    predicate="is_closed",
                    object_id=false_entity.id,
                    valid_from=event_time,
                    asserted_at=event_time,
                    artifact=event_artifact,
                )
                print(f"[events]     reopened by {event_actor} at {event_time}", flush=True)
                event_claims += 1

            elif event_type == "assigned" and event.get("assignee"):
                assignee_entity = resolver.canonicalize_entity(event["assignee"], "User")
                resolver.create_or_update_claim(
                    subject_id=issue_entity.id,
                    predicate="assigned_to",
                    object_id=assignee_entity.id,
                    valid_from=event_time,
                    asserted_at=event_time,
                    artifact=event_artifact,
                )
                print(f"[events]     assigned → {event['assignee']} at {event_time}", flush=True)
                event_claims += 1

            elif event_type == "unassigned" and event.get("assignee"):
                assignee_entity = resolver.canonicalize_entity(event["assignee"], "User")
                resolver.supersede_claim(
                    subject_id=issue_entity.id,
                    predicate="assigned_to",
                    object_id=assignee_entity.id,
                    valid_to=event_time,
                )
                print(f"[events]     unassigned {event['assignee']} at {event_time}", flush=True)

            elif event_type == "labeled" and event.get("label"):
                label_entity = resolver.canonicalize_entity(event["label"], "Label")
                resolver.create_or_update_claim(
                    subject_id=issue_entity.id,
                    predicate="has_label",
                    object_id=label_entity.id,
                    valid_from=event_time,
                    asserted_at=event_time,
                    artifact=event_artifact,
                )
                print(f"[events]     labeled  '{event['label']}' at {event_time}", flush=True)
                event_claims += 1

            elif event_type == "unlabeled" and event.get("label"):
                label_entity = resolver.canonicalize_entity(event["label"], "Label")
                resolver.supersede_claim(
                    subject_id=issue_entity.id,
                    predicate="has_label",
                    object_id=label_entity.id,
                    valid_to=event_time,
                )
                print(f"[events]     unlabeled '{event['label']}' at {event_time}", flush=True)

            # Silently ignored: mentioned, subscribed, locked, renamed, milestoned, etc.

        print(f"[events]   ✓ {event_claims} claims from events", flush=True)
        print(
            f"[ingest] Issue #{issue['number']} done — "
            f"semantic: {issue_claims_saved}, comments: {comment_claims_total}, events: {event_claims}",
            flush=True,
        )

    db.close()

    print("\n" + "=" * 60, flush=True)
    print("[ingest] ✅ Ingestion complete!", flush=True)
    print(f"[ingest]   total claims saved  : {total_claims}", flush=True)
    print(f"[ingest]   total evidence rows : {total_evidence}", flush=True)
    print(f"[ingest]   skipped artifacts   : {total_skipped_artifacts}  (already in DB)", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()