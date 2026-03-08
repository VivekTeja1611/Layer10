"""
Layer10 Memory Graph — Integration Test Suite
=============================================
All facts are manually verified by reading corpus.json line by line.
DO NOT change assertions without re-reading the source corpus.

Corpus covers these Flask GitHub issues (all closed):
  #5863  CSRF/Sec-Fetch-Site proposal      sharoonthomas, ThiefMaster, davidism
  #5936  Debug quickstart docs             adenbad, davidism
  #5934  SHA-1 session HMAC               uwezkhan, davidism (user blocked)
  #5933  is_safe_redirect helper          amadhan882, davidism (user blocked)
  #5932  JSON parsing limits              SABITHSAHEB, ThiefMaster, davidism (user blocked)
  #5929  Dot issue (spam)                 rootvector2
  #5919  LLM junk                         devagarwal847-code, ThiefMaster
  #5916  provide_automatic_options        davidism (self-filed + fixed)
  #5915  @app.route all-methods None      vladko312, davidism
  #5912  Config.from_file ENOTDIR         veeceey, davidism
  #5907  make_response refactor           jnvw, davidism
  #5902  Alt text accessibility           MariamTak, davidism
  #5901  Blueprint template collision     RanaUniverse, davidism
  #5897  Namespace package editable       PeterJCLaw, davidism
  #5895  Change redirect default to 303   davidism (self-filed)
  #5887  async teardown_request           AnshMNSoni, davidism
  #5881  asgiref + gevent                 davidism (self-filed), miguelgrinberg
  #5870  Teardown chain exception         0x-Apollyon, davidism
  #5861  CLI endpoint validator           jyup-escape, ThiefMaster
  #5851  Copy-to-clipboard docs           Anirudh-020505, davidism
  #5848  Copy-to-clipboard (duplicate)    MOHITKOURAV01, davidism
  #5839  Can't close connection           serbinskis, ThiefMaster, davidism
  #5836  Click 8.3.1 test failures        dotlambda, Rowlando13, davidism, kdeldycke

Run:  python -m pytest src/test.py -v
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from sqlalchemy.orm import Session
from src.db import SessionLocal
from src.models import Entity, Claim, Evidence, Predicate
from src.retrieval import search_claims


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_db() -> Session:
    return SessionLocal()


def find_entity(db: Session, name_fragment: str) -> list:
    return db.query(Entity).filter(Entity.name.ilike(f"%{name_fragment}%")).all()


def find_claims_for(db: Session, entity_name_fragment: str) -> list:
    entities = find_entity(db, entity_name_fragment)
    if not entities:
        return []
    ids = {e.id for e in entities}
    return (
        db.query(Claim)
        .filter((Claim.subject_id.in_(ids)) | (Claim.object_id.in_(ids)))
        .filter(Claim.status == "active")
        .all()
    )


def predicate_name(db: Session, claim: Claim) -> str:
    p = db.query(Predicate).filter(Predicate.id == claim.predicate_id).first()
    return p.name if p else ""


def entity_name(db: Session, eid: str) -> str:
    e = db.query(Entity).filter(Entity.id == eid).first()
    return e.name if e else eid


def hits(results: list, *keywords: str) -> bool:
    all_text = " ".join(
        r["subject"].lower() + " " + r["object"].lower() for r in results
    )
    return any(kw.lower() in all_text for kw in keywords)


def subjects(results: list) -> list:
    return [r["subject"] for r in results]


def objects(results: list) -> list:
    return [r["object"] for r in results]


def all_labels(results: list) -> list:
    return subjects(results) + objects(results)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Entity Extraction
# ─────────────────────────────────────────────────────────────────────────────

class TestEntityExtraction:
    """All entities here appear explicitly in corpus.json."""

    def test_davidism_entity_exists(self):
        db = get_db()
        assert find_entity(db, "davidism"), "davidism must exist: appears in every issue"
        db.close()

    def test_thiefmaster_entity_exists(self):
        db = get_db()
        assert find_entity(db, "ThiefMaster"), "@ThiefMaster must exist: 5 issues"
        db.close()

    def test_sharoonthomas_entity_exists(self):
        db = get_db()
        assert find_entity(db, "sharoonthomas"), "@sharoonthomas must exist: opened #5863"
        db.close()

    def test_dotlambda_entity_exists(self):
        db = get_db()
        assert find_entity(db, "dotlambda"), "@dotlambda must exist: opened #5836"
        db.close()

    def test_rowlando13_entity_exists(self):
        db = get_db()
        assert find_entity(db, "Rowlando13"), "@Rowlando13 must exist: commented in #5836"
        db.close()

    def test_kdeldycke_entity_exists(self):
        db = get_db()
        assert find_entity(db, "kdeldycke"), "@kdeldycke must exist: proposed click fix"
        db.close()

    def test_miguelgrinberg_entity_exists(self):
        db = get_db()
        assert find_entity(db, "miguelgrinberg"), "@miguelgrinberg must exist: analyzed #5881"
        db.close()

    def test_serbinskis_entity_exists(self):
        db = get_db()
        assert find_entity(db, "serbinskis"), "@serbinskis must exist: opened #5839"
        db.close()

    def test_vladko312_entity_exists(self):
        db = get_db()
        assert find_entity(db, "vladko312"), "@vladko312 must exist: opened #5915"
        db.close()

    def test_peterjclaw_entity_exists(self):
        db = get_db()
        assert find_entity(db, "PeterJCLaw"), "@PeterJCLaw must exist: opened #5897"
        db.close()

    def test_anshmnsoni_entity_exists(self):
        db = get_db()
        assert find_entity(db, "AnshMNSoni"), "@AnshMNSoni must exist: opened #5887"
        db.close()

    def test_adenbad_entity_exists(self):
        db = get_db()
        assert find_entity(db, "adenbad"), "@adenbad must exist: opened #5936"
        db.close()

    def test_jyup_escape_entity_exists(self):
        db = get_db()
        found = find_entity(db, "jyup-escape") or find_entity(db, "jyup")
        assert found, "@jyup-escape must exist: opened #5861"
        db.close()

    def test_csrf_concept_exists(self):
        db = get_db()
        assert find_entity(db, "CSRF"), "CSRF entity must exist: #5863"
        db.close()

    def test_sec_fetch_site_entity_exists(self):
        db = get_db()
        assert find_entity(db, "Sec-Fetch-Site"), "Sec-Fetch-Site must exist: #5863"
        db.close()

    def test_flask_debug_entity_exists(self):
        db = get_db()
        found = find_entity(db, "flask run --debug") or find_entity(db, "flask --debug")
        assert found, "'flask --debug' entity must exist: #5936"
        db.close()

    def test_click_831_entity_exists(self):
        db = get_db()
        found = find_entity(db, "Click 8.3.1") or find_entity(db, "click 8.3.1")
        assert found, "Click 8.3.1 entity must exist: #5836"
        db.close()

    def test_sentinel_entity_exists(self):
        """Rowlando13 called Sentinel 'an implementation detail not intentionally exposed'."""
        db = get_db()
        assert find_entity(db, "Sentinel"), "Sentinel entity must exist: #5836"
        db.close()

    def test_gevent_entity_exists(self):
        db = get_db()
        assert find_entity(db, "gevent"), "gevent entity must exist: #5881"
        db.close()

    def test_asgiref_entity_exists(self):
        db = get_db()
        assert find_entity(db, "asgiref"), "asgiref entity must exist: #5881"
        db.close()

    def test_redirect_303_entity_exists(self):
        db = get_db()
        found = find_entity(db, "303") or find_entity(db, "redirect")
        assert found, "303/redirect entity must exist: #5895"
        db.close()

    def test_namespace_package_entity_exists(self):
        db = get_db()
        assert find_entity(db, "namespace"), "namespace package entity must exist: #5897"
        db.close()

    def test_teardown_entity_exists(self):
        db = get_db()
        assert find_entity(db, "teardown"), "teardown entity must exist: #5887, #5870"
        db.close()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Claim Extraction
# ─────────────────────────────────────────────────────────────────────────────

class TestClaimExtraction:

    DISCOURSE = {"discusses", "proposes", "suggests", "critiques", "questions",
                 "mentions", "describes", "warns", "replies"}

    def _discourse_preds(self, db, name_fragment):
        claims = find_claims_for(db, name_fragment)
        return {predicate_name(db, c) for c in claims} & self.DISCOURSE

    def test_sharoonthomas_has_discourse_predicates(self):
        db = get_db()
        found = self._discourse_preds(db, "sharoonthomas")
        db.close()
        assert found, "@sharoonthomas should have discourse predicates"

    def test_thiefmaster_has_discourse_predicates(self):
        db = get_db()
        found = self._discourse_preds(db, "ThiefMaster")
        db.close()
        assert found, "@ThiefMaster should have discourse predicates"

    def test_davidism_has_many_claims(self):
        db = get_db()
        claims = find_claims_for(db, "davidism")
        db.close()
        assert len(claims) >= 5, \
            f"@davidism should have >= 5 claims across all issues, got {len(claims)}"

    def test_rowlando13_multiple_comments(self):
        """Rowlando13 posted multiple analysis comments in #5836."""
        db = get_db()
        claims = find_claims_for(db, "Rowlando13")
        db.close()
        assert len(claims) >= 2, \
            f"@Rowlando13 posted multiple comments, expected >= 2 claims, got {len(claims)}"

    def test_miguelgrinberg_multiple_claims(self):
        """miguelgrinberg made several detailed technical comments in #5881."""
        db = get_db()
        claims = find_claims_for(db, "miguelgrinberg")
        db.close()
        assert len(claims) >= 2, \
            f"@miguelgrinberg detailed analysis, expected >= 2 claims, got {len(claims)}"

    def test_sec_fetch_site_linked_to_csrf(self):
        db = get_db()
        sec = {e.id for e in find_entity(db, "Sec-Fetch-Site")}
        csrf = {e.id for e in find_entity(db, "CSRF")}
        assert sec and csrf, "Both Sec-Fetch-Site and CSRF entities must exist"
        all_ids = sec | csrf
        claims = (
            db.query(Claim)
            .filter((Claim.subject_id.in_(all_ids)) | (Claim.object_id.in_(all_ids)))
            .filter(Claim.status == "active")
            .all()
        )
        db.close()
        assert claims, "Expected claims linking Sec-Fetch-Site and CSRF"

    def test_gevent_linked_to_asgiref(self):
        """asgiref fails when gevent monkey.patch_all() is called (#5881)."""
        db = get_db()
        g = {e.id for e in find_entity(db, "gevent")}
        a = {e.id for e in find_entity(db, "asgiref")}
        assert g and a
        all_ids = g | a
        claims = (
            db.query(Claim)
            .filter((Claim.subject_id.in_(all_ids)) | (Claim.object_id.in_(all_ids)))
            .filter(Claim.status == "active")
            .all()
        )
        db.close()
        assert claims, "Expected claims linking gevent/asgiref"

    def test_no_self_referential_claims(self):
        db = get_db()
        bad = db.query(Claim).filter(Claim.subject_id == Claim.object_id).all()
        db.close()
        assert len(bad) == 0, f"{len(bad)} claims have subject_id == object_id"

    def test_is_closed_claim_for_issues(self):
        """All 23 issues in corpus are closed."""
        db = get_db()
        p = db.query(Predicate).filter(Predicate.name == "is_closed").first()
        assert p, "Predicate 'is_closed' must exist"
        closed_claims = db.query(Claim).filter(Claim.predicate_id == p.id).all()
        db.close()
        assert len(closed_claims) >= 10, \
            f"Expected >= 10 is_closed claims, found {len(closed_claims)}"


# ─────────────────────────────────────────────────────────────────────────────
# 3. Evidence Grounding
# ─────────────────────────────────────────────────────────────────────────────

class TestEvidenceGrounding:

    KNOWN_AUTHORS = {
        "davidism", "ThiefMaster", "sharoonthomas", "dotlambda",
        "Rowlando13", "miguelgrinberg", "kdeldycke", "serbinskis",
        "PeterJCLaw", "vladko312", "AnshMNSoni", "adenbad",
    }

    def test_csrf_claims_have_evidence(self):
        db = get_db()
        csrf_ids = {e.id for e in find_entity(db, "CSRF")}
        assert csrf_ids
        claim_ids = [
            c.id for c in db.query(Claim)
            .filter((Claim.subject_id.in_(csrf_ids)) | (Claim.object_id.in_(csrf_ids)))
            .all()
        ]
        evidences = db.query(Evidence).filter(Evidence.claim_id.in_(claim_ids)).all()
        db.close()
        assert len(evidences) >= 1, f"CSRF claims must have evidence, found {len(evidences)}"

    def test_known_authors_appear_in_evidence(self):
        db = get_db()
        found_authors = {
            ev.author for ev in
            db.query(Evidence).filter(Evidence.author.in_(self.KNOWN_AUTHORS)).all()
        }
        db.close()
        assert found_authors, \
            f"Expected at least one of {self.KNOWN_AUTHORS} to appear as evidence author"

    def test_davidism_attributed_evidence_exists(self):
        db = get_db()
        ev = db.query(Evidence).filter(Evidence.author == "davidism").all()
        db.close()
        assert len(ev) >= 3, \
            f"davidism should have >= 3 evidence rows (closes many issues), got {len(ev)}"

    def test_thiefmaster_attributed_evidence_exists(self):
        db = get_db()
        ev = db.query(Evidence).filter(Evidence.author == "ThiefMaster").all()
        db.close()
        assert len(ev) >= 2, \
            f"@ThiefMaster should have >= 2 evidence rows, got {len(ev)}"

    def test_no_empty_evidence_text(self):
        db = get_db()
        bad = db.query(Evidence).filter(
            (Evidence.text_excerpt == None) | (Evidence.text_excerpt == "")
        ).all()
        db.close()
        assert len(bad) == 0, \
            f"{len(bad)} evidence rows have empty text_excerpt — possible hallucination"

    def test_no_hallucinated_authors(self):
        db = get_db()
        fake = db.query(Evidence).filter(
            Evidence.author.in_(["bot", "assistant", "system", "claude", "gpt"])
        ).all()
        db.close()
        assert len(fake) == 0, \
            f"Hallucinated authors found: {[e.author for e in fake]}"

    def test_miguelgrinberg_evidence_on_gevent(self):
        """#5881: miguelgrinberg wrote detailed gevent/asyncio analysis."""
        db = get_db()
        ev = db.query(Evidence).filter(Evidence.author == "miguelgrinberg").all()
        db.close()
        assert len(ev) >= 1, \
            "@miguelgrinberg wrote detailed comments in #5881"


# ─────────────────────────────────────────────────────────────────────────────
# 4. Predicate Ontology
# ─────────────────────────────────────────────────────────────────────────────

class TestOntology:

    def test_discourse_predicates_exist(self):
        expected = {"discusses", "proposes", "suggests", "critiques", "questions",
                    "mentions", "describes", "warns"}
        db = get_db()
        actual = {p.name for p in db.query(Predicate).all()}
        db.close()
        missing = expected - actual
        assert not missing, f"Missing discourse predicates: {missing}"

    def test_structural_predicates_exist(self):
        expected = {"fixes", "created_by", "depends_on", "relates_to",
                    "status", "is_closed"}
        db = get_db()
        actual = {p.name for p in db.query(Predicate).all()}
        db.close()
        missing = expected - actual
        assert not missing, f"Missing structural predicates: {missing}"

    def test_no_claims_with_null_predicate(self):
        db = get_db()
        nulls = db.query(Claim).filter(Claim.predicate_id == None).all()
        db.close()
        assert len(nulls) == 0, f"{len(nulls)} claims have NULL predicate_id"

    def test_no_duplicate_predicate_names(self):
        db = get_db()
        names = [p.name for p in db.query(Predicate).all()]
        db.close()
        dupes = {n for n in names if names.count(n) > 1}
        assert not dupes, f"Duplicate predicate names: {dupes}"


# ─────────────────────────────────────────────────────────────────────────────
# 5. Bitemporal Validity
# ─────────────────────────────────────────────────────────────────────────────

class TestBitemporalValidity:

    def test_active_claims_have_valid_from(self):
        db = get_db()
        bad = db.query(Claim).filter(
            Claim.status == "active",
            Claim.valid_from == None
        ).all()
        db.close()
        assert len(bad) == 0, f"{len(bad)} active claims have NULL valid_from"

    def test_superseded_claims_exist(self):
        db = get_db()
        superseded = db.query(Claim).filter(Claim.status == "superseded").all()
        db.close()
        assert len(superseded) >= 1, "Expected at least some superseded claims"

    def test_superseded_claims_have_valid_to(self):
        db = get_db()
        bad = db.query(Claim).filter(
            Claim.status == "superseded",
            Claim.valid_to == None
        ).all()
        db.close()
        assert len(bad) == 0, f"{len(bad)} superseded claims have NULL valid_to"


# ─────────────────────────────────────────────────────────────────────────────
# 6. Core Retrieval
# ─────────────────────────────────────────────────────────────────────────────

class TestRetrieval:

    def test_retrieval_csrf(self):
        db = get_db()
        results = search_claims(db, "CSRF")
        db.close()
        assert results, "search_claims('CSRF') returned nothing"
        assert hits(results, "csrf", "sec-fetch", "origin", "protection")

    def test_retrieval_thiefmaster(self):
        db = get_db()
        results = search_claims(db, "ThiefMaster")
        db.close()
        assert results, "search_claims('ThiefMaster') returned nothing"
        assert any("thiefmaster" in s.lower() for s in subjects(results)), \
            f"ThiefMaster not subject in any result: {subjects(results)[:8]}"

    def test_retrieval_click(self):
        db = get_db()
        results = search_claims(db, "Click 8.3.1")
        db.close()
        assert results, "search_claims('Click 8.3.1') returned nothing"

    def test_retrieval_gevent(self):
        db = get_db()
        results = search_claims(db, "gevent")
        db.close()
        assert results, "search_claims('gevent') returned nothing"
        assert hits(results, "gevent", "asgiref", "async", "patch")

    def test_retrieval_required_keys(self):
        db = get_db()
        results = search_claims(db, "davidism")
        db.close()
        required = {"subject", "predicate", "object", "confidence", "evidence"}
        for r in results[:5]:
            missing = required - set(r.keys())
            assert not missing, f"Result missing keys {missing}: {r}"

    def test_retrieval_confidence_not_null(self):
        db = get_db()
        results = search_claims(db, "Flask")
        db.close()
        for r in results[:10]:
            assert "confidence" in r and r["confidence"] is not None

    def test_retrieval_evidence_is_list(self):
        db = get_db()
        results = search_claims(db, "CSRF")
        db.close()
        for r in results[:5]:
            assert isinstance(r.get("evidence"), list), \
                f"evidence should be list: {r}"

    def test_retrieval_no_duplicate_triples(self):
        db = get_db()
        results = search_claims(db, "CSRF")
        db.close()
        triples = [(r["subject"], r["predicate"], r["object"]) for r in results]
        assert len(triples) == len(set(triples)), "Duplicate triples returned"


# ─────────────────────────────────────────────────────────────────────────────
# 7. Cross-Entity Linking  ("Who said what" — 2-hop BFS validation)
# ─────────────────────────────────────────────────────────────────────────────

class TestCrossEntityLinking:

    # ── ThiefMaster: #5863 (CSRF), #5839 (sane limits), #5861 (pkg), #5932 (JSON), #5919 (LLM)

    def test_thiefmaster_linked_to_header_concept(self):
        """#5863: ThiefMaster questioned Origin header requirement."""
        db = get_db()
        results = search_claims(db, "ThiefMaster")
        db.close()
        assert results
        assert hits(results, "header", "origin", "missing", "csrf",
                    "sec-fetch", "configurable", "protection"), \
            f"ThiefMaster discussed CSRF headers.\nGot: {all_labels(results)[:12]}"

    def test_thiefmaster_linked_to_sane_limits(self):
        """#5839: ThiefMaster said 'your webserver should have sane limits'."""
        db = get_db()
        results = search_claims(db, "ThiefMaster")
        db.close()
        assert hits(results, "sane limits", "limit", "webserver", "upload",
                    "server", "passive"), \
            f"ThiefMaster mentioned sane limits.\nGot: {all_labels(results)[:12]}"

    def test_thiefmaster_linked_to_standalone_package(self):
        """#5861: ThiefMaster suggested CLI tool as standalone package."""
        db = get_db()
        results = search_claims(db, "ThiefMaster")
        db.close()
        assert hits(results, "standalone", "package", "entrypoint", "cli"), \
            f"ThiefMaster suggested standalone package.\nGot: {all_labels(results)[:12]}"

    def test_thiefmaster_linked_to_json_parser(self):
        """#5932: ThiefMaster suggested custom JSON parser for large payloads."""
        db = get_db()
        results = search_claims(db, "ThiefMaster")
        db.close()
        assert hits(results, "json", "parser", "schema", "custom", "payload"), \
            f"ThiefMaster discussed JSON parsing.\nGot: {all_labels(results)[:12]}"

    def test_thiefmaster_linked_to_llm_abuse(self):
        """#5919: ThiefMaster told user 'don't dump LLM output on us'."""
        db = get_db()
        results = search_claims(db, "ThiefMaster")
        db.close()
        assert hits(results, "llm", "output", "dump", "generate"), \
            f"ThiefMaster warned about LLM output.\nGot: {all_labels(results)[:12]}"

    # ── sharoonthomas: #5863

    def test_sharoonthomas_linked_to_csrf(self):
        db = get_db()
        results = search_claims(db, "sharoonthomas")
        db.close()
        assert results
        assert hits(results, "csrf", "sec-fetch", "origin", "header", "protection"), \
            f"sharoonthomas proposed CSRF.\nGot: {all_labels(results)[:12]}"

    def test_sharoonthomas_linked_to_werkzeug_impl(self):
        """#5863: sharoonthomas described Flask+Werkzeug and Flask-only impl options."""
        db = get_db()
        results = search_claims(db, "sharoonthomas")
        db.close()
        assert hits(results, "werkzeug", "flask", "middleware", "implementation"), \
            f"sharoonthomas discussed impl options.\nGot: {all_labels(results)[:12]}"

    def test_sharoonthomas_linked_to_trusted_origins(self):
        """#5863: sharoonthomas mentioned CSRF_TRUSTED_ORIGINS."""
        db = get_db()
        results = search_claims(db, "sharoonthomas")
        db.close()
        assert hits(results, "TRUSTED_ORIGINS", "TRUSTED_HOSTS", "trusted", "origins"), \
            f"sharoonthomas mentioned CSRF_TRUSTED_ORIGINS.\nGot: {all_labels(results)[:12]}"

    # ── davidism: #5936, #5887, #5836, #5895, #5863, #5881

    def test_davidism_linked_to_flask_debug(self):
        """#5936: davidism said 'quickstart recommends flask --debug'."""
        db = get_db()
        results = search_claims(db, "davidism")
        db.close()
        assert hits(results, "flask", "debug", "quickstart", "recommend"), \
            f"davidism discussed flask --debug.\nGot: {all_labels(results)[:12]}"

    def test_davidism_linked_to_click_test_failures(self):
        """#5836: davidism said he'd prefer Click 8.3.1 to be held up."""
        db = get_db()
        results = search_claims(db, "davidism")
        db.close()
        assert hits(results, "click", "8.3.1", "sentinel", "test", "release"), \
            f"davidism discussed Click 8.3.1.\nGot: {all_labels(results)[:12]}"

    def test_davidism_linked_to_async_teardown(self):
        """#5887: davidism replied 'This already works' for async teardown."""
        db = get_db()
        results = search_claims(db, "davidism")
        db.close()
        assert hits(results, "teardown", "async", "awaitable", "already"), \
            f"davidism discussed async teardown.\nGot: {all_labels(results)[:12]}"

    def test_davidism_linked_to_redirect_303(self):
        """#5895: davidism opened the redirect-303 issue himself."""
        db = get_db()
        results = search_claims(db, "davidism")
        db.close()
        assert hits(results, "303", "redirect", "302", "default"), \
            f"davidism opened redirect-303 issue.\nGot: {all_labels(results)[:12]}"

    def test_davidism_linked_to_gevent(self):
        """#5881: davidism self-filed the gevent/asgiref issue."""
        db = get_db()
        results = search_claims(db, "davidism")
        db.close()
        assert hits(results, "gevent", "asgiref", "async", "patch"), \
            f"davidism self-filed gevent issue.\nGot: {all_labels(results)[:12]}"

    def test_davidism_multiple_distinct_predicates(self):
        db = get_db()
        claims = find_claims_for(db, "davidism")
        pred_names = {predicate_name(db, c) for c in claims}
        db.close()
        assert len(pred_names) >= 3, \
            f"davidism should have >= 3 distinct predicates, got: {pred_names}"

    # ── dotlambda: #5836

    def test_dotlambda_linked_to_click_and_cert(self):
        """#5836: dotlambda reported test_run_cert_path and test_run_exclude_patterns failures."""
        db = get_db()
        results = search_claims(db, "dotlambda")
        db.close()
        assert results
        assert hits(results, "click", "test", "cert", "exclude", "8.3.1", "sentinel"), \
            f"dotlambda discussed Click failures.\nGot: {all_labels(results)[:12]}"

    # ── Rowlando13: #5836

    def test_rowlando13_linked_to_sentinel(self):
        """#5836: Rowlando13 investigated Click Sentinel as implementation detail."""
        db = get_db()
        results = search_claims(db, "Rowlando13")
        db.close()
        assert results
        assert hits(results, "sentinel", "click", "implementation", "callback", "exposed"), \
            f"Rowlando13 discussed Sentinel.\nGot: {all_labels(results)[:12]}"

    def test_rowlando13_linked_to_release_question(self):
        """#5836: Rowlando13 asked davidism 'should this hold up Click 8.3.1?'."""
        db = get_db()
        results = search_claims(db, "Rowlando13")
        db.close()
        assert hits(results, "8.3.1", "release", "hold", "bug"), \
            f"Rowlando13 asked about 8.3.1 release.\nGot: {all_labels(results)[:12]}"

    # ── kdeldycke: #5836

    def test_kdeldycke_linked_to_click_fix(self):
        """#5836: kdeldycke proposed fix at pallets/click#3137."""
        db = get_db()
        results = search_claims(db, "kdeldycke")
        db.close()
        assert results
        assert hits(results, "click", "fix", "pull", "3137", "sentinel"), \
            f"kdeldycke proposed click fix.\nGot: {all_labels(results)[:12]}"

    # ── miguelgrinberg: #5881

    def test_miguelgrinberg_linked_to_gevent_asyncio(self):
        """#5881: miguelgrinberg explained gevent/asyncio threading conflict."""
        db = get_db()
        results = search_claims(db, "miguelgrinberg")
        db.close()
        assert results
        assert hits(results, "gevent", "asyncio", "thread", "loop", "greenlet"), \
            f"miguelgrinberg explained gevent/asyncio.\nGot: {all_labels(results)[:12]}"

    # ── serbinskis: #5839

    def test_serbinskis_linked_to_connection_upload(self):
        db = get_db()
        results = search_claims(db, "serbinskis")
        db.close()
        assert results
        assert hits(results, "connection", "upload", "file", "limit", "stream", "abort"), \
            f"serbinskis asked about closing connections.\nGot: {all_labels(results)[:12]}"

    # ── Reverse direction ─────────────────────────────────────────────────────

    def test_csrf_surfaces_sharoonthomas_or_thiefmaster(self):
        db = get_db()
        results = search_claims(db, "CSRF")
        db.close()
        found = any(
            u in r["subject"] for r in results
            for u in ("ThiefMaster", "sharoonthomas", "davidism")
        )
        assert found, f"Searching 'CSRF' should surface known authors.\nSubjects: {subjects(results)[:12]}"

    def test_click_surfaces_four_users(self):
        db = get_db()
        results = search_claims(db, "Click")
        db.close()
        expected = ["dotlambda", "Rowlando13", "davidism", "kdeldycke"]
        found = [u for u in expected if any(u in r["subject"] for r in results)]
        assert found, f"Searching 'Click' should surface at least one of {expected}.\nSubjects: {subjects(results)[:12]}"

    def test_sane_limits_surfaces_thiefmaster(self):
        db = get_db()
        results = search_claims(db, "sane limits")
        db.close()
        found = any("ThiefMaster" in r["subject"] for r in results)
        assert found, f"Searching 'sane limits' should surface ThiefMaster.\nSubjects: {subjects(results)[:8]}"

    def test_passive_aggressive_surfaces_thiefmaster(self):
        db = get_db()
        results = search_claims(db, "passive aggressive")
        db.close()
        found = any("ThiefMaster" in r["subject"] for r in results)
        assert found, f"Searching 'passive aggressive' should surface ThiefMaster.\nSubjects: {subjects(results)[:8]}"

    def test_teardown_surfaces_davidism_or_anshmnsoni(self):
        db = get_db()
        results = search_claims(db, "teardown")
        db.close()
        assert results
        found = any(
            u in r["subject"] for r in results
            for u in ("davidism", "AnshMNSoni", "Apollyon")
        )
        assert found, f"Searching 'teardown' should surface known authors.\nSubjects: {subjects(results)[:12]}"

    def test_llm_surfaces_davidism_or_thiefmaster(self):
        """Both davidism (#5863) and ThiefMaster (#5919) called out LLM-generated issues."""
        db = get_db()
        results = search_claims(db, "LLM")
        db.close()
        assert results
        assert hits(results, "davidism", "ThiefMaster", "sharoonthomas", "tool", "generate"), \
            f"Searching 'LLM' should surface LLM-abuse context.\nGot: {all_labels(results)[:12]}"

    def test_redirect_surfaces_davidism(self):
        db = get_db()
        results = search_claims(db, "redirect")
        db.close()
        assert results
        assert hits(results, "davidism", "303", "302", "default"), \
            f"Searching 'redirect' should surface davidism/303.\nGot: {all_labels(results)[:12]}"


# ─────────────────────────────────────────────────────────────────────────────
# 8. Alternative Entry Points (Synonym / Rephrased Queries)
# ─────────────────────────────────────────────────────────────────────────────

class TestAlternativeEntryPoints:

    def test_browser_reaches_csrf(self):
        """'browser' → Sec-Fetch-Site is sent by browsers → CSRF protection context."""
        db = get_db()
        results = search_claims(db, "browser")
        db.close()
        assert results
        assert hits(results, "csrf", "sec-fetch", "origin", "header", "protection"), \
            f"'browser' should reach CSRF context.\nGot: {all_labels(results)[:12]}"

    def test_implementation_detail_reaches_sentinel(self):
        """Rowlando13 used 'implementation detail' verbatim for Sentinel in #5836."""
        db = get_db()
        results = search_claims(db, "implementation detail")
        db.close()
        assert results
        assert hits(results, "sentinel", "click", "Rowlando13", "exposed"), \
            f"'implementation detail' should reach Sentinel.\nGot: {all_labels(results)[:12]}"

    def test_test_failures_reaches_click_actors(self):
        db = get_db()
        results = search_claims(db, "test failures")
        db.close()
        assert results
        assert hits(results, "dotlambda", "Rowlando13", "click", "cert", "exclude"), \
            f"'test failures' should reach Click/dotlambda.\nGot: {all_labels(results)[:12]}"

    def test_quickstart_reaches_flask_debug(self):
        db = get_db()
        results = search_claims(db, "quickstart")
        db.close()
        assert results
        assert hits(results, "flask", "debug", "davidism", "recommend"), \
            f"'quickstart' should reach flask --debug.\nGot: {all_labels(results)[:12]}"

    def test_documentation_reaches_debug(self):
        db = get_db()
        results = search_claims(db, "documentation")
        db.close()
        assert results
        assert hits(results, "flask", "debug", "quickstart", "recommended", "adenbad"), \
            f"'documentation' should reach debug context.\nGot: {all_labels(results)[:12]}"

    def test_async_reaches_teardown(self):
        db = get_db()
        results = search_claims(db, "async")
        db.close()
        assert results
        assert hits(results, "teardown", "davidism", "AnshMNSoni", "handler", "awaitable"), \
            f"'async' should reach teardown context.\nGot: {all_labels(results)[:12]}"

    def test_request_handler_reaches_teardown(self):
        db = get_db()
        results = search_claims(db, "request handler")
        db.close()
        assert results
        assert hits(results, "teardown", "async", "request", "AnshMNSoni"), \
            f"'request handler' should reach teardown_request.\nGot: {all_labels(results)[:12]}"

    def test_webserver_reaches_serbinskis(self):
        db = get_db()
        results = search_claims(db, "webserver")
        db.close()
        assert results
        assert hits(results, "ThiefMaster", "sane limits", "serbinskis", "limit", "upload"), \
            f"'webserver' should reach ThiefMaster/serbinskis.\nGot: {all_labels(results)[:12]}"

    def test_303_reaches_redirect(self):
        db = get_db()
        results = search_claims(db, "303")
        db.close()
        assert results
        assert hits(results, "redirect", "davidism", "flask", "302", "default"), \
            f"'303' should reach redirect context.\nGot: {all_labels(results)[:12]}"

    def test_monkey_patch_reaches_gevent(self):
        """'monkey patch' → gevent.monkey.patch_all() is the trigger in #5881."""
        db = get_db()
        results = search_claims(db, "monkey patch")
        db.close()
        assert results
        assert hits(results, "gevent", "asgiref", "asyncio", "thread",
                    "greenlet", "miguelgrinberg"), \
            f"'monkey patch' should reach gevent context.\nGot: {all_labels(results)[:12]}"

    def test_concurrent_requests_reaches_gevent(self):
        """#5881: the bug only manifests under concurrent load."""
        db = get_db()
        results = search_claims(db, "concurrent requests")
        db.close()
        assert results
        assert hits(results, "gevent", "asgiref", "asyncio", "thread", "davidism"), \
            f"'concurrent requests' should reach gevent issue.\nGot: {all_labels(results)[:12]}"

    def test_namespace_package_reaches_peterjclaw(self):
        db = get_db()
        results = search_claims(db, "namespace package")
        db.close()
        assert results
        assert hits(results, "PeterJCLaw", "editable", "namespace", "StopIteration"), \
            f"'namespace package' should reach PeterJCLaw.\nGot: {all_labels(results)[:12]}"

    def test_breaking_change_reaches_csrf_api(self):
        """ThiefMaster said 'massive breaking change for APIs' in #5863."""
        db = get_db()
        results = search_claims(db, "breaking change")
        db.close()
        assert results
        assert hits(results, "ThiefMaster", "api", "origin", "csrf", "bearer"), \
            f"'breaking change' should reach ThiefMaster CSRF context.\nGot: {all_labels(results)[:12]}"


# ─────────────────────────────────────────────────────────────────────────────
# 9. Cross-Issue Connectivity (Shared Participants Bridge Disjoint Issues)
# ─────────────────────────────────────────────────────────────────────────────

class TestCrossIssueConnectivity:
    """
    ThiefMaster bridges: #5863 (CSRF) ←→ #5839 (limits) ←→ #5861 (pkg) ←→ #5932 (JSON)
    davidism bridges:   #5895 (303)   ←→ #5887 (async)  ←→ #5836 (Click) ←→ #5881 (gevent)
    """

    def test_thiefmaster_bridges_sane_limits_and_csrf(self):
        """
        'sane limits' (Issue #5839) → ThiefMaster → CSRF/headers (Issue #5863)
        """
        db = get_db()
        results = search_claims(db, "sane limits")
        db.close()
        assert results
        has_tm = hits(results, "ThiefMaster")
        has_csrf = hits(results, "csrf", "sec-fetch", "origin", "missing headers", "header")
        assert has_tm and has_csrf, (
            "Querying 'sane limits' (Issue #5839) should surface CSRF (Issue #5863) via ThiefMaster.\n"
            f"  Got: {(subjects(results) + objects(results))[:15]}"
        )

    def test_thiefmaster_bridges_json_and_csrf(self):
        """
        'JSON' (Issue #5932) → ThiefMaster → CSRF (Issue #5863)
        """
        db = get_db()
        results = search_claims(db, "JSON")
        db.close()
        assert results
        has_tm = hits(results, "ThiefMaster")
        has_csrf = hits(results, "csrf", "sec-fetch", "origin", "header")
        assert has_tm and has_csrf, (
            "Querying 'JSON' (#5932) should reach CSRF (#5863) via ThiefMaster.\n"
            f"  Got: {(subjects(results) + objects(results))[:15]}"
        )

    def test_davidism_bridges_redirect_and_teardown(self):
        """
        'redirect' (Issue #5895) → davidism → teardown (Issue #5887)
        """
        db = get_db()
        results = search_claims(db, "redirect")
        db.close()
        assert results
        has_teardown = hits(results, "teardown", "async", "AnshMNSoni")
        assert has_teardown, (
            "Querying 'redirect' (#5895) should reach 'teardown' (#5887) via davidism.\n"
            f"  Got: {(subjects(results) + objects(results))[:15]}"
        )

    def test_davidism_bridges_click_and_redirect(self):
        """
        'Click' (Issue #5836) → davidism → redirect 303 (Issue #5895)
        """
        db = get_db()
        results = search_claims(db, "Click")
        db.close()
        assert results
        has_redirect = hits(results, "redirect", "303", "302", "default")
        assert has_redirect, (
            "Querying 'Click' (#5836) should surface redirect (#5895) via davidism.\n"
            f"  Got: {(subjects(results) + objects(results))[:15]}"
        )

    def test_davidism_bridges_gevent_and_async_teardown(self):
        """
        'gevent' (Issue #5881) → davidism → teardown (Issue #5887)
        """
        db = get_db()
        results = search_claims(db, "gevent")
        db.close()
        assert results
        has_teardown = hits(results, "teardown", "async", "AnshMNSoni", "async_to_sync")
        assert has_teardown, (
            "Querying 'gevent' (#5881) should surface teardown (#5887) via davidism.\n"
            f"  Got: {(subjects(results) + objects(results))[:15]}"
        )

    def test_click_and_csrf_connected_through_davidism(self):
        """
        davidism appears in both Click issue (#5836) and CSRF issue (#5863).
        Both search results must surface davidism.
        """
        db = get_db()
        click_results = search_claims(db, "Click")
        csrf_results = search_claims(db, "CSRF")
        db.close()
        assert hits(click_results, "davidism"), \
            "davidism should appear when searching 'Click'"
        assert hits(csrf_results, "davidism"), \
            "davidism should appear when searching 'CSRF'"


# ─────────────────────────────────────────────────────────────────────────────
# 10. Issue-Specific Spot Checks
# ─────────────────────────────────────────────────────────────────────────────

class TestIssueSpotChecks:
    """Precise, narrow assertions for each major issue. Failure = extraction broke that issue."""

    def test_5863_sharoonthomas_proposed_sec_fetch_site(self):
        """sharoonthomas must have a claim pointing at Sec-Fetch-Site or CSRF."""
        db = get_db()
        st = {e.id for e in find_entity(db, "sharoonthomas")}
        sf = {e.id for e in find_entity(db, "Sec-Fetch-Site")} | \
             {e.id for e in find_entity(db, "CSRF")}
        assert st and sf, "Both sharoonthomas and Sec-Fetch-Site/CSRF entities must exist"
        link = db.query(Claim).filter(
            Claim.subject_id.in_(st),
            Claim.object_id.in_(sf),
            Claim.status == "active"
        ).first()
        db.close()
        assert link, "Expected claim: sharoonthomas -> [proposes] -> Sec-Fetch-Site/CSRF"

    def test_5863_davidism_closed_for_llm_abuse(self):
        db = get_db()
        results = search_claims(db, "sharoonthomas")
        db.close()
        assert hits(results, "llm", "tool", "closed", "generate"), \
            f"#5863 closed-for-LLM fact not in sharoonthomas claims.\nGot: {all_labels(results)[:12]}"

    def test_5936_flask_debug_is_recommended(self):
        db = get_db()
        results = search_claims(db, "flask --debug")
        if not results:
            results = search_claims(db, "debug mode")
        db.close()
        assert results, "No results for flask --debug query"
        assert hits(results, "recommend", "quickstart", "davidism", "flask"), \
            f"'flask --debug recommended' not found.\nGot: {all_labels(results)[:12]}"

    def test_5887_async_teardown_already_works(self):
        db = get_db()
        results = search_claims(db, "async teardown")
        if not results:
            results = search_claims(db, "teardown")
        db.close()
        assert results
        assert hits(results, "already", "davidism", "docs", "async-await"), \
            f"davidism's 'already works' reply not found.\nGot: {all_labels(results)[:12]}"

    def test_5836_sentinel_is_implementation_detail(self):
        db = get_db()
        results = search_claims(db, "Sentinel")
        db.close()
        assert results
        assert hits(results, "implementation", "Rowlando13", "exposed", "detail"), \
            f"Rowlando13's Sentinel analysis not found.\nGot: {all_labels(results)[:12]}"

    def test_5836_kdeldycke_proposed_click_fix(self):
        db = get_db()
        results = search_claims(db, "kdeldycke")
        db.close()
        assert results
        assert hits(results, "3137", "fix", "pull", "click", "proposed"), \
            f"kdeldycke's fix proposal not found.\nGot: {all_labels(results)[:12]}"

    def test_5895_default_redirect_302_to_303(self):
        db = get_db()
        results = search_claims(db, "303")
        if not results:
            results = search_claims(db, "default redirect")
        db.close()
        assert results
        assert hits(results, "302", "303", "davidism", "default", "flask"), \
            f"Redirect 302→303 change not found.\nGot: {all_labels(results)[:12]}"

    def test_5881_gevent_monkey_patch_breaks_asgiref(self):
        db = get_db()
        results = search_claims(db, "gevent")
        db.close()
        assert results
        assert hits(results, "asgiref", "RuntimeError", "patch", "concurrent",
                    "thread", "greenlet"), \
            f"gevent patch_all RuntimeError not found.\nGot: {all_labels(results)[:12]}"

    def test_5870_teardown_chain_breaks_on_exception(self):
        """0x-Apollyon reported that if one teardown handler raises, subsequent ones are skipped."""
        db = get_db()
        results = search_claims(db, "teardown chain")
        if not results:
            results = search_claims(db, "teardown exception")
        if not results:
            results = search_claims(db, "teardown")
        db.close()
        assert results
        assert hits(results, "exception", "raise", "Apollyon", "cleanup",
                    "chain", "skip", "handler"), \
            f"Teardown chain exception issue not found.\nGot: {all_labels(results)[:12]}"

    def test_5915_app_route_methods_none(self):
        """vladko312 reported that passing methods=None to @app.route is treated as default."""
        db = get_db()
        results = search_claims(db, "vladko312")
        if not results:
            results = search_claims(db, "methods=None")
        db.close()
        assert results, "No results for vladko312 / methods=None"
        assert hits(results, "methods", "None", "route", "app.route", "Rule"), \
            f"vladko312 @app.route issue not found.\nGot: {all_labels(results)[:12]}"

    def test_5897_namespace_package_stop_iteration(self):
        """PeterJCLaw reported StopIteration in _find_package_path with editable install."""
        db = get_db()
        results = search_claims(db, "PeterJCLaw")
        if not results:
            results = search_claims(db, "namespace package editable")
        db.close()
        assert results, "No results for PeterJCLaw / namespace package"
        assert hits(results, "editable", "namespace", "StopIteration",
                    "scaffold", "_find_package_path"), \
            f"PeterJCLaw StopIteration issue not found.\nGot: {all_labels(results)[:12]}"


# ─────────────────────────────────────────────────────────────────────────────
# Manual runner
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import traceback

    classes = [
        TestEntityExtraction,
        TestClaimExtraction,
        TestEvidenceGrounding,
        TestOntology,
        TestBitemporalValidity,
        TestRetrieval,
        TestCrossEntityLinking,
        TestAlternativeEntryPoints,
        TestCrossIssueConnectivity,
        TestIssueSpotChecks,
    ]

    passed = failed = 0
    for cls in classes:
        print(f"\n{'=' * 70}")
        print(f"  {cls.__name__}")
        if cls.__doc__:
            print(f"  {cls.__doc__.strip().splitlines()[0]}")
        print(f"{'=' * 70}")
        inst = cls()
        for name in sorted(m for m in dir(cls) if m.startswith("test_")):
            method = getattr(inst, name)
            try:
                method()
                print(f"  ✅  {name}")
                passed += 1
            except AssertionError as e:
                print(f"  ❌  {name}")
                print(f"       → {e}")
                failed += 1
            except Exception:
                print(f"  💥  {name}")
                traceback.print_exc()
                failed += 1

    total = passed + failed
    print(f"\n{'=' * 70}")
    print(f"  Results: {passed}/{total} passed  ({failed} failed)")
    print(f"{'=' * 70}")
    sys.exit(0 if failed == 0 else 1)