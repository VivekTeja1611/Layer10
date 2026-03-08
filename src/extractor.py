"""
extractor.py — Three-layer claim extraction pipeline.

Layer 1 — LLM (Azure OpenAI)
    Reads natural language, finds candidates, quotes signal words.
    Job: linguistic understanding only.

Layer 2 — NLI model (DeBERTa, runs locally)
    Checks: does the text_excerpt actually ENTAIL the claim?
    Job: logical consistency between evidence and claim.

Layer 3 — Symbolic validator (deterministic Python rules)
    Enforces: negation, hypotheticals, empty fields, predicate whitelist.
    Job: hard logical constraints that must never be probabilistic.
"""

import re
import os
import json
import time
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()

try:
    from openai import AzureOpenAI
except ImportError:
    AzureOpenAI = None

try:
    from transformers import pipeline as hf_pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

# The only predicates allowed into the graph.
# If the LLM returns anything outside this set, the claim is rejected.
ALLOWED_PREDICATES = {
    "mentions", "relates_to", "depends_on", "fixes", "introduces",
    "describes", "created_by", "belongs_to", "discusses", "proposes",
    "questions", "suggests", "critiques", "warns", "states"  
}

# The only entity types allowed.
ALLOWED_ENTITY_TYPES = {
    "Issue", "User", "Status", "Boolean", "Concept", "Repository", "Label"
}

# Layer 3: words that signal the claim is negated.
# The LLM quotes the exact signal word — we classify it deterministically.
NEGATION_SIGNALS = {
    "not", "never", "doesn't", "don't", "didn't", "isn't", "aren't",
    "wasn't", "weren't", "cannot", "can't", "no longer", "neither",
    "nor", "without", "fails to", "unable to"
}

# Layer 3: words that signal the claim is hypothetical / conditional.
HYPOTHETICAL_SIGNALS = {
    "if", "would", "could", "were to", "assuming", "suppose",
    "in theory", "hypothetically", "what if", "imagine"
}

# Layer 3: words that signal personal opinion / weak speculation.
OPINION_SIGNALS = {
    "i think", "i believe", "probably", "seems", "seems like",
    "perhaps", "maybe", "not sure", "i wonder", "i suspect",
    "i'd guess", "possibly"
}

# NLI confidence threshold — claims below this are rejected as ungrounded.
NLI_ENTAILMENT_THRESHOLD = 0.40


# ---------------------------------------------------------------------------
# DATA CLASS
# ---------------------------------------------------------------------------

class ClaimCandidate:
    def __init__(
        self,
        subject_name: str,
        subject_type: str,
        predicate: str,
        object_name: str,
        object_type: str,
        text_excerpt: str,
        start_offset: int,
        end_offset: int,
        confidence: float = 1.0,
        modality: str = "fact",          
        negation_signal: Optional[str] = None,
        modality_signal: Optional[str] = None,
    ):
        self.subject_name = subject_name
        self.subject_type = subject_type
        self.predicate = predicate
        self.object_name = object_name
        self.object_type = object_type
        self.text_excerpt = text_excerpt
        self.start_offset = start_offset
        self.end_offset = end_offset
        self.confidence = confidence
        self.modality = modality
        self.negation_signal = negation_signal
        self.modality_signal = modality_signal

    def __repr__(self):
        return (
            f"ClaimCandidate({self.subject_name!r} -{self.predicate}-> "
            f"{self.object_name!r} | modality={self.modality} conf={self.confidence:.2f})"
        )


# ---------------------------------------------------------------------------
# LAYER 2: NLI VALIDATOR
# ---------------------------------------------------------------------------

class NLIValidator:
    """
    Uses a local DeBERTa NLI model to check whether a text_excerpt
    actually entails the claim being made.

    Loaded once and reused for all claims.
    Set enabled=False to skip NLI (e.g. in testing or if model unavailable).
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled and TRANSFORMERS_AVAILABLE
        self._model = None

        if self.enabled:
            print("Loading NLI model (cross-encoder/nli-deberta-v3-base)...")
            print("First run will download ~400MB. Subsequent runs use cache.")
            try:
                self._model = hf_pipeline(
                    "text-classification",
                    model="cross-encoder/nli-deberta-v3-base",
                    # Run on CPU — remove device=-1 if you have a GPU
                    # device=-1,
                )
                print("NLI model loaded.")
            except Exception as e:
                print(f"NLI model failed to load: {e}. NLI validation disabled.")
                self.enabled = False

    def score(self, excerpt: str, claim_text: str) -> float:
        """
        Returns a float 0.0–1.0 representing how strongly the excerpt
        entails the claim.

        0.0  = excerpt contradicts the claim (reject)
        0.3  = excerpt is neutral to the claim (weak evidence)
        1.0  = excerpt strongly entails the claim (accept)
        """
        if not self.enabled or self._model is None:
            return 1.0  # passthrough when NLI disabled

        try:
            result = self._model(f"{excerpt} [SEP] {claim_text}")[0]
            label = result["label"].upper()
            score = result["score"]

            if label == "CONTRADICTION":
                return 0.0
            elif label == "ENTAILMENT":
                return score
            else:  # NEUTRAL
                return score * 0.3

        except Exception as e:
            print(f"NLI scoring failed: {e}")
            return 1.0  # passthrough on error


# ---------------------------------------------------------------------------
# LAYER 3: SYMBOLIC VALIDATOR
# ---------------------------------------------------------------------------

def classify_modality(negation_signal: Optional[str], modality_signal: Optional[str]) -> str:
    """
    Deterministically classify claim modality from the signal words
    the LLM quoted directly from the text.

    This is purely rule-based — no LLM judgment involved.
    """
    if negation_signal:
        sig = negation_signal.lower().strip()
        if any(w in sig for w in NEGATION_SIGNALS):
            return "negation"

    if modality_signal:
        sig = modality_signal.lower().strip()
        if any(w in sig for w in HYPOTHETICAL_SIGNALS):
            return "hypothetical"
        if any(w in sig for w in OPINION_SIGNALS):
            return "opinion"

    return "fact"


def apply_modality_confidence(candidate: ClaimCandidate) -> ClaimCandidate:
    """
    Adjust confidence based on modality.
    Negations and hypotheticals are rejected outright (confidence=0).
    Opinions are heavily discounted.
    """
    if candidate.modality == "negation":
        DISCOURSE_PREDICATES = {"discusses", "proposes", "questions", "suggests", "critiques", "warns", "states"}
        if candidate.predicate not in DISCOURSE_PREDICATES:
            candidate.confidence = 0.0
    elif candidate.modality == "hypothetical":
        candidate.confidence = 0.0
    elif candidate.modality == "opinion":
        candidate.confidence *= 0.4

    return candidate


def validate_fields(c: dict) -> Optional[dict]:
    """
    Hard field validation — reject any claim with empty or invalid fields.
    Returns cleaned dict or None if the claim should be rejected.
    """
    subject_name = str(c.get("subject_name", "")).strip()
    object_name  = str(c.get("object_name",  "")).strip()
    predicate    = str(c.get("predicate",    "")).strip().lower()
    subject_type = str(c.get("subject_type", "Concept")).strip().capitalize()
    object_type  = str(c.get("object_type",  "Concept")).strip().capitalize()
    text_excerpt = str(c.get("text_excerpt", "")).strip()

    # Guard empty fields
    if not subject_name or not object_name or not predicate or not text_excerpt:
        return None

    # Enforce predicate whitelist — reject unknown predicates entirely
    if predicate not in ALLOWED_PREDICATES:
        print(f"  Rejected unknown predicate: '{predicate}'")
        return None

    # Normalize entity type — if LLM returns something unexpected, default to Concept
    if subject_type not in ALLOWED_ENTITY_TYPES:
        subject_type = "Concept"
    if object_type not in ALLOWED_ENTITY_TYPES:
        object_type = "Concept"

    return {
        "subject_name": subject_name,
        "subject_type": subject_type,
        "predicate": predicate,
        "object_name": object_name,
        "object_type": object_type,
        "text_excerpt": text_excerpt,
        "negation_signal": c.get("negation_signal"),   # may be None
        "modality_signal": c.get("modality_signal"),   # may be None
    }


# ---------------------------------------------------------------------------
# LAYER 1: LLM EXTRACTOR
# ---------------------------------------------------------------------------

# The system prompt asks the LLM to:
#   1. Quote signal words directly from the text (not classify them)
#   2. Return exact text_excerpt for grounding
#   3. Stay within allowed predicates and entity types
SYSTEM_PROMPT = """\
You are a semantic extraction engine forming a structured knowledge graph from GitHub issues.

Extract meaningful technical claims, problem statements, dependencies, and relationships.

━━━ RULES ━━━

ENTITY TYPES: classify every subject and object as exactly one of:
  Issue, User, Status, Boolean, Concept, Repository, Label

PREDICATES: use exactly one of:
  mentions, relates_to, depends_on, fixes, introduces, describes,
  created_by, belongs_to, discusses, proposes, questions, suggests, critiques,
  warns, states

CLAIM DIRECTION (CRITICAL — FIX 1):
  For discourse predicates (discusses, proposes, questions, suggests, critiques, warns, states):
    - The SUBJECT must ALWAYS be the GitHub User (the person speaking/writing).
    - The OBJECT must be the topic, concept, issue, or technical fact they are discussing.
    - NEVER put a topic/issue as subject and a user as object.
    - CORRECT:   subject_name="davidism",  subject_type="User",  predicate="states",   object_name="async teardown works",  object_type="Concept"
    - WRONG:     subject_name="teardown",  subject_type="Concept", predicate="discusses", object_name="@davidism", object_type="User"
  
  MODERATION FACTS (CRITICAL):
    - You MUST eagerly extract any statements about user moderation, rules, or LLM abuse.
    - If the user uses a pronoun like "You", substitute the provided Issue Author's name into the Concept (e.g. object_name="sharoonthomas is using an LLM tool", object_type="Concept").
  For technical predicates (fixes, introduces, describes, relates_to, depends_on):
    - Direction follows natural causality (A fixes B means A resolves B).

GROUNDING: for each claim, copy the EXACT substring from the text as text_excerpt.
  - No ellipsis (...), no truncation, no paraphrasing.
  - Must be character-for-character identical to the source text.

SIGNAL WORDS: for each claim, identify the linguistic signals present:
  - negation_signal: copy the EXACT word/phrase from the text that negates the claim,
    e.g. "does not", "never", "isn't". Set to null if no negation.
  - modality_signal: copy the EXACT word/phrase that qualifies the claim,
    e.g. "may", "should", "I think", "if", "would". Set to null if stated as plain fact.

DISCOURSE: capture User → predicate → Concept/Issue relations, not just technical facts.
  Example: subject_name="davidism", subject_type="User", predicate="critiques",
           object_name="LLM-generated issues", object_type="Concept"

━━━ OUTPUT FORMAT ━━━
Respond ONLY with valid JSON:
{
  "claims": [
    {
      "subject_name": "...",
      "subject_type": "...",
      "predicate": "...",
      "object_name": "...",
      "object_type": "...",
      "text_excerpt": "...",
      "negation_signal": "..." or null,
      "modality_signal": "..." or null
    }
  ]
}
"""


class Extractor:
    """
    Three-layer claim extraction pipeline.

    Layer 1: LLM extracts candidates with quoted signal words.
    Layer 2: NLI model checks excerpt actually entails the claim.
    Layer 3: Symbolic rules enforce logical constraints deterministically.
    """

    def __init__(self, nli_enabled: bool = True):
        if AzureOpenAI is None:
            raise ImportError("Please install openai: pip install openai")

        api_key       = os.environ.get("AZURE_OPENAI_API_KEY", "").strip()
        azure_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").strip()

        if azure_endpoint:
            if not azure_endpoint.startswith("http"):
                azure_endpoint = f"https://{azure_endpoint}"
            azure_endpoint = azure_endpoint.rstrip("/")

        if not api_key or not azure_endpoint:
            print("WARNING: AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT must be set.")

        self.client = AzureOpenAI(
            api_key=api_key,
            api_version="2024-12-01-preview",
            azure_endpoint=azure_endpoint,
        )
        self.deployment_name = os.environ.get("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-mini")

        # Layer 2: NLI validator (loads model once, reuses for all claims)
        self.nli = NLIValidator(enabled=nli_enabled)

    # -----------------------------------------------------------------------
    # PUBLIC INTERFACE
    # -----------------------------------------------------------------------

    def extract(self, artifact_content: str) -> List[ClaimCandidate]:
        """
        Extract validated claims from artifact_content.
        Returns only claims that pass all three layers.
        FIX 2: No minimum length filter – even a 1-word comment is processed.
        """
        if not artifact_content or not artifact_content.strip():
            return []

        all_claims = []

        # Sliding window for long artifacts
        window_size = 3000
        overlap     = 300
        start       = 0

        while start < len(artifact_content):
            end        = min(start + window_size, len(artifact_content))
            chunk_text = artifact_content[start:end]
            chunk_claims = self._extract_chunk(chunk_text, global_offset=start)
            all_claims.extend(chunk_claims)
            if end == len(artifact_content):
                break
            start += window_size - overlap

        # Deduplicate claims that appeared in the overlap zone
        # Key: (subject_name, predicate, object_name) — same logical claim regardless of offset
        seen = set()
        deduped = []
        for c in all_claims:
            key = (c.subject_name.lower(), c.predicate, c.object_name.lower())
            if key not in seen:
                seen.add(key)
                deduped.append(c)

        return deduped

    # -----------------------------------------------------------------------
    # LAYER 1: LLM EXTRACTION
    # -----------------------------------------------------------------------

    def _extract_chunk(self, text: str, global_offset: int) -> List[ClaimCandidate]:
        """Send one chunk to the LLM, parse results, pass through layers 2 and 3."""
        max_retries = 3
        base_delay  = 2

        for attempt in range(max_retries):
            try:
                completion = self.client.chat.completions.create(
                    model=self.deployment_name,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user",   "content": text},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.1,
                )

                raw = completion.choices[0].message.content
                extracted_data = json.loads(raw)
                claims = self._process_raw_claims(
                    extracted_data.get("claims", []), text, global_offset
                )
                return claims

            except Exception as e:
                if "429" in str(e) and attempt < max_retries - 1:
                    sleep_time = base_delay * (2 ** attempt)
                    print(f"Rate limited. Sleeping {sleep_time}s (attempt {attempt+1}/{max_retries})")
                    time.sleep(sleep_time)
                    continue

                print(f"LLM extraction failed: {e}")
                break

        return []

    # -----------------------------------------------------------------------
    # LAYER 3 + GROUNDING: process each raw claim from LLM
    # -----------------------------------------------------------------------

    def _process_raw_claims(
        self, raw_claims: list, text: str, global_offset: int
    ) -> List[ClaimCandidate]:
        """
        For each raw LLM claim:
          1. Validate and clean fields (Layer 3 — field rules)
          2. Ground the text_excerpt to an exact offset
          3. Classify modality from quoted signal words (Layer 3 — logic rules)
          4. Score with NLI (Layer 2)
          5. Apply confidence adjustments and reject if needed
        """
        candidates = []

        # FIX 1: Discourse predicates where the User must be subject
        DISCOURSE_PREDICATES = {
            "discusses", "proposes", "questions", "suggests", "critiques", "warns", "states"
        }

        for raw in raw_claims:

            # --- Layer 3a: field validation and predicate whitelist ---
            cleaned = validate_fields(raw)
            if cleaned is None:
                continue

            # --- FIX 1: direction enforcement ---
            # If a discourse predicate has User as object and non-User as subject, swap.
            if (cleaned["predicate"] in DISCOURSE_PREDICATES
                    and cleaned["object_type"] == "User"
                    and cleaned["subject_type"] != "User"):
                print(
                    f"  FIX1 direction swap: "
                    f"{cleaned['subject_name']} -> {cleaned['predicate']} -> {cleaned['object_name']}"
                )
                cleaned["subject_name"], cleaned["object_name"] = (
                    cleaned["object_name"], cleaned["subject_name"]
                )
                cleaned["subject_type"], cleaned["object_type"] = (
                    cleaned["object_type"], cleaned["subject_type"]
                )

            # --- Grounding: find excerpt in text ---
            candidate = self._ground_excerpt(cleaned, text, global_offset)
            if candidate is None:
                print(f"  Hallucination rejected: '{cleaned['text_excerpt'][:60]}...'")
                continue

            # --- Layer 3b: classify modality from quoted signal words ---
            candidate.modality = classify_modality(
                candidate.negation_signal,
                candidate.modality_signal,
            )
            candidate = apply_modality_confidence(candidate)

            # Reject negations and hypotheticals outright — they have no place
            # in a factual knowledge graph without a NOT predicate
            if candidate.confidence == 0.0:
                print(f"  Rejected ({candidate.modality}): {candidate.subject_name} -> {candidate.predicate} -> {candidate.object_name}")
                continue

            # --- Layer 2: NLI entailment check ---
            # BUG FIX 1: Score against the grounded text_excerpt, NOT the full
            # chunk. DeBERTa NLI is a cross-encoder designed for short premise/
            # hypothesis pairs — feeding 3000 chars as premise consistently
            # returns NEUTRAL scores, tanking everything below the threshold.
            #
            # BUG FIX 2: Construct a natural-language hypothesis instead of raw
            # triple-speak ("amadhan882 proposes X").  NLI models score
            # natural sentences significantly better.
            _PREDICATE_TEMPLATES = {
                "states":     "The text states that {obj}.",
                "suggests":   "The text suggests {obj}.",
                "proposes":   "The text proposes {obj}.",
                "discusses":  "The text discusses {obj}.",
                "describes":  "The text describes {obj}.",
                "mentions":   "The text mentions {obj}.",
                "warns":      "The text warns about {obj}.",
                "critiques":  "The text critiques {obj}.",
                "questions":  "The text questions {obj}.",
                "fixes":      "{subj} fixes {obj}.",
                "introduces": "{subj} introduces {obj}.",
                "relates_to": "{subj} relates to {obj}.",
                "depends_on": "{subj} depends on {obj}.",
                "created_by": "{subj} was created by {obj}.",
                "belongs_to": "{subj} belongs to {obj}.",
            }
            tmpl = _PREDICATE_TEMPLATES.get(
                candidate.predicate,
                "{subj} {pred} {obj}."
            )
            claim_text = tmpl.format(
                subj=candidate.subject_name,
                pred=candidate.predicate,
                obj=candidate.object_name,
            )
            nli_score = self.nli.score(candidate.text_excerpt, claim_text)

            if nli_score < NLI_ENTAILMENT_THRESHOLD:
                print(
                    f"  NLI rejected (score={nli_score:.2f}): "
                    f"{candidate.subject_name} -> {candidate.predicate}"
                )
                continue

            # Final confidence = modality-adjusted confidence * NLI entailment score
            candidate.confidence = round(candidate.confidence * nli_score, 3)

            print(
                f"  Accepted [{candidate.modality}, conf={candidate.confidence:.2f}]: "
                f"{candidate.subject_name} -> {candidate.predicate} -> {candidate.object_name}"
            )
            candidates.append(candidate)

        return candidates

    # -----------------------------------------------------------------------
    # GROUNDING HELPERS
    # -----------------------------------------------------------------------

    def _ground_excerpt(
        self, cleaned: dict, text: str, global_offset: int
    ) -> Optional[ClaimCandidate]:
        """
        Try to find the text_excerpt in the chunk text.
        First tries exact match, then a soft normalized fallback.
        Returns a ClaimCandidate with correct offsets, or None if not found.
        """
        raw_excerpt = cleaned["text_excerpt"]

        # Clean common LLM escape artifacts
        clean_excerpt = raw_excerpt.strip()
        for old, new in [("...", ""), ("\\\\", "\\"), ("\\\"", '"'), ("\\n", "\n")]:
            clean_excerpt = clean_excerpt.strip(old) if old == "..." else clean_excerpt.replace(old, new)
        clean_excerpt = clean_excerpt.strip()

        # --- Exact match ---
        idx = text.find(clean_excerpt)
        if idx != -1:
            return self._build_candidate(cleaned, clean_excerpt, idx, global_offset)

        # --- Soft fallback: normalized word-boundary search ---
        idx, length = self._soft_find(clean_excerpt, text)
        if idx != -1:
            actual_excerpt = text[idx: idx + length]
            return self._build_candidate(cleaned, actual_excerpt, idx, global_offset)

        return None

    def _soft_find(self, excerpt: str, text: str):
        """
        Try to locate a slightly munged excerpt using first/last word boundaries.
        Returns (start_idx, length) or (-1, 0).
        """
        def normalize(s):
            return re.sub(r'\W+', ' ', s).lower().strip()

        words = excerpt.split()
        if len(words) < 2:
            return -1, 0

        valid_words = [normalize(w) for w in words if normalize(w)]
        if len(valid_words) < 2:
            return -1, 0

        start_word = valid_words[0]
        end_word   = valid_words[-1]

        start_pattern = r'\b' + re.escape(start_word) + r'\b'
        start_matches = [m.start() for m in re.finditer(start_pattern, text.lower())]

        best_idx = -1
        best_len = 0

        for s_idx in start_matches:
            max_window  = len(excerpt) * 2
            search_area = text.lower()[s_idx: s_idx + max_window]
            end_pattern = r'\b' + re.escape(end_word) + r'\b'
            e_matches   = [m.end() for m in re.finditer(end_pattern, search_area)]

            if e_matches:
                e_idx = s_idx + e_matches[0]
                span  = e_idx - s_idx
                if best_idx == -1 or span < best_len:
                    best_idx = s_idx
                    best_len = span

        return best_idx, best_len

    def _build_candidate(
        self, cleaned: dict, excerpt: str, idx: int, global_offset: int
    ) -> ClaimCandidate:
        return ClaimCandidate(
            subject_name     = cleaned["subject_name"],
            subject_type     = cleaned["subject_type"],
            predicate        = cleaned["predicate"],
            object_name      = cleaned["object_name"],
            object_type      = cleaned["object_type"],
            text_excerpt     = excerpt,
            start_offset     = idx + global_offset,
            end_offset       = idx + len(excerpt) + global_offset,
            confidence       = 1.0,   # will be adjusted by modality + NLI
            negation_signal  = cleaned.get("negation_signal"),
            modality_signal  = cleaned.get("modality_signal"),
        )

    # -----------------------------------------------------------------------
    # GROUNDING VALIDATOR (called externally to double-check stored claims)
    # -----------------------------------------------------------------------

    def validate_grounding(self, claim: ClaimCandidate, artifact_content: str) -> bool:
        """
        Verify a stored claim's excerpt still matches the artifact at the recorded offsets.
        Use this as a sanity check after ingestion.
        """
        if claim.start_offset < 0 or claim.end_offset > len(artifact_content):
            return False
        snippet = artifact_content[claim.start_offset: claim.end_offset]
        return snippet == claim.text_excerpt