"""
query.py — Query the knowledge graph and synthesize answers.

Usage:
    python -m src.query "Who closed issue 5916?"
    python -m src.query "What labels does issue 5881 have?"
    python -m src.query "Is issue 5934 still open?"
"""

import sys
import os
from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session
from dotenv import load_dotenv

from src.db import SessionLocal
from src.retrieval import search_claims

try:
    from openai import AzureOpenAI
except ImportError:
    AzureOpenAI = None

load_dotenv()


# ---------------------------------------------------------------------------
# STOPWORDS — filtered out before keyword search
# These words appear in almost every sentence and produce noise, not signal.
# ---------------------------------------------------------------------------
STOPWORDS = {
    "what", "does", "that", "this", "with", "have", "from", "they", "will",
    "been", "were", "when", "then", "than", "also", "into", "your", "more",
    "about", "which", "there", "their", "would", "could", "should", "these",
    "those", "after", "while", "where", "being", "every", "some", "over",
    "such", "just", "like", "well", "even", "both", "each", "much", "very",
    "still", "only", "back", "most", "many", "make", "made", "take", "used",
    "using", "issue", "issues",   # too generic for this corpus
    "flask",                       # appears in almost every claim — too broad
}


# ---------------------------------------------------------------------------
# CONTEXT PACK BUILDER
# ---------------------------------------------------------------------------

def build_context_pack(results: List[Dict[str, Any]]) -> str:
    """
    Format retrieved claims into a readable context pack for the LLM.

    Ranking priority:
      1. Active claims always rank above superseded ones
      2. Within same status, rank by confidence (descending)

    Superseded claims are included but clearly labeled "HISTORICAL"
    so the LLM can reason correctly about temporal state.
    """
    if not results:
        return ""

    # Sort: active first, then by confidence descending
    # This prevents a high-confidence superseded claim from outranking
    # a lower-confidence active claim and misleading the LLM
    def rank_key(r):
        status_priority = 0 if r.get("status") == "active" else 1
        confidence = r.get("confidence", 0)
        return (status_priority, -confidence)

    results = sorted(results, key=rank_key)

    lines = ["=== RETRIEVED CONTEXT PACK ==="]

    for i, res in enumerate(results[:10]):
        status = res.get("status", "unknown")

        # Clearly label historical claims so the LLM doesn't treat them as current
        if status == "superseded":
            status_label = "HISTORICAL — no longer active"
        elif status == "active":
            status_label = "ACTIVE"
        else:
            status_label = status.upper()

        lines.append(
            f"\n[Claim {i+1}] {res['subject']} -> {res['predicate']} -> {res['object']}"
        )
        lines.append(f"Status: {status_label} | Confidence: {res['confidence']:.2f}")

        if res.get("valid_from"):
            valid_range = f"Valid from: {str(res['valid_from'])[:10]}"
            if res.get("valid_to"):
                valid_range += f" to {str(res['valid_to'])[:10]}"
            lines.append(valid_range)

        if res.get("evidence"):
            lines.append("Evidence:")
            # Most recent evidence first — surfaces contemporary proof
            ranked_ev = sorted(
                res["evidence"],
                key=lambda e: e.get("timestamp") or "",
                reverse=True,
            )
            for ev in ranked_ev[:3]:  # cap at 3 evidence items per claim
                author = ev.get("author", "unknown")
                date = str(ev.get("timestamp", ""))[:10] or "unknown date"
                excerpt = ev.get("text_excerpt", "").strip()
                lines.append(f'  - [{author} on {date}]: "{excerpt}"')

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# KEYWORD EXTRACTION
# ---------------------------------------------------------------------------

def extract_search_terms(question: str) -> List[str]:
    """
    Extract meaningful search terms from the question.

    Filters out:
    - Words shorter than 4 characters (too generic)
    - Common stopwords (appear in everything, return noise)
    - Pure punctuation

    Also normalizes issue references like "#5916" -> "5916"
    so they match how issues are stored in the DB.
    """
    # Remove punctuation except # (for issue refs) and /
    cleaned = question.replace("?", "").replace(".", "").replace(",", "")

    terms = []
    for word in cleaned.split():
        # Normalize issue references: #5916 -> 5916
        word = word.lstrip("#")

        # Filter short words and stopwords
        if len(word) <= 3:
            continue
        if word.lower() in STOPWORDS:
            continue

        terms.append(word)

    return list(dict.fromkeys(terms))  # preserve order, deduplicate


# ---------------------------------------------------------------------------
# QUERY ENGINE
# ---------------------------------------------------------------------------

class QueryEngine:
    """
    Wraps retrieval + LLM synthesis.
    Client is initialized once and reused across queries.
    """

    def __init__(self):
        self.client: Optional[AzureOpenAI] = None

        if AzureOpenAI is not None:
            api_key        = os.environ.get("AZURE_OPENAI_API_KEY", "").strip()
            azure_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").strip()

            if azure_endpoint and not azure_endpoint.startswith("http"):
                azure_endpoint = f"https://{azure_endpoint}"
            azure_endpoint = azure_endpoint.rstrip("/")

            if api_key and azure_endpoint:
                self.client = AzureOpenAI(
                    api_key=api_key,
                    api_version="2024-12-01-preview",
                    azure_endpoint=azure_endpoint,
                )
            else:
                print("WARNING: AZURE_OPENAI_API_KEY or AZURE_OPENAI_ENDPOINT not set.")

        self.deployment_name = os.environ.get("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-mini")

    def retrieve(self, db: Session, question: str) -> List[Dict[str, Any]]:
        """
        Extract meaningful keywords from question, run a single
        multi-term search, and return deduplicated results.
        """
        search_terms = extract_search_terms(question)

        if not search_terms:
            # Fallback: search the whole question if no terms survive filtering
            return search_claims(db, question)

        # Single search call with all terms rather than N separate calls.
        # search_claims should accept a list and use OR conditions internally.
        # If your search_claims only accepts a single string, pass the most
        # specific term (longest, least likely to be generic).
        all_results = []
        seen_ids = set()

        # Sort by length descending — longer terms are more specific
        for term in sorted(search_terms, key=len, reverse=True):
            results = search_claims(db, term)
            for r in results:
                if r["claim_id"] not in seen_ids:
                    seen_ids.add(r["claim_id"])
                    all_results.append(r)

        return all_results

    def synthesize(self, question: str, context: str) -> Optional[str]:
        """
        Use Azure OpenAI to answer the question based solely on the context pack.
        Returns the answer string, or None if LLM is unavailable.
        """
        if self.client is None:
            return None

        system_prompt = (
            "You are an assistant answering questions about a GitHub repository "
            "based SOLELY on the provided Context Pack.\n\n"
            "The context pack contains claims extracted from GitHub issues and comments, "
            "along with the exact source text that grounds each claim.\n\n"
            "Rules:\n"
            "- If a claim is labeled HISTORICAL, it was once true but is no longer active. "
            "Do not present historical claims as current facts.\n"
            "- If a claim is labeled ACTIVE, it represents the current state.\n"
            "- Always cite the Claim number (e.g. [Claim 1]) that supports each statement.\n"
            "- If the context pack does not contain enough information to answer, "
            "say exactly: 'I do not have enough information to answer that.'\n"
            "- Do not speculate beyond what the context pack states."
        )

        # Wrap the question in a clear delimiter to reduce prompt injection risk
        user_content = (
            f"Context Pack:\n{context}\n\n"
            f"---\n"
            f"Question: {question}\n"
            f"---\n"
            f"Answer based only on the context pack above."
        )

        try:
            response = self.client.chat.completions.create(
                model=self.deployment_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_content},
                ],
                temperature=0.0,  # deterministic — this is a factual lookup
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"LLM synthesis failed: {e}")
            return None


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print("Usage: python -m src.query \"Your question here\"")
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    print(f"\nQuestion: {question}")

    engine = QueryEngine()
    db: Session = SessionLocal()

    try:
        print("\nRetrieving context from knowledge graph...")
        results = engine.retrieve(db, question)

        if not results:
            print("No relevant context found in the knowledge graph.")
            return

        context_pack = build_context_pack(results)
        print(context_pack)

        if engine.client is not None:
            print("\nSynthesizing answer...\n")
            answer = engine.synthesize(question, context_pack)
            if answer:
                print("=== ANSWER ===")
                print(answer)
                print("==============\n")
        else:
            print("\nInstall openai package and set credentials to synthesize an answer.")

    finally:
        db.close()


if __name__ == "__main__":
    main()