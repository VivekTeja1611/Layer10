import hashlib

def generate_hash(content: str) -> str:
    """Generate SHA-256 hash for artifact content."""
    return hashlib.sha256(content.encode()).hexdigest()
