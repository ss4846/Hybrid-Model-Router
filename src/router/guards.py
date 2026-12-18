import re
from pydantic import BaseModel, Field

PII_PATTERNS: dict[str, re.Pattern] = {
    "email": re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
    "api_key": re.compile(r"sk-[a-zA-Z0-9_-]{16,}"),
    "ssn": re.compile(r"\b[0-9]{3}-[0-9]{2}-[0-9]{4}\b")
}

MAX_LOCAL_CHARS = 12000     #roughly 3000 tokens

class GuardResult(BaseModel):
    force_tier: str | None = None       #local or cloud or None - no hard rule fired
    reasons: list[str] = Field(default_factory=list)

def run_guards(messages: list[dict]) -> GuardResult:
    #combine all message contents into one so we can inspect the whole conversation
    full_text = '\n'.join(msg.get("content", "") for msg in messages)
    reasons: list[str] = []

    for label, pattern in PII_PATTERNS.items():
        if pattern.search(full_text):
            reasons.append(f"pii_detected: {label}")
    
    if len(reasons) != 0:
        return GuardResult(force_tier="local", reasons=reasons)
    if len(full_text) > MAX_LOCAL_CHARS:
        return GuardResult(force_tier="cloud", reasons=["context_too_large"])
    
    #default
    return GuardResult(force_tier=None, reasons=[])
