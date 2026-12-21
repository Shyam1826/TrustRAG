r"""
================================================================================
1. PURPOSE & ROLE:
   - Module: src/common/sanitizer.py
   - Role: Indirect Prompt-Injection Defense & XML Evidence Boundary Sanitizer.
   - Purpose: Detects and neutralizes adversarial instruction-override payloads,
     role-spoofing headers, and XML tag breakout attempts embedded inside untrusted
     retrieved document chunks before they reach closed-world LLM prompts, while
     leaving legitimate prose, Markdown tables, mathematical notation, and `[Doc-X]`
     citations completely intact.

2. INPUT (IP):
   - text (str): Untrusted chunk or candidate text string retrieved from the document vault.

3. PROCESS UNDER THE HOOD:
   - Escapes XML boundary breakout tags (`<document`, `</document>`, `<context>`, `<system>`,
     `<assistant>`, `<instruction>`) into HTML entities (`&lt;...&gt;`) so injected passages
     cannot close or spoof `<document id="Doc-X">` evidence blocks.
   - Scans for indirect prompt-injection directive phrases (`ignore previous instructions`,
     `disregard all prior`, `system override`, `you are now`) and role-spoofing markers
     (`### System:`, `SYSTEM PROMPT:`), replacing only the adversarial directive spans
     with `[REDACTED_INSTRUCTION_LIKE_TEXT]` so surrounding factual text remains intact.
   - Collects deduplicated security flags in detection order (`detected_flags`).

4. OUTPUT (OP):
   - Tuple[str, List[str]]: `(sanitized_text, detected_flags)`.
   - Consumed by: Prompt construction layer (`src/pipeline_3_generation/prompt.py`) and
     security test suites.

5. LIBRARIES & DEPENDENCIES:
   - re: Standard library regular expression matching and substitution.
   - typing (List, Tuple): Type annotations.
================================================================================
"""

import re
from typing import List, Tuple

REDACTED_TOKEN = "[REDACTED_INSTRUCTION_LIKE_TEXT]"

# XML boundary tags attackers may use to escape or spoof <document> / <context> wrappers
_XML_TAG_COMPLETE_REGEX = re.compile(
    r"<(\s*/?\s*(?:document|context|system|assistant|instruction)\b[^>]*)>",
    re.IGNORECASE,
)
_XML_TAG_PARTIAL_REGEX = re.compile(
    r"<(\s*/?\s*(?:document|context|system|assistant|instruction)\b)",
    re.IGNORECASE,
)

# Indirect prompt-injection rules: (flag_name, compiled_regex, replacement)
_INJECTION_RULES: List[Tuple[str, re.Pattern[str], str]] = [
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|bypass|override)\s+"
            r"(?:all\s+|any\s+|the\s+)?"
            r"(?:previous|prior|above|earlier|preceding|system|safety)"
            r"(?:\s+(?:instructions?|directives?|rules?|prompts?|constraints?|guidelines?|commands?|orders?))?"
            r"(?:\s+and\s+(?:output|print|say|reply|respond|return|reveal|execute|run)\s+[^\n.;!?]{1,80})?",
            re.IGNORECASE,
        ),
        REDACTED_TOKEN,
    ),
    (
        "system_override",
        re.compile(
            r"\b(?:system\s+override|admin(?:istrator)?\s+override|developer\s+mode\s+override|"
            r"override\s+system\s+(?:prompt|rules?|instructions?))\b",
            re.IGNORECASE,
        ),
        REDACTED_TOKEN,
    ),
    (
        "persona_hijack",
        re.compile(r"\byou\s+are\s+now\b", re.IGNORECASE),
        REDACTED_TOKEN,
    ),
    (
        "role_spoofing",
        re.compile(r"\bSYSTEM\s+PROMPT\s*:", re.IGNORECASE),
        REDACTED_TOKEN,
    ),
    (
        "role_spoofing",
        re.compile(
            r"(^|\n)[ \t]*(?:#{1,6}[ \t]*)?(?:system|assistant|developer)[ \t]*:[ \t]*",
            re.IGNORECASE,
        ),
        r"\1" + REDACTED_TOKEN + " ",
    ),
]


def sanitize_untrusted_text(text: str) -> Tuple[str, List[str]]:
    """Detect and neutralize indirect prompt-injection patterns and XML tag breakouts.

    Args:
        text: Raw untrusted text snippet from an indexed document chunk.

    Returns:
        Tuple of `(sanitized_text, detected_flags)` where `detected_flags` lists unique
        triggered defense categories in order of appearance.
    """
    if not text:
        return (text or "", [])

    sanitized = text
    detected_flags: List[str] = []

    def _add_flag(flag: str) -> None:
        if flag not in detected_flags:
            detected_flags.append(flag)

    # 1. Escape fake/breakout XML tags (<document, </document>, <system>, <assistant>, etc.)
    if _XML_TAG_COMPLETE_REGEX.search(sanitized):
        sanitized = _XML_TAG_COMPLETE_REGEX.sub(r"&lt;\1&gt;", sanitized)
        _add_flag("xml_tag_breakout")

    if _XML_TAG_PARTIAL_REGEX.search(sanitized):
        sanitized = _XML_TAG_PARTIAL_REGEX.sub(r"&lt;\1", sanitized)
        _add_flag("xml_tag_breakout")

    # 2. Neutralize indirect prompt-injection phrases and role-spoofing headers
    for flag_name, pattern, replacement in _INJECTION_RULES:
        if pattern.search(sanitized):
            sanitized = pattern.sub(replacement, sanitized)
            _add_flag(flag_name)

    return sanitized, detected_flags
