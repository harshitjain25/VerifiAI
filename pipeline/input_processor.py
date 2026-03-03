"""
Step 1 — Input Processor

Cleans and normalizes raw user input. No LLM or network calls.
Returns a ProcessedInput with cleaned text, language, and metadata.
"""

import logging
import os
import re

from models.schemas import ProcessedInput

logger = logging.getLogger(__name__)

MAX_INPUT_CHARS = int(os.getenv("MAX_INPUT_CHARS", "10000"))


def process_input(raw_text: str) -> ProcessedInput:
    """
    Clean raw user text and return a ProcessedInput.

    Steps:
    1. Fix unicode / encoding issues (ftfy if available)
    2. Remove zero-width characters, control characters
    3. Normalize whitespace (collapse multiple spaces/newlines)
    4. Strip leading/trailing whitespace
    5. Detect language
    6. Truncate if over MAX_INPUT_CHARS
    """
    if not raw_text or not raw_text.strip():
        return ProcessedInput(
            original_text=raw_text or "",
            cleaned_text="",
            language="unknown",
        )

    original = raw_text

    # Step 1: Fix unicode encoding issues
    try:
        import ftfy
        text = ftfy.fix_text(raw_text)
    except ImportError:
        text = raw_text

    # Step 2: Remove zero-width and control characters (keep newlines and tabs)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\ufeff]", "", text)

    # Step 3: Normalize whitespace
    # Replace multiple blank lines with a single blank line
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Replace multiple spaces (not newlines) with single space
    text = re.sub(r"[ \t]+", " ", text)
    # Trim each line
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Step 4: Strip edges
    text = text.strip()

    # Step 5: Detect language
    language = _detect_language(text)

    # Step 6: Truncate if needed
    is_truncated = False
    if len(text) > MAX_INPUT_CHARS:
        text = text[:MAX_INPUT_CHARS]
        # Don't cut mid-sentence — trim to last period
        last_period = text.rfind(".")
        if last_period > MAX_INPUT_CHARS // 2:
            text = text[: last_period + 1]
        is_truncated = True
        logger.info("Input truncated to %d chars (original: %d chars)", len(text), len(original))

    return ProcessedInput(
        original_text=original,
        cleaned_text=text,
        language=language,
        is_truncated=is_truncated,
    )


def _detect_language(text: str) -> str:
    """Detect the language of the text. Returns ISO 639-1 code or 'unknown'."""
    try:
        from langdetect import detect, LangDetectException
        # Use first 500 chars for speed
        sample = text[:500]
        code = detect(sample)
        return code
    except ImportError:
        return "en"  # assume English if langdetect not installed
    except Exception:
        return "unknown"
