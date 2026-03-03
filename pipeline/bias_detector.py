"""
Step 9 — Bias & Manipulation Detector

Analyzes the original input text (not the LLM output) for signals of
emotional manipulation, sensationalism, and missing attribution.

No LLM or network calls — pure text analysis using regex and word lists.
Returns a BiasReport with a manipulation score (0.0 = clean, 1.0 = highly manipulative).
"""

import logging
import re

from models.schemas import BiasFlag, BiasReport, ProcessedInput, RiskLevel

logger = logging.getLogger(__name__)

# ─── Word Lists ───────────────────────────────────────────────────────────────

# Sensational / clickbait phrases
_SENSATIONAL_PHRASES = [
    "you won't believe", "shocking", "bombshell", "explosive", "breaking",
    "they don't want you to know", "doctors hate", "one weird trick",
    "what they're hiding", "the truth about", "exposed", "wake up",
    "open your eyes", "share before deleted", "banned information",
    "mainstream media won't tell", "secret they're hiding",
    "99% of people don't know", "this will change everything",
    "they lied to you", "the real truth",
]

# Vague authority (claim without named source)
_VAGUE_AUTHORITY_PATTERNS = [
    r"\bexperts say\b", r"\bscientists say\b", r"\bdoctors say\b",
    r"\bresearchers say\b", r"\bstudies show\b", r"\baccording to experts\b",
    r"\bsome experts\b", r"\bmany experts\b", r"\bpeople are saying\b",
    r"\beveryone knows\b", r"\bit is well known\b", r"\bthey say\b",
]

# Loaded / emotionally charged words
_LOADED_WORDS = [
    "poison", "toxic", "deadly", "kill", "murder", "genocide", "holocaust",
    "slavery", "traitor", "criminal", "corrupt", "evil", "satanic", "demonic",
    "globalist", "elite", "cabal", "deep state", "plandemic", "scamdemic",
    "hoax", "fake news", "propaganda", "brainwash", "mind control",
    "depopulation", "microchip", "5g", "chemtrail",
    "forced", "mandatory", "compulsory vaccine",
    "illegal alien", "invasion", "replacement",
]

# Extreme urgency / call-to-action patterns
_URGENCY_PATTERNS = [
    r"\bshare (this|now|immediately|before it.s deleted)\b",
    r"\bforward (this|to everyone)\b",
    r"\bmust (read|watch|see|share)\b",
    r"\bsend (this|to all)\b",
    r"\bspread (the word|this)\b",
    r"\bbefore (they|it).s (deleted|removed|banned)\b",
    r"\bact (now|fast|quickly|immediately)\b",
    r"\bwake up (people|america|sheeple)\b",
]

# All-caps word detection (shouting)
_CAPS_WORD_PATTERN = re.compile(r"\b[A-Z]{4,}\b")

# Exclamation mark excess
_EXCLAMATION_PATTERN = re.compile(r"!{2,}|(?:!\s*){2,}")


def detect_bias(processed_input: ProcessedInput) -> BiasReport:
    """
    Analyze cleaned input text for manipulation and bias signals.
    Returns a BiasReport with flags, flagged words, and an overall score.
    """
    text = processed_input.cleaned_text
    text_lower = text.lower()

    flags: list[BiasFlag] = []
    flagged_words: list[str] = []

    # ── Check 1: Sensational phrases ──────────────────────────────────────────
    found_sensational = []
    for phrase in _SENSATIONAL_PHRASES:
        if phrase in text_lower:
            found_sensational.append(phrase)

    if found_sensational:
        flags.append(BiasFlag(
            flag_type="sensational_phrase",
            description=f"Contains {len(found_sensational)} sensational phrase(s) commonly used in misinformation.",
            flagged_text=", ".join(f'"{p}"' for p in found_sensational[:3]),
        ))
        flagged_words.extend(found_sensational)

    # ── Check 2: Vague authority ───────────────────────────────────────────────
    found_vague = []
    for pattern in _VAGUE_AUTHORITY_PATTERNS:
        matches = re.findall(pattern, text_lower)
        found_vague.extend(matches)

    if found_vague:
        flags.append(BiasFlag(
            flag_type="vague_authority",
            description=(
                f"Uses {len(found_vague)} vague authority reference(s) without naming specific sources. "
                "Claims citing 'experts' or 'studies' without attribution are difficult to verify."
            ),
            flagged_text=", ".join(f'"{m}"' for m in found_vague[:3]),
        ))
        flagged_words.extend(found_vague)

    # ── Check 3: Loaded / charged words ──────────────────────────────────────
    found_loaded = []
    for word in _LOADED_WORDS:
        if re.search(r"\b" + re.escape(word) + r"\b", text_lower):
            found_loaded.append(word)

    if found_loaded:
        flags.append(BiasFlag(
            flag_type="loaded_language",
            description=f"Contains {len(found_loaded)} emotionally charged word(s) that may indicate bias.",
            flagged_text=", ".join(f'"{w}"' for w in found_loaded[:5]),
        ))
        flagged_words.extend(found_loaded)

    # ── Check 4: Urgency / call-to-action patterns ────────────────────────────
    found_urgency = []
    for pattern in _URGENCY_PATTERNS:
        matches = re.findall(pattern, text_lower)
        if matches:
            found_urgency.append(pattern.replace(r"\b", "").replace("(", "").replace(")", "").split("|")[0][:30])

    if found_urgency:
        flags.append(BiasFlag(
            flag_type="urgency_pressure",
            description="Contains urgency language pressuring readers to share or act — a common viral misinformation tactic.",
            flagged_text=None,
        ))

    # ── Check 5: ALL CAPS words (shouting) ────────────────────────────────────
    caps_words = _CAPS_WORD_PATTERN.findall(text)
    if len(caps_words) >= 3:
        flags.append(BiasFlag(
            flag_type="excessive_caps",
            description=f"Contains {len(caps_words)} all-caps word(s), which may indicate emotional amplification.",
            flagged_text=" ".join(caps_words[:5]),
        ))
        flagged_words.extend(caps_words)

    # ── Check 6: Excessive exclamation marks ─────────────────────────────────
    excl_count = len(_EXCLAMATION_PATTERN.findall(text))
    if excl_count >= 2:
        flags.append(BiasFlag(
            flag_type="excessive_punctuation",
            description=f"Contains {excl_count} instance(s) of repeated or excessive exclamation marks.",
            flagged_text=None,
        ))

    # ── Compute manipulation score ────────────────────────────────────────────
    manipulation_score = _compute_manipulation_score(flags, text)

    # ── Determine risk level ──────────────────────────────────────────────────
    if manipulation_score >= 0.6:
        risk_level = RiskLevel.HIGH
    elif manipulation_score >= 0.3:
        risk_level = RiskLevel.MEDIUM
    else:
        risk_level = RiskLevel.LOW

    logger.info(
        "Bias detection: %d flags, manipulation_score=%.2f, risk=%s",
        len(flags), manipulation_score, risk_level.value
    )

    return BiasReport(
        flags=flags,
        risk_level=risk_level,
        flagged_words=list(set(flagged_words)),
        manipulation_score=round(manipulation_score, 3),
    )


def _compute_manipulation_score(flags: list[BiasFlag], text: str) -> float:
    """
    Compute a 0-1 manipulation score based on detected flags.

    Weights:
      sensational_phrase: 0.25
      vague_authority: 0.15
      loaded_language: 0.20
      urgency_pressure: 0.25
      excessive_caps: 0.10
      excessive_punctuation: 0.05
    """
    flag_weights = {
        "sensational_phrase": 0.25,
        "vague_authority": 0.15,
        "loaded_language": 0.20,
        "urgency_pressure": 0.25,
        "excessive_caps": 0.10,
        "excessive_punctuation": 0.05,
    }

    score = 0.0
    for flag in flags:
        score += flag_weights.get(flag.flag_type, 0.05)

    return min(1.0, score)
