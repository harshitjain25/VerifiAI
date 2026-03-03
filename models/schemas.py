from __future__ import annotations

import uuid
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, model_validator


# ─── Enums ────────────────────────────────────────────────────────────────────

class ClaimType(str, Enum):
    NUMBER = "number"
    DATE = "date"
    PERSON = "person"
    POLICY = "policy"
    HEALTH = "health"
    FINANCIAL = "financial"
    GENERAL = "general"


class Importance(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Verdict(str, Enum):
    SUPPORTS = "SUPPORTS"
    REFUTES = "REFUTES"
    NOT_ENOUGH_INFO = "NOT_ENOUGH_INFO"
    CONTESTED = "CONTESTED"


class CredibilityLabel(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


# ─── Input Layer ──────────────────────────────────────────────────────────────

class ProcessedInput(BaseModel):
    original_text: str
    cleaned_text: str
    language: str = "en"
    char_count: int = 0
    word_count: int = 0
    is_truncated: bool = False

    @model_validator(mode="after")
    def compute_counts(self) -> ProcessedInput:
        self.char_count = len(self.cleaned_text)
        self.word_count = len(self.cleaned_text.split())
        return self


# ─── Claim Extraction ─────────────────────────────────────────────────────────

class Claim(BaseModel):
    claim_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    claim_text: str
    claim_type: ClaimType
    importance: Importance


class ClaimExtractionOutput(BaseModel):
    claims: list[Claim]
    total_claims: int = 0

    @model_validator(mode="after")
    def set_total(self) -> ClaimExtractionOutput:
        self.total_claims = len(self.claims)
        return self


# ─── Query Building ───────────────────────────────────────────────────────────

class ClaimWithQueries(Claim):
    queries: list[str] = Field(default_factory=list)


# ─── Retrieval ────────────────────────────────────────────────────────────────

class EvidenceChunk(BaseModel):
    text: str
    url: str
    source_name: str
    domain_weight: float = 1.0
    bm25_score: float = 0.0
    embed_score: float = 0.0
    hybrid_score: float = 0.0


class ClaimWithEvidence(ClaimWithQueries):
    raw_chunks: list[EvidenceChunk] = Field(default_factory=list)


# ─── Verification ─────────────────────────────────────────────────────────────

class Citation(BaseModel):
    url: str
    source_name: str
    snippet: str


class VerificationResult(BaseModel):
    claim_id: str
    claim_text: str
    claim_type: ClaimType
    importance: Importance
    verdict: Verdict
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: str
    citations: list[Citation] = Field(default_factory=list)
    is_contested: bool = False
    embed_similarity: Optional[float] = None


# ─── Scoring ──────────────────────────────────────────────────────────────────

class VerdictBreakdown(BaseModel):
    supports_count: int = 0
    refutes_count: int = 0
    not_enough_info_count: int = 0
    contested_count: int = 0


class CredibilityScore(BaseModel):
    raw_score: float
    normalized_score: float
    label: CredibilityLabel
    breakdown: VerdictBreakdown


# ─── Bias Detection ───────────────────────────────────────────────────────────

class BiasFlag(BaseModel):
    flag_type: str
    description: str
    flagged_text: Optional[str] = None


class BiasReport(BaseModel):
    flags: list[BiasFlag] = Field(default_factory=list)
    risk_level: RiskLevel
    flagged_words: list[str] = Field(default_factory=list)
    manipulation_score: float = Field(ge=0.0, le=1.0)


# ─── Run Metadata ─────────────────────────────────────────────────────────────

class RunMetadata(BaseModel):
    llm_model: str
    embedding_model: str
    search_provider: str
    total_claims: int
    total_evidence_chunks: int
    run_duration_seconds: float
    timestamp: str


# ─── Top-Level Pipeline Result ────────────────────────────────────────────────

class PipelineResult(BaseModel):
    processed_input: ProcessedInput
    claims: list[Claim]
    verification_results: list[VerificationResult]
    credibility_score: CredibilityScore
    bias_report: BiasReport
    run_metadata: RunMetadata
