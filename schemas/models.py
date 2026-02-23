"""
Retail Doctor - Pydantic Data Models

Defines the validated output schemas for each tool and the final diagnostic report.
Every tool output is validated through these models before aggregation.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class SentimentLabel(str, Enum):
    """Enumeration for sentiment classification."""
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    MIXED = "mixed"


class FindingCategory(str, Enum):
    """Categories for visual audit findings."""
    LIGHTING = "lighting"
    LAYOUT = "layout"
    CLEANLINESS = "cleanliness"
    BRAND_CONSISTENCY = "brand_consistency"
    SIGNAGE = "signage"
    PRODUCT_DISPLAY = "product_display"
    CUSTOMER_FLOW = "customer_flow"
    OTHER = "other"


# ---------------------------------------------------------------------------
# Tool 1: Vision Analysis
# ---------------------------------------------------------------------------

class Finding(BaseModel):
    """A single finding from the visual audit."""
    category: FindingCategory
    description: str = Field(..., min_length=5, max_length=500)
    severity: str = Field(
        ...,
        description="Severity level: low, medium, high",
        pattern=r"^(low|medium|high)$",
    )
    evidence_photo_ids: list[str] = Field(
        default_factory=list,
        description="List of photo IDs that support this finding",
    )


class VisualAnalysisResult(BaseModel):
    """Output schema for the Vision Analyzer tool."""
    score: int = Field(..., ge=0, le=100, description="Visual quality score 0-100")
    findings: list[Finding] = Field(default_factory=list)
    evidence: list[str] = Field(
        default_factory=list,
        description="Photo IDs referenced as evidence",
    )
    summary: str = Field(
        ...,
        min_length=10,
        max_length=2000,
        description="Executive summary of the visual analysis",
    )

    @field_validator("score")
    @classmethod
    def validate_score(cls, v: int) -> int:
        if not 0 <= v <= 100:
            raise ValueError("Score must be between 0 and 100")
        return v


# ---------------------------------------------------------------------------
# Tool 2: Social Sentiment Analysis
# ---------------------------------------------------------------------------

class DiscussionTheme(BaseModel):
    """A theme found in social media discussions."""
    theme: str = Field(..., min_length=2, max_length=200)
    sentiment: SentimentLabel
    mention_count: int = Field(default=0, ge=0)


class SocialSentimentResult(BaseModel):
    """Output schema for the Social Sentiment Analyzer tool."""
    keywords: list[str] = Field(
        default_factory=list,
        description="Top sentiment keywords about the brand",
    )
    themes: list[DiscussionTheme] = Field(default_factory=list)
    public_perception: str = Field(
        ...,
        min_length=10,
        max_length=2000,
        description="Summary of public perception",
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Source URLs for the sentiment data",
    )
    overall_sentiment: SentimentLabel = Field(default=SentimentLabel.NEUTRAL)


# ---------------------------------------------------------------------------
# Tool 3: Customer Reviews
# ---------------------------------------------------------------------------

class ReviewEntry(BaseModel):
    """A single customer review."""
    text: str = Field(..., min_length=1, max_length=2000)
    rating: Optional[float] = Field(None, ge=1.0, le=5.0)
    date: Optional[str] = Field(None, description="Review date as string")
    sentiment: SentimentLabel = Field(default=SentimentLabel.NEUTRAL)


class CustomerReviewResult(BaseModel):
    """Output schema for the Review Analyzer tool."""
    service_score: int = Field(..., ge=0, le=100, description="Service quality score 0-100")
    sentiment: SentimentLabel = Field(default=SentimentLabel.NEUTRAL)
    key_quotes: list[str] = Field(
        default_factory=list,
        description="Most representative review quotes",
    )
    reviews: list[ReviewEntry] = Field(default_factory=list)
    total_reviews_analyzed: int = Field(default=0, ge=0)
    average_rating: Optional[float] = Field(None, ge=1.0, le=5.0)
    evidence: list[str] = Field(
        default_factory=list,
        description="Source URLs or review IDs",
    )


# ---------------------------------------------------------------------------
# Final Diagnostic Report
# ---------------------------------------------------------------------------

class Recommendation(BaseModel):
    """A single recommendation from the diagnostic."""
    priority: str = Field(
        ...,
        description="Priority level: low, medium, high, critical",
        pattern=r"^(low|medium|high|critical)$",
    )
    category: str
    description: str = Field(..., min_length=10, max_length=500)
    expected_impact: str = Field(default="", max_length=300)


class DiagnosticReport(BaseModel):
    """The final aggregated diagnostic report combining all tool outputs."""
    overall_score: int = Field(..., ge=0, le=100)
    brand_name: str
    store_address: str
    generated_at: str = Field(
        default_factory=lambda: datetime.now().isoformat(),
    )
    visual_analysis: Optional[VisualAnalysisResult] = None
    social_sentiment: Optional[SocialSentimentResult] = None
    customer_reviews: Optional[CustomerReviewResult] = None
    recommendations: list[Recommendation] = Field(default_factory=list)
    processing_log: list[str] = Field(
        default_factory=list,
        description="Log of tools called and their status",
    )
