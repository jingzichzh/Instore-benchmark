"""
Retail Doctor - Report Synthesis Module

Takes the raw outputs from all three analysis tools and synthesizes them
into a single, validated diagnostic report with scoring and recommendations.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from loguru import logger

from schemas.models import (
    CustomerReviewResult,
    DiagnosticReport,
    Recommendation,
    SocialSentimentResult,
    VisualAnalysisResult,
)
from schemas.validator import (
    validate_review_output,
    validate_social_output,
    validate_vision_output,
)


# Sentiment to numeric score mapping
SENTIMENT_SCORES = {
    "positive": 85,
    "mixed": 60,
    "neutral": 50,
    "negative": 25,
}

# Score weights
WEIGHT_VISUAL = 0.50
WEIGHT_SOCIAL = 0.20
WEIGHT_REVIEW = 0.30


def synthesize_report(
    brand_name: str,
    store_address: str,
    vision_data: dict[str, Any] | None = None,
    social_data: dict[str, Any] | None = None,
    review_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Synthesize a complete diagnostic report from individual tool outputs.

    Validates each tool's output against its Pydantic schema, computes
    the overall score, and generates actionable recommendations.

    Args:
        brand_name: The retail brand name.
        store_address: The store address.
        vision_data: Raw output from the vision tool (dict or None).
        social_data: Raw output from the social sentiment tool (dict or None).
        review_data: Raw output from the review tool (dict or None).

    Returns:
        A dictionary representing the final diagnostic report.
    """
    logger.info(f"Synthesizing report for {brand_name} at {store_address}")

    # Validate each tool output
    validated_vision = _validate_or_none(vision_data, validate_vision_output, "Vision")
    validated_social = _validate_or_none(social_data, validate_social_output, "Social")
    validated_review = _validate_or_none(review_data, validate_review_output, "Review")

    # Compute overall score
    overall_score = _compute_overall_score(
        validated_vision, validated_social, validated_review
    )

    # Generate recommendations
    recommendations = _generate_recommendations(
        validated_vision, validated_social, validated_review
    )

    # Build the report
    report = DiagnosticReport(
        overall_score=overall_score,
        brand_name=brand_name,
        store_address=store_address,
        visual_analysis=validated_vision,
        social_sentiment=validated_social,
        customer_reviews=validated_review,
        recommendations=recommendations,
    )

    logger.info(f"Report synthesized: overall_score={overall_score}")
    return json.loads(report.model_dump_json())


def _validate_or_none(
    data: dict[str, Any] | None,
    validator_fn: Any,
    tool_name: str,
) -> Any | None:
    """Validate tool data, returning the model or None on failure."""
    if data is None:
        logger.warning(f"{tool_name} data is None, skipping validation")
        return None

    result, errors = validator_fn(data)
    if errors:
        logger.warning(f"{tool_name} validation errors: {errors}")
    if result is None:
        logger.error(f"{tool_name} validation failed completely")
    return result


def _compute_overall_score(
    vision: VisualAnalysisResult | None,
    social: SocialSentimentResult | None,
    review: CustomerReviewResult | None,
) -> int:
    """
    Compute the weighted overall score from all three analyses.

    Weights: Visual 50%, Social 20%, Review 30%.
    If a component is missing, its weight is redistributed proportionally.
    """
    scores: list[tuple[float, float]] = []  # (score, weight)

    if vision is not None:
        scores.append((float(vision.score), WEIGHT_VISUAL))

    if social is not None:
        sentiment_score = SENTIMENT_SCORES.get(social.overall_sentiment.value, 50)
        scores.append((float(sentiment_score), WEIGHT_SOCIAL))

    if review is not None:
        scores.append((float(review.service_score), WEIGHT_REVIEW))

    if not scores:
        return 0

    # Normalize weights
    total_weight = sum(w for _, w in scores)
    weighted_sum = sum(s * (w / total_weight) for s, w in scores)

    return max(0, min(100, round(weighted_sum)))


def _generate_recommendations(
    vision: VisualAnalysisResult | None,
    social: SocialSentimentResult | None,
    review: CustomerReviewResult | None,
) -> list[Recommendation]:
    """Generate actionable recommendations based on all analysis findings."""
    recommendations: list[Recommendation] = []

    # Vision-based recommendations
    if vision is not None:
        for finding in vision.findings:
            if finding.severity in ("medium", "high"):
                priority = "critical" if finding.severity == "high" else "high"
                recommendations.append(Recommendation(
                    priority=priority,
                    category=finding.category.value,
                    description=f"Address {finding.category.value} issue: {finding.description}",
                    expected_impact=f"Improving {finding.category.value} can increase visual appeal score.",
                ))

        if vision.score < 70:
            recommendations.append(Recommendation(
                priority="high",
                category="visual_merchandising",
                description="Visual merchandising score is below 70. Consider a comprehensive store refresh including lighting, layout review, and display updates.",
                expected_impact="A coordinated visual refresh can improve scores by 15-25 points.",
            ))

    # Social sentiment recommendations
    if social is not None:
        if social.overall_sentiment.value in ("negative", "mixed"):
            recommendations.append(Recommendation(
                priority="high",
                category="brand_perception",
                description=f"Social media sentiment is {social.overall_sentiment.value}. Monitor online discussions and address recurring negative themes.",
                expected_impact="Proactive social media management can shift perception within 3-6 months.",
            ))

        for theme in social.themes:
            if theme.sentiment.value == "negative":
                recommendations.append(Recommendation(
                    priority="medium",
                    category="social_media",
                    description=f"Negative sentiment detected for '{theme.theme}' theme ({theme.mention_count} mentions). Investigate and address root causes.",
                    expected_impact=f"Resolving '{theme.theme}' concerns will improve public perception.",
                ))

    # Review-based recommendations
    if review is not None:
        if review.service_score < 60:
            recommendations.append(Recommendation(
                priority="critical",
                category="customer_service",
                description="Customer service score is critically low. Implement immediate staff training and service recovery programs.",
                expected_impact="Service improvements typically show results within 1-3 months in review scores.",
            ))
        elif review.service_score < 80:
            recommendations.append(Recommendation(
                priority="medium",
                category="customer_service",
                description="Customer service score has room for improvement. Focus on consistency and personalization of service.",
                expected_impact="Consistent service improvements can lift scores by 10-15 points.",
            ))

        if review.sentiment.value == "negative":
            recommendations.append(Recommendation(
                priority="high",
                category="customer_experience",
                description="Overall customer review sentiment is negative. Conduct root cause analysis on the most frequent complaints.",
                expected_impact="Addressing top complaints can shift sentiment from negative to mixed within 2-4 months.",
            ))

    # Sort by priority
    priority_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    recommendations.sort(key=lambda r: priority_order.get(r.priority, 99))

    return recommendations[:8]  # Cap at 8 recommendations
