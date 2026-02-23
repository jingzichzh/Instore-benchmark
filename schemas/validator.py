"""
Retail Doctor - Schema Validator

Validates tool outputs and the final diagnostic report against Pydantic schemas.
Provides safe parsing with error collection instead of hard failures.
"""

from __future__ import annotations

import json
from typing import Any

from loguru import logger
from pydantic import ValidationError

from schemas.models import (
    CustomerReviewResult,
    DiagnosticReport,
    SocialSentimentResult,
    VisualAnalysisResult,
)


def validate_tool_output(
    data: dict[str, Any] | str,
    schema_class: type,
) -> tuple[Any | None, list[str]]:
    """
    Validate a tool's raw output against its Pydantic schema.

    Args:
        data: Raw output from a tool (dict or JSON string).
        schema_class: The Pydantic model class to validate against.

    Returns:
        Tuple of (validated_model_or_None, list_of_error_messages).
    """
    errors: list[str] = []

    # Parse JSON string if needed
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError as e:
            errors.append(f"Invalid JSON: {e}")
            return None, errors

    if not isinstance(data, dict):
        errors.append(f"Expected dict, got {type(data).__name__}")
        return None, errors

    try:
        validated = schema_class.model_validate(data)
        return validated, []
    except ValidationError as e:
        for err in e.errors():
            loc = " -> ".join(str(x) for x in err["loc"])
            errors.append(f"{loc}: {err['msg']}")
        return None, errors


def validate_vision_output(data: dict[str, Any] | str) -> tuple[VisualAnalysisResult | None, list[str]]:
    """Validate vision tool output."""
    return validate_tool_output(data, VisualAnalysisResult)


def validate_social_output(data: dict[str, Any] | str) -> tuple[SocialSentimentResult | None, list[str]]:
    """Validate social sentiment tool output."""
    return validate_tool_output(data, SocialSentimentResult)


def validate_review_output(data: dict[str, Any] | str) -> tuple[CustomerReviewResult | None, list[str]]:
    """Validate review tool output."""
    return validate_tool_output(data, CustomerReviewResult)


def validate_report(data: dict[str, Any] | str) -> tuple[DiagnosticReport | None, list[str]]:
    """
    Validate the final diagnostic report.

    Args:
        data: Raw report data (dict or JSON string).

    Returns:
        Tuple of (validated_report_or_None, list_of_error_messages).
    """
    report, errors = validate_tool_output(data, DiagnosticReport)
    if report and errors:
        logger.warning(f"Report validation warnings: {errors}")
    return report, errors
