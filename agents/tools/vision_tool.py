"""
Retail Doctor - Vision Analyzer Tool

Analyzes store photos using Google Gemini Vision API to assess visual
merchandising quality, lighting, layout, cleanliness, and brand consistency.

Uses the smolagents @tool decorator for integration with the orchestrator.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

from loguru import logger
from smolagents import tool


VISION_ANALYSIS_PROMPT = """You are a retail visual merchandising expert conducting a store audit.

Analyze the provided store photos and evaluate the following aspects:
1. **Lighting**: Quality, consistency, ambiance, spotlighting on products
2. **Layout**: Store flow, product placement, navigation ease, space utilization
3. **Cleanliness**: Overall tidiness, floor condition, dust, organization
4. **Brand Consistency**: Alignment with brand identity, signage, color schemes
5. **Product Display**: Presentation quality, stock levels, visual appeal
6. **Signage**: Clarity, placement, brand alignment
7. **Customer Flow**: Ease of movement, congestion points

For each photo, identify specific findings with their severity (low/medium/high).

Brand context: {brand_name}
Store location: {store_address}

Return your analysis as a JSON object with this EXACT structure:
{{
    "score": <integer 0-100>,
    "findings": [
        {{
            "category": "<one of: lighting, layout, cleanliness, brand_consistency, signage, product_display, customer_flow, other>",
            "description": "<specific finding description>",
            "severity": "<low|medium|high>",
            "evidence_photo_ids": ["photo_1", "photo_2"]
        }}
    ],
    "evidence": ["photo_1", "photo_3"],
    "summary": "<executive summary of the visual audit>"
}}

Return ONLY valid JSON, no markdown fences, no extra text.
"""


@tool
def analyze_store_visuals(
    photo_paths: list[str],
    brand_name: str,
    store_address: str,
) -> str:
    """Analyze store photos to assess visual merchandising quality using Gemini Vision API.

    Evaluates lighting, layout, cleanliness, brand consistency, product displays,
    signage, and customer flow from uploaded store photos.

    Args:
        photo_paths: List of file paths to store photos (3-5 images). Each path should point to a valid image file (JPEG, PNG, or WebP).
        brand_name: The retail brand name being audited (e.g., "Dior", "Zara").
        store_address: The physical store address for context (e.g., "30 Avenue Montaigne, Paris").

    Returns:
        A JSON string containing the visual analysis result with score, findings, evidence, and summary.
    """
    import google.genai as genai
    from google.genai import types

    logger.info(f"Vision tool called: {len(photo_paths)} photos, brand={brand_name}")

    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        logger.error("GEMINI_API_KEY not set")
        return json.dumps({
            "score": 0,
            "findings": [],
            "evidence": [],
            "summary": "Error: GEMINI_API_KEY not configured.",
        })

    client = genai.Client(api_key=api_key)

    # Build multimodal content parts
    parts: list = []

    # Add the text prompt
    prompt_text = VISION_ANALYSIS_PROMPT.format(
        brand_name=brand_name,
        store_address=store_address,
    )
    parts.append(types.Part.from_text(text=prompt_text))

    # Add each photo as an inline image
    valid_photo_count = 0
    for idx, photo_path in enumerate(photo_paths[:5]):  # Max 5 photos
        photo_id = f"photo_{idx + 1}"
        path = Path(photo_path)

        if not path.exists():
            logger.warning(f"Photo not found: {photo_path}")
            continue

        # Read and encode the image
        mime_type = _get_mime_type(path)
        image_bytes = path.read_bytes()

        parts.append(types.Part.from_bytes(
            data=image_bytes,
            mime_type=mime_type,
        ))
        parts.append(types.Part.from_text(text=f"[This is {photo_id}]"))
        valid_photo_count += 1

    if valid_photo_count == 0:
        logger.error("No valid photos provided")
        return json.dumps({
            "score": 0,
            "findings": [],
            "evidence": [],
            "summary": "Error: No valid photos could be loaded for analysis.",
        })

    logger.info(f"Sending {valid_photo_count} photos to Gemini Vision")

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[types.Content(role="user", parts=parts)],
            config=types.GenerateContentConfig(
                temperature=0.3,
                max_output_tokens=4096,
            ),
        )

        raw_text = response.text.strip()
        # Clean potential markdown fences
        if raw_text.startswith("```"):
            raw_text = raw_text.split("\n", 1)[1] if "\n" in raw_text else raw_text[3:]
        if raw_text.endswith("```"):
            raw_text = raw_text[:-3].strip()
        if raw_text.startswith("json"):
            raw_text = raw_text[4:].strip()

        # Validate it's proper JSON
        parsed = json.loads(raw_text)
        logger.info(f"Vision analysis complete: score={parsed.get('score', 'N/A')}")
        return json.dumps(parsed)

    except json.JSONDecodeError as e:
        logger.error(f"Gemini returned invalid JSON: {e}")
        return json.dumps({
            "score": 50,
            "findings": [],
            "evidence": [],
            "summary": f"Warning: Could not parse Gemini response. Raw output was received but failed JSON validation.",
        })
    except Exception as e:
        logger.error(f"Gemini Vision API error: {e}")
        return json.dumps({
            "score": 0,
            "findings": [],
            "evidence": [],
            "summary": f"Error calling Gemini Vision API: {str(e)}",
        })


def _get_mime_type(path: Path) -> str:
    """Determine MIME type from file extension."""
    ext = path.suffix.lower()
    mime_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }
    return mime_map.get(ext, "image/jpeg")
