"""
Retail Doctor - Social Sentiment Analyzer Tool

Scrapes and analyzes social media discussions about a brand/store
using DuckDuckGo search to find Reddit, Twitter, and other social mentions.

Uses the smolagents @tool decorator for integration with the orchestrator.
"""

from __future__ import annotations

import json
import re
from collections import Counter

from loguru import logger
from smolagents import tool


# Keywords that indicate sentiment direction
POSITIVE_KEYWORDS = {
    "luxury", "elegant", "beautiful", "amazing", "excellent", "love", "wonderful",
    "stunning", "premium", "perfect", "incredible", "impressive", "outstanding",
    "refined", "sophisticated", "gorgeous", "classy", "exceptional", "delightful",
    "welcoming", "friendly", "helpful", "professional", "attentive", "knowledgeable",
}

NEGATIVE_KEYWORDS = {
    "rude", "expensive", "overpriced", "dirty", "disappointing", "terrible",
    "worst", "horrible", "awful", "poor", "bad", "slow", "unfriendly", "cold",
    "arrogant", "pushy", "snobbish", "crowded", "messy", "broken", "fake",
    "scam", "disrespectful", "unhelpful", "incompetent", "ignored", "rip-off",
}


@tool
def analyze_social_sentiment(
    brand_name: str,
    location: str,
) -> str:
    """Analyze social media sentiment about a retail brand and specific store location.

    Searches DuckDuckGo for social media discussions (Reddit, Twitter, forums)
    about the brand at the given location, then classifies sentiment and extracts themes.

    Args:
        brand_name: The retail brand name to search for (e.g., "Dior", "Louis Vuitton").
        location: The store location or city for context (e.g., "Paris", "Avenue Montaigne Paris").

    Returns:
        A JSON string containing sentiment keywords, discussion themes, public perception, source URLs, and overall sentiment.
    """
    from duckduckgo_search import DDGS

    logger.info(f"Social sentiment tool called: brand={brand_name}, location={location}")

    queries = [
        f"{brand_name} {location} store review reddit",
        f"{brand_name} {location} experience opinions",
        f"{brand_name} store {location} twitter",
        f"{brand_name} {location} customer service",
    ]

    all_results: list[dict] = []
    sources: list[str] = []

    try:
        ddgs = DDGS()

        for query in queries:
            try:
                results = ddgs.text(query, max_results=10)
                for r in results:
                    all_results.append({
                        "title": r.get("title", ""),
                        "body": r.get("body", ""),
                        "href": r.get("href", ""),
                    })
                    if r.get("href"):
                        sources.append(r["href"])
            except Exception as e:
                logger.warning(f"Search query failed: {query} -> {e}")
                continue

    except Exception as e:
        logger.error(f"DuckDuckGo search failed: {e}")
        return json.dumps({
            "keywords": [],
            "themes": [],
            "public_perception": f"Error: Could not search social media. {str(e)}",
            "sources": [],
            "overall_sentiment": "neutral",
        })

    if not all_results:
        return json.dumps({
            "keywords": [],
            "themes": [],
            "public_perception": f"No social media discussions found for {brand_name} at {location}.",
            "sources": [],
            "overall_sentiment": "neutral",
        })

    # Analyze sentiment from all collected text
    all_text = " ".join(
        f"{r['title']} {r['body']}" for r in all_results
    ).lower()

    # Extract keyword frequencies
    words = re.findall(r'\b[a-z]{3,}\b', all_text)
    word_freq = Counter(words)

    # Score positive vs negative
    pos_hits = {w for w in POSITIVE_KEYWORDS if w in all_text}
    neg_hits = {w for w in NEGATIVE_KEYWORDS if w in all_text}

    pos_score = len(pos_hits)
    neg_score = len(neg_hits)

    if pos_score > neg_score * 1.5:
        overall = "positive"
    elif neg_score > pos_score * 1.5:
        overall = "negative"
    elif pos_score > 0 and neg_score > 0:
        overall = "mixed"
    else:
        overall = "neutral"

    # Build sentiment keywords (top matches)
    sentiment_keywords = sorted(
        list(pos_hits | neg_hits),
        key=lambda w: word_freq.get(w, 0),
        reverse=True,
    )[:15]

    # Extract discussion themes
    themes = _extract_themes(all_results, pos_hits, neg_hits)

    # Build perception summary
    perception = _build_perception_summary(
        brand_name, location, overall, pos_hits, neg_hits, len(all_results),
    )

    # Deduplicate sources
    unique_sources = list(dict.fromkeys(sources))[:20]

    result = {
        "keywords": sentiment_keywords,
        "themes": themes,
        "public_perception": perception,
        "sources": unique_sources,
        "overall_sentiment": overall,
    }

    logger.info(f"Social analysis complete: sentiment={overall}, {len(unique_sources)} sources")
    return json.dumps(result)


def _extract_themes(
    results: list[dict],
    pos_hits: set[str],
    neg_hits: set[str],
) -> list[dict]:
    """Extract discussion themes from search results."""
    theme_candidates: dict[str, dict] = {}

    # Categorize results into themes based on content
    theme_patterns = {
        "Customer Service": ["service", "staff", "employee", "helpful", "rude", "attentive"],
        "Store Experience": ["store", "visit", "experience", "atmosphere", "ambiance"],
        "Product Quality": ["product", "quality", "material", "craft", "authentic"],
        "Pricing": ["price", "expensive", "overpriced", "value", "worth", "cost"],
        "Brand Image": ["luxury", "brand", "reputation", "prestige", "elegant"],
        "Store Environment": ["clean", "design", "interior", "display", "beautiful"],
    }

    for result in results:
        text = f"{result['title']} {result['body']}".lower()
        for theme_name, keywords in theme_patterns.items():
            if any(kw in text for kw in keywords):
                if theme_name not in theme_candidates:
                    theme_candidates[theme_name] = {"count": 0, "pos": 0, "neg": 0}
                theme_candidates[theme_name]["count"] += 1

                # Determine theme sentiment
                text_pos = sum(1 for w in pos_hits if w in text)
                text_neg = sum(1 for w in neg_hits if w in text)
                theme_candidates[theme_name]["pos"] += text_pos
                theme_candidates[theme_name]["neg"] += text_neg

    themes = []
    for name, data in sorted(
        theme_candidates.items(), key=lambda x: x[1]["count"], reverse=True
    ):
        if data["pos"] > data["neg"]:
            sentiment = "positive"
        elif data["neg"] > data["pos"]:
            sentiment = "negative"
        else:
            sentiment = "neutral"

        themes.append({
            "theme": name,
            "sentiment": sentiment,
            "mention_count": data["count"],
        })

    return themes[:8]


def _build_perception_summary(
    brand_name: str,
    location: str,
    overall: str,
    pos_hits: set[str],
    neg_hits: set[str],
    result_count: int,
) -> str:
    """Build a human-readable summary of public perception."""
    parts = [
        f"Based on {result_count} social media mentions of {brand_name} ({location}), "
        f"the overall public perception is {overall}."
    ]

    if pos_hits:
        parts.append(
            f"Positive aspects highlighted include: {', '.join(sorted(pos_hits)[:5])}."
        )

    if neg_hits:
        parts.append(
            f"Concerns raised include: {', '.join(sorted(neg_hits)[:5])}."
        )

    if not pos_hits and not neg_hits:
        parts.append("Limited sentiment indicators were found in the available discussions.")

    return " ".join(parts)
