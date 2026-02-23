"""
Retail Doctor - Review Analyzer Tool

Scrapes and analyzes customer reviews for a specific store using
Google Maps/Places data accessed via web scraping through DuckDuckGo
and direct review page parsing.

Uses the smolagents @tool decorator for integration with the orchestrator.
"""

from __future__ import annotations

import json
import re
from collections import Counter

from loguru import logger
from smolagents import tool


@tool
def analyze_customer_reviews(
    brand_name: str,
    store_address: str,
) -> str:
    """Scrape and analyze customer reviews for a specific retail store location.

    Searches for Google Maps reviews and other review platforms using DuckDuckGo,
    then analyzes sentiment, extracts key quotes, and calculates service quality metrics.

    Args:
        brand_name: The retail brand name (e.g., "Dior", "Gucci").
        store_address: The full store address to find reviews for (e.g., "30 Avenue Montaigne, 75008 Paris").

    Returns:
        A JSON string containing service_score, sentiment, key_quotes, reviews, total_reviews_analyzed, average_rating, and evidence.
    """
    from duckduckgo_search import DDGS

    logger.info(f"Review tool called: brand={brand_name}, address={store_address}")

    # Search for reviews from multiple sources
    queries = [
        f"{brand_name} {store_address} Google reviews",
        f"{brand_name} {store_address} customer reviews",
        f"\"{brand_name}\" \"{store_address}\" review rating",
        f"{brand_name} store review {_extract_city(store_address)}",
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
                logger.warning(f"Search failed for: {query} -> {e}")
                continue

    except Exception as e:
        logger.error(f"DuckDuckGo search failed: {e}")
        return json.dumps({
            "service_score": 0,
            "sentiment": "neutral",
            "key_quotes": [],
            "reviews": [],
            "total_reviews_analyzed": 0,
            "average_rating": None,
            "evidence": [],
        })

    if not all_results:
        return json.dumps({
            "service_score": 50,
            "sentiment": "neutral",
            "key_quotes": [],
            "reviews": [],
            "total_reviews_analyzed": 0,
            "average_rating": None,
            "evidence": [],
        })

    # Extract and analyze review content
    reviews = _extract_reviews(all_results)
    key_quotes = _extract_key_quotes(all_results)
    ratings = _extract_ratings(all_results)
    sentiment = _classify_overall_sentiment(all_results)
    service_score = _compute_service_score(all_results, ratings)

    avg_rating = round(sum(ratings) / len(ratings), 1) if ratings else None

    unique_sources = list(dict.fromkeys(sources))[:15]

    result = {
        "service_score": service_score,
        "sentiment": sentiment,
        "key_quotes": key_quotes[:10],
        "reviews": reviews[:20],
        "total_reviews_analyzed": len(all_results),
        "average_rating": avg_rating,
        "evidence": unique_sources,
    }

    logger.info(
        f"Review analysis complete: score={service_score}, sentiment={sentiment}, "
        f"{len(reviews)} reviews, avg_rating={avg_rating}"
    )
    return json.dumps(result)


def _extract_city(address: str) -> str:
    """Extract a likely city name from an address string."""
    parts = [p.strip() for p in address.split(",")]
    # Usually the city is the last or second-to-last part
    for part in reversed(parts):
        cleaned = re.sub(r'\d{4,}', '', part).strip()
        if cleaned and len(cleaned) > 2:
            return cleaned
    return parts[-1] if parts else ""


def _extract_reviews(results: list[dict]) -> list[dict]:
    """Extract individual review-like entries from search results."""
    reviews = []
    for r in results:
        body = r.get("body", "").strip()
        if not body or len(body) < 20:
            continue

        # Try to extract a rating from the text
        rating = _find_rating_in_text(f"{r.get('title', '')} {body}")
        sentiment = _classify_text_sentiment(body)

        reviews.append({
            "text": body[:500],
            "rating": rating,
            "date": None,
            "sentiment": sentiment,
        })

    return reviews


def _extract_key_quotes(results: list[dict]) -> list[str]:
    """Extract the most representative review quotes."""
    quotes = []
    seen = set()

    for r in results:
        body = r.get("body", "").strip()
        if not body or len(body) < 30:
            continue

        # Take meaningful sentences
        sentences = re.split(r'[.!?]+', body)
        for sentence in sentences:
            sentence = sentence.strip()
            if (
                len(sentence) > 30
                and len(sentence) < 300
                and sentence.lower() not in seen
            ):
                seen.add(sentence.lower())
                quotes.append(sentence)

    # Sort by length (prefer medium-length, descriptive quotes)
    quotes.sort(key=lambda q: abs(len(q) - 100))
    return quotes[:10]


def _extract_ratings(results: list[dict]) -> list[float]:
    """Extract numeric ratings from search result text."""
    ratings = []
    for r in results:
        text = f"{r.get('title', '')} {r.get('body', '')}"
        rating = _find_rating_in_text(text)
        if rating is not None:
            ratings.append(rating)
    return ratings


def _find_rating_in_text(text: str) -> float | None:
    """Find a star rating in text like '4.5/5' or '4.5 stars'."""
    patterns = [
        r'(\d+\.?\d*)\s*/\s*5',       # 4.5/5
        r'(\d+\.?\d*)\s*(?:star|étoile)',  # 4.5 stars / étoiles
        r'rating[:\s]+(\d+\.?\d*)',    # rating: 4.5
        r'(\d+\.?\d*)\s*out of\s*5',   # 4.5 out of 5
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                val = float(match.group(1))
                if 1.0 <= val <= 5.0:
                    return val
            except ValueError:
                continue
    return None


def _classify_text_sentiment(text: str) -> str:
    """Simple keyword-based sentiment classification for a single text."""
    text_lower = text.lower()
    pos_words = {
        "great", "excellent", "amazing", "love", "wonderful", "fantastic",
        "beautiful", "perfect", "best", "friendly", "helpful", "recommend",
        "impressive", "outstanding", "superb", "pleasant",
    }
    neg_words = {
        "bad", "terrible", "awful", "worst", "rude", "disappointed",
        "horrible", "poor", "slow", "dirty", "overpriced", "unfriendly",
        "avoid", "waste", "disappointing", "mediocre",
    }

    pos_count = sum(1 for w in pos_words if w in text_lower)
    neg_count = sum(1 for w in neg_words if w in text_lower)

    if pos_count > neg_count:
        return "positive"
    elif neg_count > pos_count:
        return "negative"
    return "neutral"


def _classify_overall_sentiment(results: list[dict]) -> str:
    """Classify the overall sentiment across all results."""
    sentiments = Counter()
    for r in results:
        text = f"{r.get('title', '')} {r.get('body', '')}"
        s = _classify_text_sentiment(text)
        sentiments[s] += 1

    if not sentiments:
        return "neutral"

    # Determine overall
    total = sum(sentiments.values())
    pos_ratio = sentiments.get("positive", 0) / total
    neg_ratio = sentiments.get("negative", 0) / total

    if pos_ratio > 0.5:
        return "positive"
    elif neg_ratio > 0.5:
        return "negative"
    elif pos_ratio > 0.2 and neg_ratio > 0.2:
        return "mixed"
    return "neutral"


def _compute_service_score(results: list[dict], ratings: list[float]) -> int:
    """Compute a service quality score from 0-100."""
    scores = []

    # Factor 1: Average rating (if available), scaled to 0-100
    if ratings:
        avg = sum(ratings) / len(ratings)
        scores.append(avg / 5.0 * 100)

    # Factor 2: Sentiment ratio
    sentiments = Counter()
    for r in results:
        text = f"{r.get('title', '')} {r.get('body', '')}"
        s = _classify_text_sentiment(text)
        sentiments[s] += 1

    total = sum(sentiments.values())
    if total > 0:
        pos = sentiments.get("positive", 0)
        neg = sentiments.get("negative", 0)
        sentiment_score = ((pos - neg) / total + 1) / 2 * 100
        scores.append(sentiment_score)

    if not scores:
        return 50  # Default neutral score

    return max(0, min(100, round(sum(scores) / len(scores))))
