"""
Retail Doctor - smolagents Orchestrator

Coordinates the three analysis tools (Vision, Social, Reviews) using
HuggingFace's smolagents framework with a ToolCallingAgent.

The LLM decides which tools to call based on user input and synthesizes
the final diagnostic report from all tool outputs.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from loguru import logger
from smolagents import CodeAgent, InferenceClientModel, ToolCallingAgent

from agents.tools.review_tool import analyze_customer_reviews
from agents.tools.social_tool import analyze_social_sentiment
from agents.tools.vision_tool import analyze_store_visuals


# System instructions for the orchestrator agent
ORCHESTRATOR_INSTRUCTIONS = """You are the Retail Doctor, an expert retail store diagnostic agent.

Your job is to perform a comprehensive diagnostic audit of a retail store by coordinating three analysis tools:

1. **analyze_store_visuals**: Analyze store photos for visual merchandising quality (lighting, layout, cleanliness, brand consistency).
2. **analyze_social_sentiment**: Search and analyze social media discussions about the brand at the given location.
3. **analyze_customer_reviews**: Search and analyze customer reviews for the specific store.

## Workflow

When given a store to diagnose, you MUST:
1. Call `analyze_store_visuals` with the provided photo paths, brand name, and store address.
2. Call `analyze_social_sentiment` with the brand name and location.
3. Call `analyze_customer_reviews` with the brand name and store address.
4. After collecting all three results, synthesize a final diagnostic report.

## Final Report Format

Your final answer MUST be a valid JSON object with this exact structure:
{
    "overall_score": <weighted average of all scores, integer 0-100>,
    "brand_name": "<brand>",
    "store_address": "<address>",
    "visual_analysis": <parsed result from vision tool>,
    "social_sentiment": <parsed result from social tool>,
    "customer_reviews": <parsed result from review tool>,
    "recommendations": [
        {
            "priority": "<low|medium|high|critical>",
            "category": "<category>",
            "description": "<specific actionable recommendation>",
            "expected_impact": "<expected improvement>"
        }
    ],
    "processing_log": ["<list of tools called and their status>"]
}

## Scoring Rules

- Overall score = 50% visual_analysis.score + 20% social_sentiment_score + 30% customer_reviews.service_score
- For social sentiment score: positive=85, mixed=60, neutral=50, negative=25
- Generate 3-8 specific, actionable recommendations based on all findings

## Critical Rules

- ALWAYS call all three tools - do not skip any.
- ALWAYS return valid JSON as your final answer.
- Each tool returns a JSON string - parse it before including in the report.
- If a tool fails, include an error note in processing_log but still produce the report.
"""


class RetailDoctorOrchestrator:
    """
    Manages the smolagents-based orchestrator for Retail Doctor diagnostics.

    Uses ToolCallingAgent to coordinate vision, social, and review analysis tools
    via LLM-driven function calling.
    """

    def __init__(
        self,
        model_id: str | None = None,
        hf_token: str | None = None,
        max_steps: int = 10,
    ):
        """
        Initialize the orchestrator.

        Args:
            model_id: HuggingFace model ID for the orchestrator LLM.
            hf_token: HuggingFace API token.
            max_steps: Maximum agent steps before stopping.
        """
        self.model_id = model_id or os.getenv(
            "ORCHESTRATOR_MODEL", "Qwen/Qwen2.5-72B-Instruct"
        )
        self.hf_token = hf_token or os.getenv("HF_TOKEN", "")
        self.max_steps = max_steps
        self._agent: ToolCallingAgent | None = None
        self._processing_log: list[str] = []

        logger.info(f"Orchestrator initialized with model: {self.model_id}")

    def _build_agent(self) -> ToolCallingAgent:
        """Build and return the smolagents ToolCallingAgent."""
        logger.info("Building smolagents ToolCallingAgent...")

        model = InferenceClientModel(
            model_id=self.model_id,
            token=self.hf_token if self.hf_token else None,
        )

        tools = [
            analyze_store_visuals,
            analyze_social_sentiment,
            analyze_customer_reviews,
        ]

        agent = ToolCallingAgent(
            tools=tools,
            model=model,
            instructions=ORCHESTRATOR_INSTRUCTIONS,
            max_steps=self.max_steps,
        )

        logger.info(
            f"Agent built with {len(tools)} tools: "
            f"{[t.name for t in tools]}"
        )
        return agent

    @property
    def agent(self) -> ToolCallingAgent:
        """Lazy-initialize and return the agent."""
        if self._agent is None:
            self._agent = self._build_agent()
        return self._agent

    def run_diagnostic(
        self,
        photo_paths: list[str],
        brand_name: str,
        store_address: str,
    ) -> dict[str, Any]:
        """
        Run a full store diagnostic using the smolagents orchestrator.

        Args:
            photo_paths: List of file paths to store photos.
            brand_name: The retail brand name.
            store_address: The full store address.

        Returns:
            The parsed diagnostic report as a dictionary.
        """
        self._processing_log = []
        start_time = time.time()

        self._log(f"Starting diagnostic for {brand_name} at {store_address}")
        self._log(f"Photos provided: {len(photo_paths)}")
        self._log(f"Orchestrator model: {self.model_id}")

        # Build the task prompt
        photo_list = json.dumps(photo_paths)
        task = (
            f"Perform a complete retail store diagnostic for:\n"
            f"- Brand: {brand_name}\n"
            f"- Address: {store_address}\n"
            f"- Store photos: {photo_list}\n\n"
            f"Call all three analysis tools and synthesize the results into "
            f"a final diagnostic report as specified in your instructions."
        )

        try:
            self._log("Invoking smolagents orchestrator...")
            result = self.agent.run(task)
            self._log("Agent completed successfully")

            # Parse the agent's output
            report = self._parse_agent_output(result, brand_name, store_address)

            elapsed = round(time.time() - start_time, 1)
            self._log(f"Diagnostic complete in {elapsed}s")
            report["processing_log"] = self._processing_log

            return report

        except Exception as e:
            logger.error(f"Orchestrator error: {e}")
            self._log(f"ERROR: {str(e)}")

            elapsed = round(time.time() - start_time, 1)
            self._log(f"Diagnostic failed after {elapsed}s")

            return {
                "overall_score": 0,
                "brand_name": brand_name,
                "store_address": store_address,
                "visual_analysis": None,
                "social_sentiment": None,
                "customer_reviews": None,
                "recommendations": [],
                "processing_log": self._processing_log,
                "error": str(e),
            }

    def run_diagnostic_direct(
        self,
        photo_paths: list[str],
        brand_name: str,
        store_address: str,
        progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        """
        Run diagnostic by calling tools directly (bypass LLM orchestration).

        Useful as a fallback or for testing when LLM API is unavailable.
        Calls each tool sequentially and synthesizes the result.

        Args:
            photo_paths: List of file paths to store photos.
            brand_name: The retail brand name.
            store_address: The full store address.
            progress_callback: Optional callable(message: str) for progress updates.

        Returns:
            The diagnostic report as a dictionary.
        """
        from core.diagnosis import synthesize_report

        self._processing_log = []
        start_time = time.time()

        def _notify(msg: str):
            self._log(msg)
            if progress_callback:
                progress_callback(msg)

        _notify(f"Starting direct diagnostic for {brand_name}")

        # Tool 1: Vision Analysis
        _notify("Calling Vision Analyzer...")
        try:
            vision_raw = analyze_store_visuals(
                photo_paths=photo_paths,
                brand_name=brand_name,
                store_address=store_address,
            )
            vision_data = json.loads(vision_raw)
            _notify(f"Vision analysis complete: score={vision_data.get('score', 'N/A')}")
        except Exception as e:
            logger.error(f"Vision tool failed: {e}")
            vision_data = None
            _notify(f"Vision analysis failed: {e}")

        # Tool 2: Social Sentiment
        _notify("Calling Social Sentiment Analyzer...")
        try:
            social_raw = analyze_social_sentiment(
                brand_name=brand_name,
                location=store_address,
            )
            social_data = json.loads(social_raw)
            _notify(f"Social analysis complete: sentiment={social_data.get('overall_sentiment', 'N/A')}")
        except Exception as e:
            logger.error(f"Social tool failed: {e}")
            social_data = None
            _notify(f"Social analysis failed: {e}")

        # Tool 3: Customer Reviews
        _notify("Calling Review Analyzer...")
        try:
            review_raw = analyze_customer_reviews(
                brand_name=brand_name,
                store_address=store_address,
            )
            review_data = json.loads(review_raw)
            _notify(f"Review analysis complete: score={review_data.get('service_score', 'N/A')}")
        except Exception as e:
            logger.error(f"Review tool failed: {e}")
            review_data = None
            _notify(f"Review analysis failed: {e}")

        # Synthesize
        _notify("Synthesizing diagnostic report...")
        report = synthesize_report(
            brand_name=brand_name,
            store_address=store_address,
            vision_data=vision_data,
            social_data=social_data,
            review_data=review_data,
        )

        elapsed = round(time.time() - start_time, 1)
        _notify(f"Diagnostic complete in {elapsed}s")
        report["processing_log"] = self._processing_log

        return report

    def _parse_agent_output(
        self,
        raw_output: Any,
        brand_name: str,
        store_address: str,
    ) -> dict[str, Any]:
        """Parse the agent's raw output into a structured report dict."""
        # The agent should return a JSON string
        if isinstance(raw_output, str):
            try:
                # Clean markdown fences if present
                text = raw_output.strip()
                if text.startswith("```"):
                    text = text.split("\n", 1)[1] if "\n" in text else text[3:]
                if text.endswith("```"):
                    text = text[:-3].strip()
                if text.startswith("json"):
                    text = text[4:].strip()

                report = json.loads(text)
                if isinstance(report, dict):
                    report.setdefault("brand_name", brand_name)
                    report.setdefault("store_address", store_address)
                    return report
            except json.JSONDecodeError:
                logger.warning("Agent output is not valid JSON, wrapping it")

        # Fallback: wrap the raw output
        return {
            "overall_score": 0,
            "brand_name": brand_name,
            "store_address": store_address,
            "visual_analysis": None,
            "social_sentiment": None,
            "customer_reviews": None,
            "recommendations": [],
            "raw_agent_output": str(raw_output),
        }

    def _log(self, message: str) -> None:
        """Add a message to the processing log."""
        timestamp = time.strftime("%H:%M:%S")
        entry = f"[{timestamp}] {message}"
        self._processing_log.append(entry)
        logger.info(message)

    def get_processing_log(self) -> list[str]:
        """Return the current processing log."""
        return list(self._processing_log)
