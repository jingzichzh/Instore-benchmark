"""
Retail Doctor - Configuration Settings

Centralizes all environment variables and project-wide constants.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env file from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# --- API Keys ---
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
HF_TOKEN: str = os.getenv("HF_TOKEN", "")

# --- Model Configuration ---
GEMINI_VISION_MODEL: str = "gemini-2.5-flash"
ORCHESTRATOR_MODEL: str = os.getenv("ORCHESTRATOR_MODEL", "Qwen/Qwen2.5-72B-Instruct")

# --- Logging ---
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
LOG_DIR: Path = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

# --- Paths ---
UPLOAD_DIR: Path = PROJECT_ROOT / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

# --- Tool Defaults ---
MAX_PHOTOS: int = 5
MAX_SEARCH_RESULTS: int = 20
MAX_REVIEWS: int = 50
SOCIAL_SEARCH_PLATFORMS: list[str] = ["reddit", "twitter", "trustpilot"]
