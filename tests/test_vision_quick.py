"""
Quick test for the vision tool.

Downloads sample store images from URLs to temp files, then runs
analyze_store_visuals and prints the result.

Run from project root: python tests/test_vision_quick.py
Requires GEMINI_API_KEY in .env for real API calls.
"""

import json
import os
import sys
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load .env
from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

# Windows-friendly stdout (avoid UnicodeEncodeError on emoji)
def out(msg: str) -> None:
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()

# Sample store image URLs (Unsplash)
TEST_IMAGE_URLS = [
    "https://images.unsplash.com/photo-1441986300917-64674bd600d8",  # retail store
    "https://images.unsplash.com/photo-1567401893414-76b7b1e5a7a5",  # store interior
]


def download_image(url: str, save_path: Path) -> bool:
    """Download image from URL to local path. Returns True on success."""
    try:
        import urllib.request
        urllib.request.urlretrieve(url, save_path)
        return save_path.exists() and save_path.stat().st_size > 0
    except Exception as e:
        sys.stderr.write(f"Download failed for {url}: {e}\n")
        return False


def main():
    if not os.getenv("GEMINI_API_KEY"):
        out("ERROR: GEMINI_API_KEY not set. Add it to .env (see ENV_SETUP.md).")
        sys.exit(1)

    from agents.tools.vision_tool import analyze_store_visuals

    out("Downloading test images...")
    temp_dir = PROJECT_ROOT / "uploads" / "test"
    temp_dir.mkdir(parents=True, exist_ok=True)

    test_photos = []
    for i, url in enumerate(TEST_IMAGE_URLS):
        path = temp_dir / f"test_vision_{i + 1}.jpg"
        if not download_image(url, path):
            out("Skipping failed download.")
            continue
        test_photos.append(str(path))

    if not test_photos:
        out("ERROR: No images could be downloaded. Check network or use local image paths.")
        sys.exit(1)

    out(f"Using {len(test_photos)} image(s): {test_photos}")
    out("Calling vision tool (Gemini API)...")

    result_str = analyze_store_visuals(
        photo_paths=test_photos,
        brand_name="Sephora",
        store_address="Champs-Elysees, Paris",
    )

    result = json.loads(result_str)

    out("")
    out("[OK] Vision Tool Result:")
    out(f"Score: {result.get('score')}")
    summary = result.get("summary", "")
    out(f"Summary: {summary[:250]}{'...' if len(summary) > 250 else ''}")
    findings = result.get("findings", [])
    out(f"Findings (first 2): {findings[:2]}")
    out(f"Evidence: {result.get('evidence')}")


if __name__ == "__main__":
    main()
