"""
Retail Doctor - Application Entry Point

Launches the Streamlit UI or runs a CLI diagnostic.

Usage:
    # Launch Streamlit UI
    streamlit run app/streamlit_app.py

    # Or use this entry point:
    python run.py [--cli --brand "Dior" --address "30 Avenue Montaigne, Paris" --photos photo1.jpg photo2.jpg]
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import GEMINI_API_KEY, HF_TOKEN


def run_streamlit():
    """Launch the Streamlit app."""
    import subprocess
    app_path = PROJECT_ROOT / "app" / "streamlit_app.py"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app_path)],
        cwd=str(PROJECT_ROOT),
    )


def run_cli(args):
    """Run a diagnostic from the command line."""
    from agents.orchestrator import RetailDoctorOrchestrator

    orchestrator = RetailDoctorOrchestrator()

    print(f"\n{'='*60}")
    print(f"  Retail Doctor - Store Diagnostic")
    print(f"{'='*60}")
    print(f"  Brand:   {args.brand}")
    print(f"  Address: {args.address}")
    print(f"  Photos:  {len(args.photos)} file(s)")
    print(f"  Mode:    {'smolagents' if args.agent else 'direct'}")
    print(f"{'='*60}\n")

    def progress(msg):
        print(f"  >> {msg}")

    if args.agent:
        report = orchestrator.run_diagnostic(
            photo_paths=args.photos,
            brand_name=args.brand,
            store_address=args.address,
        )
    else:
        report = orchestrator.run_diagnostic_direct(
            photo_paths=args.photos,
            brand_name=args.brand,
            store_address=args.address,
            progress_callback=progress,
        )

    print(f"\n{'='*60}")
    print(f"  DIAGNOSTIC REPORT")
    print(f"{'='*60}")
    print(json.dumps(report, indent=2, default=str))

    # Save to file
    output_path = PROJECT_ROOT / "logs" / f"report_{args.brand.lower().replace(' ', '_')}.json"
    output_path.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nReport saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Retail Doctor - AI Store Diagnostics")
    parser.add_argument("--cli", action="store_true", help="Run in CLI mode instead of Streamlit")
    parser.add_argument("--brand", type=str, help="Brand name (CLI mode)")
    parser.add_argument("--address", type=str, help="Store address (CLI mode)")
    parser.add_argument("--photos", nargs="+", help="Photo file paths (CLI mode)")
    parser.add_argument("--agent", action="store_true", help="Use smolagents orchestrator instead of direct calls")

    args = parser.parse_args()

    if args.cli:
        if not all([args.brand, args.address, args.photos]):
            parser.error("CLI mode requires --brand, --address, and --photos")
        run_cli(args)
    else:
        run_streamlit()


if __name__ == "__main__":
    main()
