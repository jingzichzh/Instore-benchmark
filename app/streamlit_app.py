"""
Retail Doctor - Streamlit UI

A modern 3-tab interface for the Retail Doctor diagnostic system.
- Tab 1: Input (photo upload, brand name, store address)
- Tab 2: Diagnostic Report (scores, findings, evidence)
- Tab 3: Processing Log (tool calls and status)
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import streamlit as st

# Ensure project root is on the Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import GEMINI_API_KEY, HF_TOKEN, UPLOAD_DIR
from agents.orchestrator import RetailDoctorOrchestrator


# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Retail Doctor",
    page_icon="🏪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #6c757d;
        margin-bottom: 2rem;
    }
    .score-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 16px;
        padding: 1.5rem;
        color: white;
        text-align: center;
        margin-bottom: 1rem;
    }
    .score-number {
        font-size: 3rem;
        font-weight: 800;
        line-height: 1;
    }
    .score-label {
        font-size: 0.9rem;
        opacity: 0.9;
        margin-top: 0.3rem;
    }
    .finding-card {
        background: #f8f9fa;
        border-left: 4px solid #667eea;
        border-radius: 0 8px 8px 0;
        padding: 1rem;
        margin-bottom: 0.8rem;
    }
    .finding-high {
        border-left-color: #dc3545;
    }
    .finding-medium {
        border-left-color: #ffc107;
    }
    .finding-low {
        border-left-color: #28a745;
    }
    .log-entry {
        font-family: 'Courier New', monospace;
        font-size: 0.85rem;
        padding: 0.3rem 0;
        color: #495057;
    }
    .recommendation-card {
        background: #ffffff;
        border: 1px solid #e9ecef;
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 0.8rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    .priority-critical { color: #dc3545; font-weight: 700; }
    .priority-high { color: #e67e22; font-weight: 700; }
    .priority-medium { color: #f1c40f; font-weight: 600; }
    .priority-low { color: #27ae60; font-weight: 600; }
    .sentiment-positive { color: #28a745; }
    .sentiment-negative { color: #dc3545; }
    .sentiment-mixed { color: #ffc107; }
    .sentiment-neutral { color: #6c757d; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------

if "report" not in st.session_state:
    st.session_state.report = None
if "processing_log" not in st.session_state:
    st.session_state.processing_log = []
if "is_running" not in st.session_state:
    st.session_state.is_running = False


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### Configuration")

    mode = st.radio(
        "Orchestration Mode",
        ["Direct (No LLM)", "smolagents (LLM Orchestrated)"],
        index=0,
        help="Direct mode calls tools sequentially without LLM orchestration. "
             "smolagents mode uses an LLM to decide tool calling order.",
    )

    st.divider()

    st.markdown("### API Status")
    gemini_ok = bool(GEMINI_API_KEY)
    hf_ok = bool(HF_TOKEN)

    st.markdown(f"{'✅' if gemini_ok else '❌'} Gemini API Key")
    st.markdown(f"{'✅' if hf_ok else '❌'} HuggingFace Token")

    if mode == "smolagents (LLM Orchestrated)" and not hf_ok:
        st.warning("HF_TOKEN required for smolagents mode. Switch to Direct mode or set the token.")

    st.divider()
    st.markdown("### About")
    st.markdown(
        "**Retail Doctor** performs AI-powered store diagnostics by analyzing "
        "photos, social media, and customer reviews."
    )


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown('<p class="main-header">Retail Doctor</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">AI-Powered Retail Store Diagnostic System</p>',
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_input, tab_report, tab_log = st.tabs([
    "📋 Store Input",
    "📊 Diagnostic Report",
    "📜 Processing Log",
])


# ---------------------------------------------------------------------------
# Tab 1: Input
# ---------------------------------------------------------------------------

with tab_input:
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### Store Information")

        brand_name = st.text_input(
            "Brand Name",
            placeholder="e.g., Dior, Zara, Apple",
            help="The retail brand operating this store.",
        )

        store_address = st.text_input(
            "Store Address",
            placeholder="e.g., 30 Avenue Montaigne, 75008 Paris",
            help="The full physical address of the store.",
        )

    with col2:
        st.markdown("#### Store Photos")

        uploaded_files = st.file_uploader(
            "Upload 3-5 store photos",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            help="Upload photos of the store interior, exterior, displays, etc.",
        )

        if uploaded_files:
            st.markdown(f"**{len(uploaded_files)} photo(s) uploaded**")
            # Show thumbnails
            cols = st.columns(min(len(uploaded_files), 5))
            for idx, (col, file) in enumerate(zip(cols, uploaded_files[:5])):
                with col:
                    st.image(file, caption=f"Photo {idx + 1}", use_container_width=True)

    st.divider()

    # Validation
    can_run = bool(brand_name and store_address and uploaded_files)

    if not can_run:
        st.info("Please fill in the brand name, store address, and upload at least one photo to begin.")

    col_btn1, col_btn2, _ = st.columns([1, 1, 3])

    with col_btn1:
        run_button = st.button(
            "Run Diagnostic",
            type="primary",
            disabled=not can_run or st.session_state.is_running,
            use_container_width=True,
        )

    with col_btn2:
        if st.button("Clear Results", use_container_width=True):
            st.session_state.report = None
            st.session_state.processing_log = []
            st.rerun()

    # ---------------------------------------------------------------------------
    # Run Diagnostic
    # ---------------------------------------------------------------------------

    if run_button and can_run:
        st.session_state.is_running = True
        st.session_state.processing_log = []

        # Save uploaded photos to temp directory
        photo_paths = []
        for idx, uploaded_file in enumerate(uploaded_files[:5]):
            save_path = UPLOAD_DIR / f"photo_{idx + 1}{Path(uploaded_file.name).suffix}"
            save_path.write_bytes(uploaded_file.getvalue())
            photo_paths.append(str(save_path))

        progress_bar = st.progress(0, text="Initializing diagnostic...")
        log_container = st.empty()
        logs: list[str] = []

        def progress_callback(msg: str):
            logs.append(msg)
            st.session_state.processing_log = list(logs)
            # Update progress estimate
            step_count = len(logs)
            progress = min(0.95, step_count / 10)
            progress_bar.progress(progress, text=msg)

        try:
            orchestrator = RetailDoctorOrchestrator()

            if mode == "smolagents (LLM Orchestrated)":
                progress_callback("Using smolagents orchestrator...")
                report = orchestrator.run_diagnostic(
                    photo_paths=photo_paths,
                    brand_name=brand_name,
                    store_address=store_address,
                )
                st.session_state.processing_log = orchestrator.get_processing_log()
            else:
                report = orchestrator.run_diagnostic_direct(
                    photo_paths=photo_paths,
                    brand_name=brand_name,
                    store_address=store_address,
                    progress_callback=progress_callback,
                )

            st.session_state.report = report
            progress_bar.progress(1.0, text="Diagnostic complete!")

        except Exception as e:
            st.error(f"Diagnostic failed: {str(e)}")
            progress_callback(f"ERROR: {str(e)}")

        finally:
            st.session_state.is_running = False
            st.rerun()


# ---------------------------------------------------------------------------
# Tab 2: Diagnostic Report
# ---------------------------------------------------------------------------

with tab_report:
    report = st.session_state.report

    if report is None:
        st.info("No diagnostic report available. Run a diagnostic from the Input tab.")
    else:
        # Overall Score
        st.markdown("---")
        col_score, col_brand, col_addr = st.columns([1, 1, 1])

        with col_score:
            score = report.get("overall_score", 0)
            score_color = (
                "#28a745" if score >= 80
                else "#ffc107" if score >= 60
                else "#dc3545"
            )
            st.markdown(
                f'<div class="score-card" style="background: linear-gradient(135deg, {score_color}88, {score_color}cc)">'
                f'<div class="score-number">{score}</div>'
                f'<div class="score-label">Overall Score</div></div>',
                unsafe_allow_html=True,
            )

        with col_brand:
            st.metric("Brand", report.get("brand_name", "N/A"))

        with col_addr:
            st.metric("Location", report.get("store_address", "N/A"))

        st.markdown("---")

        # Sub-sections
        sub_col1, sub_col2, sub_col3 = st.columns(3)

        # Visual Analysis
        with sub_col1:
            st.markdown("#### Visual Analysis")
            va = report.get("visual_analysis")
            if va:
                va_score = va.get("score", 0) if isinstance(va, dict) else getattr(va, "score", 0)
                st.metric("Visual Score", va_score)

                summary = va.get("summary", "") if isinstance(va, dict) else getattr(va, "summary", "")
                if summary:
                    st.markdown(f"*{summary[:300]}*")

                findings = va.get("findings", []) if isinstance(va, dict) else getattr(va, "findings", [])
                if findings:
                    st.markdown("**Findings:**")
                    for f in findings:
                        if isinstance(f, dict):
                            sev = f.get("severity", "low")
                            cat = f.get("category", "other")
                            desc = f.get("description", "")
                        else:
                            sev = getattr(f, "severity", "low")
                            cat = getattr(f, "category", "other")
                            desc = getattr(f, "description", "")

                        icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(sev, "⚪")
                        st.markdown(f"{icon} **{cat}**: {desc}")
            else:
                st.warning("Visual analysis not available.")

        # Social Sentiment
        with sub_col2:
            st.markdown("#### Social Sentiment")
            ss = report.get("social_sentiment")
            if ss:
                sentiment = (
                    ss.get("overall_sentiment", "neutral")
                    if isinstance(ss, dict)
                    else getattr(ss, "overall_sentiment", "neutral")
                )
                if hasattr(sentiment, "value"):
                    sentiment = sentiment.value

                sentiment_icon = {
                    "positive": "😊",
                    "negative": "😟",
                    "mixed": "😐",
                    "neutral": "😶",
                }.get(sentiment, "❓")
                st.metric("Sentiment", f"{sentiment_icon} {sentiment.title()}")

                keywords = (
                    ss.get("keywords", []) if isinstance(ss, dict)
                    else getattr(ss, "keywords", [])
                )
                if keywords:
                    st.markdown("**Keywords:** " + ", ".join(keywords[:10]))

                perception = (
                    ss.get("public_perception", "")
                    if isinstance(ss, dict)
                    else getattr(ss, "public_perception", "")
                )
                if perception:
                    st.markdown(f"*{perception[:300]}*")

                themes = (
                    ss.get("themes", []) if isinstance(ss, dict)
                    else getattr(ss, "themes", [])
                )
                if themes:
                    st.markdown("**Discussion Themes:**")
                    for t in themes[:5]:
                        if isinstance(t, dict):
                            name = t.get("theme", "")
                            t_sent = t.get("sentiment", "neutral")
                            count = t.get("mention_count", 0)
                        else:
                            name = getattr(t, "theme", "")
                            t_sent = getattr(t, "sentiment", "neutral")
                            count = getattr(t, "mention_count", 0)
                        if hasattr(t_sent, "value"):
                            t_sent = t_sent.value
                        st.markdown(f"- **{name}** ({t_sent}, {count} mentions)")
            else:
                st.warning("Social sentiment analysis not available.")

        # Customer Reviews
        with sub_col3:
            st.markdown("#### Customer Reviews")
            cr = report.get("customer_reviews")
            if cr:
                svc_score = (
                    cr.get("service_score", 0) if isinstance(cr, dict)
                    else getattr(cr, "service_score", 0)
                )
                st.metric("Service Score", svc_score)

                avg_rating = (
                    cr.get("average_rating") if isinstance(cr, dict)
                    else getattr(cr, "average_rating", None)
                )
                if avg_rating:
                    st.metric("Average Rating", f"{avg_rating}/5.0")

                cr_sentiment = (
                    cr.get("sentiment", "neutral") if isinstance(cr, dict)
                    else getattr(cr, "sentiment", "neutral")
                )
                if hasattr(cr_sentiment, "value"):
                    cr_sentiment = cr_sentiment.value
                st.markdown(f"**Overall Sentiment:** {cr_sentiment.title()}")

                quotes = (
                    cr.get("key_quotes", []) if isinstance(cr, dict)
                    else getattr(cr, "key_quotes", [])
                )
                if quotes:
                    st.markdown("**Key Quotes:**")
                    for q in quotes[:5]:
                        st.markdown(f'> "{q}"')
            else:
                st.warning("Customer review analysis not available.")

        # Recommendations
        st.markdown("---")
        st.markdown("### Recommendations")

        recs = report.get("recommendations", [])
        if recs:
            for rec in recs:
                if isinstance(rec, dict):
                    priority = rec.get("priority", "medium")
                    category = rec.get("category", "")
                    desc = rec.get("description", "")
                    impact = rec.get("expected_impact", "")
                else:
                    priority = getattr(rec, "priority", "medium")
                    category = getattr(rec, "category", "")
                    desc = getattr(rec, "description", "")
                    impact = getattr(rec, "expected_impact", "")

                prio_icon = {
                    "critical": "🚨", "high": "🔴", "medium": "🟡", "low": "🟢"
                }.get(priority, "⚪")

                st.markdown(
                    f'<div class="recommendation-card">'
                    f'<span class="priority-{priority}">{prio_icon} {priority.upper()}</span> '
                    f"| <strong>{category}</strong><br/>"
                    f"{desc}"
                    f"{'<br/><em>' + impact + '</em>' if impact else ''}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.info("No recommendations generated yet.")

        # Raw JSON export
        st.markdown("---")
        with st.expander("View Raw JSON Report"):
            st.json(report)

        st.download_button(
            label="Download Report (JSON)",
            data=json.dumps(report, indent=2, default=str),
            file_name=f"retail_doctor_report_{report.get('brand_name', 'unknown')}.json",
            mime="application/json",
        )


# ---------------------------------------------------------------------------
# Tab 3: Processing Log
# ---------------------------------------------------------------------------

with tab_log:
    st.markdown("#### Processing Log")
    st.markdown("Shows which tools were called and their execution status.")

    log = st.session_state.processing_log
    if report and "processing_log" in report:
        log = report["processing_log"]

    if log:
        for entry in log:
            if "ERROR" in entry.upper():
                st.markdown(f'<div class="log-entry" style="color: #dc3545;">❌ {entry}</div>', unsafe_allow_html=True)
            elif "complete" in entry.lower() or "success" in entry.lower():
                st.markdown(f'<div class="log-entry" style="color: #28a745;">✅ {entry}</div>', unsafe_allow_html=True)
            elif "calling" in entry.lower() or "invoking" in entry.lower():
                st.markdown(f'<div class="log-entry" style="color: #007bff;">🔄 {entry}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="log-entry">📝 {entry}</div>', unsafe_allow_html=True)
    else:
        st.info("No processing log available. Run a diagnostic to see tool execution details.")
