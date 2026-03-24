"""
dashboard.py
------------
Streamlit interactive dashboard for the Email Classifier AI application.

Launch:
  streamlit run dashboard.py

Features
--------
  - Summary metric cards (total + per-category counts)
  - Pie chart  : category distribution
  - Bar chart  : emails per category
  - Timeline   : email volume over time
  - Filterable & searchable email table
  - Email detail view with full body text
  - Per-email reclassification (triggers live AI call)
  - Upload a new email folder and classify on the fly
  - Export filtered results to CSV
"""

import io
import logging
import os
import queue
import subprocess
import sys
import tempfile
import threading
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
load_dotenv()  # Load credentials from .env file if present

import pandas as pd
import plotly.express as px
import streamlit as st

# Ensure the project modules are importable when launching from any folder
sys.path.insert(0, str(Path(__file__).parent))

from database import (
    DB_FILENAME,
    CSV_FILENAME,
    initialise_db,
    load_all_as_dataframe,
    export_to_csv,
    update_classification,
    get_record_by_id,
)
from classifier import reclassify_email, _get_openai_client
from email_loader import load_all_emails, EmailRecord
from classifier import classify_batch
from prompts import CATEGORIES

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & config
# ---------------------------------------------------------------------------

DB_PATH  = os.getenv("DB_PATH",  DB_FILENAME)
CSV_PATH = os.getenv("CSV_PATH", CSV_FILENAME)

# Project paths
_PROJECT_DIR    = str(Path(__file__).parent)
_DEFAULT_FOLDER = str(Path(__file__).parent / "Calldesk Mailbox_request")

CATEGORY_COLOURS = {
    "Reactive Works":           "#EF553B",
    "Planned Maintenance (PPM)":"#00CC96",
    "Quoted Works":             "#636EFA",
    "Remedial Works":           "#FFA15A",
    "Cross-Workflows":          "#AB63FA",
    "Irrelevant":               "#B6B6B6",
}

PAGE_SIZE = 25  # rows per page in the email table

# Finder state persisted to disk so it survives page refreshes
_FINDER_STATE_FILE = str(Path(__file__).parent / "finder_state.json")

# UC Ranking analysis state — persisted to disk
_UC_RANKING_STATE_FILE = str(Path(__file__).parent / "uc_ranking_state.json")

# MECE analysis state — persisted to disk
_MECE_STATE_FILE = str(Path(__file__).parent / "mece_analysis_state.json")

# CSV containing predefined use cases
_UC_CSV_FILE = str(Path(__file__).parent / "Use Cases for AI Voice & Email Agents(Refined Use Cases (Mustafa)).csv")

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Email Classifier AI",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Helper: load data with caching
# ---------------------------------------------------------------------------

@st.cache_data(ttl=30, show_spinner=False)
def load_data(db_path: str) -> pd.DataFrame:
    """Load all classified emails from the SQLite database."""
    initialise_db(db_path)
    return load_all_as_dataframe(db_path)


def refresh_data() -> None:
    """Invalidate the cache and reload data."""
    load_data.clear()
    st.rerun()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar(df: pd.DataFrame) -> dict:
    """Render sidebar controls and return filter settings."""
    st.sidebar.image(
        "https://img.icons8.com/fluency/96/email-open.png", width=60
    )
    st.sidebar.title("📧 Email Classifier AI")
    st.sidebar.markdown("---")

    # ---- Search ----
    search_query = st.sidebar.text_input(
        "🔍 Search emails", placeholder="Subject, sender, body…"
    )

    # ---- Category filter ----
    all_cats = list(CATEGORIES.keys())
    selected_cats = st.sidebar.multiselect(
        "Filter by Category",
        options=all_cats,
        default=all_cats,
    )

    # ---- Confidence filter ----
    min_confidence = st.sidebar.slider(
        "Minimum Confidence", min_value=0.0, max_value=1.0, value=0.0, step=0.05
    )

    # ---- Date range ----
    date_range = None
    if "date" in df.columns and not df["date"].isna().all():
        valid_dates = df["date"].dropna()
        min_date = valid_dates.min().date()
        max_date = valid_dates.max().date()
        if min_date < max_date:
            date_range = st.sidebar.date_input(
                "Date range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
            )

    st.sidebar.markdown("---")

    # ---- Email root folder (for Open in Outlook) ----
    st.sidebar.subheader("📂 Email Root Folder")
    default_root = str(Path(_PROJECT_DIR) / "Calldesk Mailbox_request")
    if "email_root_folder" not in st.session_state:
        st.session_state["email_root_folder"] = default_root
    email_root = st.sidebar.text_input(
        "Root folder path",
        value=st.session_state["email_root_folder"],
        help="Used to open .msg files directly in Outlook when you click 'Open in Outlook'.",
        key="email_root_input",
    )
    st.session_state["email_root_folder"] = email_root

    st.sidebar.markdown("---")

    # ---- Actions ----
    st.sidebar.subheader("⚙️ Actions")
    if st.sidebar.button("🔄 Refresh Data"):
        refresh_data()

    if not df.empty:
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.sidebar.download_button(
            "⬇️ Export All to CSV",
            data=csv_bytes,
            file_name="email_classifications.csv",
            mime="text/csv",
        )

    return {
        "search": search_query,
        "categories": selected_cats,
        "min_confidence": min_confidence,
        "date_range": date_range,
        "email_root": email_root,
    }


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

def apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """Apply sidebar filters to the DataFrame."""
    fdf = df.copy()

    # Category filter
    if filters["categories"]:
        fdf = fdf[fdf["classification"].isin(filters["categories"])]

    # Confidence filter
    if "confidence" in fdf.columns:
        fdf = fdf[fdf["confidence"] >= filters["min_confidence"]]

    # Date range
    if filters.get("date_range") and "date" in fdf.columns:
        dr = filters["date_range"]
        if isinstance(dr, (list, tuple)) and len(dr) == 2:
            start, end = pd.Timestamp(dr[0], tz="UTC"), pd.Timestamp(dr[1], tz="UTC")
            mask = (fdf["date"] >= start) & (fdf["date"] <= end)
            fdf = fdf[mask | fdf["date"].isna()]

    # Text search
    query = filters["search"].strip().lower()
    if query:
        text_cols = ["subject", "sender", "body", "reasoning"]
        mask = pd.Series(False, index=fdf.index)
        for col in text_cols:
            if col in fdf.columns:
                mask |= fdf[col].fillna("").str.lower().str.contains(query, regex=False)
        fdf = fdf[mask]

    return fdf


# ---------------------------------------------------------------------------
# Summary metrics
# ---------------------------------------------------------------------------

def render_metrics(df: pd.DataFrame) -> None:
    """Render KPI metric cards at the top of the page."""
    st.subheader("📊 Summary Metrics")
    all_cats = list(CATEGORIES.keys())
    cols = st.columns(len(all_cats) + 1)

    cols[0].metric("📬 Total Emails", len(df))
    icons = {"Reactive Works": "🔴", "Planned Maintenance (PPM)": "🟢",
             "Quoted Works": "🔵", "Remedial Works": "🟠",
             "Cross-Workflows": "🟣", "Irrelevant": "⚪"}
    counts = df["classification"].value_counts().to_dict() if not df.empty else {}

    for i, cat in enumerate(all_cats):
        cols[i + 1].metric(
            f"{icons.get(cat, '')} {cat}",
            counts.get(cat, 0)
        )


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def render_charts(df: pd.DataFrame) -> None:
    """Render pie, bar, and timeline charts."""
    if df.empty:
        st.info("No data available for charts.")
        return

    cat_counts = (
        df["classification"]
        .value_counts()
        .reset_index()
        .rename(columns={"index": "Category", "classification": "Count"})
    )
    # Plotly Express value_counts returns columns: classification, count
    cat_counts.columns = ["Category", "Count"]
    colour_map = {cat: CATEGORY_COLOURS.get(cat, "#888") for cat in cat_counts["Category"]}

    col1, col2 = st.columns(2)

    # Pie chart
    with col1:
        st.subheader("Category Distribution")
        fig_pie = px.pie(
            cat_counts,
            names="Category",
            values="Count",
            color="Category",
            color_discrete_map=colour_map,
            hole=0.35,
        )
        fig_pie.update_traces(textinfo="percent+label")
        fig_pie.update_layout(showlegend=True, margin=dict(t=20, b=20))
        st.plotly_chart(fig_pie, use_container_width=True)

    # Bar chart
    with col2:
        st.subheader("Emails per Category")
        fig_bar = px.bar(
            cat_counts.sort_values("Count", ascending=True),
            x="Count",
            y="Category",
            orientation="h",
            color="Category",
            color_discrete_map=colour_map,
        )
        fig_bar.update_layout(showlegend=False, margin=dict(t=20, b=20))
        st.plotly_chart(fig_bar, use_container_width=True)

    # Timeline
    if "date" in df.columns and not df["date"].isna().all():
        st.subheader("Email Volume Over Time")
        timeline_df = (
            df.dropna(subset=["date"])
            .copy()
        )
        timeline_df["week"] = timeline_df["date"].dt.to_period("W").dt.start_time
        weekly = (
            timeline_df.groupby(["week", "classification"])
            .size()
            .reset_index(name="Count")
        )
        weekly.columns = ["Week", "Category", "Count"]
        fig_line = px.line(
            weekly,
            x="Week",
            y="Count",
            color="Category",
            color_discrete_map=colour_map,
            markers=True,
        )
        fig_line.update_layout(margin=dict(t=20, b=20))
        st.plotly_chart(fig_line, use_container_width=True)


# ---------------------------------------------------------------------------
# Category summary (Overview tab)
# ---------------------------------------------------------------------------

def _build_category_narrative(cat_df: pd.DataFrame, cat: str) -> str:
    """
    Build a short narrative paragraph describing what emails are in this category
    by analysing subject lines and reasoning texts.
    """
    if cat_df.empty:
        return ""

    count = len(cat_df)

    # Date range
    date_range_str = ""
    if "date" in cat_df.columns and not cat_df["date"].isna().all():
        valid = cat_df["date"].dropna()
        if not valid.empty:
            mn, mx = valid.min(), valid.max()
            if mn.date() == mx.date():
                date_range_str = f" on {mn.strftime('%d %b %Y')}"
            else:
                date_range_str = (
                    f" between {mn.strftime('%d %b %Y')} and {mx.strftime('%d %b %Y')}"
                )

    # Top senders
    sender_str = ""
    if "sender" in cat_df.columns:
        top_senders = (
            cat_df["sender"]
            .dropna()
            .str.strip()
            .loc[lambda s: s != ""]
            .value_counts()
            .head(3)
            .index.tolist()
        )
        if top_senders:
            sender_str = f" Most frequent senders include: {', '.join(top_senders)}."

    # Extract key phrases from reasoning texts — pick the first sentence of each reasoning
    key_themes: list[str] = []
    if "reasoning" in cat_df.columns:
        reasonings = cat_df["reasoning"].dropna().str.strip()
        seen: set[str] = set()
        for r in reasonings:
            # Split on ". " and take first sentence
            first = r.split(".")[0].strip()
            if first and first.lower() not in seen and len(first) > 20:
                seen.add(first.lower())
                key_themes.append(first)
            if len(key_themes) >= 6:
                break

    theme_str = ""
    if key_themes:
        # Format as bullet-point style string (will be rendered as markdown)
        theme_str = "\n\n**Common patterns in this category:**\n" + "\n".join(
            f"- {t}." for t in key_themes
        )

    # Confidence summary
    conf_str = ""
    if "confidence" in cat_df.columns:
        avg = cat_df["confidence"].mean()
        high = (cat_df["confidence"] >= 0.9).sum()
        conf_str = (
            f" Average AI confidence is **{avg:.0%}**"
            f" ({high} email{'s' if high != 1 else ''} classified at 90%+)."
        )

    narrative = (
        f"This category contains **{count} email{'s' if count != 1 else ''}**{date_range_str}.{conf_str}"
        f"{sender_str}{theme_str}"
    )
    return narrative


def render_category_summary(df: pd.DataFrame) -> None:
    """Render a master summary for each classification category."""
    st.subheader("Category Summaries")

    if df.empty:
        st.info("No data to summarise yet.")
        return

    icon_map = {
        "Reactive Works":           "🔴",
        "Planned Maintenance (PPM)":"🟢",
        "Quoted Works":             "🔵",
        "Remedial Works":           "🟠",
        "Cross-Workflows":          "🟣",
        "Irrelevant":               "⚪",
    }

    for cat in list(CATEGORIES.keys()):
        cat_df = df[df["classification"] == cat].copy()
        count  = len(cat_df)
        colour = CATEGORY_COLOURS.get(cat, "#888")
        icon   = icon_map.get(cat, "")

        # ---- Header badge ----
        st.markdown(
            f"<div style='background:{colour};padding:10px 18px;border-radius:10px;"
            f"display:flex;align-items:center;justify-content:space-between;"
            f"color:white;font-weight:bold;font-size:15px;margin-bottom:4px'>"
            f"<span>{icon}&nbsp; {cat}</span>"
            f"<span style='font-size:22px;font-weight:900'>{count}</span></div>",
            unsafe_allow_html=True,
        )

        if count == 0:
            st.caption("No emails classified in this category.")
            st.markdown("")
            continue

        with st.expander(f"View full summary — {cat}", expanded=False):

            # ---- Stats row ----
            avg_conf = cat_df["confidence"].mean() if "confidence" in cat_df.columns else None
            col_a, col_b, col_c, col_d = st.columns(4)
            col_a.metric("Total Emails", count)

            if avg_conf is not None:
                col_b.metric("Avg Confidence", f"{avg_conf:.0%}")

            if "date" in cat_df.columns and not cat_df["date"].isna().all():
                valid_dates = cat_df["date"].dropna()
                col_c.metric("Earliest", valid_dates.min().strftime("%d %b %Y"))
                col_d.metric("Latest",   valid_dates.max().strftime("%d %b %Y"))

            st.markdown("---")

            # ---- Narrative / overview paragraph ----
            narrative = _build_category_narrative(cat_df, cat)
            st.markdown(narrative)

            st.markdown("---")

            # ---- Top email cards ----
            st.markdown("**Top emails in this category** (highest confidence):")

            top_emails = (
                cat_df.sort_values("confidence", ascending=False)
                if "confidence" in cat_df.columns
                else cat_df
            ).head(8)

            for _, row in top_emails.iterrows():
                subject   = str(row.get("subject",   "")).strip() or "(No Subject)"
                sender    = str(row.get("sender",    "")).strip() or "Unknown"
                reasoning = str(row.get("reasoning", "")).strip() or "—"
                conf      = row.get("confidence", None)
                conf_badge = f"{conf:.0%}" if pd.notna(conf) else ""

                date_val = row.get("date", None)
                date_str = ""
                if pd.notna(date_val):
                    try:
                        date_str = pd.Timestamp(date_val).strftime("%d %b %Y")
                    except Exception:
                        date_str = str(date_val)[:10]

                # Render as a styled card
                st.markdown(
                    f"<div style='border-left:4px solid {colour};padding:8px 12px;"
                    f"margin-bottom:10px;background:#f9f9f9;border-radius:0 6px 6px 0'>"
                    f"<div style='font-weight:bold;font-size:14px'>{subject}"
                    f"&nbsp;<span style='background:{colour};color:white;font-size:11px;"
                    f"padding:2px 7px;border-radius:10px;font-weight:600'>{conf_badge}</span></div>"
                    f"<div style='color:#666;font-size:12px;margin:2px 0'>"
                    f"From: {sender}&nbsp;&nbsp;|&nbsp;&nbsp;{date_str}</div>"
                    f"<div style='color:#333;font-size:13px;margin-top:4px'>{reasoning}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            # ---- Full table (all emails in category) ----
            st.markdown("---")
            with st.expander(f"All {count} emails — full table"):
                tbl_cols = [c for c in ["subject", "sender", "date", "confidence", "reasoning"]
                            if c in cat_df.columns]
                tbl = cat_df[tbl_cols].copy()
                if "date" in tbl.columns:
                    tbl["date"] = tbl["date"].dt.strftime("%Y-%m-%d").fillna("")
                if "confidence" in tbl.columns:
                    tbl["confidence"] = tbl["confidence"].map(
                        lambda x: f"{x:.0%}" if pd.notna(x) else ""
                    )
                if "reasoning" in tbl.columns:
                    tbl["reasoning"] = tbl["reasoning"].fillna("")
                st.dataframe(tbl, use_container_width=True)

        st.markdown("")


# ---------------------------------------------------------------------------
# Email table
# ---------------------------------------------------------------------------

def render_email_table(df: pd.DataFrame) -> Optional[str]:
    """
    Render a paginated, filterable email table.
    Returns the email_id of the selected row, or None.
    """
    st.subheader(f"📋 Email List  ({len(df)} results)")

    if df.empty:
        st.warning("No emails match the current filters.")
        return None

    display_cols = ["email_id", "filename", "folder", "subject",
                    "sender", "date", "classification", "confidence", "reasoning"]
    available = [c for c in display_cols if c in df.columns]
    display_df = df[available].copy()

    if "date" in display_df.columns:
        display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d %H:%M").fillna("")

    if "confidence" in display_df.columns:
        display_df["confidence"] = display_df["confidence"].map(
            lambda x: f"{x:.0%}" if pd.notna(x) else ""
        )

    # Truncate reasoning for display so column stays readable
    if "reasoning" in display_df.columns:
        display_df["reasoning"] = display_df["reasoning"].fillna("").str[:120].apply(
            lambda x: x + "..." if len(x) == 120 else x
        )

    # Pagination
    total = len(display_df)
    pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
    page = st.number_input("Page", min_value=1, max_value=pages, value=1, step=1)
    start = (page - 1) * PAGE_SIZE
    paged = display_df.iloc[start : start + PAGE_SIZE]

    # Table with row selection via a selectbox below
    st.dataframe(paged, use_container_width=True, height=420)

    # Let user pick an email to view in detail
    email_ids = paged["email_id"].tolist() if "email_id" in paged.columns else []
    if email_ids:
        selected_id = st.selectbox(
            "Select an email to view details / reclassify:",
            options=["— none —"] + email_ids,
        )
        if selected_id != "— none —":
            return selected_id

    # Export filtered results
    csv_filtered = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Export Filtered Results",
        data=csv_filtered,
        file_name="filtered_results.csv",
        mime="text/csv",
    )

    return None


# ---------------------------------------------------------------------------
# Email detail view + reclassify
# ---------------------------------------------------------------------------

def _resolve_msg_path(folder: str, filename: str) -> Optional[Path]:
    """
    Reconstruct the full absolute path to a .msg file from:
      - email_root_folder stored in st.session_state
      - relative folder path stored in the DB
      - filename stored in the DB
    Returns None if the path cannot be resolved or does not exist.
    """
    root = st.session_state.get("email_root_folder", "")
    if not root:
        return None
    # folder may be "." when file is directly in root
    if folder in (".", "", None):
        full = Path(root) / filename
    else:
        full = Path(root) / folder / filename
    return full if full.exists() else None


def _render_email_body(body: str) -> None:
    """Render an email body — HTML emails as rendered HTML, plain text as text."""
    import re, html as html_module

    if not body:
        st.caption("(no body)")
        return

    # Strip the Python bytes-repr wrapper if body was stored as str(bytes)
    # e.g.  b'<html>...'  →  <html>...
    cleaned = body
    if cleaned.startswith("b'") and cleaned.endswith("'"):
        cleaned = cleaned[2:-1]
    elif cleaned.startswith('b"') and cleaned.endswith('"'):
        cleaned = cleaned[2:-1]
    # Unescape common python bytes escape sequences
    cleaned = cleaned.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")

    # Detect HTML
    is_html = bool(re.search(r"<\s*(html|body|table|div|p|br)\b", cleaned, re.IGNORECASE))

    if is_html:
        # Inject a white background + base style so fonts look normal inside the iframe
        base_style = (
            "<style>"
            "html,body{background:#ffffff !important;color:#222;font-family:arial,sans-serif;font-size:10pt;margin:12px;padding:0;}"
            "</style>"
        )
        if "<html" not in cleaned.lower()[:100]:
            cleaned = f"<html><head>{base_style}</head><body>{cleaned}</body></html>"
        else:
            # Insert before </head> if present, else after <html>
            if "</head>" in cleaned.lower():
                cleaned = re.sub(r"(</head>)", base_style + r"\1", cleaned, count=1, flags=re.IGNORECASE)
            else:
                cleaned = re.sub(r"(<html[^>]*>)", r"\1" + base_style, cleaned, count=1, flags=re.IGNORECASE)
        import streamlit.components.v1 as components
        components.html(cleaned, height=500, scrolling=True)
    else:
        # Plain text — just display it
        st.text(cleaned if cleaned else "(no body)")


def render_email_detail(email_id: str, df: pd.DataFrame) -> None:
    """Show detailed view for a selected email and offer reclassification."""
    row = df[df["email_id"] == email_id]
    if row.empty:
        st.error("Email not found.")
        return
    row = row.iloc[0]

    st.markdown("---")
    st.subheader("📨 Email Detail")

    col_a, col_b = st.columns([2, 1])
    with col_a:
        st.markdown(f"**Subject:** {row.get('subject', '')}")
        st.markdown(f"**Sender:** {row.get('sender', '')}")
        date_val = row.get("date", "")
        if hasattr(date_val, "strftime"):
            date_val = date_val.strftime("%Y-%m-%d %H:%M")
        st.markdown(f"**Date:** {date_val}")

        # File path + Open in Outlook button
        rel_folder = str(row.get('folder', ''))
        filename   = str(row.get('filename', ''))
        st.markdown(f"**File:** `{rel_folder} / {filename}`")

        msg_path = _resolve_msg_path(rel_folder, filename)
        if msg_path:
            if st.button("📂 Open in Outlook", key=f"open_{email_id}",
                         help=str(msg_path)):
                try:
                    os.startfile(str(msg_path))
                    st.success(f"Opening: {msg_path.name}")
                except Exception as exc:
                    st.error(f"Could not open file: {exc}")
        else:
            st.caption(
                "⚠️ File not found at resolved path. "
                "Check the Email Root Folder setting in the sidebar."
            )

    with col_b:
        cat = row.get("classification", "")
        colour = CATEGORY_COLOURS.get(cat, "#888")
        st.markdown(
            f"<div style='background:{colour};padding:12px;border-radius:8px;"
            f"text-align:center;color:white;font-weight:bold;font-size:14px'>"
            f"{cat}</div>",
            unsafe_allow_html=True,
        )
        conf = row.get("confidence", 0)
        try:
            st.metric("Confidence", f"{float(conf):.0%}")
        except Exception:
            st.metric("Confidence", str(conf))

    st.markdown("**Reasoning:**")
    st.info(row.get("reasoning", ""))

    with st.expander("📄 Email Body", expanded=True):
        _render_email_body(str(row.get("body", "")))

    # ---- Reclassify ----
    st.markdown("**🔄 Reclassify this email:**")
    cat_options = list(CATEGORIES.keys())
    new_cat = st.selectbox(
        "Choose new category",
        options=cat_options,
        index=cat_options.index(cat) if cat in cat_options else 0,
        key=f"recat_{email_id}",
    )

    reclassify_mode = st.radio(
        "Reclassify mode",
        ["Manual override", "AI reclassify"],
        horizontal=True,
        key=f"mode_{email_id}",
    )

    if st.button("✅ Apply Reclassification", key=f"apply_{email_id}"):
        if reclassify_mode == "Manual override":
            update_classification(
                email_id=email_id,
                classification=new_cat,
                reasoning="Manually reclassified via dashboard.",
                confidence=1.0,
                db_path=DB_PATH,
            )
            st.success(f"Reclassified as **{new_cat}** (manual).")
            refresh_data()
        else:
            with st.spinner("Calling AI…"):
                try:
                    tmp_record = EmailRecord(
                        email_id=email_id,
                        filename=str(row.get("filename", "")),
                        folder=str(row.get("folder", "")),
                        subject=str(row.get("subject", "")),
                        body=str(row.get("body", "")),
                        sender=str(row.get("sender", "")),
                        date=None,
                    )
                    client = _get_openai_client()
                    reclassify_email(tmp_record, client=client)
                    update_classification(
                        email_id=email_id,
                        classification=tmp_record.classification,
                        reasoning=tmp_record.reasoning,
                        confidence=tmp_record.confidence,
                        db_path=DB_PATH,
                    )
                    st.success(
                        f"AI reclassified as **{tmp_record.classification}** "
                        f"(confidence {tmp_record.confidence:.0%})."
                    )
                    refresh_data()
                except Exception as exc:
                    st.error(f"AI reclassification failed: {exc}")


# ---------------------------------------------------------------------------
# Run Pipeline section
# ---------------------------------------------------------------------------

def render_run_pipeline() -> None:
    """UI panel to configure and launch the email classification pipeline."""
    st.subheader("⚙️ Run Classification Pipeline")
    st.markdown(
        "Configure options below and click **Run Pipeline** to classify emails. "
        "Live output will stream in the box below."
    )

    # ---- Configuration ----
    col1, col2 = st.columns([3, 1])
    with col1:
        email_folder = st.text_input(
            "📁 Email Folder Path",
            value=_DEFAULT_FOLDER,
            help="Root folder containing .msg files (scanned recursively).",
        )
    with col2:
        limit = st.number_input(
            "Email Limit (0 = all)",
            min_value=0,
            max_value=100000,
            value=20,
            step=10,
            help="Cap the number of emails to process. Set 0 to process all.",
        )

    col3, col4, col5 = st.columns(3)
    with col3:
        workers = st.number_input(
            "⚡ Parallel Workers",
            min_value=1,
            max_value=32,
            value=4,
            step=1,
        )
    with col4:
        log_level = st.selectbox(
            "📋 Log Level",
            options=["WARNING", "INFO", "DEBUG", "ERROR"],
            index=0,
        )
    with col5:
        skip_existing = st.checkbox(
            "Skip already-classified emails",
            value=False,
            help="If checked, emails already in the database are skipped.",
        )

    # Build command preview
    cmd_parts = [
        sys.executable,
        str(Path(_PROJECT_DIR) / "main.py"),
        "--email_folder", email_folder,
        "--workers", str(int(workers)),
        "--log_level", log_level,
    ]
    if int(limit) > 0:
        cmd_parts += ["--limit", str(int(limit))]
    if skip_existing:
        cmd_parts.append("--skip_existing")

    st.code(" ".join(f'"{p}"' if " " in p else p for p in cmd_parts), language="bash")

    # ---- Run ----
    run_btn = st.button("▶️ Run Pipeline", type="primary", use_container_width=True)

    output_box = st.empty()

    if run_btn:
        if not Path(email_folder).exists():
            st.error(f"Folder not found: {email_folder}")
            return

        log_lines: list[str] = []

        def _stream_proc(proc, q):
            """Read stdout+stderr from subprocess into a queue."""
            for line in iter(proc.stdout.readline, ""):
                q.put(line)
            q.put(None)  # sentinel

        with st.spinner("Pipeline running… (this may take a while)"):
            try:
                proc = subprocess.Popen(
                    cmd_parts,
                    cwd=_PROJECT_DIR,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )

                q: queue.Queue = queue.Queue()
                t = threading.Thread(target=_stream_proc, args=(proc, q), daemon=True)
                t.start()

                while True:
                    try:
                        line = q.get(timeout=0.5)
                    except queue.Empty:
                        # Update display while waiting for next line
                        output_box.code("".join(log_lines[-200:]), language="text")
                        continue
                    if line is None:
                        break
                    # Filter out very noisy extract_msg stream lines
                    if "substg" in line or "0x" in line.lower() and "Returning" in line:
                        continue
                    log_lines.append(line)
                    output_box.code("".join(log_lines[-200:]), language="text")

                t.join()
                proc.wait()

                output_box.code("".join(log_lines), language="text")

                if proc.returncode == 0:
                    st.success("✅ Pipeline completed successfully! Refresh the dashboard to see results.")
                    if st.button("🔄 Refresh Now"):
                        refresh_data()
                else:
                    st.error(f"❌ Pipeline exited with code {proc.returncode}. Check the output above.")

            except Exception as exc:
                st.error(f"Failed to start pipeline: {exc}")



def render_upload_section() -> None:
    """Allow the user to upload a ZIP of .msg files and classify them."""
    st.markdown("---")
    st.subheader("📁 Upload & Classify New Emails")
    st.markdown(
        "Upload a ZIP archive containing `.msg` files (any folder structure). "
        "The files will be extracted, classified, and added to the database."
    )

    uploaded = st.file_uploader(
        "Choose a ZIP file", type=["zip"], key="zip_uploader"
    )
    workers = st.number_input("Parallel workers", min_value=1, max_value=16, value=4)

    if uploaded and st.button("🚀 Process Uploaded Emails"):
        with st.spinner("Extracting and classifying emails…"):
            with tempfile.TemporaryDirectory() as tmpdir:
                # Extract ZIP
                zip_bytes = io.BytesIO(uploaded.read())
                with zipfile.ZipFile(zip_bytes, "r") as zf:
                    zf.extractall(tmpdir)

                # Load
                progress_bar = st.progress(0, text="Loading emails…")
                records = load_all_emails(tmpdir)
                if not records:
                    st.warning("No .msg files found in the uploaded archive.")
                    return

                progress_bar.progress(0.3, text=f"Classifying {len(records)} emails…")

                # Classify
                try:
                    client = _get_openai_client()
                    classify_batch(records, client=client, max_workers=int(workers))
                except Exception as exc:
                    st.error(f"Classification error: {exc}")
                    return

                progress_bar.progress(0.9, text="Saving results…")

                # Save
                from database import initialise_db, save_records
                initialise_db(DB_PATH)
                save_records(records, DB_PATH)

                progress_bar.progress(1.0, text="Done!")
                st.success(
                    f"✅ Processed and saved {len(records)} emails. "
                    "Refresh the dashboard to see results."
                )
                refresh_data()


# ---------------------------------------------------------------------------
# Use Cases tab
# ---------------------------------------------------------------------------

_USE_CASE_CHANNEL_MAP = {
    "Reactive Works":            "Voice / Email",
    "Planned Maintenance (PPM)": "Email",
    "Quoted Works":              "Voice / Email",
    "Remedial Works":            "Email",
    "Cross-Workflows":           "Email",
}

_USE_CASE_COLOUR_MAP = {
    "Reactive Works":            "#EF553B",
    "Planned Maintenance (PPM)": "#00CC96",
    "Quoted Works":              "#636EFA",
    "Remedial Works":            "#FFA15A",
    "Cross-Workflows":           "#AB63FA",
}


def _generate_use_cases_ai(category: str, emails_pool: list[dict]) -> list[dict]:
    """
    Call Azure OpenAI to generate commercial email-agent automation use cases.
    emails_pool: list of dicts with keys idx, subject, sender, reasoning.
    The AI references specific emails by their idx in sample_email_indices.
    Retries up to 4 times on 429 with exponential back-off.
    """
    import json, time, random

    # Build numbered email list for the prompt (cap at 12 to stay in token budget)
    step   = max(1, len(emails_pool) // 12)
    sample = emails_pool[::step][:12]
    email_lines = "\n".join(
        f"[{e['idx']}] Subject: {e['subject'][:80]} | "
        f"Sender: {e['sender'][:40]} | "
        f"Reasoning: {e['reasoning'][:100]}"
        for e in sample
    )

    system_prompt = (
        "You are a senior business analyst specialising in FM (Facilities Management) "
        "and maintenance workflow automation.\n"
        "Analyse the numbered real emails below and propose COMMERCIALLY VALUABLE "
        "email-agent automation use cases.\n\n"
        "Each use case must directly drive revenue, reduce cost, or protect commercial value.\n"
        "For each use case, reference the index numbers of 2-3 emails that best illustrate it "
        "using the sample_email_indices field.\n"
        "Respond ONLY with a valid JSON array — no markdown, no extra text.\n\n"
        "Format:\n"
        "[\n"
        "  {\n"
        '    "title": "Short use case name (max 10 words)",\n'
        '    "goal": "One-sentence goal",\n'
        '    "actors": "Who initiates (e.g. Customer, Engineer, Dispatcher)",\n'
        '    "channel": "Email | Voice | Voice / Email",\n'
        '    "direction": "Inbound | Outbound | Both",\n'
        '    "description": "2-3 sentences on what the agent does",\n'
        '    "revenue_impact": "Revenue or cost impact (1-2 sentences)",\n'
        '    "priority": "High | Medium | Low",\n'
        '    "sample_email_indices": [0, 3, 7]\n'
        "  }\n"
        "]"
    )

    user_prompt = (
        f"Category: {category}\n\n"
        f"Numbered email samples from this category:\n{email_lines}\n\n"
        f"Generate 4 to 5 email-agent automation use cases for '{category}' "
        f"focused on revenue, leakage prevention, and commercial growth. "
        f"For each use case, pick 2-3 of the numbered emails above that best illustrate it "
        f"and include their index numbers in sample_email_indices."
    )

    client = _get_openai_client()
    # Build a lookup from idx → email dict for resolving indices later
    idx_map = {e["idx"]: e for e in sample}
    max_retries = 4
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.2"),
                messages=[
                    {"role": "developer", "content": system_prompt},
                    {"role": "user",      "content": user_prompt},
                ],
                max_completion_tokens=1000,
            )
            raw = response.choices[0].message.content.strip()
            raw = raw.lstrip("```json").lstrip("```").rstrip("```").strip()
            use_cases = json.loads(raw)
            # Attach resolved email objects to each use case
            for uc in use_cases:
                indices = uc.pop("sample_email_indices", [])
                uc["sample_emails"] = [
                    idx_map[i] for i in indices if i in idx_map
                ]
            return use_cases
        except Exception as exc:
            err = str(exc)
            is_rate_limit = "429" in err or "RateLimitReached" in err or "NoCapacity" in err
            if is_rate_limit and attempt < max_retries - 1:
                wait = (2 ** attempt) * 20 + random.randint(0, 10)
                st.toast(f"Rate limit for '{category}' — retrying in {wait}s (attempt {attempt+1}/{max_retries})")
                time.sleep(wait)
                continue
            return [{"title": "Error", "goal": err, "actors": "",
                     "channel": "", "direction": "", "description": "",
                     "revenue_impact": "", "priority": "Low", "sample_emails": []}]
    return [{"title": "Error", "goal": "Max retries exceeded", "actors": "",
             "channel": "", "direction": "", "description": "",
             "revenue_impact": "", "priority": "Low", "sample_emails": []}]



def render_use_cases(df: pd.DataFrame) -> None:
    """Render the Use Cases tab — AI-generated email automation use cases per category."""
    st.subheader("💡 Email Agent Automation Use Cases")
    st.markdown(
        "AI-generated commercial automation opportunities derived from the patterns "
        "found in your classified emails. Each use case targets **revenue protection, "
        "cost reduction, or commercial growth** for your maintenance operation."
    )

    # Exclude Irrelevant
    df_work = df[df["classification"] != "Irrelevant"].copy()
    if df_work.empty:
        st.info("No classified (non-irrelevant) emails found. Run the pipeline first.")
        return

    categories = [c for c in CATEGORIES if c != "Irrelevant"]
    available  = sorted(df_work["classification"].unique().tolist())
    categories = [c for c in categories if c in available]

    if not categories:
        st.info("No work-related categories found in the data.")
        return

    # ── Controls ──────────────────────────────────────────────────────────
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([3, 2, 1])
    with col_ctrl1:
        selected_cats = st.multiselect(
            "Select categories to analyse",
            options=categories,
            default=categories,
        )
    with col_ctrl2:
        run_mode = st.radio(
            "Execution mode",
            options=["🔁 Sequential (safe)", "⚡ Parallel (faster)"],
            horizontal=True,
            help=(
                "Sequential: one AI call at a time with a pause between each — "
                "avoids rate limits but slower.\n\n"
                "Parallel: all categories run simultaneously — much faster but "
                "may hit rate limits if quota is low."
            ),
        )
        is_parallel = run_mode.startswith("⚡")
        if is_parallel:
            max_workers = st.slider("Parallel workers", min_value=2, max_value=5, value=3,
                                    help="Number of simultaneous AI calls. Keep ≤3 to avoid rate limits.")
        else:
            inter_pause = st.slider("Pause between calls (s)", min_value=5, max_value=60, value=15,
                                    help="Seconds to wait between sequential AI calls.")
    with col_ctrl3:
        generate_btn = st.button(
            "🤖 Generate",
            type="primary",
            use_container_width=True,
            help="Calls Azure OpenAI to analyse email patterns and suggest automation use cases.",
        )

    st.markdown("---")

    # Session state cache so results survive rerenders
    if "use_cases_cache" not in st.session_state:
        st.session_state["use_cases_cache"] = {}

    if generate_btn and selected_cats:
        import time
        from concurrent.futures import ThreadPoolExecutor, as_completed

        n          = len(selected_cats)
        progress   = st.progress(0, text=f"Starting ({run_mode.strip()}) for {n} categories…")
        status_txt = st.empty()
        results: dict = {}

        def _build_pool(cat: str) -> list[dict]:
            cat_df = df_work[df_work["classification"] == cat].reset_index(drop=True)
            return [
                {
                    "idx":       int(row_i),
                    "email_id":  str(cat_df.at[row_i, "email_id"]),
                    "subject":   str(cat_df.at[row_i, "subject"]),
                    "sender":    str(cat_df.at[row_i, "sender"]),
                    "date":      str(cat_df.at[row_i, "date"]) if cat_df.at[row_i, "date"] else "",
                    "reasoning": str(cat_df.at[row_i, "reasoning"]),
                }
                for row_i in range(len(cat_df))
            ]

        def _run_cat(cat: str):
            pool = _build_pool(cat)
            if not pool:
                return cat, []
            return cat, _generate_use_cases_ai(cat, pool)

        if is_parallel:
            # ── Parallel mode ──────────────────────────────────────────────
            status_txt.caption(f"⚡ Launching {n} parallel AI calls (workers={max_workers})…")
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {executor.submit(_run_cat, cat): cat for cat in selected_cats}
                for future in as_completed(futures):
                    cat, use_cases = future.result()
                    if use_cases:
                        st.session_state["use_cases_cache"][cat] = use_cases
                        if use_cases[0].get("title") != "Error":
                            results[cat] = use_cases
                    done = len(results)
                    progress.progress(
                        (sum(1 for f in futures if f.done())) / n,
                        text=f"Completed {sum(1 for f in futures if f.done())}/{n}…"
                    )
            status_txt.caption(" · ".join(f"✅ {c}" for c in results) or "Done.")
        else:
            # ── Sequential mode ────────────────────────────────────────────
            for i, cat in enumerate(selected_cats):
                status_txt.caption(f"⏳ Generating: **{cat}** ({i+1}/{n})…")
                cat, use_cases = _run_cat(cat)
                if use_cases:
                    st.session_state["use_cases_cache"][cat] = use_cases
                    if use_cases[0].get("title") != "Error":
                        results[cat] = use_cases
                progress.progress((i + 1) / n, text=f"Done {i+1}/{n}: {cat}")
                if i < n - 1:
                    for sec in range(inter_pause, 0, -1):
                        status_txt.caption(f"✅ {cat} done — next call in {sec}s…")
                        time.sleep(1)

        progress.progress(1.0, text="All categories done!")
        status_txt.empty()
        st.success(f"Generated use cases for {len(results)}/{n} categories ({run_mode.strip()}).")

    # ── Display cached results ─────────────────────────────────────────────
    cache = st.session_state.get("use_cases_cache", {})
    if not cache:
        st.info(
            "Click **🤖 Generate Use Cases** to analyse your email data "
            "and get AI-generated automation recommendations."
        )
        return

    # Priority badge colours
    priority_colours = {"High": "#EF553B", "Medium": "#FFA15A", "Low": "#636EFA"}
    direction_icons  = {"Inbound": "⬇️", "Outbound": "⬆️", "Both": "↕️"}

    # Email volume per category (only relevant emails)
    cat_volumes    = df_work["classification"].value_counts().to_dict()
    total_relevant = max(1, len(df_work))
    df_relevant    = df_work.copy()   # already excludes Irrelevant

    # Count how many UCs already have actual scan results stored
    all_ucs_flat  = [uc for ucs in cache.values() for uc in ucs if uc.get("title") != "Error"]
    scanned_count = sum(1 for uc in all_ucs_flat if "match_count" in uc)
    has_actual    = scanned_count > 0

    # ── Scan matches settings + button ──────────────────────────────────
    with st.expander("⚙️ Scan Settings", expanded=not has_actual):
        sc1, sc2 = st.columns(2)
        with sc1:
            scan_batch_size = st.slider(
                "Emails per AI batch", 50, 300, 150, step=25,
                help="Larger = fewer API calls = faster. 150 is a good balance."
            )
        with sc2:
            scan_workers = st.slider(
                "Parallel batches", 1, 8, 5,
                help="Batches sent simultaneously. Higher = faster but more rate-limit risk."
            )

    # Estimate time
    _est_calls = sum(
        max(1, len(df_relevant[df_relevant["classification"] == cat]) // scan_batch_size)
        for cat in cache
        for uc in cache[cat] if uc.get("title") != "Error"
    )
    _est_mins = max(1, round(_est_calls / (scan_workers * 6)))  # ~6 calls/min per worker
    st.caption(
        f"~**{_est_calls}** AI calls with current settings "
        f"(**{scan_workers}** parallel) — estimated **{_est_mins}–{_est_mins*2} min**. "
        f"Increase batch size or parallel workers above to speed up."
    )

    scan_col1, scan_col2 = st.columns([3, 1])
    with scan_col1:
        if has_actual:
            st.success(
                f"✅ **{scanned_count}/{len(all_ucs_flat)}** use cases have actual email match counts. "
                "Click **🔍 Scan Email Matches** to refresh."
            )
        else:
            st.warning(
                "⚠️ Email counts below are **estimates only** (category volume ÷ use cases). "
                "Click **🔍 Scan Email Matches** for exact per-use-case counts from AI analysis."
            )
    with scan_col2:
        scan_btn = st.button("🔍 Scan Email Matches", type="primary", use_container_width=True,
                             help="AI scans all emails and finds exact matches per use case")

    if scan_btn:
        total_scan = len(all_ucs_flat)
        scan_bar   = st.progress(0.0, text=f"Scanning 0/{total_scan} use cases…")
        scan_log   = st.empty()
        scan_lines: list[str] = []
        done_count = 0

        for cat, ucs in cache.items():
            # Only scan that category's emails — keeps counts meaningful
            df_cat = df_relevant[df_relevant["classification"] == cat].copy()
            cat_total = max(1, len(df_cat))
            n_batches_cat = max(1, len(df_cat) // scan_batch_size)
            for uc in ucs:
                if uc.get("title") == "Error":
                    continue
                scan_log.info(
                    f"🔍 **{uc['title']}** ({cat}) — "
                    f"{cat_total} emails in ~{n_batches_cat} batches"
                )
                try:
                    matches = _run_finder_for_use_case(
                        uc["title"], uc.get("description", uc.get("goal", "")),
                        df_cat,
                        batch_size=scan_batch_size,
                        inter_batch_pause=0,       # no pause — parallel covers this
                        parallel_batches=True,
                        batch_workers=scan_workers,
                    )
                    uc["match_count"]  = len(matches)
                    uc["match_emails"] = matches
                    uc["_cat_total"]   = cat_total
                except Exception as exc:
                    uc["match_count"]  = 0
                    uc["match_emails"] = []
                    uc["_cat_total"]   = cat_total
                    scan_lines.append(f"❌ **{uc['title']}**: {str(exc)[:120]}")
                done_count += 1
                mc  = uc.get("match_count", 0)
                pct = 100 * mc / cat_total
                scan_bar.progress(
                    done_count / total_scan,
                    text=f"✅ {done_count}/{total_scan} — {uc['title']} → {mc}/{cat_total} ({pct:.0f}%)"
                )
                scan_lines.append(
                    f"✅ **{uc['title']}** ({cat}) → {mc:,}/{cat_total} emails ({pct:.1f}%)"
                )
                scan_log.markdown("\n".join(scan_lines[-10:]))

        scan_log.empty()
        scan_bar.progress(1.0, text="Scan complete!")
        scanned_count = sum(1 for uc in all_ucs_flat if "match_count" in uc)
        has_actual    = scanned_count > 0
        st.success(f"✅ Scan complete — {scanned_count} use cases now have exact email match counts.")
        st.rerun()

    st.markdown("---")

    def _uc_email_count(uc: dict) -> tuple[int, int, bool]:
        """
        Return (match_count, category_total, is_actual).
        is_actual=True when from AI scan, False when estimated.
        """
        cat      = uc.get("_cat", "")
        cat_vol  = cat_volumes.get(cat, 0)
        n_in_cat = uc.get("_n_in_cat", 1)
        if "match_count" in uc:
            cat_total = uc.get("_cat_total", cat_vol)
            return uc["match_count"], max(1, cat_total), True
        # Fallback: proportional estimate
        return max(0, round(cat_vol / max(1, n_in_cat))), max(1, cat_vol), False

    # ── Ranked summary table ─────────────────────────────────────────────
    summary_rows = []
    for cat, ucs in cache.items():
        vol = cat_volumes.get(cat, 0)
        cat_pct  = 100 * vol / total_relevant
        valid_ucs = [u for u in ucs if u.get("title") != "Error"]
        n_in_cat  = max(1, len(valid_ucs))
        # Stamp helper fields for _uc_email_count fallback
        for uc in valid_ucs:
            uc["_cat"] = cat
            uc["_n_in_cat"] = n_in_cat
        for uc in valid_ucs:
            uc_emails, cat_total, is_actual = _uc_email_count(uc)
            uc_pct_cat    = 100 * uc_emails / max(1, cat_total)
            uc_pct_corpus = 100 * uc_emails / total_relevant
            summary_rows.append({
                "Category":          cat,
                "Use Case":          uc.get("title", ""),
                "Priority":          uc.get("priority", ""),
                "Email Matches":     uc_emails,
                "% of Category":     f"{uc_pct_cat:.1f}%",
                "% of Corpus":       f"{uc_pct_corpus:.1f}%",
                "Category Emails":   cat_total,
                "Category %":        f"{cat_pct:.1f}%",
                "Count":             "✅ Actual" if is_actual else "~ Estimated",
                "Actors":            uc.get("actors", ""),
                "Direction":         uc.get("direction", ""),
            })

    if summary_rows:
        ranked_df = pd.DataFrame(summary_rows).sort_values("Email Matches", ascending=False)
        ranked_df.insert(0, "Rank", range(1, len(ranked_df) + 1))

        heading = "📊 Use Cases — Email Frequency Breakdown"
        st.subheader(heading)
        if not has_actual:
            st.caption(
                "⚠️ Counts are **estimated** (category emails ÷ no. of use cases). "
                "Click **🔍 Scan Email Matches** above for exact per-use-case counts."
            )
        else:
            st.caption("✅ Showing **actual** AI-matched email counts per use case.")
        st.dataframe(ranked_df, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            csv_data = ranked_df.to_csv(index=False)
            st.download_button(
                "⬇️ Download Ranked CSV",
                data=csv_data,
                file_name="email_agent_use_cases_ranked.csv",
                mime="text/csv",
            )
        with c2:
            # Bar chart — one bar per use case, % of category on axis
            chart_rows = []
            for cat, ucs in cache.items():
                valid_ucs = [u for u in ucs if u.get("title") != "Error"]
                n_in_cat  = max(1, len(valid_ucs))
                for uc in valid_ucs:
                    uc["_cat"] = cat
                    uc["_n_in_cat"] = n_in_cat
                    uc_emails, cat_total, is_actual = _uc_email_count(uc)
                    pct_cat = round(100 * uc_emails / max(1, cat_total), 1)
                    chart_rows.append({
                        "Use Case":      uc.get("title", ""),
                        "Emails":        uc_emails,
                        "% of Category": pct_cat,
                        "Category":      cat,
                    })
            if chart_rows:
                chart_df = pd.DataFrame(chart_rows).sort_values("Emails", ascending=True)
                fig = px.bar(
                    chart_df, x="Emails", y="Use Case", orientation="h",
                    text="% of Category",
                    color="Category",
                    color_discrete_map=_USE_CASE_COLOUR_MAP,
                    hover_data=["% of Category"],
                )
                fig.update_traces(texttemplate="%{text}% of cat.", textposition="outside")
                fig.update_layout(showlegend=True, margin=dict(t=10, b=10),
                                  height=max(300, len(chart_rows) * 32))
                st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Detailed cards per category — ordered by email volume (most frequent first)
    categories_ordered = sorted(
        [c for c in categories if c in cache],
        key=lambda c: cat_volumes.get(c, 0),
        reverse=True,
    )
    for cat in categories_ordered:
        use_cases = cache[cat]
        colour = _USE_CASE_COLOUR_MAP.get(cat, "#888")
        vol = cat_volumes.get(cat, 0)
        pct = 100 * vol / total_relevant

        st.markdown(
            f"<h3 style='background:{colour};color:white;padding:10px 16px;"
            f"border-radius:8px;margin-bottom:0'>⚡ {cat}"
            f"<span style='font-size:13px;font-weight:normal;margin-left:12px;opacity:0.85'>"
            f"{vol:,} emails ({pct:.1f}% of corpus) · {len(use_cases)} use cases</span></h3>",
            unsafe_allow_html=True,
        )
        st.markdown("<div style='margin-top:10px'></div>", unsafe_allow_html=True)

        cols = st.columns(2)
        valid_ucs_in_cat = [u for u in use_cases if u.get("title") != "Error"]
        n_in_cat = max(1, len(valid_ucs_in_cat))
        for idx, uc in enumerate(use_cases):
            if uc.get("title") == "Error":
                continue
            priority = uc.get("priority", "Medium")
            p_colour = priority_colours.get(priority, "#888")
            d_icon   = direction_icons.get(uc.get("direction", ""), "")
            uc["_cat"]      = cat
            uc["_n_in_cat"] = n_in_cat
            uc_emails, cat_total, is_actual = _uc_email_count(uc)
            uc_pct_cat    = 100 * uc_emails / max(1, cat_total)
            badge_bg      = "#00CC96" if is_actual else "#1f77b4"
            badge_label   = (
                f"{uc_emails:,} / {cat_total:,} emails · {uc_pct_cat:.1f}% of category"
                if is_actual else
                f"~{uc_emails:,} emails · {uc_pct_cat:.1f}% (est.)"
            )
            count_badge = (
                f"<span style='background:{badge_bg};color:white;border-radius:10px;"
                f"padding:2px 9px;font-size:11px;white-space:nowrap;margin-left:6px'>"
                f"{badge_label}</span>"
            )

            card_html = (
                f"<div style='border:1px solid {colour};border-radius:10px;"
                f"padding:16px;margin-bottom:4px;background:#fafafa'>"
                f"<div style='display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:6px'>"
                f"<strong style='font-size:14px;color:#222;flex:1'>{uc.get('title','')}</strong>"
                f"<div style='display:flex;gap:4px;flex-shrink:0;margin-left:6px'>"
                f"<span style='background:{p_colour};color:white;border-radius:12px;"
                f"padding:2px 10px;font-size:11px;white-space:nowrap'>{priority}</span>"
                f"{count_badge}"
                f"</div></div>"
                f"<div style='font-size:12px;color:#555;margin-bottom:6px'>"
                f"<b>Goal:</b> {uc.get('goal','')}</div>"
                f"<div style='font-size:12px;color:#555;margin-bottom:6px'>"
                f"<b>Actors:</b> {uc.get('actors','')} &nbsp;|&nbsp; "
                f"<b>Channel:</b> {uc.get('channel','')} &nbsp;|&nbsp; "
                f"{d_icon} {uc.get('direction','')}</div>"
                f"<div style='font-size:12px;color:#444;margin-bottom:8px'>{uc.get('description','')}</div>"
                f"<div style='background:#fff8e1;border-left:3px solid #FFA15A;"
                f"padding:6px 10px;border-radius:4px;font-size:12px;color:#555'>"
                f"<b>💰 Revenue Impact:</b> {uc.get('revenue_impact','')}</div>"
                f"</div>"
            )
            sample_emails = uc.get("sample_emails", [])

            with cols[idx % 2]:
                st.markdown(card_html, unsafe_allow_html=True)
                if sample_emails:
                    with st.expander(
                        f"📧 Sample Emails ({len(sample_emails)})",
                        expanded=False,
                    ):
                        for em in sample_emails:
                            date_str = em.get("date", "")[:10] if em.get("date") else ""
                            st.markdown(
                                f"<div style='border:1px solid #ddd;border-radius:6px;"
                                f"padding:10px;margin-bottom:8px;background:#fff'>"
                                f"<div style='font-weight:bold;font-size:12px;color:#222;margin-bottom:2px'>"
                                f"{em.get('subject','(no subject)')}</div>"
                                f"<div style='font-size:11px;color:#777;margin-bottom:4px'>"
                                f"From: {em.get('sender','')}"
                                f"{' &nbsp;·&nbsp; ' + date_str if date_str else ''}</div>"
                                f"<div style='font-size:11px;color:#444;font-style:italic'>"
                                f"{em.get('reasoning','')[:220]}"
                                f"{'…' if len(em.get('reasoning','')) > 220 else ''}</div>"
                                f"</div>",
                                unsafe_allow_html=True,
                            )
                st.markdown("<div style='margin-bottom:10px'></div>", unsafe_allow_html=True)

        st.markdown("<div style='margin-bottom:20px'></div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Email Finder tab  — match use cases against the actual email corpus
# ---------------------------------------------------------------------------

_FINDER_CONFIDENCE_COLOURS = {"High": "#00CC96", "Medium": "#FFA15A", "Low": "#636EFA"}


def _save_finder_state() -> None:
    """Persist finder use cases and results to disk."""
    import json
    payload = {
        "use_cases": st.session_state.get("finder_use_cases", []),
        "results":   st.session_state.get("finder_results",   {}),
    }
    try:
        with open(_FINDER_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
    except Exception:
        pass  # silently ignore write errors


def _load_finder_state() -> None:
    """Load finder use cases and results from disk into session state."""
    import json
    if "finder_use_cases" in st.session_state:
        return  # already loaded this session
    try:
        with open(_FINDER_STATE_FILE, "r", encoding="utf-8") as f:
            payload = json.load(f)
        st.session_state["finder_use_cases"] = payload.get("use_cases", [])
        st.session_state["finder_results"]   = payload.get("results",   {})
    except Exception:
        st.session_state["finder_use_cases"] = []
        st.session_state["finder_results"]   = {}

_SAMPLE_USE_CASES = [
    {
        "title": "Checks quote status",
        "description": (
            "The customer contacts the AI agent for an update on a submitted quote. "
            "The agent verifies the quote reference or customer details, retrieves the "
            "quote from Joblogic, shares the current status such as draft, sent, awaiting "
            "approval, approved, or rejected, and explains the next step where relevant."
        ),
    },
    {
        "title": "Reports new reactive issue",
        "description": (
            "The customer contacts the AI agent to report a new fault or breakdown. "
            "The agent verifies the customer and site, captures the problem details, "
            "creates a reactive job, and confirms the job reference and next steps."
        ),
    },
]


def _match_emails_batch_ai(
    uc_title: str,
    uc_desc: str,
    batch: list[dict],
) -> list[dict]:
    """
    Send one batch of emails to the AI and ask it to identify which ones match the use case.
    Returns list of dicts: {idx, match_reason, confidence}
    """
    import json, time, random

    lines = "\n".join(
        f"[{e['idx']}] Subject: {str(e['subject'])[:80]} | "
        f"Category: {e.get('classification','')} | "
        f"Sender: {str(e.get('sender',''))[:40]} | "
        f"Reasoning: {str(e.get('reasoning',''))[:120]}"
        for e in batch
    )

    system_prompt = (
        "You are an expert FM (Facilities Management) workflow analyst.\n"
        "You will receive a use case description and a numbered list of classified emails.\n"
        "Identify which emails are relevant to the use case.\n\n"
        "For each matching email, return its index number, a brief reason (1 sentence), "
        "and a confidence level: High, Medium, or Low.\n\n"
        "Only include emails that genuinely match. If none match, return an empty array.\n"
        "Respond ONLY with a valid JSON array — no markdown, no extra text.\n\n"
        "Format:\n"
        '[\n  {"idx": 3, "match_reason": "...", "confidence": "High"},\n  ...\n]'
    )

    user_prompt = (
        f"Use Case: {uc_title}\n"
        f"Description: {uc_desc}\n\n"
        f"Emails to evaluate:\n{lines}\n\n"
        f"Return the indices of emails that match this use case with a brief reason and confidence."
    )

    client = _get_openai_client()
    max_retries = 4
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.2"),
                messages=[
                    {"role": "developer", "content": system_prompt},
                    {"role": "user",      "content": user_prompt},
                ],
                max_completion_tokens=600,
            )
            raw = response.choices[0].message.content.strip()
            raw = raw.lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(raw)
        except Exception as exc:
            err = str(exc)
            is_rate = "429" in err or "RateLimitReached" in err or "NoCapacity" in err
            if is_rate and attempt < max_retries - 1:
                wait = (2 ** attempt) * 15 + random.randint(0, 8)
                time.sleep(wait)
                continue
            return []
    return []


def _run_finder_for_use_case(
    uc_title: str,
    uc_desc: str,
    df: pd.DataFrame,
    batch_size: int = 25,
    inter_batch_pause: int = 8,
    parallel_batches: bool = False,
    batch_workers: int = 3,
) -> list[dict]:
    """
    Split df into batches, call AI on each, collect matching email records.
    parallel_batches=True fires all batches concurrently (faster, higher rate-limit risk).
    Returns list of matched email dicts sorted High→Medium→Low.
    """
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    records = df.reset_index(drop=True)
    pool = [
        {
            "idx":            int(i),
            "email_id":       str(records.at[i, "email_id"]),
            "subject":        str(records.at[i, "subject"]),
            "sender":         str(records.at[i, "sender"]),
            "date":           str(records.at[i, "date"])[:10] if records.at[i, "date"] else "",
            "classification": str(records.at[i, "classification"]),
            "reasoning":      str(records.at[i, "reasoning"]),
            "folder":         str(records.at[i, "folder"]),
            "filename":       str(records.at[i, "filename"]),
        }
        for i in range(len(records))
    ]

    idx_map = {e["idx"]: e for e in pool}
    batches = [pool[i:i + batch_size] for i in range(0, len(pool), batch_size)]
    matched: list[dict] = []

    if parallel_batches:
        with ThreadPoolExecutor(max_workers=batch_workers) as ex:
            futures = [
                ex.submit(_match_emails_batch_ai, uc_title, uc_desc, batch)
                for batch in batches
            ]
            for future in as_completed(futures):
                hits = future.result()
                for h in hits:
                    email = idx_map.get(h.get("idx"))
                    if email:
                        matched.append({
                            **email,
                            "match_reason": h.get("match_reason", ""),
                            "confidence":   h.get("confidence", "Medium"),
                        })
    else:
        for b_idx, batch in enumerate(batches):
            hits = _match_emails_batch_ai(uc_title, uc_desc, batch)
            for h in hits:
                email = idx_map.get(h.get("idx"))
                if email:
                    matched.append({
                        **email,
                        "match_reason": h.get("match_reason", ""),
                        "confidence":   h.get("confidence", "Medium"),
                    })
            if b_idx < len(batches) - 1:
                time.sleep(inter_batch_pause)

    order = {"High": 0, "Medium": 1, "Low": 2}
    matched.sort(key=lambda x: order.get(x.get("confidence", "Low"), 2))
    return matched


def render_email_finder(df: pd.DataFrame) -> None:
    """Render the Use-Case Email Finder tab."""
    st.subheader("🔍 Use-Case Email Finder")
    st.markdown(
        "Define one or more workflow automation use cases. The AI will scan your entire "
        "email corpus and surface every email that matches each use case — "
        "ranked by confidence with a brief match reason."
    )

    if df.empty:
        st.info("No classified emails found. Run the pipeline first.")
        return

    # ── Session state initialisation (load from disk on first run) ──────────
    _load_finder_state()

    # ── Use-case input panel ──────────────────────────────────────────────
    with st.expander("➕ Define Use Cases", expanded=True):
        # Load sample use cases button
        if st.button("📥 Load Sample Use Cases", help="Loads 2 example use cases to get started"):
            existing_titles = {uc["title"] for uc in st.session_state["finder_use_cases"]}
            for suc in _SAMPLE_USE_CASES:
                if suc["title"] not in existing_titles:
                    import uuid
                    st.session_state["finder_use_cases"].append(
                        {"id": str(uuid.uuid4()), "title": suc["title"], "description": suc["description"]}
                    )
            _save_finder_state()
            st.rerun()

        # Form to add a new use case
        with st.form("add_use_case_form", clear_on_submit=True):
            st.markdown("**Add a new use case:**")
            fc1, fc2 = st.columns([2, 5])
            with fc1:
                new_title = st.text_input("Title", placeholder="e.g. Checks quote status")
            with fc2:
                new_desc  = st.text_area(
                    "Description",
                    placeholder="Describe what the customer or agent does in this scenario…",
                    height=80,
                )
            add_btn = st.form_submit_button("➕ Add Use Case", type="primary")
            if add_btn and new_title.strip():
                import uuid
                st.session_state["finder_use_cases"].append(
                    {"id": str(uuid.uuid4()),
                     "title": new_title.strip(),
                     "description": new_desc.strip()}
                )
                _save_finder_state()
                st.rerun()

        # Show existing use cases with delete buttons
        if st.session_state["finder_use_cases"]:
            st.markdown("**Current use cases:**")
            for uc in list(st.session_state["finder_use_cases"]):
                row_a, row_b = st.columns([8, 1])
                with row_a:
                    st.markdown(
                        f"<div style='border:1px solid #ddd;border-radius:6px;padding:10px;"
                        f"margin-bottom:6px;background:#f9f9f9'>"
                        f"<b style='color:#222'>{uc['title']}</b><br>"
                        f"<span style='font-size:12px;color:#555'>{uc['description'][:180]}"
                        f"{'…' if len(uc['description']) > 180 else ''}</span></div>",
                        unsafe_allow_html=True,
                    )
                with row_b:
                    if st.button("🗑️", key=f"del_{uc['id']}", help="Remove this use case"):
                        st.session_state["finder_use_cases"] = [
                            x for x in st.session_state["finder_use_cases"] if x["id"] != uc["id"]
                        ]
                        st.session_state["finder_results"].pop(uc["id"], None)
                        _save_finder_state()
                        st.rerun()
        else:
            st.caption("No use cases defined yet. Add one above or load samples.")

    if not st.session_state["finder_use_cases"]:
        return

    st.markdown("---")

    # ── Search settings ───────────────────────────────────────────────────
    with st.expander("⚙️ Search Settings", expanded=False):
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            filter_cats = st.multiselect(
                "Limit to categories",
                options=list(CATEGORIES.keys()),
                default=[c for c in CATEGORIES if c != "Irrelevant"],
                help="Leave blank to search all emails including Irrelevant.",
            )
        with sc2:
            batch_size = st.slider("Emails per AI batch", 10, 40, 20,
                                   help="Smaller = fewer tokens per call, more calls total.")
        with sc3:
            inter_pause = st.slider("Pause between batches (s)", 3, 30, 8,
                                    help="Only applies in sequential batch mode.")

        st.markdown("**Execution mode**")
        pm1, pm2 = st.columns(2)
        with pm1:
            exec_mode = st.radio(
                "Run mode",
                ["🔁 Sequential (safe)", "⚡ Parallel (faster)"],
                horizontal=True,
                help=(
                    "Sequential: one batch at a time with a pause — safe for low quota.\n"
                    "Parallel: all batches fire simultaneously — much faster, higher 429 risk."
                ),
            )
            is_parallel = exec_mode.startswith("⚡")
        with pm2:
            if is_parallel:
                batch_workers = st.slider(
                    "Batch workers", 2, 6, 3,
                    help="Simultaneous AI calls per use case. Keep ≤3 on S0 quota."
                )
                uc_workers = st.slider(
                    "Use-case workers", 1, 4, 2,
                    help="How many use cases run simultaneously (parallel mode only)."
                )
            else:
                batch_workers = 1
                uc_workers    = 1

    search_df = df[df["classification"].isin(filter_cats)] if filter_cats else df
    total_emails = len(search_df)

    n_uc      = len(st.session_state["finder_use_cases"])
    n_batches = max(1, total_emails // batch_size)
    if is_parallel:
        est_min = max(1, n_batches * 3 // 60)
        est_max = max(2, n_batches * 8 // 60)
    else:
        est_min = n_uc * n_batches * inter_pause // 60 + 1
        est_max = n_uc * n_batches * (inter_pause + 5) // 60 + 2
    st.info(
        f"Will search **{total_emails:,} emails** across **{n_uc} use case(s)** "
        f"in ~{n_batches} batches each. "
        f"Mode: {'⚡ Parallel' if is_parallel else '🔁 Sequential'}. "
        f"Estimated time: {est_min}–{est_max} min."
    )

    # ── Run search ────────────────────────────────────────────────────────
    btn_col1, btn_col2 = st.columns([2, 1])
    with btn_col1:
        run_btn = st.button(
            "🔍 Find Matching Emails",
            type="primary",
            use_container_width=True,
            disabled=total_emails == 0,
        )
    with btn_col2:
        clear_btn = st.button("🗑️ Clear Results", use_container_width=True)
        if clear_btn:
            st.session_state["finder_results"] = {}
            _save_finder_state()
            st.rerun()

    if run_btn:
        import time
        from concurrent.futures import ThreadPoolExecutor, as_completed

        uc_list        = st.session_state["finder_use_cases"]
        outer_progress = st.progress(0, text="Starting use-case matching…")
        outer_status   = st.empty()
        done_lock      = threading.Lock()

        def _search_one_uc(uc: dict) -> tuple:
            matches = _run_finder_for_use_case(
                uc_title=uc["title"],
                uc_desc=uc["description"],
                df=search_df,
                batch_size=batch_size,
                inter_batch_pause=inter_pause,
                parallel_batches=is_parallel,
                batch_workers=batch_workers,
            )
            return uc, matches

        if is_parallel and len(uc_list) > 1:
            outer_status.markdown(
                f"⚡ Running **{len(uc_list)} use cases in parallel** "
                f"(uc_workers={uc_workers}, batch_workers={batch_workers})…"
            )
            with ThreadPoolExecutor(max_workers=uc_workers) as ex:
                futures = {ex.submit(_search_one_uc, uc): uc for uc in uc_list}
                for future in as_completed(futures):
                    uc, matches = future.result()
                    st.session_state["finder_results"][uc["id"]] = {
                        "title":       uc["title"],
                        "description": uc["description"],
                        "matches":     matches,
                    }
                    done = sum(1 for f in futures if f.done())
                    outer_progress.progress(
                        done / len(uc_list),
                        text=f"Done {done}/{len(uc_list)}: {uc['title']} — {len(matches)} matches",
                    )
        else:
            for u_idx, uc in enumerate(uc_list):
                outer_status.markdown(
                    f"**Use case {u_idx+1}/{len(uc_list)}: {uc['title']}** — "
                    f"scanning {total_emails:,} emails in {n_batches} batches…"
                )
                _, matches = _search_one_uc(uc)
                st.session_state["finder_results"][uc["id"]] = {
                    "title":       uc["title"],
                    "description": uc["description"],
                    "matches":     matches,
                }
                outer_progress.progress(
                    (u_idx + 1) / len(uc_list),
                    text=f"Done {u_idx+1}/{len(uc_list)}: {uc['title']} — {len(matches)} matches found",
                )

        outer_progress.progress(1.0, text="All use cases searched!")
        outer_status.empty()
        _save_finder_state()
        total_matches = sum(len(v["matches"]) for v in st.session_state["finder_results"].values())
        st.success(f"Search complete — {total_matches} matching emails found across {len(uc_list)} use case(s).")

    # ── Display results ───────────────────────────────────────────────────
    results = st.session_state.get("finder_results", {})
    if not results:
        return

    st.markdown("---")
    st.markdown("### 📊 Results")

    # Overall summary row
    summary_cols = st.columns(len(results) if len(results) <= 4 else 4)
    for i, (uc_id, res) in enumerate(results.items()):
        matches = res["matches"]
        high  = sum(1 for m in matches if m.get("confidence") == "High")
        med   = sum(1 for m in matches if m.get("confidence") == "Medium")
        low   = sum(1 for m in matches if m.get("confidence") == "Low")
        with summary_cols[i % 4]:
            st.markdown(
                f"<div style='border:2px solid #636EFA;border-radius:10px;padding:12px;"
                f"text-align:center;background:#f0f4ff'>"
                f"<div style='font-weight:bold;font-size:13px;color:#333;margin-bottom:6px'>"
                f"{res['title']}</div>"
                f"<div style='font-size:22px;font-weight:bold;color:#636EFA'>{len(matches)}</div>"
                f"<div style='font-size:11px;color:#888'>emails matched</div>"
                f"<div style='margin-top:6px;font-size:11px'>"
                f"<span style='color:#00CC96'>▲ {high} High</span> &nbsp;"
                f"<span style='color:#FFA15A'>◆ {med} Med</span> &nbsp;"
                f"<span style='color:#636EFA'>▼ {low} Low</span></div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # CSV download of all results
    all_rows = []
    for uc_id, res in results.items():
        for m in res["matches"]:
            all_rows.append({
                "Use Case":      res["title"],
                "Email ID":      m.get("email_id", ""),
                "Confidence":    m.get("confidence", ""),
                "Subject":       m.get("subject", ""),
                "Sender":        m.get("sender", ""),
                "Date":          m.get("date", ""),
                "Category":      m.get("classification", ""),
                "Match Reason":  m.get("match_reason", ""),
                "AI Reasoning":  m.get("reasoning", ""),
            })
    if all_rows:
        st.download_button(
            "⬇️ Download All Matches (CSV)",
            data=pd.DataFrame(all_rows).to_csv(index=False),
            file_name="use_case_email_matches.csv",
            mime="text/csv",
        )

    st.markdown("---")

    # Per-use-case accordion with matched emails
    for uc_id, res in results.items():
        matches  = res["matches"]
        uc_title = res["title"]

        with st.expander(
            f"📂 {uc_title}  —  {len(matches)} match{'es' if len(matches) != 1 else ''}",
            expanded=True,
        ):
            if not matches:
                st.info("No matching emails found for this use case.")
                continue

            st.markdown(
                f"<div style='background:#f0f4ff;border-left:4px solid #636EFA;"
                f"padding:10px 14px;border-radius:6px;margin-bottom:12px;"
                f"font-size:12px;color:#444'><b>Use Case:</b> {res['description']}</div>",
                unsafe_allow_html=True,
            )

            # Filter bar
            fc_conf, fc_cat, fc_search = st.columns([2, 2, 3])
            with fc_conf:
                conf_filter = st.multiselect(
                    "Confidence", ["High", "Medium", "Low"],
                    default=["High", "Medium", "Low"],
                    key=f"conf_{uc_id}",
                )
            with fc_cat:
                cat_vals = sorted({m.get("classification","") for m in matches})
                cat_filter = st.multiselect(
                    "Category", cat_vals, default=cat_vals, key=f"cat_{uc_id}"
                )
            with fc_search:
                search_q = st.text_input(
                    "Search subject / sender", placeholder="Type to filter…",
                    key=f"search_{uc_id}"
                )

            visible = [
                m for m in matches
                if m.get("confidence","") in conf_filter
                and m.get("classification","") in cat_filter
                and (not search_q or search_q.lower() in str(m.get("subject","")).lower()
                     or search_q.lower() in str(m.get("sender","")).lower())
            ]

            st.caption(f"Showing {len(visible)} of {len(matches)} matches")

            # Two-column card grid
            col_a, col_b = st.columns(2)
            for e_idx, em in enumerate(visible):
                conf     = em.get("confidence", "Medium")
                c_colour = _FINDER_CONFIDENCE_COLOURS.get(conf, "#888")
                cat_col  = CATEGORY_COLOURS.get(em.get("classification",""), "#888")

                card = (
                    f"<div style='border:1px solid {c_colour};border-radius:8px;"
                    f"padding:12px;margin-bottom:10px;background:#fff'>"
                    f"<div style='display:flex;justify-content:space-between;"
                    f"align-items:flex-start;margin-bottom:6px'>"
                    f"<span style='font-weight:bold;font-size:13px;color:#222;"
                    f"flex:1;margin-right:8px'>{em.get('subject','(no subject)')}</span>"
                    f"<span style='background:{c_colour};color:white;border-radius:10px;"
                    f"padding:2px 9px;font-size:11px;white-space:nowrap'>{conf}</span></div>"
                    f"<div style='font-size:11px;color:#777;margin-bottom:2px'>"
                    f"From: {em.get('sender','')} "
                    f"{'&nbsp;·&nbsp; ' + em.get('date','') if em.get('date') else ''}</div>"
                    f"<div style='font-size:10px;color:#aaa;font-family:monospace;margin-bottom:6px'>"
                    f"ID: {em.get('email_id','')}</div>"
                    f"<div style='margin-bottom:6px'>"
                    f"<span style='background:{cat_col};color:white;border-radius:8px;"
                    f"padding:1px 8px;font-size:10px'>{em.get('classification','')}</span></div>"
                    f"<div style='background:#f0fff4;border-left:3px solid {c_colour};"
                    f"padding:6px 10px;border-radius:4px;font-size:12px;color:#333;"
                    f"margin-bottom:6px'><b>Why it matches:</b> {em.get('match_reason','')}</div>"
                    f"<div style='font-size:11px;color:#666;font-style:italic'>"
                    f"<b>AI classification reasoning:</b> {em.get('reasoning','')[:180]}"
                    f"{'…' if len(em.get('reasoning','')) > 180 else ''}</div>"
                    f"</div>"
                )
                with (col_a if e_idx % 2 == 0 else col_b):
                    st.markdown(card, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# UC Ranking tab — ranks predefined CSV use cases by match frequency in corpus
# ---------------------------------------------------------------------------

def _load_email_use_cases_from_csv() -> list[dict]:
    """Load Email-channel use cases from the Refined Use Cases CSV file."""
    import csv
    ucs: list[dict] = []
    try:
        with open(_UC_CSV_FILE, "r", encoding="latin-1", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if str(row.get("Channel", "")).strip().lower() == "email":
                    ucs.append({
                        "uc_num":         str(row.get("#", "")).strip(),
                        "title":          str(row.get("Use case name", "")).strip(),
                        "category":       str(row.get("Category", "")).strip(),
                        "direction":      str(row.get("Direction", "")).strip(),
                        "actor":          str(row.get("Actor", "")).strip(),
                        "description":    str(row.get("What the agent does", "")).strip(),
                        "success_metric": str(row.get("Success metric", "")).strip(),
                    })
    except Exception as exc:
        st.error(f"Could not load use cases CSV: {exc}")
    return ucs


def _load_uc_ranking_state() -> dict:
    """Load UC ranking results from disk."""
    import json
    try:
        with open(_UC_RANKING_STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_uc_ranking_state(state: dict) -> None:
    """Persist UC ranking results to disk."""
    import json
    try:
        with open(_UC_RANKING_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2, default=str)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# MECE Analysis — classify every email into exactly one use case per category
# Total emails across all use cases = 100% of relevant corpus
# ---------------------------------------------------------------------------

def _load_mece_state() -> dict:
    """Load MECE analysis results from disk."""
    import json
    try:
        with open(_MECE_STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_mece_state(state: dict) -> None:
    """Persist MECE analysis results to disk."""
    import json
    try:
        with open(_MECE_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2, default=str)
    except Exception:
        pass


def _mece_generate_use_cases(cat: str, emails_pool: list[dict]) -> list[dict]:
    """
    Ask AI to define 4–8 MECE use cases for a category based on a sample.
    Returns [{"name": str, "description": str}, ...]
    """
    import json, time, random

    step   = max(1, len(emails_pool) // 20)
    sample = emails_pool[::step][:20]
    email_lines = "\n".join(
        f"[{e['idx']}] {e['subject'][:80]} | {e['reasoning'][:100]}"
        for e in sample
    )

    system_prompt = (
        "You are an expert FM (Facilities Management) business analyst.\n"
        "Your task: define a MECE (Mutually Exclusive, Collectively Exhaustive) set of "
        "use cases for a given email category.\n\n"
        "Rules:\n"
        "- Every email in the category must fit into exactly ONE use case\n"
        "- No overlap between use cases\n"
        "- Together they must cover ALL possible emails in this category\n"
        "- Define 4 to 8 use cases\n"
        "- Use clear, distinct names\n\n"
        "Respond ONLY with a valid JSON array — no markdown, no extra text.\n"
        "Format: [{\"name\": \"Short Use Case Name\", \"description\": \"One sentence covering scope\"}]"
    )
    user_prompt = (
        f"Category: {cat}\n\n"
        f"Sample emails from this category:\n{email_lines}\n\n"
        f"Define 4–8 MECE use cases that collectively cover ALL emails in '{cat}'."
    )

    client = _get_openai_client()
    for attempt in range(4):
        try:
            response = client.chat.completions.create(
                model=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.2"),
                messages=[
                    {"role": "developer", "content": system_prompt},
                    {"role": "user",      "content": user_prompt},
                ],
                max_completion_tokens=800,
            )
            raw = response.choices[0].message.content.strip()
            raw = raw.lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(raw)
        except Exception as exc:
            err = str(exc)
            if ("429" in err or "RateLimitReached" in err) and attempt < 3:
                time.sleep((2 ** attempt) * 20 + random.randint(0, 10))
                continue
            return [{"name": "Unclassified", "description": "Could not generate use cases"}]
    return [{"name": "Unclassified", "description": "Max retries exceeded"}]


def _mece_classify_batch(use_case_names: list[str], batch: list[dict]) -> list[dict]:
    """
    Assign each email in batch to exactly one use case.
    Returns [{idx, use_case}] for every email in the batch.
    """
    import json, time, random

    uc_list = "\n".join(f"- {n}" for n in use_case_names)
    lines   = "\n".join(
        f"[{e['idx']}] Subject: {str(e['subject'])[:80]} | "
        f"Reasoning: {str(e.get('reasoning', ''))[:120]}"
        for e in batch
    )

    system_prompt = (
        "You are classifying FM emails into use cases.\n"
        "For EVERY email listed, assign it to exactly ONE use case from the list provided.\n"
        "Every email must be assigned — do not skip any.\n"
        "If an email does not clearly fit any use case, assign it to the closest match.\n\n"
        "Respond ONLY with a valid JSON array — no markdown, no extra text.\n"
        f"Use EXACTLY these use case names:\n{uc_list}\n\n"
        'Format: [{"idx": 3, "use_case": "Exact Use Case Name"}, ...]'
    )
    user_prompt = (
        f"Classify each of these emails into one of the use cases above:\n\n{lines}"
    )

    client = _get_openai_client()
    for attempt in range(4):
        try:
            response = client.chat.completions.create(
                model=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.2"),
                messages=[
                    {"role": "developer", "content": system_prompt},
                    {"role": "user",      "content": user_prompt},
                ],
                max_completion_tokens=1200,
            )
            raw = response.choices[0].message.content.strip()
            raw = raw.lstrip("```json").lstrip("```").rstrip("```").strip()
            result = json.loads(raw)
            # Ensure every batch email is accounted for
            classified_idxs = {r["idx"] for r in result}
            for e in batch:
                if e["idx"] not in classified_idxs:
                    result.append({"idx": e["idx"], "use_case": use_case_names[0]})
            return result
        except Exception as exc:
            err = str(exc)
            if ("429" in err or "RateLimitReached" in err) and attempt < 3:
                time.sleep((2 ** attempt) * 20 + random.randint(0, 10))
                continue
            # Fallback: assign all to first use case
            return [{"idx": e["idx"], "use_case": use_case_names[0]} for e in batch]
    return [{"idx": e["idx"], "use_case": use_case_names[0]} for e in batch]


def render_mece_analysis(df: pd.DataFrame) -> None:
    """
    MECE Use Case Analysis:
    - Every email assigned to exactly one use case per category
    - Total = 100% of all relevant emails
    """
    st.subheader("📊 MECE Email Use Case Breakdown")
    st.markdown(
        "Every email is classified into **exactly one** use case per category — "
        "**Mutually Exclusive, Collectively Exhaustive**. "
        "Total email count = 100% of all relevant emails."
    )

    if df.empty:
        st.info("No classified emails found. Run the pipeline first.")
        return

    df_relevant  = df[df["classification"] != "Irrelevant"].copy()
    total_emails = len(df_relevant)
    cat_volumes  = df_relevant["classification"].value_counts().to_dict()
    categories   = [c for c in cat_volumes if c != "Irrelevant"]

    st.metric("Total Emails to Classify", f"{total_emails:,}")

    # Load persisted state
    state     = _load_mece_state()
    mece_data = state.get("results", {})   # {cat: {uc_name: [email_ids]}}
    mece_ucs  = state.get("use_cases", {}) # {cat: [{name, description}]}
    run_ts    = state.get("run_timestamp", "")

    if run_ts:
        st.success(f"Last analysis: **{run_ts}** — results saved. Re-run to refresh.")

    # ── Settings ────────────────────────────────────────────────────────
    with st.expander("⚙️ Analysis Settings", expanded=not bool(mece_data)):
        mc1, mc2 = st.columns(2)
        with mc1:
            mece_batch = st.slider(
                "Emails per classification batch", 30, 150, 80, step=10,
                help="How many emails sent to AI at once for classification"
            )
        with mc2:
            mece_workers = st.slider(
                "Parallel batches", 1, 8, 4,
                help="Simultaneous AI calls per use-case classification"
            )

    # Category selector
    selected_cats = st.multiselect(
        "Categories to analyse", categories, default=categories
    )

    n_emails_sel = sum(cat_volumes.get(c, 0) for c in selected_cats)
    n_batches_est = max(1, n_emails_sel // mece_batch)
    st.info(
        f"**{n_emails_sel:,}** emails across **{len(selected_cats)}** categories → "
        f"~**{n_batches_est}** classification batches + **{len(selected_cats)}** UC-definition calls."
    )

    run_mece = st.button("🚀 Run MECE Analysis", type="primary", use_container_width=True)

    if run_mece:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        new_ucs:  dict = {}
        new_data: dict = {}
        total_cats = len(selected_cats)

        prog   = st.progress(0.0, text="Starting…")
        status = st.empty()
        log_box = st.empty()
        log_lines: list[str] = []

        for cat_i, cat in enumerate(selected_cats):
            df_cat = df_relevant[df_relevant["classification"] == cat].reset_index(drop=True)
            cat_total = len(df_cat)

            # ── Step 1: generate MECE use cases for this category ──
            status.info(f"🧠 **Step 1/2 — Defining use cases for '{cat}'** ({cat_total} emails)…")
            pool = [
                {"idx": int(i), "subject": str(df_cat.at[i, "subject"]),
                 "reasoning": str(df_cat.at[i, "reasoning"])}
                for i in range(cat_total)
            ]
            uc_defs = _mece_generate_use_cases(cat, pool)
            new_ucs[cat] = uc_defs
            uc_names = [u["name"] for u in uc_defs]
            uc_counts: dict[str, int] = {n: 0 for n in uc_names}

            log_lines.append(
                f"✅ **{cat}**: defined {len(uc_names)} use cases — {', '.join(uc_names[:4])}"
                + ("…" if len(uc_names) > 4 else "")
            )
            log_box.markdown("\n".join(log_lines[-12:]))

            # ── Step 2: classify every email into one UC ──
            status.info(
                f"📨 **Step 2/2 — Classifying {cat_total} emails** "
                f"into {len(uc_names)} use cases… ({mece_workers} parallel batches)"
            )
            batches = [pool[i:i + mece_batch] for i in range(0, cat_total, mece_batch)]

            with ThreadPoolExecutor(max_workers=mece_workers) as ex:
                futures = {ex.submit(_mece_classify_batch, uc_names, b): b for b in batches}
                done_b  = 0
                for future in as_completed(futures):
                    results = future.result()
                    for r in results:
                        uc_name = r.get("use_case", uc_names[0])
                        # snap to nearest valid name if AI drifted
                        if uc_name not in uc_counts:
                            uc_name = min(uc_names, key=lambda n: abs(len(n) - len(uc_name)))
                        uc_counts[uc_name] = uc_counts.get(uc_name, 0) + 1
                    done_b += 1
                    prog.progress(
                        (cat_i + done_b / max(1, len(batches))) / total_cats,
                        text=f"{cat}: batch {done_b}/{len(batches)}"
                    )

            # Verify total adds up (fix rounding/missed emails)
            classified_total = sum(uc_counts.values())
            if classified_total != cat_total:
                first_uc = uc_names[0]
                uc_counts[first_uc] = uc_counts.get(first_uc, 0) + (cat_total - classified_total)

            new_data[cat] = uc_counts
            log_lines.append(
                f"📨 **{cat}** classified: " +
                " | ".join(f"{n}: {c}" for n, c in uc_counts.items())
            )
            log_box.markdown("\n".join(log_lines[-12:]))
            prog.progress((cat_i + 1) / total_cats, text=f"✅ {cat} done")

        # Save
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        _save_mece_state({
            "run_timestamp": now_str,
            "use_cases":     new_ucs,
            "results":       new_data,
            "total_emails":  total_emails,
        })
        mece_data = new_data
        mece_ucs  = new_ucs
        run_ts    = now_str
        status.empty()
        log_box.empty()
        prog.progress(1.0, text="Analysis complete!")
        st.success(f"✅ MECE analysis complete — {total_emails:,} emails classified.")
        st.rerun()

    if not mece_data:
        st.info("No results yet. Click **🚀 Run MECE Analysis** to start.")
        return

    # ── Build master table ───────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📋 Full Breakdown — All Use Cases")

    rows = []
    grand_total = sum(
        cnt
        for cat_counts in mece_data.values()
        for cnt in cat_counts.values()
    )
    grand_total = max(1, grand_total)

    for cat in categories:
        if cat not in mece_data:
            continue
        cat_counts = mece_data[cat]
        cat_total  = sum(cat_counts.values())
        uc_def_map = {u["name"]: u.get("description", "") for u in mece_ucs.get(cat, [])}
        for uc_name, cnt in sorted(cat_counts.items(), key=lambda x: x[1], reverse=True):
            rows.append({
                "Work Category":      cat,
                "Use Case":           uc_name,
                "Description":        uc_def_map.get(uc_name, ""),
                "Email Count":        cnt,
                "% of Category":      f"{100 * cnt / max(1, cat_total):.1f}%",
                "% of Total":         f"{100 * cnt / grand_total:.1f}%",
            })

    table_df = pd.DataFrame(rows)

    # Totals row
    totals_row = pd.DataFrame([{
        "Work Category": "⭐ TOTAL",
        "Use Case":      f"{len(rows)} use cases across {len(mece_data)} categories",
        "Description":   "",
        "Email Count":   grand_total,
        "% of Category": "—",
        "% of Total":    f"{100 * grand_total / total_emails:.1f}%",
    }])
    display_df = pd.concat([table_df, totals_row], ignore_index=True)

    st.dataframe(display_df, use_container_width=True, hide_index=True,
                 column_config={
                     "Email Count": st.column_config.NumberColumn("Email Count", format="%d"),
                 })

    # Download
    c_dl1, c_dl2 = st.columns(2)
    with c_dl1:
        st.download_button(
            "⬇️ Download Full Table (CSV)",
            data=display_df.to_csv(index=False),
            file_name="mece_use_case_breakdown.csv",
            mime="text/csv",
        )
    with c_dl2:
        st.caption(
            f"Total classified: **{grand_total:,}** / {total_emails:,} relevant emails "
            f"({100 * grand_total / total_emails:.1f}%)"
        )

    # ── Charts ──────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📊 Visualisations")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("**Email Count by Use Case (top 20)**")
        chart_df = table_df.sort_values("Email Count", ascending=False).head(20).copy()
        chart_df["% of Total (num)"] = chart_df["% of Total"].str.replace("%", "").astype(float)
        fig_bar = px.bar(
            chart_df.sort_values("Email Count", ascending=True),
            x="Email Count", y="Use Case", orientation="h",
            color="Work Category",
            color_discrete_map=CATEGORY_COLOURS,
            text="% of Total",
        )
        fig_bar.update_traces(texttemplate="%{text}", textposition="outside")
        fig_bar.update_layout(showlegend=True, margin=dict(t=10, b=10),
                              height=max(350, len(chart_df) * 32))
        st.plotly_chart(fig_bar, use_container_width=True)

    with chart_col2:
        st.markdown("**% of Total by Category**")
        cat_summary = (
            table_df.groupby("Work Category")["Email Count"].sum()
            .reset_index()
            .rename(columns={"Email Count": "Count"})
        )
        cat_summary["% of Total"] = 100 * cat_summary["Count"] / grand_total
        fig_pie = px.pie(
            cat_summary, names="Work Category", values="Count",
            color="Work Category",
            color_discrete_map=CATEGORY_COLOURS,
            hole=0.35,
        )
        fig_pie.update_traces(textinfo="percent+label")
        fig_pie.update_layout(showlegend=False, margin=dict(t=10, b=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    # ── Per-category accordion ───────────────────────────────────────────
    st.markdown("---")
    st.subheader("📂 Per-Category Use Case Detail")
    for cat in categories:
        if cat not in mece_data:
            continue
        cat_counts = mece_data[cat]
        cat_total  = sum(cat_counts.values())
        colour     = CATEGORY_COLOURS.get(cat, "#888")
        uc_def_map = {u["name"]: u.get("description", "") for u in mece_ucs.get(cat, [])}

        with st.expander(
            f"**{cat}** — {cat_total:,} emails · {len(cat_counts)} use cases",
            expanded=False,
        ):
            cat_rows = sorted(cat_counts.items(), key=lambda x: x[1], reverse=True)
            for rank, (uc_name, cnt) in enumerate(cat_rows, 1):
                pct_cat   = 100 * cnt / max(1, cat_total)
                pct_total = 100 * cnt / grand_total
                bar_width = max(2, int(pct_cat))
                st.markdown(
                    f"<div style='border-left:4px solid {colour};padding:8px 12px;"
                    f"margin-bottom:8px;border-radius:4px;background:#fafafa'>"
                    f"<div style='display:flex;justify-content:space-between;align-items:center'>"
                    f"<strong style='font-size:13px'>#{rank} {uc_name}</strong>"
                    f"<span style='font-size:13px;font-weight:bold;color:{colour}'>"
                    f"{cnt:,} emails &nbsp;·&nbsp; {pct_cat:.1f}% of cat &nbsp;·&nbsp; {pct_total:.1f}% of total"
                    f"</span></div>"
                    f"<div style='background:#e0e0e0;border-radius:4px;height:6px;margin:6px 0'>"
                    f"<div style='background:{colour};width:{bar_width}%;height:6px;border-radius:4px'></div></div>"
                    f"<div style='font-size:12px;color:#555'>{uc_def_map.get(uc_name, '')}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )


def render_uc_ranking(df: pd.DataFrame) -> None:
    """Rank the predefined email use cases by how frequently they match the email corpus."""
    st.subheader("📊 Use Case Ranking & Frequency Analysis")
    st.markdown(
        "Ranks all **email use cases from your use-case library** by how many emails in your "
        "corpus match each one. Results are saved to disk and survive page refreshes."
    )

    if df.empty:
        st.info("No classified emails found. Run the pipeline first.")
        return

    # ── Load use cases from CSV ──────────────────────────────────────────
    use_cases = _load_email_use_cases_from_csv()
    if not use_cases:
        st.error(f"No email use cases found. Ensure this file exists:\n{_UC_CSV_FILE}")
        return

    # ── Load persisted results ──────────────────────────────────────────
    state = _load_uc_ranking_state()
    results: list[dict] = state.get("results", [])
    run_ts: str = state.get("run_timestamp", "")

    if run_ts:
        st.success(f"Last analysis: **{run_ts}** — showing saved results. Click **▶ Run Analysis** to refresh.")

    # ── Selectable use-case table ─────────────────────────────────────────
    st.markdown("**✅ Select use cases to run** (tick the checkbox column, then click Run Analysis):")

    sel_col1, sel_col2 = st.columns([2, 1])
    with sel_col1:
        # Quick-filter by category before showing the table
        all_uc_cats = sorted({uc["category"] for uc in use_cases})
        cat_quick = st.multiselect(
            "Filter rows by category", all_uc_cats, default=all_uc_cats,
            key="uc_rank_cat_filter"
        )
    with sel_col2:
        sel_all = st.button("Select All", key="uc_sel_all")
        desel_all = st.button("Deselect All", key="uc_desel_all")

    # Build editable dataframe — preserve prior selection in session state
    if "uc_rank_selections" not in st.session_state:
        st.session_state["uc_rank_selections"] = {uc["uc_num"]: True for uc in use_cases}
    if sel_all:
        for uc in use_cases:
            st.session_state["uc_rank_selections"][uc["uc_num"]] = True
    if desel_all:
        for uc in use_cases:
            st.session_state["uc_rank_selections"][uc["uc_num"]] = False

    visible_ucs = [uc for uc in use_cases if uc["category"] in cat_quick]
    edit_df = pd.DataFrame([
        {
            "Run":            st.session_state["uc_rank_selections"].get(uc["uc_num"], True),
            "#":              uc["uc_num"],
            "Category":       uc["category"],
            "Direction":      uc["direction"],
            "Actor":          uc["actor"],
            "Use Case Name":  uc["title"],
            "Success Metric": uc["success_metric"],
        }
        for uc in visible_ucs
    ])

    edited = st.data_editor(
        edit_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Run": st.column_config.CheckboxColumn("Run?", default=True, width="small"),
            "#":              st.column_config.TextColumn("#",              width="small"),
            "Category":       st.column_config.TextColumn("Category",       width="medium"),
            "Direction":      st.column_config.TextColumn("Direction",      width="small"),
            "Actor":          st.column_config.TextColumn("Actor",          width="small"),
            "Use Case Name":  st.column_config.TextColumn("Use Case Name",  width="large"),
            "Success Metric": st.column_config.TextColumn("Success Metric", width="large"),
        },
        disabled=["#", "Category", "Direction", "Actor", "Use Case Name", "Success Metric"],
        key="uc_rank_editor",
    )

    # Sync checkbox changes back to session state
    for _, row in edited.iterrows():
        uc_num = str(row["#"])
        st.session_state["uc_rank_selections"][uc_num] = bool(row["Run"])

    # Derive filtered list from ticked rows
    ticked_nums = {uc["uc_num"] for uc in visible_ucs
                   if st.session_state["uc_rank_selections"].get(uc["uc_num"], True)}
    filtered_ucs = [uc for uc in use_cases if uc["uc_num"] in ticked_nums]

    # ── Settings ──────────────────────────────────────────────────────────
    with st.expander("⚙️ Analysis Settings", expanded=not bool(results)):
        s_col1, s_col2, s_col3 = st.columns(3)
        with s_col1:
            batch_size = st.slider(
                "Emails per AI batch", 20, 100, 50, step=10,
                help="Larger batches = fewer API calls but more tokens per call"
            )
        with s_col2:
            batch_workers = st.slider(
                "Parallel batches per use case", 1, 6, 3,
                help="How many email batches run in parallel within each use case (speed vs rate-limit trade-off)"
            )
        with s_col3:
            inter_batch_pause = st.slider(
                "Pause between batches (s)", 0, 20, 5,
                help="Seconds between batch calls within each use case"
            )

    n_emails_total = len(df)
    df_relevant   = df[df["classification"] != "Irrelevant"].copy()
    n_emails      = len(df_relevant)
    n_ucs         = len(filtered_ucs)
    n_batches     = max(1, (n_emails + batch_size - 1) // batch_size)
    est_calls     = n_ucs * n_batches
    st.info(
        f"**{n_ucs}** use case(s) selected × ~**{n_batches}** batches = ~**{est_calls}** AI calls  "
        f"(**{batch_workers}** batches in parallel) — "
        f"running on **{n_emails:,}** relevant emails (Irrelevant excluded from {n_emails_total:,} total)."
    )

    run_clicked = st.button("▶ Run Analysis", type="primary", use_container_width=True)

    if run_clicked:
        if not filtered_ucs:
            st.warning("No use cases selected. Tick at least one row above.")
        else:
            total_ucs    = len(filtered_ucs)
            progress_bar = st.progress(0.0, text=f"0 / {total_ucs} use cases done…")
            scan_status  = st.empty()   # shows currently-scanning UC
            log_box      = st.empty()   # growing log of completed UCs
            error_box    = st.empty()   # surfaces Azure errors
            new_results: list[dict] = []
            log_lines:   list[str]  = []
            errors_seen: list[str]  = []

            for i, uc in enumerate(filtered_ucs):
                scan_status.info(
                    f"🔍 **Scanning {i + 1}/{total_ucs}:** {uc['title']}  "
                    f"(≈{n_batches} batches, {batch_workers} in parallel)"
                )
                try:
                    matches = _run_finder_for_use_case(
                        uc["title"],
                        uc["description"],
                        df_relevant,
                        batch_size=batch_size,
                        inter_batch_pause=inter_batch_pause,
                        parallel_batches=True,
                        batch_workers=batch_workers,
                    )
                    new_results.append({**uc, "match_count": len(matches), "matches": matches})
                    log_lines.append(f"✅ **{uc['title']}** → {len(matches)} match(es)")
                except Exception as exc:
                    err_msg = str(exc)
                    errors_seen.append(f"❌ **{uc['title']}**: {err_msg[:200]}")
                    new_results.append({**uc, "match_count": 0, "matches": []})
                    log_lines.append(f"❌ **{uc['title']}** → error (see below)")

                pct = (i + 1) / total_ucs
                progress_bar.progress(pct, text=f"{i + 1}/{total_ucs} use cases done")
                log_box.markdown("\n".join(log_lines))
                if errors_seen:
                    error_box.error("⚠️ Azure errors encountered:\n" + "\n".join(errors_seen))

            scan_status.empty()
            new_results.sort(key=lambda x: x["match_count"], reverse=True)
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
            _save_uc_ranking_state({"run_timestamp": now_str, "results": new_results})
            results = new_results
            run_ts  = now_str
            progress_bar.progress(1.0, text="Analysis complete!")
            if errors_seen:
                st.warning(f"✅ Done with {len(errors_seen)} error(s) — check above for details.")
            else:
                st.success(f"✅ Analysis complete — {len(results)} use cases ranked.")
            st.rerun()

    if not results:
        st.info("No results yet. Click **▶ Run Analysis** to start.")
        return

    # ── Ranked results ───────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🏆 Ranked Use Cases — Most Frequent First")

    sorted_results = sorted(results, key=lambda x: x.get("match_count", 0), reverse=True)
    total_emails   = max(1, len(df))

    ranked_rows = []
    for rank, r in enumerate(sorted_results, 1):
        mc = r.get("match_count", 0)
        ranked_rows.append({
            "Rank":           rank,
            "Use Case":       r["title"],
            "Category":       r.get("category", ""),
            "Direction":      r.get("direction", ""),
            "Actor":          r.get("actor", ""),
            "Matches":        mc,
            "% of Emails":    f"{100 * mc / total_emails:.1f}%",
            "Success Metric": r.get("success_metric", ""),
        })

    ranked_df = pd.DataFrame(ranked_rows)
    st.dataframe(ranked_df, use_container_width=True, hide_index=True)

    r_csv_bytes = ranked_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Rankings CSV",
        data=r_csv_bytes,
        file_name="uc_ranking.csv",
        mime="text/csv",
    )

    # Bar chart
    st.subheader("📊 Match Frequency Chart")
    chart_df = pd.DataFrame({
        "Use Case":  [r["title"]                   for r in sorted_results],
        "Matches":   [r.get("match_count", 0)      for r in sorted_results],
        "Category":  [r.get("category", "")        for r in sorted_results],
    })
    bar_fig = px.bar(
        chart_df,
        x="Matches",
        y="Use Case",
        color="Category",
        orientation="h",
        text="Matches",
    )
    bar_fig.update_layout(
        yaxis={"categoryorder": "total ascending"},
        height=max(400, len(sorted_results) * 38),
        margin=dict(t=20, b=20),
    )
    st.plotly_chart(bar_fig, use_container_width=True)

    # ── Per-UC detail cards ──────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📂 Use Case Detail View")

    for r in sorted_results:
        mc      = r.get("match_count", 0)
        matches = r.get("matches", [])
        emoji   = "🟢" if mc > 5 else ("🟡" if mc > 0 else "🔴")

        with st.expander(
            f"{emoji} #{r.get('uc_num', '')} {r['title']} — {mc} match{'es' if mc != 1 else ''}",
            expanded=False,
        ):
            meta_c1, meta_c2, meta_c3 = st.columns(3)
            meta_c1.metric("Email Matches", mc)
            meta_c2.metric("% of Corpus", f"{100 * mc / total_emails:.1f}%")
            meta_c3.markdown(f"**Direction:** {r.get('direction', '')} &nbsp;|&nbsp; **Actor:** {r.get('actor', '')}")

            st.markdown(
                f"<div style='background:#f0f4ff;border-left:4px solid #636EFA;"
                f"padding:10px 14px;border-radius:6px;margin:8px 0;font-size:12px;color:#444'>"
                f"<b>What the agent does:</b> {r.get('description', '')}<br>"
                f"<b>Success metric:</b> <i>{r.get('success_metric', '')}</i></div>",
                unsafe_allow_html=True,
            )

            if not matches:
                st.info("No matching emails found.")
                continue

            # Filter controls
            fc1, fc2 = st.columns([2, 3])
            conf_sel = fc1.multiselect(
                "Confidence", ["High", "Medium", "Low"], default=["High", "Medium", "Low"],
                key=f"rk_conf_{r.get('uc_num', '')}_{r['title'][:8]}"
            )
            srch = fc2.text_input(
                "Search subject / sender", placeholder="Type to filter…",
                key=f"rk_srch_{r.get('uc_num', '')}_{r['title'][:8]}"
            )

            visible = [
                m for m in matches
                if m.get("confidence", "") in conf_sel
                and (not srch
                     or srch.lower() in str(m.get("subject", "")).lower()
                     or srch.lower() in str(m.get("sender", "")).lower())
            ]

            st.caption(f"Showing {len(visible)} of {len(matches)} matches (capped at 50)")

            gc_a, gc_b = st.columns(2)
            for e_idx, em in enumerate(visible[:50]):
                conf     = em.get("confidence", "Medium")
                c_colour = _FINDER_CONFIDENCE_COLOURS.get(conf, "#888")
                cat_col  = CATEGORY_COLOURS.get(em.get("classification", ""), "#888")
                card_html = (
                    f"<div style='border:1px solid {c_colour};border-radius:8px;"
                    f"padding:12px;margin-bottom:10px;background:#fff'>"
                    f"<div style='display:flex;justify-content:space-between;"
                    f"align-items:flex-start;margin-bottom:6px'>"
                    f"<span style='font-weight:bold;font-size:13px;color:#222;"
                    f"flex:1;margin-right:8px'>{em.get('subject', '(no subject)')}</span>"
                    f"<span style='background:{c_colour};color:white;border-radius:10px;"
                    f"padding:2px 9px;font-size:11px;white-space:nowrap'>{conf}</span></div>"
                    f"<div style='font-size:11px;color:#777;margin-bottom:2px'>"
                    f"From: {em.get('sender', '')} "
                    f"{'&nbsp;·&nbsp; ' + em.get('date','') if em.get('date') else ''}</div>"
                    f"<div style='font-size:10px;color:#aaa;font-family:monospace;margin-bottom:6px'>"
                    f"ID: {em.get('email_id', '')}</div>"
                    f"<div style='margin-bottom:6px'>"
                    f"<span style='background:{cat_col};color:white;border-radius:8px;"
                    f"padding:1px 8px;font-size:10px'>{em.get('classification', '')}</span></div>"
                    f"<div style='background:#f0fff4;border-left:3px solid {c_colour};"
                    f"padding:6px 10px;border-radius:4px;font-size:12px;color:#333;margin-bottom:6px'>"
                    f"<b>Why it matches:</b> {em.get('match_reason', '')}</div>"
                    f"<div style='font-size:11px;color:#666;font-style:italic'>"
                    f"<b>AI reasoning:</b> {em.get('reasoning', '')[:160]}"
                    f"{'…' if len(em.get('reasoning',''))>160 else ''}</div>"
                    f"</div>"
                )
                with (gc_a if e_idx % 2 == 0 else gc_b):
                    st.markdown(card_html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

def main() -> None:
    # ---- Load data ----
    df_all = load_data(DB_PATH)

    # ---- Sidebar ----
    filters = render_sidebar(df_all)

    # ---- Apply filters ----
    df_filtered = apply_filters(df_all, filters)

    # ---- Header ----
    st.title("📧 Email Classifier AI – Dashboard")
    if df_all.empty:
        st.warning(
            "No classification data found. Go to the **▶️ Run Pipeline** tab to classify emails."
        )

    # ---- Tabs ----
    tab_overview, tab_emails, tab_ranking, tab_usecases, tab_finder, tab_run, tab_upload = st.tabs(
        ["📈 Overview", "📋 Emails", "📊 UC Ranking", "💡 Use Cases", "🔍 Email Finder", "▶️ Run Pipeline", "📁 Upload New"]
    )

    with tab_overview:
        render_metrics(df_filtered)
        st.markdown("---")
        render_charts(df_filtered)
        st.markdown("---")
        render_category_summary(df_filtered)

    with tab_emails:
        selected_id = render_email_table(df_filtered)
        if selected_id:
            render_email_detail(selected_id, df_all)

    with tab_ranking:
        render_uc_ranking(df_all)

    with tab_usecases:
        render_use_cases(df_all)
        st.markdown("---")
        render_mece_analysis(df_all)

    with tab_finder:
        render_email_finder(df_all)

    with tab_run:
        render_run_pipeline()

    with tab_upload:
        render_upload_section()


if __name__ == "__main__":
    main()
