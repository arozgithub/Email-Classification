"""
main.py
-------
Command-line entry point for the Email Classifier AI pipeline.

Usage
-----
  python main.py --email_folder path/to/emails [OPTIONS]

Options
-------
  --email_folder   PATH   Root folder containing .msg files  [required]
  --db_path        PATH   SQLite database path  [default: email_results.db]
  --csv_path       PATH   CSV export path       [default: results.csv]
  --model          STR    OpenAI model name     [default: gpt-4o-mini]
  --workers        INT    Parallel API threads  [default: 4]
  --log_level      STR    Logging verbosity     [default: INFO]
  --skip_existing        If set, emails already in the DB are skipped

Environment Variables
---------------------
  OPENAI_API_KEY          Required for OpenAI
  OPENAI_MODEL            Optional model override
  AZURE_OPENAI_ENDPOINT   Set for Azure OpenAI
  AZURE_OPENAI_DEPLOYMENT Azure deployment name
  AZURE_OPENAI_API_VERSION (default: 2024-02-01)

Example
-------
  set OPENAI_API_KEY=sk-...
  python main.py --email_folder C:\\emails --workers 8
"""

import argparse
import io
import logging
import os
import sys
from pathlib import Path

# Force UTF-8 output on Windows to prevent cp1252 UnicodeEncodeError
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from dotenv import load_dotenv
load_dotenv()  # Load credentials from .env file if present

from tqdm import tqdm

from email_loader import load_all_emails
from classifier import classify_batch, _get_openai_client
from database import (
    initialise_db,
    save_records,
    export_to_csv,
    get_summary_stats,
    load_all_as_dataframe,
)


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def configure_logging(level: str) -> None:
    numeric = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric,
        format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("classifier.log", encoding="utf-8"),
        ],
    )
    # Suppress noisy extract_msg internal stream warnings
    logging.getLogger("extract_msg").setLevel(logging.WARNING)
    logging.getLogger("extract_msg.msg_classes.msg").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="email_classifier_ai",
        description="Classify Outlook .msg emails using AI.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--email_folder",
        required=True,
        metavar="PATH",
        help="Root folder containing .msg files (scanned recursively).",
    )
    parser.add_argument(
        "--db_path",
        default="email_results.db",
        metavar="PATH",
        help="Path to the SQLite results database.",
    )
    parser.add_argument(
        "--csv_path",
        default="results.csv",
        metavar="PATH",
        help="Path for the exported CSV results file.",
    )
    parser.add_argument(
        "--model",
        default=None,
        metavar="STR",
        help=(
            "OpenAI model name (overrides OPENAI_MODEL env var). "
            "For Azure, use AZURE_OPENAI_DEPLOYMENT env var instead."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        metavar="INT",
        help="Number of parallel threads for API calls.",
    )
    parser.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip emails that are already present in the database.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="INT",
        help="Cap the number of emails to process (useful for testing).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(args: argparse.Namespace) -> None:
    logger = logging.getLogger(__name__)

    # 1. Validate input folder
    email_folder = Path(args.email_folder).resolve()
    if not email_folder.exists():
        logger.error("Email folder does not exist: %s", email_folder)
        sys.exit(1)

    # 2. Initialise database
    logger.info("Initialising database: %s", args.db_path)
    initialise_db(args.db_path)

    # 3. Scan and load .msg files
    logger.info("Scanning for .msg files in: %s", email_folder)
    print(f"\n[1/4] Scanning email folder: {email_folder}")

    with tqdm(desc="Loading emails", unit="file", dynamic_ncols=True) as pbar:
        records = load_all_emails(str(email_folder), progress_callback=pbar)

    print(f"      Loaded {len(records)} emails.\n")

    # Apply sample limit if requested
    if args.limit and args.limit < len(records):
        records = records[:args.limit]
        print(f"      [LIMIT] Processing first {args.limit} emails only.\n")

    if not records:
        logger.warning("No .msg files found. Exiting.")
        print("No .msg files found - nothing to process.")
        sys.exit(0)

    # 4. (Optional) Filter already-processed emails
    if args.skip_existing:
        existing_df = load_all_as_dataframe(args.db_path)
        existing_ids = set(existing_df["email_id"].tolist()) if not existing_df.empty else set()
        before = len(records)
        records = [r for r in records if r.email_id not in existing_ids]
        skipped = before - len(records)
        if skipped:
            logger.info("Skipping %d already-classified emails.", skipped)
            print(f"      Skipping {skipped} already-classified emails.")
        if not records:
            print("All emails already classified. Exporting results.\n")
            _finish(args, logger)
            return

    # 5. AI classification
    print(f"[2/4] Classifying {len(records)} emails (workers={args.workers})...")
    logger.info("Starting AI classification with model: %s", args.model or "default")

    client = _get_openai_client()

    with tqdm(total=len(records), desc="Classifying", unit="email", dynamic_ncols=True) as pbar:
        classify_batch(
            records,
            client=client,
            model=args.model,
            max_workers=args.workers,
            progress_callback=pbar,
        )

    print("      Classification complete.\n")

    # 6. Save to database
    print("[3/4] Saving results to database...")
    save_records(records, args.db_path)
    print(f"      Saved {len(records)} records to '{args.db_path}'.\n")

    # 7. Export CSV and print summary
    _finish(args, logger)


def _finish(args: argparse.Namespace, logger: logging.Logger) -> None:
    """Export CSV and print a summary table."""
    print("[4/4] Exporting CSV...")
    export_to_csv(args.db_path, args.csv_path)
    print(f"      CSV exported to '{args.csv_path}'.\n")

    # Summary
    stats = get_summary_stats(args.db_path)
    print("=" * 45)
    print("  CLASSIFICATION SUMMARY")
    print("=" * 45)
    for label, count in stats.items():
        print(f"  {label:<30} {count:>6}")
    print("=" * 45)
    print(f"\nDone! Launch the dashboard with:\n  streamlit run dashboard.py\n")
    logger.info("Pipeline complete. Stats: %s", stats)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = parse_args()
    configure_logging(args.log_level)
    run_pipeline(args)
