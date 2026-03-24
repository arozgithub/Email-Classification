"""
classifier.py
-------------
AI-powered email classification module.

Supports:
  - OpenAI API (gpt-4o, gpt-4-turbo, gpt-3.5-turbo, etc.)
  - Retry logic with exponential back-off
  - Batch processing with optional concurrency
  - Fallback to "Irrelevant" on unrecoverable errors

Configuration is read from environment variables:
  OPENAI_API_KEY   – required
  OPENAI_MODEL     – optional, defaults to "gpt-4o-mini"
  OPENAI_BASE_URL  – optional, for Azure OpenAI or custom endpoints

For Azure OpenAI additionally set:
  AZURE_OPENAI_ENDPOINT
  AZURE_OPENAI_API_VERSION
  AZURE_OPENAI_DEPLOYMENT
"""

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

from prompts import CATEGORIES, build_system_prompt, build_user_prompt
from email_loader import EmailRecord

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Valid category names (used for response validation)
# ---------------------------------------------------------------------------
VALID_CATEGORIES = set(CATEGORIES.keys())

# ---------------------------------------------------------------------------
# OpenAI client initialisation
# ---------------------------------------------------------------------------

def _get_openai_client():
    """
    Return an openai.OpenAI (or AzureOpenAI) client, configured from env vars.
    Raises EnvironmentError if required keys are absent.
    """
    try:
        import openai
    except ImportError as exc:
        raise ImportError(
            "openai package is not installed. Run: pip install openai"
        ) from exc

    api_key = os.getenv("OPENAI_API_KEY", "")
    azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "")

    if azure_endpoint:
        # Azure OpenAI path
        api_version   = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
        client = openai.AzureOpenAI(
            api_key=api_key,
            azure_endpoint=azure_endpoint,
            api_version=api_version,
        )
        logger.info("Using Azure OpenAI endpoint: %s", azure_endpoint)
    else:
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY environment variable is not set."
            )
        base_url = os.getenv("OPENAI_BASE_URL", None)
        client = openai.OpenAI(api_key=api_key, base_url=base_url)
        logger.info("Using OpenAI API")

    return client


# ---------------------------------------------------------------------------
# Single-email classification
# ---------------------------------------------------------------------------

def classify_email(
    subject: str,
    body: str,
    email_id: str = "",
    client=None,
    model: Optional[str] = None,
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> Dict[str, object]:
    """
    Classify a single email using the configured LLM.

    Parameters
    ----------
    subject      : Email subject line.
    body         : Plain-text email body.
    email_id     : Optional identifier (included in logs).
    client       : Pre-initialised OpenAI client (created if None).
    model        : Model name override (defaults to OPENAI_MODEL env var or
                   "gpt-4o-mini").
    max_retries  : Number of retry attempts on transient errors.
    retry_delay  : Initial delay (seconds) between retries (doubles each attempt).

    Returns
    -------
    dict with keys: classification, reasoning, confidence, email_id
    """
    if client is None:
        client = _get_openai_client()

    if model is None:
        # Azure deployments use AZURE_OPENAI_DEPLOYMENT; standard uses OPENAI_MODEL
        model = (
            os.getenv("AZURE_OPENAI_DEPLOYMENT")
            or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        )

    system_prompt = build_system_prompt()
    user_prompt   = build_user_prompt(subject, body, email_id)

    last_error: Optional[Exception] = None
    delay = retry_delay

    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ],
                max_completion_tokens=512,
            )

            raw_content = response.choices[0].message.content.strip()
            result = _parse_and_validate(raw_content, email_id)
            return result

        except Exception as exc:
            last_error = exc
            logger.warning(
                "Attempt %d/%d failed for email '%s': %s",
                attempt, max_retries, email_id or subject[:40], exc,
            )
            if attempt < max_retries:
                time.sleep(delay)
                delay *= 2  # exponential back-off

    # All retries exhausted – return a safe fallback
    logger.error(
        "Classification failed for email '%s' after %d attempts. "
        "Marking as Irrelevant. Last error: %s",
        email_id or subject[:40], max_retries, last_error,
    )
    return {
        "email_id": email_id,
        "classification": "Irrelevant",
        "reasoning": f"Classification error (API failure): {last_error}",
        "confidence": 0.0,
    }


def _parse_and_validate(raw_content: str, email_id: str) -> Dict[str, object]:
    """
    Parse the raw JSON string from the LLM response and validate its fields.
    Falls back to Irrelevant if the response is malformed or contains an
    unrecognised category.
    """
    try:
        data = json.loads(raw_content)
    except json.JSONDecodeError:
        # Try to extract JSON buried in surrounding text
        import re
        match = re.search(r"\{.*\}", raw_content, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError:
                data = {}
        else:
            data = {}

    classification = data.get("classification", "Irrelevant")
    reasoning      = data.get("reasoning", "No reasoning provided.")
    confidence     = float(data.get("confidence", 0.5))

    # Validate category
    if classification not in VALID_CATEGORIES:
        # Attempt case-insensitive matching
        match_ci = next(
            (c for c in VALID_CATEGORIES if c.lower() == classification.lower()),
            None,
        )
        if match_ci:
            classification = match_ci
        else:
            logger.warning(
                "Unknown category '%s' for email '%s'. Defaulting to Irrelevant.",
                classification, email_id,
            )
            classification = "Irrelevant"
            confidence = 0.0

    return {
        "email_id": email_id,
        "classification": classification,
        "reasoning": reasoning,
        "confidence": max(0.0, min(1.0, confidence)),
    }


# ---------------------------------------------------------------------------
# Batch classification
# ---------------------------------------------------------------------------

def classify_batch(
    records: List[EmailRecord],
    client=None,
    model: Optional[str] = None,
    max_workers: int = 4,
    progress_callback=None,
) -> List[EmailRecord]:
    """
    Classify a list of EmailRecord objects in parallel.

    Parameters
    ----------
    records           : List of EmailRecord objects to classify.
    client            : Pre-initialised OpenAI client (created once and shared).
    model             : Model name override.
    max_workers       : Thread-pool size for concurrent API calls.
    progress_callback : Optional tqdm instance or callable(current, total).

    Returns
    -------
    The same list of EmailRecord objects, mutated in-place with classification
    results populated.
    """
    if not records:
        return records

    if client is None:
        client = _get_openai_client()

    total = len(records)
    logger.info("Classifying %d emails with %d threads…", total, max_workers)

    def _classify_one(record: EmailRecord) -> EmailRecord:
        result = classify_email(
            subject=record.subject,
            body=record.body,
            email_id=record.email_id,
            client=client,
            model=model,
        )
        record.classification = result["classification"]
        record.reasoning      = result["reasoning"]
        record.confidence     = result["confidence"]
        return record

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_classify_one, rec): rec for rec in records}
        completed = 0
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                rec = futures[future]
                logger.error("Unexpected error classifying %s: %s", rec.email_id, exc)
            completed += 1
            if progress_callback is not None:
                try:
                    progress_callback.update(1)
                except AttributeError:
                    progress_callback(completed, total)

    return records


# ---------------------------------------------------------------------------
# Re-classification (single email override)
# ---------------------------------------------------------------------------

def reclassify_email(
    record: EmailRecord,
    client=None,
    model: Optional[str] = None,
) -> EmailRecord:
    """
    Re-run classification for a single EmailRecord.
    Useful for the dashboard's manual reclassify feature.
    """
    result = classify_email(
        subject=record.subject,
        body=record.body,
        email_id=record.email_id,
        client=client,
        model=model,
    )
    record.classification = result["classification"]
    record.reasoning      = result["reasoning"]
    record.confidence     = result["confidence"]
    logger.info(
        "Reclassified email %s → %s (confidence %.2f)",
        record.email_id, record.classification, record.confidence,
    )
    return record
