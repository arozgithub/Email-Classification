"""
prompts.py
----------
Prompt engineering module for email classification.
Contains all system prompts, category definitions and few-shot examples
used by the AI classifier.
"""

# ---------------------------------------------------------------------------
# Category definitions – kept as a dict so they can be referenced elsewhere
# ---------------------------------------------------------------------------
CATEGORIES = {
    "Reactive Works": (
        "Unplanned maintenance tasks triggered by equipment failures, unexpected "
        "breakdowns, urgent repair requests, or safety incidents that require "
        "immediate or near-immediate attention."
    ),
    "Planned Maintenance (PPM)": (
        "Scheduled, preventive, or routine maintenance activities that are "
        "pre-arranged, recurring, or carried out as part of a maintenance programme "
        "(e.g., annual servicing, quarterly inspections, planned shutdowns)."
    ),
    "Quoted Works": (
        "Requests for pricing, estimates, or formal quotations before any physical "
        "work begins. Includes requests to scope, tender, or price a job."
    ),
    "Remedial Works": (
        "Follow-up or corrective work required after a previous job has been "
        "completed – e.g., snagging, defect rectification, warranty returns, or "
        "work needed because an earlier repair was incomplete or unsuccessful."
    ),
    "Cross-Workflows": (
        "Emails that clearly and explicitly contain content belonging to two or more "
        "of the above categories within the same message."
    ),
    "Irrelevant": (
        "Emails that do not relate to any maintenance workflow – e.g., general "
        "administration, HR communications, newsletters, personal messages, spam, "
        "or out-of-office replies."
    ),
}

# ---------------------------------------------------------------------------
# Few-shot examples – representative samples from each category
# ---------------------------------------------------------------------------
FEW_SHOT_EXAMPLES = [
    {
        "subject": "Urgent – boiler failure at Site C",
        "body": (
            "Hi, the main boiler at Site C stopped working this morning. "
            "Tenants have no heating. Please send someone ASAP."
        ),
        "classification": "Reactive Works",
        "reasoning": (
            "The email describes an unexpected boiler failure requiring immediate "
            "attendance – a classic reactive/unplanned maintenance scenario."
        ),
    },
    {
        "subject": "Annual fire alarm service – Q2 schedule",
        "body": (
            "Please find attached the Q2 schedule for annual fire alarm servicing "
            "across all sites. Contractors to attend as per the agreed dates."
        ),
        "classification": "Planned Maintenance (PPM)",
        "reasoning": (
            "The email relates to a pre-scheduled, recurring annual service – a "
            "planned preventive maintenance activity."
        ),
    },
    {
        "subject": "Request for quote – car park resurfacing",
        "body": (
            "We would like to receive a quotation for resurfacing the car park at "
            "our head office. Please visit site and submit your estimate by Friday."
        ),
        "classification": "Quoted Works",
        "reasoning": (
            "The email explicitly requests a quote/estimate for work that has not "
            "yet started."
        ),
    },
    {
        "subject": "Follow-up snagging – roof repair WO#4521",
        "body": (
            "The roof repair completed last month is still leaking in the north-west "
            "corner. Can you return to site to rectify the defect under the original "
            "work order?"
        ),
        "classification": "Remedial Works",
        "reasoning": (
            "The email requests corrective action on a previously completed repair – "
            "a remedial/snagging scenario."
        ),
    },
    {
        "subject": "Site visit – PPM and reactive quote",
        "body": (
            "During yesterday's PPM visit the engineer identified a failed pump that "
            "needs urgent replacement. Please also provide a quote for the full pump "
            "replacement before proceeding."
        ),
        "classification": "Cross-Workflows",
        "reasoning": (
            "The email contains both a reactive repair requirement and a quotation "
            "request, placing it across multiple workflow categories."
        ),
    },
    {
        "subject": "Team lunch – Friday 14th",
        "body": "Just a reminder that the team lunch is booked for Friday at 12:30.",
        "classification": "Irrelevant",
        "reasoning": (
            "The email concerns a social event and has no relation to any maintenance "
            "workflow."
        ),
    },
]


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def build_system_prompt() -> str:
    """
    Build the complete system prompt injected into every AI call.
    Includes category definitions and few-shot examples.
    """
    category_block = "\n".join(
        f"  • {name}: {desc}" for name, desc in CATEGORIES.items()
    )

    example_block = ""
    for i, ex in enumerate(FEW_SHOT_EXAMPLES, 1):
        example_block += (
            f"\nExample {i}:\n"
            f"  Subject : {ex['subject']}\n"
            f"  Body    : {ex['body']}\n"
            f"  Output  :\n"
            f"  {{\n"
            f'    "classification": "{ex["classification"]}",\n'
            f'    "reasoning": "{ex["reasoning"]}",\n'
            f'    "confidence": 0.95\n'
            f"  }}\n"
        )

    prompt = f"""You are an expert maintenance-workflow email classifier.

Your task is to read an email (subject + body) and classify it into exactly ONE
of the following categories:

{category_block}

Rules:
1. Choose the single most appropriate category.
2. Use "Cross-Workflows" ONLY when the email clearly contains two or more distinct
   workflow types – do not use it just because an email is complex.
3. Use "Irrelevant" when the email genuinely does not relate to maintenance work.
4. Provide a concise but informative reasoning (1-3 sentences).
5. Provide a confidence score between 0.0 and 1.0 reflecting how certain you are.
6. Respond ONLY with a valid JSON object – no markdown fences, no extra text, no commentary before or after.

Response format:
{{
  "classification": "<category name exactly as listed above>",
  "reasoning": "<your reasoning>",
  "confidence": <0.0-1.0>
}}

{example_block}
Now classify the email provided by the user."""

    return prompt


def build_user_prompt(subject: str, body: str, email_id: str = "") -> str:
    """
    Build the per-email user prompt.

    Parameters
    ----------
    subject  : Email subject line
    body     : Plain-text email body
    email_id : Optional identifier for traceability
    """
    id_line = f"Email ID : {email_id}\n" if email_id else ""
    # Truncate very long bodies to avoid token overruns (keep first 3000 chars)
    truncated_body = body[:3000] + ("…[truncated]" if len(body) > 3000 else "")

    return (
        f"{id_line}"
        f"Subject  : {subject}\n"
        f"Body     :\n{truncated_body}"
    )
