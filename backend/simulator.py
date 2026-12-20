"""Traffic simulator for generating normal vs. drifted monitoring data.

All simulated events are explicitly tagged ``is_simulated=1`` so demo traffic
cannot be mistaken for real production requests.

Modes:
    - ``normal``: matches the RouteOps reference distribution (balanced intents,
      concise queries, high classifier confidence, rare validation errors).
    - ``shifted``: simulates covariate + label + quality drift (much longer
      pasted logs and ambiguous text, heavy skew toward ``general`` and
      ``technical_support``, lower confidence, higher rate of malformed errors).

CLI usage:
    python -m backend.simulator --scenario normal --count 100 --reset
    python -m backend.simulator --scenario shifted --count 100 --reset
    python -m backend.simulator --scenario shifted --count 60 --mode http --url http://localhost:8000
"""

from __future__ import annotations

import argparse
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import httpx

from backend.db import clear_logs, init_db, log_prediction
from backend.model import classify_intent

Scenario = Literal["normal", "shifted"]

# Normal templates: crisp keyword matches producing mostly 0.8-1.0 confidence
# and a balanced mix matching DEFAULT_LABEL_REFERENCE.
_NORMAL_TEMPLATES: dict[str, list[str]] = {
    "billing": [
        "Please send my invoice receipt and payment confirmation for the card charge.",
        "I need a refund on my duplicate subscription billing charge and invoice.",
        "Can you check the billing fee and payment receipt on my invoice?",
        "My card was charged twice for the subscription billing cycle.",
    ],
    "technical_support": [
        "The API server returned a 502 error timeout during checkout.",
        "We hit a 500 server error exception and API crash this morning.",
        "App freeze and slow timeout error on the backend API server.",
        "Seeing repeated 503 outage error and failed API response.",
    ],
    "account_access": [
        "Cannot login, password reset locked my account MFA token.",
        "My account password reset and 2FA OTP login failed.",
        "Need permission access to sign in after account locked out.",
        "Username login blocked, please reset password and MFA access.",
    ],
    "order_status": [
        "Where is my shipped order tracking ETA and parcel delivery?",
        "Please track my package shipment and courier delivery order.",
        "My order dispatch tracking shows no delivery update yet.",
        "Can I track this parcel shipment and confirm delivery ETA?",
    ],
    "general": [
        "Hello team, quick question about store hours tomorrow.",
        "Thanks for the help earlier, have a wonderful afternoon.",
        "Could someone share general company contact details?",
    ],
}

# Moderate-confidence normal templates (single clean keyword -> 0.6-0.8 band)
# to mirror realistic baseline variance.
_NORMAL_MODERATE_TEMPLATES: dict[str, list[str]] = {
    "billing": [
        "Quick question regarding last month invoice details.",
        "Checking on my recent refund status.",
        "मेरो बिल बारे सामान्य जानकारी चाहियो।",
    ],
    "technical_support": [
        "Dashboard feels somewhat slow today.",
        "Seeing an intermittent bug when saving forms.",
        "सिस्टममा त्रुटि देखियो कृपया हेर्नुहोस्।",
    ],
    "account_access": [
        "Need help updating my account profile settings.",
        "Waiting on the login verification email.",
        "मेरो पासवर्ड अपडेट गर्न मद्दत चाहियो।",
    ],
    "order_status": [
        "Checking if my order went through already.",
        "Any update on the courier schedule?",
        "मेरो अर्डर कहिले आइपुग्छ?",
    ],
    "general": [
        "Just reaching out about partnership opportunities.",
        "Where can I find your FAQ page?",
    ],
}

# Occasional ambiguous/low-confidence queries seen even in healthy baseline traffic.
_NORMAL_LOW_CONF_TEMPLATES: list[str] = [
    "My invoice looks wrong and my login is also acting weird.",
    "The order page threw an error when checking payment.",
    "Quick note: checking whether someone received the updated form from last week about regional scheduling.",
    "Longer follow-up note with no specific topic other than thanking the team and sharing casual feedback from a meeting earlier today.",
]

# Shifted templates: longer noisy text, pasted stack traces, out-of-domain
# prose, and ambiguous cross-intent messages that lower confidence and skew labels.
_SHIFTED_TEMPLATES: list[str] = [
    (
        "Unclassified customer escalation copied from external chat thread: the user "
        "mentioned several unrelated onboarding notes, regional holiday schedules, "
        "vendor compliance documentation, partner webinars, quarterly planning feedback, "
        "and general platform impressions without clearly asking about one topic. "
        "Please triage manually once someone finishes reading the entire transcript "
        "and cross-checking internal spreadsheets from last quarter."
    ),
    (
        "Pasted log snippet from mobile webview session: WARN queue backlog rising "
        "across worker nodes during promotional campaign; retry loop triggered after "
        "long pause while background sync remained queued alongside analytics beacons "
        "and telemetry heartbeats. Ops team requested review because error budget "
        "burn rate drifted above baseline after midnight deployment window."
    ),
    (
        "Mixed inquiry touching invoice billing fees plus API timeout errors and "
        "login password confusion and missing parcel tracking updates all in one "
        "giant paragraph pasted straight from email without punctuation or clear "
        "subject line so automated routing struggles to decide which queue owns "
        "this ticket first during peak afternoon traffic."
    ),
    (
        "नयाँ अभियानको बारेमा लामो जानकारी पठाइएको छ जसमा विभिन्न विभागका सुझाव, "
        "तालिम तालिका, क्षेत्रीय कार्यालयको विवरण र सामान्य प्रश्नहरू एकै ठाउँमा "
        "मिसाएर लेखिएको हुनाले कुन टोलीले हेर्ने भन्ने स्पष्ट छैन कृपया समीक्षा गर्नुहोस्।"
    ),
    (
        "External webhook payload arrived as unstructured narrative text describing "
        "warehouse inventory reconciliation notes, carrier SLA summaries, internal "
        "audit reminders, and manual override comments from three different operators "
        "over the past seventy-two hours with no single actionable category."
    ),
    (
        "Customer forwarded a 2026 policy memo covering regional pricing adjustments, "
        "service continuity guidelines, privacy disclosures, support escalation tiers, "
        "and third-party integrations asking for someone in leadership to comment on "
        "paragraphs four through eleven before Friday afternoon."
    ),
]


def _pick_normal_text(rng: random.Random) -> str:
    """Sample a request whose expected label and confidence align with reference."""
    # ~3% occasional ambiguous/out-of-domain queries mirror realistic baseline traffic.
    if rng.random() < 0.03:
        return rng.choice(_NORMAL_LOW_CONF_TEMPLATES)

    r = rng.random()
    if r < 0.25:
        label = "billing"
    elif r < 0.50:
        label = "technical_support"
    elif r < 0.70:
        label = "account_access"
    elif r < 0.95:
        label = "order_status"
    else:
        label = "general"

    # Mix crisp (~64%) and moderate (~36%) templates to closely mirror reference bins.
    if rng.random() < 0.64:
        return rng.choice(_NORMAL_TEMPLATES[label])
    return rng.choice(_NORMAL_MODERATE_TEMPLATES[label])


def _pick_shifted_text(rng: random.Random) -> str:
    """Sample a long, noisy, ambiguous, or skewed request."""
    base = rng.choice(_SHIFTED_TEMPLATES)
    extra_padding = rng.choice(
        [
            "",
            " Additional context: ticket escalated twice via partner Slack channel.",
            " Ref note: batch sync delayed across three zones during rollover.",
            " Follow-up: user pasted browser console metadata without stack frames.",
        ]
    )
    return base + extra_padding


def _simulated_timestamps(count: int, span_minutes: int = 24) -> list[str]:
    """Generate evenly jittered UTC timestamps ending at current time."""
    end = datetime.now(timezone.utc)
    start = end - timedelta(minutes=span_minutes)
    if count <= 1:
        return [end.isoformat(timespec="milliseconds").replace("+00:00", "Z")]
    step = (end - start) / (count - 1)
    return [
        (start + step * i).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        for i in range(count)
    ]


def generate_batch_direct(
    *,
    scenario: Scenario = "normal",
    count: int = 100,
    clear_existing: bool = False,
    seed: int | None = 42,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate simulated predictions directly into SQLite (is_simulated=1)."""
    init_db(db_path)
    if clear_existing:
        clear_logs(db_path)

    rng = random.Random(seed)
    timestamps = _simulated_timestamps(count)
    malformed_rate = 0.01 if scenario == "normal" else 0.09

    created = 0
    errors = 0

    for ts in timestamps:
        if rng.random() < malformed_rate:
            # Simulate malformed/empty payload HTTP 422 error without raw text storage.
            log_prediction(
                latency_ms=round(rng.uniform(2.0, 9.0), 3),
                raw_text="",
                predicted_label="error",
                confidence=0.0,
                status_code=422,
                is_error=True,
                is_simulated=True,
                timestamp_utc=ts,
                db_path=db_path,
            )
            created += 1
            errors += 1
            continue

        text = _pick_normal_text(rng) if scenario == "normal" else _pick_shifted_text(rng)
        t0 = time.perf_counter()
        pred = classify_intent(text)
        compute_ms = (time.perf_counter() - t0) * 1000.0

        # Add realistic synthetic serving latency so charts show clear p50/p95 spread.
        if scenario == "normal":
            latency_ms = compute_ms + rng.gauss(22.0, 5.5)
            latency_ms = max(8.0, min(65.0, latency_ms))
        else:
            latency_ms = compute_ms + rng.gauss(68.0, 22.0)
            if rng.random() < 0.15:
                latency_ms += rng.uniform(55.0, 140.0)
            latency_ms = max(18.0, latency_ms)

        log_prediction(
            latency_ms=round(latency_ms, 3),
            raw_text=text,
            predicted_label=pred.label,
            confidence=pred.confidence,
            status_code=200,
            is_error=False,
            is_simulated=True,
            timestamp_utc=ts,
            db_path=db_path,
        )
        created += 1

    return {
        "scenario": scenario,
        "generated": created,
        "errors": errors,
        "is_simulated": True,
        "cleared_existing": clear_existing,
    }


def generate_batch_http(
    *,
    base_url: str,
    scenario: Scenario = "normal",
    count: int = 40,
    seed: int | None = 42,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Send simulated requests against a running FastAPI server's /predict endpoint."""
    rng = random.Random(seed)
    malformed_rate = 0.02 if scenario == "normal" else 0.10
    url = base_url.rstrip("/") + "/predict"

    sent = 0
    errors = 0
    with httpx.Client(timeout=timeout) as client:
        for _ in range(count):
            if rng.random() < malformed_rate:
                resp = client.post(url, json={"text": "   ", "is_simulated": True})
            else:
                text = (
                    _pick_normal_text(rng)
                    if scenario == "normal"
                    else _pick_shifted_text(rng)
                )
                resp = client.post(url, json={"text": text, "is_simulated": True})
            sent += 1
            if resp.status_code >= 400:
                errors += 1

    return {
        "scenario": scenario,
        "sent": sent,
        "errors": errors,
        "is_simulated": True,
        "url": url,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate simulated normal or shifted traffic for model monitoring."
    )
    parser.add_argument(
        "--scenario",
        choices=("normal", "shifted"),
        default="normal",
        help="Traffic distribution to simulate.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=100,
        help="Number of requests to generate.",
    )
    parser.add_argument(
        "--mode",
        choices=("direct", "http"),
        default="direct",
        help="Write directly to SQLite or send HTTP requests to /predict.",
    )
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="Target API base URL when --mode http is used.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear existing prediction logs before inserting (direct mode only).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible batches.",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="Optional override for SQLite database path.",
    )
    args = parser.parse_args()

    if args.mode == "direct":
        result = generate_batch_direct(
            scenario=args.scenario,
            count=args.count,
            clear_existing=args.reset,
            seed=args.seed,
            db_path=args.db_path,
        )
    else:
        result = generate_batch_http(
            base_url=args.url,
            scenario=args.scenario,
            count=args.count,
            seed=args.seed,
        )
    print(result)


if __name__ == "__main__":
    main()
