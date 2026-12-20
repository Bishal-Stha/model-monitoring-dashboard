"""Lightweight deterministic intent classifier for monitoring demonstration.

NOTE: This is intentionally a local, rule-based mock classifier simulating a
RouteOps customer-request routing service. It is NOT a production ML model; it
exists so the monitoring pipeline, privacy-aware logger, and PSI drift detector
can run locally with zero external API keys or heavy GPU weights.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

LABELS: tuple[str, ...] = (
    "billing",
    "technical_support",
    "account_access",
    "order_status",
    "general",
)

# Keyword banks supporting English (Latin) and basic Nepali (Devanagari) cues.
_INTENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "billing": (
        "invoice",
        "bill",
        "billing",
        "charge",
        "charged",
        "refund",
        "payment",
        "receipt",
        "card",
        "subscription",
        "price",
        "pricing",
        "overcharge",
        "fee",
        "बिल",
        "भुक्तानी",
        "पैसा",
        "फिर्ता",
    ),
    "technical_support": (
        "error",
        "bug",
        "crash",
        "broken",
        "timeout",
        "latency",
        "slow",
        "api",
        "server",
        "outage",
        "fail",
        "failed",
        "exception",
        "500",
        "502",
        "503",
        "glitch",
        "freeze",
        "त्रुटि",
        "बिग्रियो",
        "ढिलो",
    ),
    "account_access": (
        "login",
        "password",
        "reset",
        "locked",
        "mfa",
        "otp",
        "2fa",
        "token",
        "permission",
        "access",
        "sign in",
        "signin",
        "account",
        "username",
        "auth",
        "पासवर्ड",
        "लगइन",
        "खाता",
    ),
    "order_status": (
        "order",
        "track",
        "tracking",
        "delivery",
        "shipped",
        "shipping",
        "shipment",
        "dispatch",
        "eta",
        "package",
        "parcel",
        "cancel",
        "delivered",
        "courier",
        "अर्डर",
        "डेलिभरी",
        "प्याकेज",
    ),
}

_TOKEN_RE = re.compile(r"[\w\u0900-\u097F]+", re.UNICODE)


@dataclass(frozen=True)
class PredictionResult:
    label: str
    confidence: float
    model_version: str = "routeops-mock-rules-v1"
    is_mock_model: bool = True


def classify_intent(text: str) -> PredictionResult:
    """Classify a routing request deterministically into a label and confidence.

    Confidence rises when a single intent dominates with crisp keyword matches,
    and falls when text is very long, ambiguous (multiple competing intents), or
    contains unfamiliar vocabulary.
    """
    if not isinstance(text, str) or not text.strip():
        return PredictionResult(label="general", confidence=0.25)

    lowered = text.lower()
    tokens = _TOKEN_RE.findall(lowered)
    token_set = set(tokens)
    char_len = len(text.strip())

    scores: dict[str, float] = {}
    for label, keywords in _INTENT_KEYWORDS.items():
        score = 0.0
        for kw in keywords:
            if " " in kw:
                if kw in lowered:
                    score += 1.5
            elif kw in token_set:
                score += 1.0
        scores[label] = score

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    best_label, best_score = ranked[0]
    second_score = ranked[1][1]

    if best_score == 0.0:
        # Unrecognized input falls back to "general" with low-to-moderate confidence.
        # Longer out-of-domain inputs yield even lower confidence.
        penalty = min(0.22, max(0.0, (char_len - 40) / 1000.0))
        conf = round(max(0.22, 0.56 - penalty), 4)
        return PredictionResult(label="general", confidence=conf)

    # Margin between top and runner-up drives certainty.
    margin = best_score - second_score
    total_hits = sum(scores.values())
    dominance = best_score / total_hits if total_hits > 0 else 1.0

    # Mild base confidence plus match strength and dominance.
    # Single clean keyword hit lands around 0.72 (0.6-0.8 band); multiple aligned
    # keyword hits climb into 0.86-0.97 (0.8-1.0 band).
    base = 0.44 + 0.14 * min(best_score, 3.0) + 0.14 * dominance
    if margin == 0.0:
        # Exact tie between two intents lowers confidence sharply.
        base -= 0.24
    elif margin < 1.0:
        base -= 0.10

    # Unusually long inputs (e.g., pasted logs/stack traces) reduce confidence.
    if char_len > 140:
        length_penalty = min(0.32, (char_len - 140) / 900.0)
        base -= length_penalty

    # Very noisy inputs with many non-matching tokens also soften confidence.
    if len(tokens) > 25:
        base -= min(0.14, (len(tokens) - 25) / 250.0)

    confidence = round(min(0.97, max(0.22, base)), 4)
    return PredictionResult(label=best_label, confidence=confidence)
