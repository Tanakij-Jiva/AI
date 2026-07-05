"""Automated PII masking for enterprise governance.

User input is masked *before* it reaches conversation memory, logs, or the
LLM, and the generated answer is masked again on the way out (retrieved
context may itself contain PII). Masking is deterministic and idempotent —
already-masked tokens are never re-matched.

Pattern-based detection covers the common high-risk identifiers; plug in a
model-based detector (e.g. Presidio) behind the same interface for broader
coverage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Pattern


def luhn_valid(digits: str) -> bool:
    total = 0
    for i, char in enumerate(reversed(digits)):
        d = int(char)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _card_validator(candidate: str) -> bool:
    digits = re.sub(r"\D", "", candidate)
    return 13 <= len(digits) <= 19 and luhn_valid(digits)


def _phone_validator(candidate: str) -> bool:
    digits = re.sub(r"\D", "", candidate)
    return 9 <= len(digits) <= 15


@dataclass(frozen=True)
class PIIRule:
    label: str
    pattern: Pattern[str]
    validator: Callable[[str], bool] | None = None


DEFAULT_RULES: tuple[PIIRule, ...] = (
    PIIRule(
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    # Card before SSN/phone so long digit runs are claimed by the most
    # specific rule first.
    PIIRule(
        "CREDIT_CARD",
        re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)"),
        _card_validator,
    ),
    PIIRule("SSN", re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")),
    PIIRule(
        "PHONE",
        re.compile(
            r"(?<![\w.])\+?\d{1,3}?[ .-]?\(?\d{2,4}\)?[ .-]?\d{3,4}[ .-]?\d{3,4}(?![\w.])"
        ),
        _phone_validator,
    ),
    PIIRule(
        "IP_ADDRESS",
        re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
    ),
)


class PIIMasker:
    def __init__(self, enabled: bool = True, rules: tuple[PIIRule, ...] = DEFAULT_RULES):
        self.enabled = enabled
        self.rules = rules

    def mask(self, text: str) -> str:
        if not self.enabled or not text:
            return text
        masked = text
        for rule in self.rules:
            def _replace(match: re.Match[str], _rule: PIIRule = rule) -> str:
                candidate = match.group()
                if _rule.validator and not _rule.validator(candidate):
                    return candidate
                return f"[REDACTED_{_rule.label}]"

            masked = rule.pattern.sub(_replace, masked)
        return masked

    def mask_many(self, texts: list[str]) -> list[str]:
        return [self.mask(text) for text in texts]
