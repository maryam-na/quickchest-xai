from __future__ import annotations

import re
from typing import Sequence

import torch
from torch import nn

from src.data.clinical_text import PHI_DATE_PATTERN, PHI_EMAIL_PATTERN, PHI_PHONE_PATTERN


NAME_TRIGGER_WORDS = {
    "patient",
    "mr",
    "mrs",
    "ms",
    "miss",
    "dr",
    "doctor",
    "provider",
    "attending",
    "physician",
    "nurse",
    "contact",
    "name",
}
NON_NAME_WORDS = {
    "patient",
    "presented",
    "productive",
    "follow",
    "follow-up",
    "recommended",
    "fever",
    "cough",
    "days",
    "week",
    "month",
    "year",
    "today",
    "yesterday",
    "tomorrow",
}
TOKEN_PUNCT_RE = re.compile(r"^[^\w\s]+$")
TOKEN_ID_RE = re.compile(r"^(?:mrn|id|ssn|nhs|medicaid|medicare)[-:]?\d+$", re.IGNORECASE)


class DummyNER(nn.Module):
    """Placeholder token-level PHI detection model demonstrating pipeline readiness for text modality."""

    def __init__(self, num_labels: int = 5) -> None:
        super().__init__()
        default_labels = ("O", "NAME", "DATE", "PHONE", "EMAIL")
        self.label_names = default_labels[: int(num_labels)]
        self.num_labels = len(self.label_names)

    def _label_index(self, label: str) -> int:
        try:
            return self.label_names.index(label)
        except ValueError:
            return 0

    def _is_name_like(self, token: str, prev_token: str | None, next_token: str | None) -> bool:
        if not token or TOKEN_PUNCT_RE.fullmatch(token):
            return False

        if not token[0].isupper():
            return False

        lowered = token.lower()
        if lowered in NON_NAME_WORDS:
            return False
        if not token.replace("-", "").replace("'", "").isalpha():
            return False

        prev_lower = (prev_token or "").strip(".,:;()[]{}").lower()
        prev_token_clean = (prev_token or "").strip(".,:;()[]{}")
        next_token_clean = (next_token or "").strip(".,:;()[]{}")
        if prev_lower in NAME_TRIGGER_WORDS:
            return True
        if (
            prev_token_clean
            and prev_token_clean[:1].isupper()
            and prev_token_clean.replace("-", "").replace("'", "").isalpha()
            and prev_token_clean.lower() not in NON_NAME_WORDS
        ):
            return True
        if next_token_clean and next_token_clean[:1].isupper():
            return True
        return False

    def _detect_label(self, token: str, prev_token: str | None, next_token: str | None) -> str:
        token_clean = token.strip()
        if not token_clean:
            return "O"
        if PHI_EMAIL_PATTERN.fullmatch(token_clean):
            return "EMAIL"
        if PHI_DATE_PATTERN.fullmatch(token_clean):
            return "DATE"
        if PHI_PHONE_PATTERN.fullmatch(token_clean):
            digit_count = sum(ch.isdigit() for ch in token_clean)
            if digit_count >= 10:
                return "PHONE"
        if TOKEN_ID_RE.fullmatch(token_clean):
            return "NAME"
        if self._is_name_like(token_clean, prev_token, next_token):
            return "NAME"
        return "O"

    def forward(self, tokens: Sequence[str]) -> torch.Tensor:
        num_tokens = len(tokens)
        if num_tokens == 0:
            return torch.zeros((0, self.num_labels), dtype=torch.float32)

        logits = torch.full((num_tokens, self.num_labels), -1.5, dtype=torch.float32)
        logits[:, self._label_index("O")] = 2.5

        for idx, token in enumerate(tokens):
            prev_token = tokens[idx - 1] if idx > 0 else None
            next_token = tokens[idx + 1] if idx + 1 < num_tokens else None
            label = self._detect_label(str(token), prev_token, next_token)
            label_idx = self._label_index(label)
            if label_idx == 0:
                continue

            logits[idx, 0] = -1.0
            logits[idx, label_idx] = 3.5

            # Keep nearby PHI classes plausible but lower confidence.
            if label == "NAME":
                logits[idx, self._label_index("DATE")] = -0.25 if "DATE" in self.label_names else logits[idx, 0]
            if label == "DATE" and "PHONE" in self.label_names:
                logits[idx, self._label_index("PHONE")] = -0.5

        return torch.softmax(logits, dim=-1)
