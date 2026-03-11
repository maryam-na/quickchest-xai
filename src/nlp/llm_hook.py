from __future__ import annotations

import os
from typing import Any


class OptionalLLMHook:
    """
    Optional LLM post-processor. Disabled by default and never required.

    Enable by setting:
      - QUICKCHEST_ENABLE_LLM=1
      - QUICKCHEST_LLM_PROVIDER=openai
      - OPENAI_API_KEY=...
    """

    def __init__(self) -> None:
        self.enabled = os.getenv("QUICKCHEST_ENABLE_LLM", "0") == "1"
        self.provider = os.getenv("QUICKCHEST_LLM_PROVIDER", "").strip().lower()
        self.model = os.getenv("QUICKCHEST_LLM_MODEL", "gpt-4.1-mini")

    def maybe_refine(self, structured_explanation: dict[str, Any]) -> str | None:
        if not self.enabled:
            return None
        if self.provider != "openai":
            return None

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return None

        try:
            from openai import OpenAI
        except Exception:
            return None

        prompt = (
            "Rewrite the following CXR explanation with concise clinical wording while preserving all quantitative evidence.\n\n"
            f"{structured_explanation}"
        )

        try:
            client = OpenAI(api_key=api_key)
            response = client.responses.create(
                model=self.model,
                input=prompt,
                temperature=0.0,
            )
            return getattr(response, "output_text", None)
        except Exception:
            return None
