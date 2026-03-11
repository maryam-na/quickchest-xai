from __future__ import annotations

from typing import Sequence


def pseudonymize(tokens: Sequence[str], labels: Sequence[str]) -> list[str]:
    """
    Replace tokens labeled as PHI with their label tag.

    Example:
        tokens = ["patient", "john", "doe", "visited", "on", "12/01/2024"]
        labels = ["O", "NAME", "NAME", "O", "O", "DATE"]

    Output:
        ["patient", "[NAME]", "[NAME]", "visited", "on", "[DATE]"]

    This is a lightweight placeholder for clinical text pseudonymization.
    """
    output: list[str] = []
    for token, label in zip(tokens, labels):
        if str(label) != "O":
            output.append(f"[{label}]")
        else:
            output.append(str(token))
    return output
