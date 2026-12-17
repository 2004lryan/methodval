"""Where each computed quantity comes from.

Section numbers refer to the ICH harmonised guideline "Validation of Analytical
Procedures Q2(R2)", final version adopted on 1 November 2023 (file
ICH_Q2(R2)_Guideline_2023_1130.pdf, published by ICH). Quantities that the
guideline does not prescribe (for example the lack-of-fit F test or the
confidence interval of a slope) are labelled as general statistical methods,
with the guideline clause they support.
"""

from __future__ import annotations

GUIDELINE = "ICH Q2(R2), Validation of Analytical Procedures (adopted 1 November 2023)"

Q2 = "ICH Q2(R2)"

# Clause -> short title, as printed in the guideline's table of contents.
TITLES = {
    "2.1": "Analytical Procedure Validation Study",
    "2.3": "Reportable Range",
    "3.2.1": "Range: General Considerations",
    "3.2.2.1": "Linear Response",
    "3.2.3.2": "Based on Signal-to-Noise",
    "3.2.3.3": "Based on the Standard Deviation of a Linear Response and a Slope",
    "3.2.3.5": "Validation of Lower Range Limits: Recommended Data",
    "3.3.1.4": "Accuracy: Recommended Data",
    "3.3.2.1": "Repeatability",
    "3.3.2.2": "Intermediate Precision",
    "3.3.2.4": "Precision: Recommended Data",
}


def q2(clause: str) -> str:
    """Return a citation such as ``"ICH Q2(R2) 3.2.2.1 (Linear Response)"``."""
    title = TITLES.get(clause)
    return f"{Q2} {clause} ({title})" if title else f"{Q2} {clause}"


def stat(method: str, supports: str | None = None) -> str:
    """Citation for a general statistical method that the guideline does not prescribe."""
    text = f"General statistics: {method}; not prescribed by {Q2}"
    if supports:
        text += f"; supports {q2(supports)}"
    return text
