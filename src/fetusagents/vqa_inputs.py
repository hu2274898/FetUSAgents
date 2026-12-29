"""Shared VQA conventions, importable without the model backends."""
from __future__ import annotations

import math
import re
from typing import Optional


BRAIN_OPTION_TO_TEXT = {
    "A": "Trans-cerebellum",
    "B": "Trans-thalamic",
    "C": "Trans-ventricular",
}
BRAIN_CANONICAL_TO_OPTION = {
    text.lower(): letter for letter, text in BRAIN_OPTION_TO_TEXT.items()
}

GA_TASKS = {"ga_range_multi", "ga_trimester_binary", "ga_trimester_multi"}
GA_RANGES = {"A": (20, 27), "B": (27, 33), "C": (33, 39)}
GA_RANGE_OPTION_TO_TEXT = {
    letter: f"{low}–{high - 1} completed weeks ({low} ≤ GA < {high})"
    for letter, (low, high) in GA_RANGES.items()
}


def positive_pixel_size(value: object) -> float:
    """Validate a scalar spacing in mm per pixel before any tool runs."""
    error = "pixel_size must be a finite positive number in mm/pixel"
    try:
        size = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(error) from exc
    if isinstance(value, bool) or not math.isfinite(size) or size <= 0:
        raise ValueError(error)
    return size


# Only accept a labelled spacing or an explicit mm/px unit. Week ranges,
# option numbers and unrelated measurements in mm are not calibration data.
_NUMBER = r"[+-]?(?:\d*\.)?\d+(?:[eE][+-]?\d+)?"
_WITH_UNIT = re.compile(
    rf"(?<![\w.,+-])({_NUMBER})\s*mm\s*(?:/|per\s+)(?:px|pixels?)\b", re.I
)
_LABELLED = re.compile(
    r"\bpixel[ _-]*(?:size|spacing)\b\s*(?:is|of|[:=：])?\s*"
    rf"({_NUMBER})\s*(?:mm\b)?(?=\s*(?:$|[.,;?!](?!\d)|\())", re.I
)


def ga_pixel_size(question: str, explicit: Optional[float]) -> float:
    """Resolve input metadata and unambiguous spacings in the single-image prompt."""
    sizes = {
        positive_pixel_size(v)
        for pattern in (_WITH_UNIT, _LABELLED)
        for v in pattern.findall(question)
    }
    if explicit is not None:
        sizes.add(positive_pixel_size(explicit))
    if len(sizes) > 1:
        raise ValueError("Conflicting GA pixel sizes in the question or pixel_size metadata")
    if not sizes:
        raise ValueError(
            "GA requires image spacing in mm/pixel. Pass --pixel_size, supply "
            "metadata['pixel_size'], or include a spacing such as '0.1192 mm/pixel' in the question."
        )
    return sizes.pop()
