"""Utilities for pairing manually curated overlays with source images."""

from __future__ import annotations

import re
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_MIN_MATCH_SCORE = 0.55

_CASE_PREFIX_RE = re.compile(r"^(?:hc[\s_.-]*\d+|\d{3,})[\s_.-]+", re.IGNORECASE)
_SUFFIX_RE = re.compile(
    r"(?:[\s_.-]*(?:predicted_latrack|predicted|overlay|geom_refined|compare))+$",
    re.IGNORECASE,
)
_SEPARATOR_RE = re.compile(r"[\s_.-]+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_hardcase_stem(path_or_name: str) -> str:
    """Return a compact matching key for a curated overlay or source image."""
    value = Path(str(path_or_name)).name.lower()
    value = Path(value).stem
    value = _strip_decorations(value)
    value = _SEPARATOR_RE.sub("", value)
    return _NON_ALNUM_RE.sub("", value)


def find_best_original_match(
    overlay_path: Path,
    source_images: list[Path],
    min_score: float = DEFAULT_MIN_MATCH_SCORE,
) -> tuple[Path | None, float, str]:
    """Find the safest source-image match for an overlay.

    Matching is deterministic and ordered by exact normalized stem, substring
    containment, then token overlap. Scores are in the range [0, 1].
    """
    overlay_path = Path(overlay_path)
    overlay_key = normalize_hardcase_stem(overlay_path.name)
    overlay_tokens = _matching_tokens(overlay_path.name)
    best_path: Path | None = None
    best_score = 0.0
    best_method = "no_match"

    for source_path in source_images:
        source_path = Path(source_path)
        source_key = normalize_hardcase_stem(source_path.name)
        if not source_key:
            continue

        if overlay_key == source_key:
            return source_path, 1.0, "exact_normalized_stem"

        score = 0.0
        method = "no_match"
        if source_key in overlay_key or overlay_key in source_key:
            shorter = min(len(source_key), len(overlay_key))
            longer = max(len(source_key), len(overlay_key), 1)
            score = 0.80 + 0.19 * (shorter / longer)
            method = "substring"
        else:
            source_tokens = _matching_tokens(source_path.name)
            intersection = overlay_tokens & source_tokens
            if intersection:
                union = overlay_tokens | source_tokens
                coverage = len(intersection) / max(len(source_tokens), 1)
                jaccard = len(intersection) / max(len(union), 1)
                score = 0.65 * coverage + 0.35 * jaccard
                method = "token_overlap"

        if score > best_score:
            best_path = source_path
            best_score = score
            best_method = method

    if best_path is None or best_score < float(min_score):
        return None, best_score, best_method
    return best_path, best_score, best_method


def _strip_decorations(value: str) -> str:
    previous = None
    while value != previous:
        previous = value
        value = _CASE_PREFIX_RE.sub("", value)
        value = _SUFFIX_RE.sub("", value)
    return value.strip(" ._-")


def _matching_tokens(path_or_name: str) -> set[str]:
    value = Path(str(path_or_name)).name.lower()
    value = Path(value).stem
    value = _strip_decorations(value)
    tokens = {
        token
        for token in _NON_ALNUM_RE.sub(" ", value).split()
        if token and token not in {"jpg", "jpeg", "png", "rf"}
    }
    return tokens
