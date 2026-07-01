import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from latrack.curated_hardcase_utils import (
    find_best_original_match,
    normalize_hardcase_stem,
)


def test_normalize_hardcase_stem_removes_case_decorations() -> None:
    overlay = "00150_rs05272_jpg_rf_9e5d_predicted_latrack.jpg"
    original = "rs05272_jpg.rf.9e5d.jpg"
    assert normalize_hardcase_stem(overlay) == normalize_hardcase_stem(original)


def test_normalize_hardcase_stem_removes_hc_prefix() -> None:
    overlay = "HC_000001_MP4-0000_jpg.rf.126656_overlay.jpg"
    original = "-_MP4-0000_jpg.rf.126656.jpg"
    assert normalize_hardcase_stem(overlay) == normalize_hardcase_stem(original)


def test_find_best_original_match_prefers_exact_normalized_stem() -> None:
    overlay = Path("00150_rs05272_jpg_rf_hash_predicted_latrack.jpg")
    sources = [
        Path("rs05271_jpg.rf.other.jpg"),
        Path("rs05272_jpg.rf.hash.jpg"),
    ]
    match, score, method = find_best_original_match(overlay, sources)
    assert match == sources[1]
    assert score == 1.0
    assert method == "exact_normalized_stem"


def test_find_best_original_match_rejects_unsafe_match() -> None:
    overlay = Path("unrelated_overlay.jpg")
    sources = [Path("different_source.jpg")]
    match, score, method = find_best_original_match(overlay, sources)
    assert match is None
    assert score < 0.55
    assert method == "no_match"
