"""Preview ego-track labels over hard-case images."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    venv_python = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_python.is_file() and Path(sys.executable).resolve() != venv_python.resolve():
        os.execv(str(venv_python), [str(venv_python), *sys.argv])
    raise SystemExit("OpenCV is required. Activate the project virtual environment first.") from exc

import numpy as np  # noqa: E402


def main() -> None:
    args = parse_args()
    labels_path = resolve_path(args.labels)
    out_dir = resolve_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = json.loads(labels_path.read_text(encoding="utf-8"))
    saved = 0
    for case_id, label in payload.get("labels", {}).items():
        centerline = label.get("ego_centerline", [])
        corridor = label.get("ego_corridor", [])
        if not args.include_empty and not centerline and not corridor:
            continue

        image_path = resolve_path(Path(label.get("image_path", "")))
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            image = np.zeros((720, 1280, 3), dtype=np.uint8)
            draw_text(image, f"missing image: {image_path}", (12, 30), color=(0, 0, 255))

        preview = draw_label(image, case_id, label)
        out_path = out_dir / f"{case_id}_ego_label_preview.jpg"
        cv2.imwrite(str(out_path), preview)
        saved += 1

    print(f"saved previews: {saved}")
    print(f"out: {out_dir.relative_to(PROJECT_ROOT) if out_dir.is_relative_to(PROJECT_ROOT) else out_dir}")


def draw_label(image: np.ndarray, case_id: str, label: dict) -> np.ndarray:
    output = image.copy()
    corridor = np.asarray(label.get("ego_corridor", []), dtype=np.float32)
    if corridor.ndim == 2 and corridor.shape[0] >= 3 and corridor.shape[1] == 2:
        poly = np.rint(corridor).astype(np.int32)
        overlay = output.copy()
        cv2.fillPoly(overlay, [poly], (255, 160, 40))
        output = cv2.addWeighted(output, 0.70, overlay, 0.30, 0)
        cv2.polylines(output, [poly], True, (255, 220, 80), 2, cv2.LINE_AA)

    centerline = np.asarray(label.get("ego_centerline", []), dtype=np.float32)
    if centerline.ndim == 2 and centerline.shape[0] >= 2 and centerline.shape[1] == 2:
        pts = np.rint(centerline).astype(np.int32)
        cv2.polylines(output, [pts], False, (0, 220, 255), 5, cv2.LINE_AA)
        for point in pts:
            cv2.circle(output, tuple(point), 4, (0, 180, 255), -1, cv2.LINE_AA)

    lines = [
        f"case_id={case_id} severity={label.get('severity', '')}",
        f"scene={','.join(label.get('scene_tags', []))}",
        f"failure={','.join(label.get('failure_tags', []))}",
    ]
    for index, line in enumerate(lines):
        draw_text(output, line, (12, 24 + index * 22))
    return output


def draw_text(image: np.ndarray, text: str, origin: tuple[int, int], color=(0, 220, 255)) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview ego-track labels.")
    parser.add_argument("--labels", type=Path, default=PROJECT_ROOT / "data" / "hard_cases" / "labels" / "ego_track_labels_template.json")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "images" / "ego_label_preview")
    parser.add_argument("--include-empty", action="store_true")
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


if __name__ == "__main__":
    main()
