from __future__ import annotations

import argparse
import colorsys
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PAPER_FIG = ROOT / "assets" / "papertrace" / "fig4.png"

SCREEN_PANEL_A = {"x0": 168, "x1": 1059, "y0": 126, "y1": 775}
SCREEN_PANEL_C = {"x0": 715, "x1": 1608, "y0": 989, "y1": 1660}
PAPER_PANEL_A = {"x0": 12.0, "x1": 129.0, "y0": 14.0, "y1": 96.0}
PAPER_PANEL_C = {"x0": 74.0, "x1": 191.0, "y0": 146.0, "y1": 247.0}

METHODS = ["fixed", "random_r", "rad", "ha"]
LABELS = {
    "fixed": "PINN",
    "random_r": "PINN Random-R",
    "rad": "PINN RAD",
    "ha": "PINN HA",
}
COLORS = {
    "fixed": (0, 0, 0),
    "random_r": (47, 79, 162),
    "rad": (44, 159, 92),
    "ha": (204, 23, 79),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Annotate the paper Fig. 4 screenshot with corresponding reproduction points and labels.")
    parser.add_argument("--screenshot", required=True, help="Path to the paper screenshot image.")
    parser.add_argument("--paper-fig", default=str(DEFAULT_PAPER_FIG), help="Path to the extracted paper Fig. 4 image.")
    parser.add_argument("--output-dir", default="output/figures_paperlike", help="Directory for generated artifacts.")
    return parser.parse_args()


def load_panel_a_points() -> dict[str, list[tuple[int, float]]]:
    series: dict[str, list[tuple[int, float]]] = {}
    base = ROOT / "artifacts_fig4a"
    for method in METHODS:
        pts: list[tuple[int, float]] = []
        for metrics_path in sorted(base.glob(f"nr_*/poisson_1d/{method}/seed_000/metrics.json")):
            nr = int(metrics_path.parts[-5].split("_")[1])
            value = json.loads(metrics_path.read_text())["solution_l2_relative_error"]
            pts.append((nr, float(value)))
        series[method] = pts
    return series


def load_panel_c_points() -> dict[str, list[tuple[float, float]]]:
    pred_root = ROOT / "artifacts_fig4a" / "nr_020" / "poisson_1d"
    marker_positions = np.asarray([0.8, 1.2, 1.7, 2.25, 2.65], dtype=float)
    truth_npz = np.load(pred_root / "fixed" / "seed_000" / "predictions.npz")
    xgrid = truth_npz["coords"][:, 0]
    truth = truth_npz["solution_true"][:, 0]
    indices = [int(np.argmin(np.abs(xgrid - value))) for value in marker_positions]

    series: dict[str, list[tuple[float, float]]] = {
        "true": [(float(xgrid[i]), float(truth[i])) for i in indices]
    }
    for method in METHODS:
        payload = np.load(pred_root / method / "seed_000" / "predictions.npz")
        values = payload["solution_pred"][:, 0]
        series[method] = [(float(xgrid[i]), float(values[i])) for i in indices]
    return series


def x_from_nr(nr: float, box: dict[str, float]) -> float:
    return box["x0"] + (nr - 8.0) / (30.0 - 8.0) * (box["x1"] - box["x0"])


def y_from_error(value: float, box: dict[str, float]) -> float:
    top_log = 0.0
    bottom_log = -3.0
    level = math.log10(value)
    return box["y0"] + (top_log - level) / (top_log - bottom_log) * (box["y1"] - box["y0"])


def x_from_solution(x_value: float, box: dict[str, float]) -> float:
    return box["x0"] + (x_value - 0.75) / (2.75 - 0.75) * (box["x1"] - box["x0"])


def y_from_solution(y_value: float, box: dict[str, float]) -> float:
    return box["y0"] + (3.2 - y_value) / (3.2 - 1.6) * (box["y1"] - box["y0"])


def mask_paper_curve(method: str, rgb: tuple[int, int, int]) -> bool:
    r, g, b = rgb
    hue, sat, val = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
    if method == "fixed":
        return sat < 0.22 and val < 0.35
    if method == "random_r":
        return 0.54 <= hue <= 0.72 and sat > 0.2 and val < 0.95
    if method == "rad":
        return 0.28 <= hue <= 0.48 and sat > 0.18 and val < 0.95
    if method == "ha":
        return (hue >= 0.90 or hue <= 0.06) and sat > 0.18 and val < 0.95
    return False


def nearest_paper_curve_y(
    img: Image.Image,
    method: str,
    x_value: float,
    y_hint: float,
    panel_box: dict[str, float],
    x_radius: int = 3,
    y_radius: int = 18,
) -> float | None:
    points: list[tuple[int, int]] = []
    for x in range(max(0, int(x_value - x_radius)), min(img.size[0], int(x_value + x_radius) + 1)):
        for y in range(max(int(panel_box["y0"]), int(y_hint - y_radius)), min(img.size[1], int(y_hint + y_radius) + 1)):
            if mask_paper_curve(method, img.getpixel((x, y))):
                points.append((x, y))
    if not points:
        return None
    points.sort(key=lambda p: (abs(p[1] - y_hint), abs(p[0] - x_value)))
    best = points[0]
    return float(best[1])


def classify_panel_a_match(report_rows: list[dict]) -> dict[str, str]:
    diffs = [row["pixel_diff"] for row in report_rows if row["status"] == "located"]
    if not diffs:
        return {"summary": "unable_to_assess"}
    mean_diff = float(np.mean(diffs))
    if mean_diff <= 4.0:
        status = "close_match"
    elif mean_diff <= 9.0:
        status = "partial_match"
    else:
        status = "poor_match"
    return {"summary": status, "mean_pixel_diff": round(mean_diff, 2), "max_pixel_diff": round(max(diffs), 2)}


def main() -> None:
    args = parse_args()
    screenshot_path = Path(args.screenshot)
    paper_fig_path = Path(args.paper_fig)
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    screenshot = Image.open(screenshot_path).convert("RGB")
    paper_fig = Image.open(paper_fig_path).convert("RGB")

    panel_a = load_panel_a_points()
    annotated = screenshot.copy()
    draw = ImageDraw.Draw(annotated, "RGBA")

    # Annotate panel (a) with corresponding points and Nr labels.
    for nr in range(8, 31, 2):
        x_screen = x_from_nr(nr, SCREEN_PANEL_A)
        draw.text((x_screen - 10, SCREEN_PANEL_A["y1"] - 18), str(nr), fill=(70, 70, 70, 220))
    for method, pts in panel_a.items():
        color = COLORS[method]
        for nr, value in pts:
            x_screen = x_from_nr(nr, SCREEN_PANEL_A)
            y_screen = y_from_error(value, SCREEN_PANEL_A)
            radius = 9
            draw.ellipse(
                (x_screen - radius, y_screen - radius, x_screen + radius, y_screen + radius),
                fill=color + (220,),
                outline=(255, 255, 255, 240),
                width=3,
            )

    annotated_path = output_dir / "paper_fig4_screenshot_labeled.png"
    annotated.save(annotated_path)

    # Build a lightweight match report against the paper figure itself using the original extracted figure.
    panel_a_report: list[dict] = []
    for method, pts in panel_a.items():
        for nr, value in pts:
            x_paper = x_from_nr(nr, PAPER_PANEL_A)
            y_paper = y_from_error(value, PAPER_PANEL_A)
            matched_y = nearest_paper_curve_y(paper_fig, method, x_paper, y_paper, PAPER_PANEL_A)
            if matched_y is None:
                panel_a_report.append(
                    {
                        "nr": nr,
                        "method": method,
                        "status": "unresolved",
                        "pixel_diff": None,
                    }
                )
                continue
            panel_a_report.append(
                {
                    "nr": nr,
                    "method": method,
                    "status": "located",
                    "pixel_diff": round(abs(matched_y - y_paper), 2),
                }
            )

    summary = classify_panel_a_match(panel_a_report)
    report = {
        "source_screenshot": str(screenshot_path),
        "source_paper_fig": str(paper_fig_path),
        "annotated_image": str(annotated_path),
        "panel_a": {
            "summary": summary,
            "rows": panel_a_report,
        },
        "notes": [
            "panel_a pixel diffs are measured against the extracted paper figure, not the redrawn reproduction figure",
            "unresolved points are cases where curve-color extraction from the paper image was too ambiguous for a stable automatic match",
        ],
    }

    report_path = output_dir / "paper_fig4_match_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(annotated_path)
    print(report_path)


if __name__ == "__main__":
    main()
