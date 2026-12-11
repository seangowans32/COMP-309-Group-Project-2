"""Build the approximate neighbourhood map used by frontend/index.html.

The raw data has a latitude and longitude for every theft, but no
neighbourhood boundary shapes. So each neighbourhood's area is estimated:

1. Take the median theft location of each neighbourhood as its centre.
2. Give every neighbourhood the part of the city that is closer to its
   centre than to any other centre (a Voronoi cell).
3. Clip the cells to the outline of the city, the convex hull of all thefts.

These are approximate areas, not the official boundaries. The result is
written between the MAP_DATA markers in frontend/index.html.

Run from the project root:  python src/make_map_data.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "auto_theft.csv"
NAMES = ROOT / "data" / "neighbourhoods.csv"
PAGE = ROOT / "frontend" / "index.html"
WIDTH = 1000  # SVG units across the map


def convex_hull(points: np.ndarray) -> np.ndarray:
    pts = sorted(map(tuple, np.unique(points, axis=0)))

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and (
                (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])
            ) <= 0:
                out.pop()
            out.append(p)
        return out

    lower, upper = half(pts), half(reversed(pts))
    return np.array(lower[:-1] + upper[:-1])


def clip(poly: list[tuple[float, float]], a: float, b: float, c: float) -> list[tuple[float, float]]:
    """Keep the part of a convex polygon where a*x + b*y <= c."""
    out = []
    for i, p in enumerate(poly):
        q = poly[(i + 1) % len(poly)]
        fp, fq = a * p[0] + b * p[1] - c, a * q[0] + b * q[1] - c
        if fp <= 0:
            out.append(p)
        if (fp < 0 < fq) or (fq < 0 < fp):
            t = fp / (fp - fq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def centroid(poly: list[tuple[float, float]]) -> tuple[float, float]:
    area = cx = cy = 0.0
    for i, p in enumerate(poly):
        q = poly[(i + 1) % len(poly)]
        cross = p[0] * q[1] - q[0] * p[1]
        area += cross
        cx += (p[0] + q[0]) * cross
        cy += (p[1] + q[1]) * cross
    area /= 2
    return cx / (6 * area), cy / (6 * area)


def main() -> None:
    raw = pd.read_csv(RAW, encoding="utf-8-sig", low_memory=False,
                      usecols=["HOOD_158", "LONG_WGS84", "LAT_WGS84"])
    raw = raw[(raw["LAT_WGS84"].between(43.5, 44.0)) & (raw["LONG_WGS84"].between(-79.8, -79.0))]
    raw["HOOD_158"] = pd.to_numeric(raw["HOOD_158"], errors="coerce")
    raw = raw.dropna(subset=["HOOD_158"])
    names = pd.read_csv(NAMES).set_index("HOOD_158")["neighbourhood"]

    # Flatten longitude so that distances are roughly right at Toronto's latitude.
    scale = np.cos(np.radians(43.7))
    raw["x"] = (raw["LONG_WGS84"] + 79.8) * scale
    raw["y"] = raw["LAT_WGS84"]
    centres = raw.groupby("HOOD_158")[["x", "y"]].median()

    hull = convex_hull(raw[["x", "y"]].to_numpy())
    min_x, min_y = hull.min(axis=0)
    max_x, max_y = hull.max(axis=0)
    unit = WIDTH / (max_x - min_x)
    height = round((max_y - min_y) * unit)

    def to_svg(p):  # SVG y grows downward, latitude grows upward
        return round((p[0] - min_x) * unit, 1), round((max_y - p[1]) * unit, 1)

    sites = centres.to_numpy()
    ids = centres.index.to_list()
    shapes = {}
    for i, hood in enumerate(ids):
        poly = [tuple(p) for p in hull]
        for j in range(len(ids)):
            if i == j or not poly:
                continue
            # Points closer to site i than to site j.
            d = sites[j] - sites[i]
            mid = (sites[i] + sites[j]) / 2
            poly = clip(poly, d[0], d[1], d[0] * mid[0] + d[1] * mid[1])
        if len(poly) < 3:
            continue
        svg_poly = [to_svg(p) for p in poly]
        cx, cy = centroid(svg_poly)
        name = names.get(int(hood))
        if name is None:
            continue
        shapes[name] = {
            "d": "M" + "L".join(f"{x} {y}" for x, y in svg_poly) + "Z",
            "c": [round(cx, 1), round(cy, 1)],
        }

    outline = "M" + "L".join(f"{x} {y}" for x, y in map(to_svg, hull)) + "Z"
    payload = {"width": WIDTH, "height": height, "outline": outline, "shapes": shapes}
    block = "/*MAP_DATA_START*/const MAP = " + json.dumps(payload, separators=(",", ":")) + ";/*MAP_DATA_END*/"

    page = PAGE.read_text(encoding="utf-8")
    if "/*MAP_DATA_START*/" in page:
        page = re.sub(r"/\*MAP_DATA_START\*/.*?/\*MAP_DATA_END\*/", lambda _: block, page, flags=re.S)
        PAGE.write_text(page, encoding="utf-8")
        print(f"Updated map data in {PAGE.name}: {len(shapes)} neighbourhoods, {len(block) // 1024} KB")
    else:
        # First run, before the page has its markers: print a preview SVG for checking the shapes.
        preview = ROOT / "map_preview.svg"
        paths = "".join(f'<path d="{s["d"]}" fill="#dbeafe" stroke="#1e3a8a" stroke-width="1"/>' for s in shapes.values())
        preview.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}">{paths}</svg>')
        print(f"Wrote preview {preview} with {len(shapes)} shapes ({len(block) // 1024} KB of data)")


if __name__ == "__main__":
    main()
