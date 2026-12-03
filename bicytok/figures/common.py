"""
Figure build entry point and layout helpers.

Each manuscript figure is a module in this package exposing `makeFigure()`:
`figure<N>.py` for main figures and `figureS_<name>.py` for supplements. Panels
are axes named in a mosaic layout (`panel_figure`), drawn by functions, and
lettered in reading order by `label_panels`. `fbuild <ID>` saves the figure
to output/figure<ID>.<ext> and records each panel's letter in
output/_panels.yml, which the manuscript's `panel`/`fig` shortcodes read.
"""

import argparse
import importlib
import time
from pathlib import Path
from string import ascii_lowercase

import joblib
import matplotlib
import yaml
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text

from . import style

matplotlib.use("AGG")

OUTPUT_DIR = Path(__file__).parents[2] / "output"
PANELS_PATH = OUTPUT_DIR / "_panels.yml"
FORMATS = ("png", "svg", "pdf")
UNLETTERED_PREFIX = "_"  # mosaic names starting with this get no letter (legends)

# Disk cache for slow computations, keyed on function code and arguments (defaults
# included): pass module constants as default arguments so changing them invalidates it
cache = joblib.Memory(OUTPUT_DIR / "cache", verbose=0).cache


def main():
    """Build a figure: `fbuild 2`, `fbuild S_scan_outliers --svg`."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("figure", help="figure ID: 2 builds figure2.py")
    fmt = parser.add_mutually_exclusive_group()
    for ext in FORMATS:
        fmt.add_argument(f"--{ext}", dest="ext", action="store_const", const=ext)
    args = parser.parse_args()
    ext = args.ext or FORMATS[0]

    start = time.time()
    style.apply_style()
    module = importlib.import_module(f"{__package__}.figure{args.figure}")
    fig = module.makeFigure()
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / f"figure{args.figure}.{ext}"
    fig.savefig(path)
    record_panel_letters(args.figure, fig)
    print(f"Saved {path} in {time.time() - start:.1f} s")


def panel_figure(
    layout: list[list[str]],
    height: float,
    width: float = style.FIGURE_WIDTH_DOUBLE,
    **kwargs,
) -> tuple[Figure, dict[str, Axes]]:
    """A figure at print size with one axes per panel named in `layout` (a
    `subplot_mosaic` grid; "." leaves a cell empty)."""
    return plt.subplot_mosaic(
        layout, figsize=(width, height), layout="constrained", **kwargs
    )


def label_panels(fig: Figure, axd: dict[str, Axes]) -> None:
    """Letter each panel a, b, c, ... in reading order, aligned with the left
    edge of its labels. Call after drawing, as it measures the drawn panels."""
    fig.draw_without_rendering()
    panels = {n: ax for n, ax in axd.items() if not n.startswith(UNLETTERED_PREFIX)}
    reading = sorted(
        panels.items(),
        key=lambda item: (
            -round(item[1].get_position().y1, 2),
            item[1].get_position().x0,
        ),
    )
    for letter, (name, ax) in zip(ascii_lowercase, reading, strict=False):
        tight, box = ax.get_tightbbox(), ax.bbox
        ax.set_title(
            letter,
            loc="left",
            x=(tight.x0 - box.x0) / box.width,
            fontsize=style.FONT_SIZE_PANEL_LABEL,
            fontweight="bold",
            gid=name,
        )


def record_panel_letters(figure: str, fig: Figure) -> None:
    """Store `fig`'s panel letters under `fig<figure>` in `PANELS_PATH`."""
    letters = {t.get_gid(): t.get_text() for t in fig.findobj(Text) if t.get_gid()}
    panels = (
        yaml.safe_load(PANELS_PATH.read_text()) if PANELS_PATH.exists() else None
    ) or {}
    panels[f"fig{figure}"] = letters
    PANELS_PATH.write_text(yaml.safe_dump(panels, sort_keys=False))
