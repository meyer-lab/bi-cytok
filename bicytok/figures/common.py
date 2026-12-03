"""
Figure build entry point and layout helpers.

Each manuscript figure is a module in this package exposing `makeFigure()`:
`figure<N>.py` for main figures and `figureS_<name>.py` for supplements. Panels
are axes named in a mosaic layout (`panel_figure`), drawn by functions, and
lettered in reading order by `label_panels`. `fbuild <ID>` saves the figure
to output/figure<ID>.<ext> and records each panel's letter in
output/_panels.yml, which the manuscript's `panel`/`fig` shortcodes read.
Slow computations are cached (`cache`) in output/cache/figure<ID>/. With
--tmp, all of this goes to output/tmp/ instead, leaving output/ untouched.
"""

import argparse
import functools
import importlib
import inspect
import pickle
import platform
import shutil
import subprocess
import time
from datetime import datetime
from importlib.metadata import version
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

REPO_DIR = Path(__file__).parents[2]
OUTPUT_DIR = REPO_DIR / "output"
TMP_SUBDIR = "tmp"
FORMATS = ("png", "svg", "pdf")
UNLETTERED_PREFIX = "_"  # mosaic names starting with this get no letter (legends)
PROVENANCE_PACKAGES = ["numpy", "pandas", "scipy", "jax", "jaxopt", "pot", "matplotlib"]

# The build in progress: where it writes, and the cache entries its figure used
_BUILD = {"output": OUTPUT_DIR, "used": set()}


def main():
    """Build a figure: `fbuild 2`, `fbuild S_scan_outliers --svg`."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("figure", help="figure ID: 2 builds figure2.py")
    parser.add_argument(
        "--tmp", action="store_true", help="build into output/tmp/ with its own cache"
    )
    fmt = parser.add_mutually_exclusive_group()
    for ext in FORMATS:
        fmt.add_argument(f"--{ext}", dest="ext", action="store_const", const=ext)
    args = parser.parse_args()
    ext = args.ext or FORMATS[0]

    start = time.time()
    output = OUTPUT_DIR / TMP_SUBDIR if args.tmp else OUTPUT_DIR
    _BUILD["output"] = output
    style.apply_style()
    module = importlib.import_module(f"{__package__}.figure{args.figure}")
    fig = module.makeFigure()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"figure{args.figure}.{ext}"
    fig.savefig(path)
    record_panel_letters(output / "_panels.yml", args.figure, fig)
    prune_cache(module.__name__)
    print(f"Saved {path} in {time.time() - start:.1f} s")


def cache(func):
    """Cache `func`'s result in its figure's cache folder, one entry per call
    (function, code and arguments, defaults included), recomputed when any of
    them change. A provenance record is saved beside each new entry. Pass
    module constants as default arguments, so that changing one is seen."""

    @functools.wraps(func)
    def cached(*args, **kwargs):
        bound = inspect.signature(func).bind(*args, **kwargs)
        bound.apply_defaults()
        key = joblib.hash((inspect.getsource(func), bound.arguments))
        folder = _figure_cache(func.__module__) / func.__name__ / key
        _BUILD["used"].add(folder)
        result_path = folder / "result.pkl"
        if result_path.exists():
            return pickle.loads(result_path.read_bytes())
        start = time.time()
        result = func(*args, **kwargs)
        folder.mkdir(parents=True, exist_ok=True)
        result_path.write_bytes(pickle.dumps(result))
        provenance = _provenance(func, bound.arguments, time.time() - start)
        (folder / "provenance.yaml").write_text(
            yaml.safe_dump(provenance, sort_keys=False)
        )
        return result

    return cached


def prune_cache(module: str) -> None:
    """Delete the cache entries of figure `module` that its build did not use."""
    for entry in _figure_cache(module).glob("*/*"):
        if entry not in _BUILD["used"]:
            shutil.rmtree(entry)
    for func_dir in _figure_cache(module).glob("*"):
        if not any(func_dir.iterdir()):
            func_dir.rmdir()


def _figure_cache(module: str) -> Path:
    return _BUILD["output"] / "cache" / module.rpartition(".")[2]


def _provenance(func, arguments: dict, duration: float) -> dict:
    """What a cache entry was computed from: arguments, code version (the
    commit and any uncommitted changes), package versions, and when."""

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=REPO_DIR, capture_output=True, text=True
        ).stdout.rstrip()

    return {
        "function": f"{func.__module__}.{func.__name__}",
        "arguments": {
            k: v if isinstance(v, str | int | float | bool) else repr(v)
            for k, v in arguments.items()
        },
        "computed": datetime.now().isoformat(timespec="seconds"),
        "duration_s": round(duration, 1),
        "commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": git("status", "--porcelain").splitlines(),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in PROVENANCE_PACKAGES},
    }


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


def record_panel_letters(path: Path, figure: str, fig: Figure) -> None:
    """Store `fig`'s panel letters under `fig<figure>` in `path`."""
    letters = {t.get_gid(): t.get_text() for t in fig.findobj(Text) if t.get_gid()}
    panels = (yaml.safe_load(path.read_text()) if path.exists() else None) or {}
    panels[f"fig{figure}"] = letters
    path.write_text(yaml.safe_dump(panels, sort_keys=False))
