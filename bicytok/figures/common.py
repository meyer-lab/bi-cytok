"""
Figure build entry point, cache and layout helpers.

Each figure is a module in this package exposing `makeFigure()`: manuscript
figures are `figure<N>.py` and `figureS_<name>.py`, and analyses outside the
manuscript live under `exploratory/`. Panels are axes named in a mosaic layout
(`panel_figure`), drawn by functions, and lettered in reading order by
`label_panels`.

`fbuild 2` saves figure2.py's figure to output/figure2.<ext> and records its
panel letters in output/_panels.yml, read by the manuscript's `panel`/`fig`
shortcodes. `fbuild exploratory/scanning_analyses/scan_synergy` builds an
exploratory module, whose `makeFigure()` may return a dict of named figures,
saved as output/exploratory/scanning_analyses/scan_synergy/<name>.<ext>.
Slow computations are cached (`cache`) per build in output/cache/<build>/.
With --tmp, all of this goes to output/tmp/ instead, leaving output/ untouched.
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

# The build in progress: its name, where it writes, and the cache entries it used
_BUILD = {"name": "", "output": OUTPUT_DIR, "used": set()}


def main():
    """Build a figure: `fbuild 2`, `fbuild S_scan_outliers --svg`,
    `fbuild exploratory/scanning_analyses/scan_synergy --tmp`."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "figure", help="figure ID (2 builds figure2.py) or exploratory module path"
    )
    parser.add_argument(
        "--tmp", action="store_true", help="build into output/tmp/ with its own cache"
    )
    fmt = parser.add_mutually_exclusive_group()
    for ext in FORMATS:
        fmt.add_argument(f"--{ext}", dest="ext", action="store_const", const=ext)
    args = parser.parse_args()
    ext = args.ext or FORMATS[0]

    start = time.time()
    manuscript = "/" not in args.figure
    name = f"figure{args.figure}" if manuscript else args.figure.removesuffix(".py")
    output = OUTPUT_DIR / TMP_SUBDIR if args.tmp else OUTPUT_DIR
    _BUILD.update(name=name, output=output)
    style.apply_style()
    module = importlib.import_module(f"{__package__}.{name.replace('/', '.')}")
    figs = module.makeFigure()
    if isinstance(figs, Figure):
        path = output / f"{name}.{ext}"
        path.parent.mkdir(parents=True, exist_ok=True)
        figs.savefig(path)
    else:  # named figures, replacing the last build's
        path = output / name
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True)
        for fig_name, fig in figs.items():
            fig.savefig(path / f"{fig_name}.{ext}")
    if manuscript:
        record_panel_letters(output / "_panels.yml", args.figure, figs)
    prune_cache()
    print(f"Saved {path} in {time.time() - start:.1f} s")


def cache(func):
    """Cache `func`'s result in the build's cache folder, one entry per call
    (function, code and arguments, defaults included), recomputed when any of
    them change. An entry another build already computed (or, with --tmp, the
    main output's) is copied rather than recomputed. A provenance record is
    saved beside each new entry. Pass module constants as default arguments,
    so that changing one is seen."""

    source = inspect.getsource(func)  # as imported, even if edited mid-build

    @functools.wraps(func)
    def cached(*args, **kwargs):
        bound = inspect.signature(func).bind(*args, **kwargs)
        bound.apply_defaults()
        key = joblib.hash((source, bound.arguments))
        entry = Path(func.__name__) / key
        folder = _build_cache() / entry
        _BUILD["used"].add(folder)
        if not folder.exists():
            roots = {_BUILD["output"] / "cache", OUTPUT_DIR / "cache"}
            found = [e for r in roots for e in r.glob(f"**/{entry}") if e.is_dir()]
            if found:
                shutil.copytree(found[0], folder)
        if folder.exists():
            return pickle.loads((folder / "result.pkl").read_bytes())
        start = time.time()
        result = func(*args, **kwargs)
        folder.mkdir(parents=True)
        (folder / "result.pkl").write_bytes(pickle.dumps(result))
        provenance = _provenance(func, bound.arguments, time.time() - start)
        (folder / "provenance.yaml").write_text(
            yaml.safe_dump(provenance, sort_keys=False)
        )
        return result

    return cached


def prune_cache() -> None:
    """Delete the build's cache entries that it did not use."""
    for entry in _build_cache().glob("*/*"):
        if entry not in _BUILD["used"]:
            shutil.rmtree(entry)
    for func_dir in _build_cache().glob("*"):
        if not any(func_dir.iterdir()):
            func_dir.rmdir()


def _build_cache() -> Path:
    return _BUILD["output"] / "cache" / _BUILD["name"]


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
